"""Target-PC benchmark + failure-path checks. Run it ON the inspection PC:

    python -m vision_platform.benchmark [--model MODEL_ID] [--images 40] [--video PATH] [--camera 0]
                                        [--with-training] [--skip-failures]

Measures (CPU only): startup, model / specialist load, per-image decode / YOLO / specialist / end-to-end latency,
sustained real-time video throughput through the POC2 live core (AI fps, dropped frames, latency, FINISH latency),
process CPU / memory, camera capture rate, training impact on live inspection (training in its own low-priority
process) and that training never touches the deployed model. Failure paths: camera unavailable, invalid video,
model-load failure, CSV write failure, interrupted training, cancellation, shutdown.
Results are compared with the ASSUMED limits in platform_config.yaml (benchmark:) - confirm them with the line's
real cycle time. Report: workspace/benchmarks/benchmark_<timestamp>.json + .md
"""
import argparse
import hashlib
import json
import os
import platform as _pf
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np


def cpu_name():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        return _pf.processor()


def stats(xs):
    if not xs:
        return None
    a = np.array(xs, float)
    return {"n": len(xs), "mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}


class Sampler:
    """Process CPU % (100 = all cores) and RSS memory, sampled every 0.5 s on a thread."""

    def __init__(self):
        import psutil
        self.p = psutil.Process()
        self.cpu, self.mem, self._stop = [], [], False
        self.p.cpu_percent(None)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        import psutil
        n = psutil.cpu_count() or 1
        while not self._stop:
            time.sleep(0.5)
            self.cpu.append(self.p.cpu_percent(None) / n)
            self.mem.append(self.p.memory_info().rss / 2 ** 20)

    def stop(self):
        self._stop = True
        self.t.join(timeout=2)
        return {"cpu_percent": stats(self.cpu), "rss_mb": stats(self.mem)}


def bench_images(p, model, n_images):
    from .pipeline_adapter import run_pipeline_on_image
    from .services.inference import read_image
    imgs = [m for m in p.datasets.list_images(split="val")] or p.datasets.list_images()
    imgs = imgs[:n_images]
    loaded = p.model_cache.get(model["id"])
    handle, spec = p.evaluation.specialist_handle("deployed")
    dec, yolo, spec_ms, total, sizes = [], [], [], [], set()
    samp = Sampler()
    for m in imgs:
        t0 = time.perf_counter()
        img = read_image(p.datasets.image_path(m["id"]))
        t1 = time.perf_counter()
        dets = loaded.predict(img)
        t2 = time.perf_counter()
        req = []
        if m.get("product_id"):
            r = p.evaluation._variant_revision(m["product_id"], m["variant_id"])
            req = list(p.catalog.expected_counts(r)) if r else []
        _, info = run_pipeline_on_image(p.cfg, img, dets, handle, req)
        t3 = time.perf_counter()
        dec.append((t1 - t0) * 1000)
        yolo.append((t2 - t1) * 1000)
        if info["specialist_applied"]:
            spec_ms.append((t3 - t2) * 1000)
        total.append((t3 - t0) * 1000)
        sizes.add(f"{img.shape[1]}x{img.shape[0]}")
    return {"images": len(imgs), "resolutions": sorted(sizes), "decode_ms": stats(dec), "yolo_ms": stats(yolo),
            "specialist_ms_when_invoked": stats(spec_ms), "end_to_end_ms": stats(total),
            "specialist": spec["md5"] if spec else None, "resources": samp.stop()}


def bench_live_video(p, model, video, expected, rules, seconds=None):
    """Real-time paced video through the POC2 LiveInspector (newest-frame AI worker), like a camera."""
    import cv2
    from packet_vision.live import LiveInspector
    from .services.live_engine import build_pipeline
    spec = p.specialists.deployed()
    t0 = time.perf_counter()
    pipe, blockers, mode = build_pipeline(p.cfg, model, p.models.weights_path(model["id"]), p.model_cache.get(model["id"]),
                                          expected, rules, p.specialists.weights_path(spec["id"]) if spec else None)
    build_s = time.perf_counter() - t0
    insp = LiveInspector(pipe)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pipe.start_inspection()
    samp = Sampler()
    n, t_start, lat = 0, time.monotonic(), []
    while True:
        ok, frame = cap.read()
        if not ok or (seconds and time.monotonic() - t_start > seconds):
            break
        insp.submit(frame)
        insp.annotate(frame.copy())
        n += 1
        if n % 10 == 0:
            lat.append(insp.last_latency_ms)
        wait = t_start + n / fps - time.monotonic()
        if wait > 0:
            time.sleep(wait)
    wall = time.monotonic() - t_start
    time.sleep(0.3)
    tf = time.perf_counter()
    snap = pipe.finish_inspection()
    finish_ms = (time.perf_counter() - tf) * 1000
    res = samp.stop()
    st = insp.stats()
    t_close = time.perf_counter()
    insp.stop()
    close_ms = (time.perf_counter() - t_close) * 1000
    cap.release()
    return {"video": Path(video).name, "pipeline_build_s": round(build_s, 2), "detector_mode": mode,
            "specialist": pipe.specialist_status, "frames_in": n, "frames_processed": st["frames_processed"],
            "dropped_frames": n - st["frames_processed"], "video_fps": round(fps, 1),
            "ai_fps": round(st["frames_processed"] / wall, 2), "end_to_end_latency_ms": stats(lat),
            "finish_latency_ms": round(finish_ms, 2), "engine_result": snap["state"], "engine_reasons": snap["reasons"],
            "shutdown_ms": round(close_ms, 1), "resources": res,
            "note": "dropped frames are by design: the AI always takes the newest frame (POC2 live core)"}


def bench_camera(index, seconds=5):
    import cv2
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    open_s = time.perf_counter() - t0
    if not cap.isOpened():
        return {"index": index, "available": False, "message": "camera could not be opened"}
    n, t1, shape = 0, time.perf_counter(), None
    while time.perf_counter() - t1 < seconds:
        ok, f = cap.read()
        if ok:
            n += 1
            shape = f.shape
    cap.release()
    return {"index": index, "available": n > 0, "open_s": round(open_s, 2), "frames": n,
            "capture_fps": round(n / seconds, 1), "resolution": f"{shape[1]}x{shape[0]}" if shape else None,
            "note": "capture only - no physical packets were inspected (hardware validation pending)"}


def failure_paths(p, model, rev):
    """Each failure must be reported, never turned into a PASS."""
    out = {}
    from .services.inference import InferenceError, LoadedModel
    from .services.inspection import InspectionService, InspectionUnavailable, RecordWriteError
    from .services.inspection import open_source
    tries = [("camera_unavailable", {"camera_index": 9})]
    for name, content in (("empty.mp4", b""), ("garbage.mp4", b"not a video" * 100)):
        f = Path(tempfile.gettempdir()) / f"vp_bench_{name}"
        f.write_bytes(content)
        tries.append((f"invalid_video_{name}", {"video_path": f}))
    for key, kw in tries:
        try:
            cap = open_source(**kw)[0]
            cap.release()
            out[key] = "NOT DETECTED (bad)"
        except InspectionUnavailable as e:
            out[key] = f"reported: {e}"
    for _, kw in tries[1:]:
        kw["video_path"].unlink()
    # model load failure
    bad = Path(tempfile.gettempdir()) / "vp_bench_corrupt.pt"
    bad.write_bytes(b"corrupt" * 1000)
    try:
        LoadedModel({**model, "id": "corrupt"}, bad, p.cfg["inference"])
        out["model_load_failure"] = "NOT DETECTED (bad)"
    except (InferenceError, Exception) as e:
        out["model_load_failure"] = f"reported: {type(e).__name__}: {str(e)[:120]}"
    bad.unlink()
    # CSV write failure: the records folder is replaced by a FILE -> every write fails
    tmp = Path(tempfile.mkdtemp())
    (tmp / "records").write_text("blocks the folder")
    svc = InspectionService(p.ws, p.cfg, p.catalog, p.models, p.model_cache, p.evaluation, p.specialists)
    svc.records_dir = tmp / "records"
    st = {"product": {"name": "x"}, "variant": {"name": "y"}, "revision": rev, "model": model, "specialist": None}
    try:
        svc.append_record("image", st, {"result": "PASS", "reasons": [], "expected": {}, "detected": {},
                                        "missing": {}, "duplicates": {}, "unexpected": {}}, "bench")
        out["csv_write_failure"] = "NOT DETECTED (bad)"
    except RecordWriteError as e:
        out["csv_write_failure"] = f"reported: {str(e)[:140]}"
    return out


def bench_training(p, model, video, expected, rules, seconds):
    """Live throughput while a real training job runs; deployed weights must stay byte-identical."""
    dep = p.models.deployed_model()
    before = hashlib.md5(p.models.weights_path(dep["id"]).read_bytes(), usedforsecurity=False).hexdigest() if dep else None
    versions = [v for v in p.datasets.list_versions() if v["trainable"]]
    if not versions:
        return {"skipped": "no trainable dataset version"}
    n_models = len(p.models.list_models())
    base = {"type": "model", "model_id": dep["id"]} if dep else next(       # YOLOv8n start weights
        sp for _, sp in p.training.base_options() if sp["type"] == "weights" and sp.get("architecture") == "yolov8n")
    j = p.training.start(versions[-1]["version"], base, epochs=50, imgsz=320, batch=8, name="benchmark contention")
    t0 = time.time()
    while not p.training.progress(j["id"]).get("phase") and time.time() - t0 < 120:
        time.sleep(1)
    live = bench_live_video(p, model, video, expected, rules, seconds=seconds)
    tc = time.perf_counter()
    j = p.training.cancel(j["id"])
    cancel_s = time.perf_counter() - tc
    # interrupted training: start, kill the worker process, the job must not look successful
    j2 = p.training.start(versions[-1]["version"], base, epochs=50, imgsz=160, batch=8, name="benchmark interrupt")
    time.sleep(8)
    import psutil
    try:
        psutil.Process(j2["pid"]).kill()
    except Exception:
        pass
    time.sleep(2)
    j2 = p.training.refresh(j2["id"])
    after = hashlib.md5(p.models.weights_path(dep["id"]).read_bytes(), usedforsecurity=False).hexdigest() if dep else None
    return {"live_during_training": live, "training_threads": j["params"]["threads"],
            "cancel_status": j["status"], "cancel_seconds": round(cancel_s, 1),
            "killed_job_status": j2["status"], "killed_job_error": j2.get("error"),
            "models_registered_by_cancelled_or_killed_jobs": len(p.models.list_models()) - n_models,
            "deployed_model_unchanged": before == after if dep else "no deployed model"}


def run(args):
    import psutil
    from .core import Platform
    t0 = time.perf_counter()
    p = Platform()
    startup_s = time.perf_counter() - t0
    model = p.models.get_model(args.model) if args.model else (p.models.deployed_model() or p.models.list_models()[-1])
    t1 = time.perf_counter()
    p.model_cache.get(model["id"])
    model_load_s = time.perf_counter() - t1
    t2 = time.perf_counter()
    handle, spec = p.evaluation.specialist_handle("deployed")
    spec_load_s = time.perf_counter() - t2
    vids = p.datasets.list_videos()
    video = Path(args.video) if args.video else (p.datasets.video_path(vids[0]["id"]) if vids else None)
    rev, expected, rules = None, None, None
    for prod, var in p.catalog.variants():
        r = p.catalog.active_revision(prod["id"], var["id"]) or p.catalog.latest_revision(prod["id"], var["id"])
        if r and (not vids or (vids[0].get("product_id"), vids[0].get("variant_id")) == (prod["id"], var["id"])):
            rev, expected, rules = r, p.catalog.expected_counts(r), r["rules"]
            break
    rep = {"generated_at": datetime.now().isoformat(timespec="seconds"),
           "machine": {"cpu": cpu_name(), "logical_cores": psutil.cpu_count(), "physical_cores": psutil.cpu_count(False),
                       "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1), "os": _pf.platform(),
                       "python": _pf.python_version(), "gpu_used": False},
           "model": {"id": model["id"], "version": model["version"], "md5": model["md5"]},
           "specialist": {"md5": spec["md5"] if spec else None, "status": handle.status if handle else "none"},
           "startup": {"platform_init_s": round(startup_s, 2), "model_load_s": round(model_load_s, 2),
                       "specialist_load_s": round(spec_load_s, 2)}}
    rep["images"] = bench_images(p, model, args.images)
    if video is not None and expected:
        rep["live_video"] = bench_live_video(p, model, video, expected, rules)
        if args.with_training:
            rep["training_contention"] = bench_training(p, model, video, expected, rules, seconds=20)
    rep["camera"] = bench_camera(args.camera) if args.camera is not None else {"skipped": True}
    if not args.skip_failures and rev is not None:
        rep["failure_paths"] = failure_paths(p, model, rev)
    lim = p.cfg["benchmark"]
    checks = []

    def chk(name, value, limit, ok):
        checks.append({"check": name, "value": value, "limit": limit, "ok": bool(ok)})
    e2e = rep["images"]["end_to_end_ms"]
    if e2e:
        chk("image p95 end-to-end ms", e2e["p95"], f"<= {lim['max_image_latency_ms']}", e2e["p95"] <= lim["max_image_latency_ms"])
    if "live_video" in rep:
        lv = rep["live_video"]
        chk("live AI fps", lv["ai_fps"], f">= {lim['min_live_ai_fps']}", lv["ai_fps"] >= lim["min_live_ai_fps"])
        chk("FINISH latency ms", lv["finish_latency_ms"], f"<= {lim['max_finish_latency_ms']}",
            lv["finish_latency_ms"] <= lim["max_finish_latency_ms"])
        cpu = (lv["resources"]["cpu_percent"] or {}).get("p95", 0)
        chk("live CPU % p95", cpu, f"<= {lim['max_cpu_percent']}", cpu <= lim["max_cpu_percent"])
    if "training_contention" in rep and "live_during_training" in rep["training_contention"]:
        tl = rep["training_contention"]["live_during_training"]
        chk("live AI fps during training", tl["ai_fps"], f">= {lim['min_live_ai_fps']}", tl["ai_fps"] >= lim["min_live_ai_fps"])
        chk("deployed model unchanged by training", rep["training_contention"]["deployed_model_unchanged"], True,
            rep["training_contention"]["deployed_model_unchanged"] in (True, "no deployed model"))
    for k, v in (rep.get("failure_paths") or {}).items():
        chk(f"failure path: {k}", v, "reported", "NOT DETECTED" not in str(v))
    rep["checks"] = checks
    rep["assumptions"] = ["latency / fps / CPU limits in platform_config.yaml are ASSUMED - confirm with the real line "
                          "cycle time", "physical packets in front of the production camera were NOT tested",
                          "this PC is treated as the target PC only if it is the inspection PC"]
    d = p.ws / "benchmarks"
    d.mkdir(parents=True, exist_ok=True)
    stem = f"benchmark_{datetime.now():%Y%m%d_%H%M%S}"
    (d / f"{stem}.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    md = [f"# Benchmark — {rep['generated_at']}", "", f"**Machine:** {rep['machine']}", "",
          f"Model v{model['version']} ({model['md5'][:10]}) · specialist {rep['specialist']}", "",
          "| check | value | limit | |", "|---|---|---|---|"]
    md += [f"| {c['check']} | {c['value']} | {c['limit']} | {'OK' if c['ok'] else 'FAIL'} |" for c in checks]
    md += ["", "```json", json.dumps({k: v for k, v in rep.items() if k not in ("checks",)}, indent=1, default=str),
           "```", "", "Assumptions:"] + [f"- {a}" for a in rep["assumptions"]]
    (d / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    rep["path"] = str(d / f"{stem}.md")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--images", type=int, default=40)
    ap.add_argument("--video")
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--with-training", action="store_true")
    ap.add_argument("--skip-failures", action="store_true")
    rep = run(ap.parse_args())
    for c in rep["checks"]:
        print(("OK   " if c["ok"] else "FAIL ") + f"{c['check']}: {c['value']} (limit {c['limit']})")
    print(rep["path"])


if __name__ == "__main__":
    main()
