"""Training worker process:  python -m vision_platform.jobs.train_worker <job_dir>

Reads job.json, lets the job's model adapter train on CPU (any trainable architecture), writes progress.json after
every epoch, and registers the best checkpoint as a CANDIDATE model with its lineage. Honours cancel.flag between
batches. Every outcome ends in job.json.
"""
import json
import sys
import time
import traceback
from pathlib import Path

PLATFORM_ROOT = Path(__file__).resolve().parents[2]
if str(PLATFORM_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATFORM_ROOT))

from vision_platform.storage import Workspace, now_iso, read_json, write_json  # noqa: E402


def log(msg):
    print(f"[{now_iso()}] {msg}", flush=True)


def main(job_dir):
    """Generic worker: the job's model adapter trains (vision_platform.adapters); this module only handles progress,
    cancellation and registration of the CANDIDATE with its lineage."""
    job_dir = Path(job_dir)
    job = read_json(job_dir / "job.json")
    p = job["params"]

    def update(**kw):
        j = read_json(job_dir / "job.json")
        j.update(kw)
        write_json(job_dir / "job.json", j)

    def progress(**kw):
        cur = read_json(job_dir / "progress.json", {})
        cur.update(kw, updated_at=now_iso())
        write_json(job_dir / "progress.json", cur)

    cancel_flag = job_dir / "cancel.flag"
    try:
        import torch
        torch.set_num_threads(int(p["threads"]))
        from vision_platform.adapters import get_adapter
        adapter = get_adapter(job.get("adapter") or "ultralytics_detect")
        log(f"job {job['id']}: {adapter.label}, dataset v{job['dataset_version']} ({job.get('task_type', 'detection')}"
            f"{', crops ' + job['crop_dataset_id'] if job.get('crop_dataset_id') else ''}), "
            f"{len(job['classes'])} classes, base {job['base']['weights']}"
            + (f", detector architecture {job['architecture']}" if job.get("architecture") else ""))
        log(f"params {json.dumps(p)}  (requested device {p.get('device', 'cpu')}, {p['threads']} threads)")
        if job.get("resume_from"):
            log(f"resuming from {job['resume_from']}")
        progress(phase="training", epoch=0, epochs=p["epochs"], metrics={})
        t0 = time.time()
        # peak memory of THIS worker, recorded with the job; below the free-RAM floor the job stops itself safely
        # (Windows would otherwise swap and freeze the station) - it is reported, never retried automatically
        import threading
        import psutil
        me, mem = psutil.Process(), {"peak": 0, "low": False}
        floor = float(p.get("min_free_ram_gb", 0.6))

        def watch():
            while not mem.get("done"):
                try:
                    mem["peak"] = max(mem["peak"], me.memory_info().rss)
                    if psutil.virtual_memory().available / 2 ** 30 < floor and not mem["low"]:
                        mem["low"] = True
                        log(f"STOP: free RAM below {floor} GB - stopping safely (no retry)")
                        cancel_flag.write_text("low memory", encoding="utf-8")
                except Exception:
                    pass
                time.sleep(1.0)
        threading.Thread(target=watch, daemon=True).start()
        best, metrics = adapter.train(job, job_dir, {"progress": progress, "log": log,
                                                     "cancelled": cancel_flag.exists,
                                                     "actual": lambda used: update(actual=used)})
        mem["done"] = True
        update(peak_memory_gb=round(mem["peak"] / 2 ** 30, 2))
        if mem["low"]:
            update(status="failed", finished_at=now_iso(), error=f"stopped safely: free RAM fell below {floor} GB "
                   f"(worker peak {mem['peak'] / 2 ** 30:.2f} GB at batch {p['batch']}) - use a smaller batch or close "
                   "programs; not retried automatically", termination={"kind": "resource"})
            progress(phase="failed")
            return 1
        if cancel_flag.exists():
            update(status="cancelled", finished_at=now_iso())
            progress(phase="cancelled")
            log("cancelled - no model registered")
            return 0
        if best is None or not Path(best).exists():
            raise RuntimeError("training finished without a checkpoint")
        progress(phase="registering")
        if job.get("kind") == "verifier":                 # product identity classifier -> specialist registry
            from vision_platform.adapters.onnx_classifier import read_config
            from vision_platform.services.models import ModelRegistry, SpecialistRegistry
            ws = Workspace(job["workspace"])
            spec = SpecialistRegistry(ws, ModelRegistry(ws))
            metrics["train_seconds"] = round(time.time() - t0)
            c = read_config(best)
            x = spec.register(best, job["name"], {"type": "trained", "training_job_id": job["id"],
                                                  "crop_dataset_id": job["crop_dataset_id"],
                                                  "dataset_version": job["dataset_version"], "params": p},
                              status="candidate", adapter=adapter.id,
                              extra={"purpose": "product_verifier", "product_id": job["product_id"],
                                     "variant_id": job["variant_id"], "class_map": job["class_map"],
                                     "reject_label": job.get("reject_label"),
                                     "experimental": job.get("experimental") and {
                                         "reason": job["experimental"], "at": now_iso()},
                                     "crop_dataset_id": job["crop_dataset_id"], "training_params": p,
                                     "preprocessing": {k: c[k] for k in ("imgsz", "crop_pad", "resize", "pad_value",
                                                                         "channels", "mean", "std", "output")},
                                     "training_metrics": metrics})
            update(status="completed", finished_at=now_iso(), result_model_id=x["id"])
            progress(phase="completed")
            log(f"registered CANDIDATE classifier {x['id']} for {job['product_id']}/{job['variant_id']} "
                "(not active - compare, approve and activate it first)")
            return 0
        from vision_platform.services.models import ModelRegistry
        reg = ModelRegistry(Workspace(job["workspace"]))
        metrics["train_seconds"] = round(time.time() - t0)
        base = job["base"]
        m = reg.register(best, job["name"],
                         origin={"type": "trained", "training_job_id": job["id"],
                                 "dataset_version": job["dataset_version"], "base": base, "params": p},
                         classes=job["classes"] if adapter.task_type == "detection" else None,
                         training_metrics=metrics, adapter=adapter.id,
                         preprocessing={"imgsz": p["imgsz"]} if adapter.task_type == "classification" else None,
                         training_image_sha1=read_json(job_dir / "training_images.json", []),
                         lineage={"dataset_version": job["dataset_version"], "training_job_id": job["id"],
                                  "base_model_id": base.get("model_id"), "base_weights": Path(base["weights"]).name})
        if job.get("architecture") and m.get("architecture") != job["architecture"]:
            log(f"WARNING: the trained network is {m.get('architecture') or 'unrecognised'}, "
                f"the start weights were {job['architecture']}")
        from vision_platform.exit_codes import missing_outputs
        bad = missing_outputs(Path(job["workspace"]) / "models" / m["id"] / "weights.pt",
                              Path(job["workspace"]) / "models" / m["id"] / "model.json")
        if bad:                                          # exit 0 only with the final output in place (exit_codes.py)
            raise RuntimeError(f"registered model {m['id']} is incomplete: missing or empty {bad}")
        update(status="completed", finished_at=now_iso(), result_model_id=m["id"])
        progress(phase="completed")
        log(f"registered CANDIDATE {m['id']}" + (f" ({m['architecture']})" if m.get("architecture") else "")
            + " (not deployed - approve it in Model Registry, then deploy it to its product)")
        return 0
    except BaseException as e:
        log("FAILED: " + repr(e))
        traceback.print_exc()
        status = "cancelled" if cancel_flag.exists() else "failed"
        from vision_platform.services.resources import classify_failure, snapshot
        kind = "cancelled" if status == "cancelled" else ("resource" if isinstance(e, MemoryError) else
                                                         classify_failure(repr(e)))
        update(status=status, finished_at=now_iso(), error=None if status == "cancelled" else repr(e),
               termination={"kind": kind, "resources_at_end": snapshot()})
        progress(phase=status)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
