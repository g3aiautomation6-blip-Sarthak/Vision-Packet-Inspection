"""Full-cycle replay of recorded production videos through the REAL live engine (services/live_engine.build_pipeline:
POC2 tracking + temporal confirmation, platform CycleState, recipe_verdict) for three identity pipelines:
  A  YOLO only
  B  YOLO + crop classifier (services/verification.ProductVerifierHandle; classifier decides identity with its own
     reject rule: fusion w_det 0, per-class thresholds + margin from its config.json -> UNCERTAIN otherwise)
  C  B + OpenCV shape check (profile classes only; may only withdraw an identity)
The classifier is attached OFFLINE from its files (not registered, nothing activated). Each video's cycle = manual
ground truth [start_s, end_s]; START at the first processed frame, FINISH at end_s. Placement: the recipe's own rules
or, with --placement hidden, every expected packet "hidden_after_placement" (evidence defaults from the platform
config). Output: verdict, reason codes, packet states, every counted placement with its time, compared to the manual
ground truth (a counted placement outside its class's presentation = spurious). Read-only for the platform.

  python tools/replay_video_pipelines.py --model-id model_v018_ac125b --pid kw --vid standard
     --gt ground_truth.json --videos workspace/acceptance_videos/test-01.mp4 workspace/acceptance_videos/test-02.mp4
     --classifier-dir workspace/imports/kaggle_outputs_20261030/classifier --profile <id> --out results.json"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verifier(p, classes, classifier_dir, shape=None):
    from vision_platform.services.verification import ProductVerifierHandle
    conf = json.loads((Path(classifier_dir) / "config.json").read_text(encoding="utf-8"))
    version = {"version": 0, "groups": [{"classes": list(classes)}], "routing": {"strategy": "group"},
               "fusion": {"w_det": 0.0, "w_spec": 1.0, "min_identity_conf": 0.5, "min_classifier_conf": 0.5,
                          "class_min_conf": dict(conf["reject"]["class_thresholds"])},
               "uncertain_policy": "uncertain", "reject_policy": "uncertain", "shape": shape or {"enabled": False}}
    rec = {"adapter": "onnx_classifier", "id": "offline_classifier", "name": Path(classifier_dir).name,
           "classes": list(conf["classes"])}
    h = ProductVerifierHandle(p.cfg, version, rec, Path(classifier_dir) / "model.onnx", p.verification.shape_dir)
    assert h.available and not h.shape_error, (h.status, h.shape_error)
    return h


def run(p, model, rev, video, cyc, stride, placement, handle, cycle_rules=None):
    import cv2
    from vision_platform.pipeline_adapter import existence_gate
    from vision_platform.services.catalog import validate_cycle_rules
    from vision_platform.services.live_engine import build_pipeline, recipe_verdict
    expected = p.catalog.expected_counts(rev)
    labels = {x["class_name"]: x["slot"] for x in rev["packets"]}
    rules = dict(rev["rules"])
    if cycle_rules:
        rules["cycle"] = validate_cycle_rules({**(rules.get("cycle") or {}), **cycle_rules})
    pipe, blockers, mode = build_pipeline(p.cfg, model, p.models.weights_path(model["id"]), p.model_cache.get(model["id"]),
                                          expected, rules, None, require_start=False, placement=placement)
    if handle is not None:
        handle.engine_hook(pipe, None, existence_gate(p.cfg))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i, n_ai, t_ai, t = 0, 0, 0.0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        if t > cyc["end_s"]:
            break
        if t >= cyc["start_s"] and i % stride == 0:
            ta = time.perf_counter()
            pipe.process(frame, t)
            t_ai += time.perf_counter() - ta
            n_ai += 1
        i += 1
    cap.release()
    pipe.finish_inspection(t=t)
    v = recipe_verdict(pipe, expected, rules, labels, p.cfg["live"], blockers)
    return v, {"mode": mode, "ai_frames": n_ai, "mean_ai_ms": round(1000 * t_ai / max(1, n_ai), 1),
               "lock_events": [{k: x.get(k) for k in ("t", "event", "class_name", "object_id")}
                               for x in list(getattr(pipe, "lock_log", []))[-300:]]}


def score(v, cyc, expected):
    """Compare the engine's counted placements with the manual presentations of this cycle."""
    pres = {x["packet"]: x for x in cyc["packets"]}
    out = {}
    for c in expected:
        st = (v.get("packet_states") or {}).get(c, {})
        placed = [x for x in v.get("placements") or [] if x.get("counted") and x.get("class") == c]
        g = pres.get(c)
        ok_t = [x for x in placed if g and x.get("placed_at") is not None and
                g["first_s"] - 1.0 <= x["placed_at"] <= g["last_s"] + 2.0]
        out[c] = {"state": st.get("status"), "reason": st.get("reason"), "counted": len(placed),
                  "counted_during_its_presentation": len(ok_t),
                  "spurious_counts": len(placed) - len(ok_t),
                  "placed_at": [x.get("placed_at") for x in placed], "identity": st.get("identity")}
    truth_ok = all(out[c]["state"] == "VERIFIED" and out[c]["spurious_counts"] == 0 for c in expected)
    return out, truth_ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--pid", required=True)
    ap.add_argument("--vid", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--classifier-dir", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--veto", type=float, default=0.02)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--placement", nargs="+", default=["recipe", "hidden"])
    ap.add_argument("--pipelines", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--revision", type=int, help="recipe revision (default: active, else latest)")
    ap.add_argument("--model-ids", nargs="*", help="evaluate several registered detectors in turn (overrides "
                                                    "--model-id)")
    ap.add_argument("--cycle-rules", default="", help='JSON merged into the recipe\'s cycle rules, e.g. '
                                                     '\'{"min_track_motion": 0.5}\'')
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    from vision_platform.core import Platform
    from vision_platform.services.cycle_state import HIDDEN
    p = Platform()
    rev = p.catalog.get_revision(a.pid, a.vid, a.revision) if a.revision else \
        (p.catalog.active_revision(a.pid, a.vid) or p.catalog.latest_revision(a.pid, a.vid))
    expected = p.catalog.expected_counts(rev)
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    base_place = p.catalog.placement_rules(rev, p.cfg)
    res = {"models": a.model_ids or [a.model_id], "revision": rev["revision"], "expected": expected,
           "stride": a.stride, "cycle_rules_override": a.cycle_rules or None, "runs": []}
    for mid in a.model_ids or [a.model_id]:
        model = p.models.get_model(mid)
        handles = {"A": None}
        if "B" in a.pipelines:
            handles["B"] = verifier(p, model["classes"], a.classifier_dir)
        if "C" in a.pipelines:
            handles["C"] = verifier(p, model["classes"], a.classifier_dir, {"enabled": True, "profile": a.profile,
                                                                          "veto_below": a.veto,
                                                                          "min_valid_features": 6})
        for pl in a.placement:
            _replay_model(p, a, model, rev, expected, gt, base_place, pl, handles, res)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


def _replay_model(p, a, model, rev, expected, gt, base_place, pl, handles, res):
    from vision_platform.services.cycle_state import HIDDEN
    place = base_place if pl == "recipe" else {c: {**r, "mode": HIDDEN} for c, r in base_place.items()}
    for k in a.pipelines:
        for video in a.videos:
            cyc = next(c for c in gt["videos"][Path(video).name]["cycles"] if c["packets"])
            v, meta = run(p, model, rev, video, cyc, a.stride, place, handles[k],
                          json.loads(a.cycle_rules) if a.cycle_rules else None)
            per, truth_ok = score(v, cyc, expected)
            r = {"model": model["id"], "model_version": model["version"], "revision": rev["revision"],
                 "placement": pl, "pipeline": k, "video": Path(video).name, "result": v["result"],
                 "result_code": v.get("result_code"), "reason_codes": v.get("reason_codes"),
                 "truth_all_six_verified_no_spurious": truth_ok, "packets": per,
                 "placements": v.get("placements"), **meta}
            res["runs"].append(r)
            print(f"v{model['version']} r{rev['revision']} {pl:6} {k} {r['video']}: {v['result']} "
                  f"{v.get('reason_codes')} | "
                  + " ".join(f"{c[:2]}:{x['state']}/{x['counted']}{'!' if x['spurious_counts'] else ''}"
                             for c, x in per.items()) + f" | ai {meta['ai_frames']} fr {meta['mean_ai_ms']} ms",
                  flush=True)


if __name__ == "__main__":
    main()
