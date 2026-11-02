"""End-to-end replay of RECORDED videos as successive inspection cycles (one video = one box), through the same
live engine, cycle state and cycle-results CSV the Live Inspection uses. Read-only for the platform: the CSV goes to
<out_dir>/<day>/cycle_results.csv.

    python tools/replay_cycles.py <model_id> <product_id> <variant_id> <out_dir> <video> [<video> ...]
        [--classifier <specialist_id> --calibration <cal_id>] [--stride N] [--cycle-rules '{"timeout_s": 120}']

Per cycle: platform verdict (OK / NG + reason codes, packet states), engine result, frames, mean AI ms per frame, the
row written (exactly once). A second run continues the cycle numbers found in the CSV (restart check).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model"), ap.add_argument("pid"), ap.add_argument("vid"), ap.add_argument("out")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--classifier"), ap.add_argument("--calibration")
    ap.add_argument("--stride", type=int, default=0)
    ap.add_argument("--cycle-rules", default="")
    a = ap.parse_args(argv)
    import os
    os.chdir(ROOT)
    from vision_platform.core import Platform
    from vision_platform.pipeline_adapter import existence_gate
    from vision_platform.services.cycle_log import CycleResultLog
    from vision_platform.services.live_engine import build_pipeline, recipe_verdict
    p = Platform()
    model = p.models.get_model(a.model)
    rev = p.catalog.active_revision(a.pid, a.vid) or p.catalog.latest_revision(a.pid, a.vid)
    expected, labels = p.catalog.expected_counts(rev), {x["class_name"]: x["slot"] for x in rev["packets"]}
    rules = dict(rev["rules"])
    if a.cycle_rules:
        from vision_platform.services.catalog import validate_cycle_rules
        rules["cycle"] = validate_cycle_rules(json.loads(a.cycle_rules))
    log = CycleResultLog(Path(a.out))
    day = time.strftime("%Y-%m-%d")
    first = len(log.read(day=day, limit=10 ** 9)) + 1                 # continue numbering after a restart
    pipe, blockers, mode = build_pipeline(p.cfg, model, p.models.weights_path(a.model), p.model_cache.get(a.model),
                                          expected, rules, None, require_start=False, first_cycle_number=first,
                                          aliases=p.catalog.specialist_aliases(),
                                          placement=p.catalog.placement_rules(rev, p.cfg))
    st = {"product": {"name": a.pid}, "variant": {"name": a.vid}, "revision": rev, "model": model}
    if a.classifier:
        from vision_platform.services.verification import ProductVerifierHandle
        prop = p.verification.proposal_from_calibration(a.calibration)
        rec = p.specialists.get(a.classifier)
        h = ProductVerifierHandle(p.cfg, prop, rec, p.specialists.weights_path(rec["id"]))
        assert h.available, h.status
        h.engine_hook(pipe, None, existence_gate(p.cfg))
        st["classifier"] = rec
        mode += " + identity classifier"
    out, written = [], []

    def on_result(rec_):
        v = recipe_verdict(pipe, expected, rules, labels, p.cfg["live"], blockers)
        row = CycleResultLog.row(f"{day.replace('-', '')}-RP-{rec_['cycle_number']:04d}", v, st, rec_,
                                 Path(cur["video"]).name, "replay")
        written.append(log.append(row, day=day)[1])
        out.append({"cycle": row["Cycle ID"], "video": Path(cur["video"]).name, "result": row["Result"],
                    "reason_codes": v["reason_codes"], "engine_result": rec_.get("result"),
                    "states": {c: x["status"] for c, x in v["packet_states"].items()},
                    "detected": v["detected"], "frames": cur["frames"], "ai_frames": cur["ai"],
                    "mean_ai_ms": round(1000 * cur["ai_s"] / max(1, cur["ai"]), 1)})
    pipe.result_listeners.append(on_result)
    stride = a.stride or int(p.cfg["evidence"]["video_ai_stride"])
    cur, t_media = {}, 0.0
    for k, path in enumerate(a.videos):
        if k:
            pipe.next_cycle(t_media)                                   # the next box: a new cycle
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cur = {"video": path, "frames": 0, "ai": 0, "ai_s": 0.0}
        t0 = t_media + 0.5
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                ta = time.perf_counter()
                pipe.process(frame, t0 + i / fps)
                cur["ai_s"] += time.perf_counter() - ta
                cur["ai"] += 1
            i += 1
        cap.release()
        cur["frames"] = i
        t_media = t0 + i / fps
        pipe.finish_inspection(t=t_media)
        pipe.finish_inspection(t=t_media + 0.1)                        # a repeated FINISH must not add a row
    res = {"model": a.model, "mode": mode, "blockers": blockers, "cycles": out, "rows_written": written,
           "csv": str(log.path(day))}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
