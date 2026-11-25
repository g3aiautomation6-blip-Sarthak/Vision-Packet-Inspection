"""Replay a recorded cycle video through inspection engine v2 with a real detector (integration test / calibration).

  python tools/replay_engine_v2.py --weights <model .pt> --imgsz 960 --video workspace/acceptance_videos/test-1.mp4 \
      --fps 10 --required P1_3.6kw P2_3.6kw P3_3.6kw P4_3.6kw P5_3.6kw P6_3.6kw --out workspace/reports/replay.json

Uses a temporary store (never the live history). Reports every event, the final cycle state + validation, and the
per-frame engine latency. With a model that is not the variant's validated model the RESULT is meaningless - the run
then only proves that the pipeline works end to end on real frames.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vision_platform.inspection_engine.config import engine_config  # noqa: E402
from vision_platform.inspection_engine.detection import DetectionService  # noqa: E402
from vision_platform.inspection_engine.engine import InspectionEngine  # noqa: E402


class UltralyticsModel:
    """Same predict() contract as the platform's loaded models (services/inference.py adapters)."""

    def __init__(self, weights, imgsz):
        from ultralytics import YOLO
        self.m, self.imgsz = YOLO(weights), imgsz
        self.names = [self.m.names[i] for i in sorted(self.m.names)]

    def predict(self, frame, conf, iou=0.5, agnostic=True):
        r = self.m.predict(frame, imgsz=self.imgsz, conf=conf, iou=iou, agnostic_nms=agnostic, verbose=False)[0]
        return [{"box": b.tolist(), "class_name": self.names[int(c)], "conf": float(s)}
                for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]


def registry_model(model_id):
    """The registered model through the platform's own adapter (= live inspection, incl. its ONNX runtime)."""
    from vision_platform.adapters.ultralytics_yolo import DetectPredictor
    from vision_platform.config import load_config
    d = Path(load_config().get("workspace", "workspace")) / "models" / model_id
    rec = json.loads((d / "model.json").read_text(encoding="utf-8"))
    return DetectPredictor(rec, d / "weights.pt", load_config()["inference"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="a .pt file (PyTorch) - or use --model")
    ap.add_argument("--model", help="registry model id: loaded exactly as live inspection loads it")
    ap.add_argument("--realtime", action="store_true",
                    help="live timing: while the AI works on a frame the video keeps playing and frames are dropped")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--video", required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--required", nargs="+", required=True)
    ap.add_argument("--optional", nargs="*", default=[], help="recipe rows that may be absent (e.g. P6_3.6kw)")
    ap.add_argument("--config", help="optional JSON with engine config overrides")
    ap.add_argument("--variant", default="3_6kw/standard", help="product/variant whose platform_config settings apply")
    ap.add_argument("--specialist", choices=["config", "disabled", "correct", "force-authoritative"], default="config",
                    help="config = the variant's look-alike classifier as the live engine loads it; force-authoritative "
                         "= EVALUATION ONLY, ignores the calibration gate to show what authoritative routing would do")
    ap.add_argument("--until", type=float, help="stop the video at this second (simulates packets never placed)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    over = json.loads(Path(a.config).read_text()) if a.config else None
    from vision_platform.config import load_config
    cfg = engine_config(load_config(), over, variant=a.variant)        # same product rules as the live engine
    from vision_platform.inspection_engine.live_session import load_specialist
    spec, health = None, {"mode": "disabled"}
    if a.specialist != "disabled":
        spec, mode, health = load_specialist(cfg, load_config().get("workspace", "workspace"))
        if a.specialist == "correct" and spec is not None:
            mode, health = "correct", {**health, "mode": "correct"}
        if a.specialist == "force-authoritative" and spec is not None:
            mode, health = "authoritative", {**health, "mode": "authoritative (forced for evaluation)"}
        cfg["recognition"]["lookalike_classifier"]["mode"] = mode
    print("specialist:", health)
    model = registry_model(a.model) if a.model else UltralyticsModel(a.weights, a.imgsz)
    print("detector runtime:", getattr(model, "runtime", "pytorch"), getattr(model, "imgsz", a.imgsz))
    det = DetectionService(model, cfg["detection"]["min_conf"], cfg["detection"]["nms_iou"], cfg["detection"]["agnostic_nms"])
    with tempfile.TemporaryDirectory() as td:
        print("recognition rules:", cfg["recognition"]["no_identity_in_hand"], "| placement:",
              {k: cfg["placement"][k] for k in ("stable_s", "measured_jitter")})
        eng = InspectionEngine(cfg, "replay", "replay", {"revision": None, "required": {c: 1 for c in a.required},
                                                         "optional": {c: 1 for c in a.optional},
                                                         "fail_on_unexpected": True, "min_confidence": 0.5},
                               Path(td) / "store", detector=det, classifier=spec)
        cap = cv2.VideoCapture(a.video)
        vfps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(vfps / a.fps))
        eng.start(0.0)
        lat, i, busy_until = [], 0, 0.0
        while True:
            ok, frame = cap.read()
            tv = i / vfps
            if not ok or (a.until is not None and tv > a.until):
                break
            if (a.realtime and tv >= busy_until) or (not a.realtime and i % step == 0):
                t0 = time.perf_counter()
                eng.process_frame(frame, tv)
                lat.append((time.perf_counter() - t0) * 1000)
                busy_until = tv + lat[-1] / 1000
            i += 1
        if not lat:                                      # nothing replayed: an unreadable video is a failure
            print(f"ERROR: no frame could be read from {a.video}")
            return 1
        snap = eng.snapshot()
        if snap["cycle"]["status"] == "CYCLE_IN_PROGRESS":
            snap = eng.finish(i / vfps, by="end of video")
        events = eng.store.events()
        tracks = snap.get("tracks", [])
        rep = {"realtime": a.realtime, "ai_fps": round(len(lat) / max(1e-6, i / vfps), 1), "video": a.video, "specialist": health, "specialist_calls": getattr(spec, "calls", None), "weights": a.weights, "imgsz": a.imgsz, "replay_fps": a.fps,
               "frames_processed": len(lat),
               "latency_ms": {"mean": round(float(np.mean(lat)), 1), "p95": round(float(np.percentile(lat, 95)), 1)},
               "cycle": snap["cycle"], "tracks": tracks, "placement": snap["placement"],
               "event_counts": {t: sum(1 for e in events if e["type"] == t) for t in sorted({e["type"] for e in events})},
               "transfers": [e for e in events if e["type"] in ("packet.transfer_confirmed", "packet.duplicate_detected",
                                                                 "packet.unknown", "packet.unexpected")]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k] for k in ("ai_fps", "frames_processed", "latency_ms", "event_counts")}, indent=1))
    print("cycle:", json.dumps({k: rep["cycle"][k] for k in ("status", "result", "reason", "counts")}, indent=1))
    from vision_platform.exit_codes import finish
    return finish(a.out, label="replay report")         # 0 only with the report written (exit_codes.py)


if __name__ == "__main__":
    sys.exit(main())
