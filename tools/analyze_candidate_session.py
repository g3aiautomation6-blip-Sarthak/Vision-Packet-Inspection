"""Summarise a live candidate-test session (records/candidate_tests/<day>/ct_*.jsonl): per class the frames it was
reported in, confidence distribution, track states, box sizes (share of the frame), plus timing and non-frame events.
Read-only.  python tools/analyze_candidate_session.py <ct_file.jsonl> [--frame-size 1280 720]"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--frame-size", nargs=2, type=float, default=(1280, 720))
    a = ap.parse_args(argv)
    W, H = a.frame_size
    rows = [json.loads(x) for x in open(a.session, encoding="utf-8") if x.strip()]
    start = next((r for r in rows if r.get("event") == "start"), {})
    frames = [r for r in rows if r.get("event") == "frame"]
    other = Counter(r.get("event") for r in rows if r.get("event") not in ("frame",))
    print("model", start.get("model_id"), "v", start.get("model_version"), "md5", start.get("model_md5"),
          "| verification:", start.get("verification"), "| events", dict(other))
    ms = [r["inference_ms"] for r in frames if r.get("inference_ms")]
    print(f"frames {len(frames)}  ({frames[0]['at'] if frames else ''} .. {frames[-1]['at'] if frames else ''})  "
          f"inference ms p50 {np.median(ms):.0f} p95 {np.percentile(ms, 95):.0f}" if ms else "no frames")
    empty = sum(1 for r in frames if not r["detections"])
    print(f"frames without any detection: {empty} ({empty / max(1, len(frames)):.0%})")
    by = defaultdict(list)
    for r in frames:
        for d in r["detections"]:
            by[d["class_name"]].append((r["frame"], d))
    print(f"{'class':8} {'dets':>5} {'frames':>6} {'tracks':>6} {'conf p10/p50/p90':>18}  states  box-area%frame p50  "
          "verification")
    for c in sorted(by):
        ds = [d for _, d in by[c]]
        cf = [d["conf"] for d in ds]
        area = [(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) / (W * H) for d in ds]
        st = Counter(d.get("state") for d in ds)
        ver = Counter(d.get("verification") for d in ds)
        print(f"{c:8} {len(ds):5d} {len({f for f, _ in by[c]}):6d} {len({d.get('track_id') for d in ds}):6d} "
              f"{np.percentile(cf, 10):.2f}/{np.median(cf):.2f}/{np.percentile(cf, 90):.2f}  {dict(st)}  "
              f"{100 * np.median(area):.1f}%  {dict(ver)}")
    # per track: class sequence (identity switches)
    tracks = defaultdict(list)
    for r in frames:
        for d in r["detections"]:
            tracks[d.get("track_id")].append((r["frame"], d["class_name"], d["conf"], d.get("state")))
    print("tracks with more than one class:")
    for t, seq in tracks.items():
        cl = Counter(c for _, c, _, _ in seq)
        if len(cl) > 1:
            print(f"  track {t}: frames {seq[0][0]}-{seq[-1][0]} classes {dict(cl)} last state {seq[-1][3]}")
    ends = [r for r in rows if r.get("event") not in ("frame", "start")]
    for r in ends[-10:]:
        print("event", json.dumps(r)[:400])


if __name__ == "__main__":
    main()
