"""Replay recorded live cycles through the current engine at live timing and compare with what was reported live.

  python tools/replay_recordings.py --model model_v019_882cd6 --day 2026-11-02 \
      --required P1_3.6kw P2_3.6kw P3_3.6kw P4_3.6kw P5_3.6kw P6_3.6kw --out workspace/reports/recordings_replay.json

The ground truth of a recording is not known to this tool: "required" only defines the recipe. Read the result together
with what was actually placed. Uses temporary stores, never the live cycle history.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--day", required=True)
    ap.add_argument("--required", nargs="+", required=True)
    ap.add_argument("--store", default=str(ROOT / "workspace" / "inspection_engine"))
    ap.add_argument("--min-seconds", type=float, default=8.0, help="skip shorter recordings")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    store = Path(a.store)
    rows = []
    for mp4 in sorted((store / "recordings" / a.day).glob("*.mp4")):
        meta = json.loads(mp4.with_suffix(".json").read_text(encoding="utf-8")) if mp4.with_suffix(".json").exists() else {}
        if meta.get("seconds", 0) < a.min_seconds:
            continue
        cyc = store / "cycles" / a.day / f"{mp4.stem}.json"
        old = json.loads(cyc.read_text(encoding="utf-8")) if cyc.exists() else {}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            subprocess.run([sys.executable, str(ROOT / "tools" / "replay_engine_v2.py"), "--model", a.model, "--realtime",
                            "--video", str(mp4), "--required", *a.required, "--out", str(out)],
                           cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if not out.exists():
                rows.append({"cycle": mp4.stem, "error": "replay failed"})
                print(mp4.stem, "replay failed", flush=True)
                continue
            r = json.loads(out.read_text(encoding="utf-8"))
        c = r["cycle"]
        row = {"cycle": mp4.stem, "started": meta.get("started", "")[11:], "seconds": meta.get("seconds"),
               "live_result": old.get("result"), "live_reason": (old.get("validation") or {}).get("reason"),
               "replay_result": c.get("result"), "replay_reason": c.get("reason"), "counts": c.get("counts"),
               "corrections": c.get("corrections"), "ai_fps": r.get("ai_fps"),
               "first_count_s": min((e["t"] for e in r["transfers"] if e["type"] == "packet.transfer_confirmed"), default=None)}
        rows.append(row)
        print(f"{row['started']} {row['seconds']:>6}s | live {row['live_result']}: {(row['live_reason'] or '')[:60]:60s} | "
              f"replay {row['replay_result']}: {(row['replay_reason'] or '')[:70]} | fixes {row['corrections']}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    ok = [x for x in rows if x.get("replay_result") == "PASS"]
    print(f"replay PASS {len(ok)} of {len(rows)}")


if __name__ == "__main__":
    main()
