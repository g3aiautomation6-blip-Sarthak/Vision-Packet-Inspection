"""Operator cycle time limit per variant (set on the live inspection page): every required packet must be confirmed
within this many seconds of the cycle start, otherwise the cycle FAILs ("cycle time exceeded"). 0 = no limit.
Stored in workspace/inspection_engine/cycle_time.json (survives restarts); applies from the next cycle.
"""
from __future__ import annotations

import json
from pathlib import Path

FILE = Path("inspection_engine") / "cycle_time.json"
MAX_S = 3600


def _store(ws_root):
    try:
        return json.loads((Path(ws_root) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def get(ws_root, variant):
    return float((_store(ws_root).get(variant) or {}).get("seconds") or 0)


def validate(seconds):
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        raise ValueError("cycle time must be a number of seconds")
    if s != s or s < 0 or s > MAX_S:
        raise ValueError(f"cycle time must be 0 (no limit) or 1 - {MAX_S} s")
    if 0 < s < 1:
        raise ValueError("cycle time must be at least 1 s")
    return round(s, 1)


def set(ws_root, variant, seconds, by, at):  # noqa: A001 - module-level API (cycle_time.set)
    s = validate(seconds)
    f = Path(ws_root) / FILE
    data = _store(ws_root)
    hist = data.get("_history") or []
    hist.append({"variant": variant, "seconds": s, "by": by, "at": at})
    data[variant] = {"seconds": s, "by": by, "at": at}
    data["_history"] = hist[-200:]
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(f)
    return s
