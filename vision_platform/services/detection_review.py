"""Detection review of live inspection cycles: what the engine detected, tracked, verified and corrected, and the
operator's decisions on it.

Detect -> Track (ByteTrack) -> Verify (optional MobileNet) -> Auto-correct when supported -> Review / Confirm -> result

* rows: one per PHYSICAL track of the cycle (ByteTrack id) - the engine's class, its confidence, the detector's own
  class and the verifier's result, the cycle state (confirmed / provisional / uncertain / placement confirmed);
* change list: automatic class changes WITH their evidence - the engine's identity correction (strong, continuous
  observations of the new class, POC2 correction rule) and MobileNet verification overriding the detector's class.
  Nothing weak is ever turned into a confirmed packet here: these are the engine's own recorded decisions;
* the operator's review (confirm / correct / reject / review) is recomputed with the SAME cycle counting
  (cycle_state.reviewed_verdict), stored next to the inspection records and labelled as a person's decision -
  the model's verdict is kept unchanged beside it;
* saving the reviewed boxes as a dataset annotation happens only on an explicit request (never as a side effect).
No product-specific code: classes, counts and rules come from the recipe.
"""
import json
import threading
from collections import Counter
from datetime import datetime

from ..storage import current_user, now_iso

STATE_TEXT = {"LOCKED": "confirmed", "PROVISIONAL": "provisional", "TENTATIVE": "uncertain"}
_lock = threading.Lock()


def _name(i):
    from packet_vision.products import CLASS_NAMES
    return CLASS_NAMES[i] if i is not None and 0 <= i < len(CLASS_NAMES) else None


def _map(name, from_engine):
    return (from_engine or {}).get(name, name) if name else name


def name_map(pipe, state, from_engine=None):
    """Engine / specialist class names -> this product's class names: the engine-class map (POC2 engine) and the
    product's specialist aliases (platform class -> specialist family), restricted to the product's classes."""
    out = dict(from_engine or {})
    for plat, fam in (getattr(pipe, "platform_aliases", None) or {}).items():
        if plat in state.expected and fam not in out:
            out[fam] = plat
    return out


def _verification(o, names, final):
    """MobileNet evidence of a track: detector class vs verified class over the frames the verifier ran. It is a
    correction only when the verifier overrode the detector AND its class is the track's final class."""
    ev = list(getattr(o, "p2p3", []) or [])
    if not ev:
        return None
    det = Counter(_map(e[1], names) for e in ev)
    fin = Counter(_map(e[4], names) for e in ev)
    changed = [e for e in ev if _map(e[1], names) != _map(e[4], names)]
    d, v = det.most_common(1)[0][0], fin.most_common(1)[0][0]
    return {"frames": len(ev), "detector_class": d, "verified_class": v, "frames_changed": len(changed),
            "corrected": bool(changed) and d != v and v == final, "first_change_t": changed[0][0] if changed else None,
            "mean_confidence": round(sum(float(e[5]) for e in ev) / len(ev), 3)}


def _own_corrections(o, r, state):
    """The engine's identity corrections that belong to THIS record. On a track re-acquired by another packet after a
    hidden placement (cycle_state split), the switch to the new packet is not a correction of either packet."""
    cs = list(getattr(o, "corrections", None) or []) if o is not None else []
    sid = r.get("continues_after")
    if sid is None:
        return cs
    prev = (state.tracks.get(sid) or {}).get("cls")
    return [c for c in cs if c["t"] >= r["first_t"] and _name(c["from"]) != prev]


def track_rows(pipe, state, from_engine=None):
    """Rows of the current (or just finished) cycle's physical tracks."""
    rows = []
    objs = pipe.tracker.objects
    names = name_map(pipe, state, from_engine)
    for r in sorted(state.tracks.values(), key=lambda x: x["first_t"]):
        o = None if r.get("frozen") else objs.get(r["id"])         # a split-off record: the track carries another
        #                                                          # packet now - its own evidence is in the record
        cls = r["cls"] or r["candidate"]
        conf = r.get("conf") if r.get("frozen") else None
        if o is not None:
            conf = float(o.locked_conf) if o.locked_cls is not None else float(o.leading()[2])
        ver = _verification(o, names, _map(cls, from_engine)) if o is not None else None
        corr = [{"from": _map(_name(c["from"]), names), "to": _map(_name(c["to"]), names)}
                for c in _own_corrections(o, r, state)]
        status = r.get("status") or "TENTATIVE"
        rows.append({
            "track_id": r["id"], "class": _map(cls, from_engine), "confidence": None if conf is None else round(conf, 3),
            "engine_state": status, "state": ("placement confirmed" if r["placed"] and status == "TENTATIVE" else
                                              STATE_TEXT.get(status, status.lower())) if r["placed"] else "uncertain",
            "counted": bool(r["placed"]), "observations": r["observations"],
            "original_class": corr[0]["from"] if corr else (ver["detector_class"] if ver and ver["corrected"]
                                                             else _map(cls, from_engine)),
            "auto_corrected": bool(corr) or bool(ver and ver["corrected"]),
            "verification": ver, "corrections": corr,
            "box": [round(float(v), 1) for v in o.box] if o is not None else r.get("box"),
            "engine_track": r.get("split_from", r["id"]),
            "new_packet_on_reacquired_track": r.get("continues_after") is not None,
            "visible": bool(getattr(o, "visible", False)) if o is not None else False,
            "first_seen_s": round(r["first_t"] - _t0(pipe), 2), "last_seen_s": round(r["last_t"] - _t0(pipe), 2)})
    return rows


def _t0(pipe):
    c = pipe.cycle                                       # cycle clock: from START (timer) or the cycle's creation
    t = getattr(c, "timer_start", None)
    return float(t if t is not None else getattr(c, "started_at", 0.0) or 0.0)


def change_list(pipe, state, from_engine=None):
    """Automatic class changes of the cycle with their evidence (previous, corrected, reason, confidence, time)."""
    cfg = pipe.cfg
    k = getattr(cfg, "correction", None)
    wall = getattr(pipe.cycle, "wall_start", None)
    t0 = _t0(pipe)

    def stamp(t):
        return datetime.fromtimestamp(wall + (t - t0)).isoformat(timespec="seconds") if wall else None
    out = []
    names = name_map(pipe, state, from_engine)
    for r in state.tracks.values():
        o = pipe.tracker.objects.get(r["id"])
        if o is None:
            continue
        for c in _own_corrections(o, r, state):
            out.append({"track_id": o.id, "previous": _map(_name(c["from"]), names),
                        "corrected": _map(_name(c["to"]), names), "source": "identity correction",
                        "reason": (f">= {getattr(k, 'correction_min_strong_frames', '?')} of the last "
                                   f"{getattr(k, 'correction_recent_frames', '?')} continuous observations at >= "
                                   f"{getattr(k, 'correction_min_confidence', '?')} confidence and >= "
                                   f"{getattr(k, 'correction_lead_ratio', '?')} of the recent vote") if k else
                                  "engine identity correction rule",
                        "confidence": round(float(o.locked_conf), 3), "at_s": round(c["t"] - t0, 2),
                        "timestamp": stamp(c["t"])})
        final = _map(r["cls"] or r["candidate"], from_engine)
        ver = _verification(o, names, final)
        if ver and ver["corrected"]:
            ft = ver["first_change_t"]
            out.append({"track_id": o.id, "previous": ver["detector_class"], "corrected": final,
                        "source": "MobileNet verification",
                        "reason": f"verifier changed the detector's class in {ver['frames_changed']} of "
                                  f"{ver['frames']} verified frames",
                        "confidence": ver["mean_confidence"], "at_s": round(ft - t0, 2),
                        "timestamp": stamp(ft)})
    return sorted(out, key=lambda x: (x["at_s"] is None, x["at_s"] or 0))


def save_review(records_dir, entry):
    """Append a review to records/<date>/inspection_reviews.jsonl (next to that day's inspection records)."""
    d = records_dir / datetime.now().strftime("%Y-%m-%d")
    d.mkdir(parents=True, exist_ok=True)
    with _lock, open(d / "inspection_reviews.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def annotation_boxes(rows, decisions, frame_boxes):
    """Boxes of the review frame for a dataset annotation: accepted tracks visible in that frame with the reviewed
    class (corrected / confirmed / counted by the engine); rejected and unresolved tracks are left out."""
    out = []
    for r in rows:
        box = frame_boxes.get(r["track_id"])
        if box is None:
            continue
        d = (decisions or {}).get(str(r["track_id"])) or (decisions or {}).get(r["track_id"]) or {}
        act = d.get("action")
        if act in ("reject", "review") or (act is None and not r["counted"]):
            continue
        cls = d.get("class") if act == "correct" else r["class"]
        out.append({"class_name": cls, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})
    return out


def entry(st, model_result, reviewed, decisions, rows, changes, cycle_label):
    return {"at": now_iso(), "by": current_user(), "kind": "operator review", "cycle": cycle_label,
            "product": st["product"]["name"], "product_id": st["product"]["id"], "variant_id": st["variant"]["id"],
            "model_id": (st.get("model") or {}).get("id"), "recipe_revision": st["revision"]["revision"],
            "model_result": {k: model_result.get(k) for k in ("result", "reasons", "detected")},
            "reviewed_result": {k: reviewed.get(k) for k in ("result", "reasons", "detected")},
            "decisions": decisions, "auto_corrections": changes,
            "tracks": [{k: r[k] for k in ("track_id", "class", "confidence", "state", "original_class")} for r in rows]}
