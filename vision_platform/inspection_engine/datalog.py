"""Data log: the visual evidence of every decided cycle.

When a cycle is decided (PASS / FAIL saved) the engine keeps the frame of that moment and every packet box with its
status (counted / duplicate / unexpected / moved / pending / piece / still in view):

    <store>/snapshots/<YYYY-MM-DD>/<cycle_id>.jpg        the frame (longest side <= 1280 px)
    cycle JSON  "snapshot": {"image", "frame_wh", "boxes": [{box, identity, status, ...}], "at"}

`cycle_svg()` turns a cycle into ONE self-contained SVG (frame embedded as JPEG + vector boxes, labels, legend, result
header and reason) - the file of the Data log page and of its ZIP export. A cycle decided before the data log existed
falls back to the last frame of its recording (no boxes) or a frameless card.
"""
from __future__ import annotations

import base64
import threading
import time
from pathlib import Path
from xml.sax.saxutils import escape

import cv2

MAX_SIDE = 1280

# status -> (stroke colour, label suffix, legend text, dashed)
STYLE = {
    "counted":    ("#16a34a", "OK",          "Counted",              False),
    "duplicate":  ("#dc2626", "DUPLICATE",   "Duplicate",            False),
    "unexpected": ("#ea580c", "UNEXPECTED",  "Wrong / unexpected",   False),
    "pending":    ("#d97706", "PENDING",     "Not confirmed",        True),
    "uncertain":  ("#d97706", "UNCERTAIN",   "Not confirmed",        True),
    "piece":      ("#0891b2", "PIECE",       "Piece of a counted bag", True),
    "moved":      ("#64748b", "MOVED",       "Moved (old spot)",     True),
    "seen":       ("#94a3b8", "IN VIEW",     "In view, not placed",  True),
}
RESULT_COL = {"PASS": "#16a34a", "TRIAL_PASS": "#16a34a", "FAIL": "#dc2626"}


def short(c):
    return str(c or "?").split("_", 1)[0]


def is_pass(result):
    return "PASS" in str(result or "")


# ==================================================================== capture (engine side)
def evidence(registry, tracking):
    """Boxes of the decision: every physical packet with its allocation status + tracked boxes not yet placed."""
    boxes, pids = [], set()
    for e in registry.entries:
        a = registry.last.get(e.pid)
        if not a or e.box is None:
            continue
        pids.add(e.pid)
        boxes.append({"box": [round(float(v), 1) for v in e.box], "identity": a.get("identity"),
                      "status": a.get("status") or "pending", "corrected_from": a.get("corrected_from"),
                      "pid": e.pid})
    for tr in tracking.active():
        st = tr.meta.get("transfer") or {}
        if st.get("pid") in pids:
            continue
        ident = (tr.meta.get("identity") or {}).get("confirmed") or tr.history[-1][2]
        boxes.append({"box": [round(float(v), 1) for v in tr.box], "identity": ident, "status": "seen",
                      "conf": round(float(tr.history[-1][3]), 3)})
    return boxes


def save_frame(store_root, day, cycle_id, frame):
    """Writes the decision frame in a background thread (never delays the result). -> relative image path."""
    rel = f"snapshots/{day}/{cycle_id}.jpg"
    if frame is None:
        return None
    img = frame.copy()

    def _write():
        try:
            h, w = img.shape[:2]
            k = MAX_SIDE / max(h, w)
            small = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
            p = Path(store_root) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                p.write_bytes(buf.tobytes())
        except Exception:  # noqa: BLE001 - evidence only, never breaks inspection
            pass
    threading.Thread(target=_write, daemon=True, name="datalog-frame").start()
    return rel


# ==================================================================== SVG (report side)
def _frame_jpeg(cycle, store_root, max_w=None):
    """-> (jpeg bytes | None, source) : the decision frame, else the last frame of the cycle's recording."""
    root = Path(store_root)
    snap = cycle.get("snapshot") or {}
    img = None
    if snap.get("image") and (root / snap["image"]).exists():
        data = (root / snap["image"]).read_bytes()
        if not max_w:
            return data, "decision"
        img = cv2.imdecode(__import__("numpy").frombuffer(data, "uint8"), cv2.IMREAD_COLOR)
        src = "decision"
    else:
        day = (cycle.get("started_at") or "")[:10]
        mp4 = root / "recordings" / day / f"{cycle.get('cycle_id')}.mp4"
        if not mp4.exists():
            return None, None
        # the still view after the LAST count change (all placed packets in view), not the end of the recording
        # (by then the box may be gone); the recording starts with the cycle at a fixed frame rate
        ups = [e["t"] for e in cycle.get("events") or [] if e.get("type") == "cycle.updated" and e.get("t") is not None]
        cap = cv2.VideoCapture(str(mp4))
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 15) or 15
            at = n - 2
            if ups and cycle.get("started_t") is not None:
                at = round((max(ups) - float(cycle["started_t"]) + 1.0) * fps)
            if n > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(at, n - 2)))
            ok, img = cap.read()
            img = img if ok else None
        finally:
            cap.release()
        src = "recording"
    if img is None:
        return None, None
    if max_w and img.shape[1] > max_w:
        k = max_w / img.shape[1]
        img = cv2.resize(img, (max_w, round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80 if max_w else 88])
    return (buf.tobytes() if ok else None), src


def _wrap(text, n):
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


def cycle_svg(cycle, store_root, product_name=None, thumb=False):
    """One self-contained SVG of the decided cycle (header, frame + coloured packet boxes, legend, reason)."""
    snap = cycle.get("snapshot") or {}
    jpeg, src = _frame_jpeg(cycle, store_root, 480 if thumb else None)
    fw, fh = snap.get("frame_wh") or [1280, 720]
    if jpeg is not None and not snap.get("frame_wh"):
        im = cv2.imdecode(__import__("numpy").frombuffer(jpeg, "uint8"), cv2.IMREAD_COLOR)
        fh, fw = im.shape[:2]
    W = 1280                                     # drawing units: the frame is scaled to 1280 wide
    s = W / fw
    FH = round(fh * s)
    res = cycle.get("result") or "—"
    col = RESULT_COL.get(res, "#64748b")
    v = cycle.get("validation") or {}
    reason = v.get("reason") or ""
    reasons = v.get("reasons") or ([reason] if reason and not is_pass(res) else [])
    HDR = 96
    lines = []
    for r in (reasons if not is_pass(res) else [reason]):
        lines += _wrap(r, 120)
    lines = lines[:8]
    boxes = snap.get("boxes") or []
    used = []
    for b in boxes:
        st = b.get("status")
        if st in STYLE and st not in used:
            used.append(st)
    LEG = 44 if used else 0
    FOOT = 30 + 26 * max(1, len(lines)) + 34
    H = HDR + FH + LEG + FOOT
    when = (cycle.get("completed_at") or cycle.get("started_at") or "").replace("T", " ")
    dur = cycle.get("duration_s")
    prod = product_name or f"{cycle.get('product_id', '')} / {cycle.get('variant_id', '')}"
    counts = cycle.get("counts") or {}
    req = cycle.get("required") or {}
    e = lambda x: escape(str(x), {'"': "&quot;"})  # noqa: E731
    limit_txt = f" · limit {cycle['time_limit_s']:g} s" if cycle.get("time_limit_s") else ""
    dash_big, dash_small = ' stroke-dasharray="12 8"', ' stroke-dasharray="6 4"'
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Segoe UI, Roboto, Arial, sans-serif">',
         f'<title>{e(cycle.get("cycle_id"))} {e(res)}</title>',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         # header
         f'<rect width="{W}" height="{HDR}" fill="#0f172a"/>',
         f'<rect x="0" y="0" width="10" height="{HDR}" fill="{col}"/>',
         f'<rect x="32" y="24" rx="8" width="{40 + 16 * len(res)}" height="48" fill="{col}"/>',
         f'<text x="{52 + 8 * len(res)}" y="57" fill="#fff" font-size="26" font-weight="700" text-anchor="middle">{e(res)}</text>',
         f'<text x="{100 + 16 * len(res)}" y="44" fill="#fff" font-size="22" font-weight="600">{e(prod)}</text>',
         f'<text x="{100 + 16 * len(res)}" y="72" fill="#cbd5e1" font-size="16">Cycle {e(cycle.get("cycle_id"))}'
         f' · {e(when)}{f" · {dur:.1f} s" if isinstance(dur, (int, float)) else ""}'
         f'{limit_txt}</text>',
         f'<text x="{W - 32}" y="44" font-size="16" font-weight="600" text-anchor="end">' + "".join(
             f'<tspan fill="{"#4ade80" if counts.get(c, 0) == q else "#f87171"}">{e(short(c))} {counts.get(c, 0)}/{q}</tspan>'
             f'<tspan fill="#475569">{"  ·  " if i < len(req) - 1 else ""}</tspan>'
             for i, (c, q) in enumerate(req.items())) + '</text>',
         f'<text x="{W - 32}" y="72" fill="#94a3b8" font-size="14" text-anchor="end">'
         f'{e(cycle.get("model") or "")}{" · " if cycle.get("model") else ""}closed by {e(cycle.get("closed_by") or "?")}</text>']
    # frame
    o.append(f'<rect x="0" y="{HDR}" width="{W}" height="{FH}" fill="#1e293b"/>')
    if jpeg is not None:
        o.append(f'<image x="0" y="{HDR}" width="{W}" height="{FH}" preserveAspectRatio="none" '
                 f'href="data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"/>')
    else:
        o.append(f'<text x="{W / 2}" y="{HDR + FH / 2}" fill="#94a3b8" font-size="22" text-anchor="middle">'
                 'No frame recorded for this cycle</text>')
    if src == "recording":
        o.append(f'<rect x="{W - 330}" y="{HDR + FH - 36}" width="318" height="26" rx="4" fill="#0f172a" fill-opacity="0.75"/>'
                 f'<text x="{W - 171}" y="{HDR + FH - 18}" fill="#e2e8f0" font-size="14" text-anchor="middle">'
                 'frame from the recording (boxes not stored)</text>')
    for b in sorted(boxes, key=lambda b: b.get("status") == "counted"):     # problems drawn on top
        stroke, tag, _, dash = STYLE.get(b.get("status"), STYLE["seen"])
        x1, y1, x2, y2 = (float(z) * s for z in b["box"])
        y1, y2 = y1 + HDR, y2 + HDR
        label = f"{short(b.get('identity'))} {tag}"
        if b.get("corrected_from"):
            label += f" (read {short(b['corrected_from'])})"
        tw = 11 * len(label) + 16
        ty = y1 - 30 if y1 - 30 > HDR else y1
        o.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{x2 - x1:.1f}" height="{y2 - y1:.1f}" fill="{stroke}" '
                 f'fill-opacity="0.08" stroke="{stroke}" stroke-width="4"{dash_big if dash else ""}/>')
        o.append(f'<rect x="{x1:.1f}" y="{ty:.1f}" width="{tw}" height="30" rx="4" fill="{stroke}"/>')
        o.append(f'<text x="{x1 + 8:.1f}" y="{ty + 21:.1f}" fill="#fff" font-size="18" font-weight="700">{e(label)}</text>')
    y = HDR + FH
    if used:
        o.append(f'<rect x="0" y="{y}" width="{W}" height="{LEG}" fill="#f1f5f9"/>')
        x = 32
        for st in used:
            stroke, _, txt, dash = STYLE[st]
            o.append(f'<rect x="{x}" y="{y + 14}" width="26" height="16" fill="{stroke}" fill-opacity="0.15" '
                     f'stroke="{stroke}" stroke-width="3"{dash_small if dash else ""}/>')
            o.append(f'<text x="{x + 36}" y="{y + 28}" fill="#334155" font-size="15">{e(txt)}</text>')
            x += 60 + 8 * len(txt)
        y += LEG
    # reason
    o.append(f'<text x="32" y="{y + 30}" fill="#0f172a" font-size="16" font-weight="700">'
             f'{"Result" if is_pass(res) else "Failure reason"}</text>')
    for i, ln in enumerate(lines or ["—"]):
        o.append(f'<text x="32" y="{y + 56 + 26 * i}" fill="{"#334155" if is_pass(res) else "#b91c1c"}" '
                 f'font-size="17">{e(ln)}</text>')
    o.append(f'<text x="{W - 32}" y="{H - 12}" fill="#94a3b8" font-size="12" text-anchor="end">'
             f'Vision Platform data log · generated {time.strftime("%Y-%m-%d %H:%M")}</text>')
    o.append("</svg>")
    return "\n".join(o)
