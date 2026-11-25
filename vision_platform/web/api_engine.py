"""Inspection engine v2 API: controls that are not covered by /api/live/start|finish|next, cycle history and
statistics (reports: /api/history). Live state reaches the page through /api/live/state (key `engine_v2`), the platform's
existing real-time mechanism (polled every 500 ms by the inspection page; events carry ids and seq numbers so a
re-delivered event never changes a count - counts come only from the engine's cycle state).
"""
import hashlib

from flask import Blueprint, current_app, request

from ..inspection_engine.config import engine_config
from ..inspection_engine.store import CycleStore, ReportService
from ..storage import current_user
from .util import ApiError, body, ok, req, safe_id

bp = Blueprint("api_engine", __name__, url_prefix="/api/engine")


def P():
    return current_app.config["VP_PLATFORM"]


def _session():
    s = P().inspection.live
    if s is None or getattr(s, "engine_name", None) != "inspection_engine_v2":
        raise ApiError("no inspection engine v2 session is open for this product", status=409, code="conflict")
    return s


def _store():
    return CycleStore(P().ws.root / engine_config(P().cfg)["storage"]["dir"])


def _call(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ValueError as e:                       # refused by the engine (e.g. next cycle while the box is full)
        raise ApiError(str(e), status=409, code="conflict")
    except Exception as e:
        from ..services.inspection import InspectionUnavailable
        if isinstance(e, InspectionUnavailable):
            raise ApiError(str(e), status=409, code="conflict")
        raise


@bp.get("/state")
def state():
    return ok(_session().engine.snapshot())


@bp.post("/stop")
def stop():
    return ok(_call(_session().stop_inspection))


@bp.post("/confirm-box-cleared")
def confirm_box_cleared():
    s = _session()
    snap = _call(s.confirm_box_cleared)
    P().ws.audit("inspection.box_cleared", snap["cycle"]["cycle_id"] if snap.get("cycle") else "-", by=current_user())
    return ok(snap)


@bp.post("/reset")
def reset():
    """Recovery: closes an unfinished cycle as FAIL (kept in history) and starts a new one. Needs a reason, and the
    supervisor PIN when platform_config.yaml inspection_engine.reset_pin_sha256 is set."""
    d = body()
    reason = req(d, "reason")
    pin_hash = (engine_config(P().cfg).get("reset_pin_sha256") or "").strip().lower()
    if pin_hash and hashlib.sha256(str(d.get("pin", "")).encode()).hexdigest() != pin_hash:
        raise ApiError("supervisor PIN required for a reset", status=403, code="forbidden")
    user = str(d.get("user") or current_user())[:60]
    snap = _call(_session().reset, user, reason)
    P().ws.audit("inspection.reset", snap["cycle"]["cycle_id"], by=user, reason=reason)
    return ok(snap)


def _filters():
    a = request.args
    f = {"date_from": a.get("from") or None, "date_to": a.get("to") or None,
         "product_id": safe_id(a["product_id"]) if a.get("product_id") else None,
         "variant_id": safe_id(a["variant_id"]) if a.get("variant_id") else None}
    if a.get("day"):
        f["date_from"] = f["date_to"] = a["day"]
    return f


@bp.get("/history")
def history():
    rep = ReportService(_store(), P().catalog)
    rows = rep.rows(**_filters())
    lim = req(request.args, "limit", int, False, 200, lo=1, hi=5000)
    return ok({"summary": rep.summary(rows), "rows": rows[-lim:][::-1]})


@bp.get("/cycles/<cid>")
def cycle(cid):
    c = _store().get_cycle(safe_id(cid, "cycle id"))
    if c is None:
        raise ApiError("cycle not found", status=404, code="not_found")
    return ok(c)



# ==================================================================== data log (visual evidence of every decided cycle)
def _dl_filters():
    from .util import safe_day
    a = request.args
    f = {"date_from": safe_day(a["from"]) if a.get("from") else None, "date_to": safe_day(a["to"]) if a.get("to") else None,
         "product_id": safe_id(a["product_id"]) if a.get("product_id") else None,
         "variant_id": safe_id(a["variant_id"]) if a.get("variant_id") else None}
    if f["date_from"] and f["date_to"] and f["date_from"] > f["date_to"]:
        raise ApiError("the start date is after the end date", code="invalid_field")
    return f


def _pname(pid, vid, cache={}):  # noqa: B006 - per-process name cache
    k = (pid, vid)
    if k not in cache:
        try:
            pr = P().catalog.get_product(pid)
            vn = next((v["name"] for v in pr.get("variants", []) if v["id"] == vid), vid)
            cache[k] = pr["name"] + ("" if vn in ("Standard", "standard", None) else f" — {vn}")
        except Exception:  # noqa: BLE001
            cache[k] = f"{pid} / {vid}"
    return cache[k]


def _dl_row(c):
    from ..inspection_engine import datalog
    v = c.get("validation") or {}
    snap = c.get("snapshot") or {}
    at = c.get("completed_at") or c.get("started_at") or ""
    return {"cycle_id": c["cycle_id"], "date": at[:10], "time": at[11:19], "result": c.get("result"),
            "pass": datalog.is_pass(c.get("result")), "reason": v.get("reason") or "", "duration_s": c.get("duration_s"),
            "product": _pname(c.get("product_id"), c.get("variant_id")), "boxes": len(snap.get("boxes") or []),
            "evidence": "decision" if snap.get("image") else "recording" if
            (_store().root / "recordings" / at[:10] / f"{c['cycle_id']}.mp4").exists() else "none"}


@bp.get("/datalog")
def datalog_list():
    """Decided cycles of the period split into PASS and FAIL (newest first) for the Data log page."""
    cyc = [c for c in _store().cycles(**_dl_filters()) if c.get("closed") and c.get("result")]
    rows = [_dl_row(c) for c in reversed(cyc)]
    lim = int(request.args.get("limit", 120))
    ps, fs = [r for r in rows if r["pass"]], [r for r in rows if not r["pass"]]
    return ok({"pass": ps[:lim], "fail": fs[:lim], "total_pass": len(ps), "total_fail": len(fs)})


@bp.get("/datalog/<cycle_id>.svg")
def datalog_svg(cycle_id):
    from flask import Response
    from ..inspection_engine import datalog
    c = _store().get_cycle(safe_id(cycle_id))
    if c is None:
        raise ApiError("unknown cycle", status=404, code="not_found")
    svg = datalog.cycle_svg(c, _store().root, _pname(c.get("product_id"), c.get("variant_id")),
                            thumb=request.args.get("thumb") == "1")
    headers = {"Cache-Control": "private, max-age=300"}
    if request.args.get("download") == "1":
        headers["Content-Disposition"] = f'attachment; filename="{c["cycle_id"]}_{c.get("result")}.svg"'
    return Response(svg, mimetype="image/svg+xml", headers=headers)


@bp.get("/datalog/export")
def datalog_export():
    """ZIP: PASS/ and FAIL/ folders with one SVG per cycle (<date>_<time>_<cycle_id>.svg) + index.csv."""
    import csv
    import io
    import re
    import zipfile
    from flask import Response
    from ..inspection_engine import datalog
    f = _dl_filters()
    only = request.args.get("result")                        # PASS | FAIL | None (both)
    st = _store()
    cyc = [c for c in st.cycles(**f) if c.get("closed") and c.get("result")]
    if only in ("PASS", "FAIL"):
        cyc = [c for c in cyc if datalog.is_pass(c.get("result")) == (only == "PASS")]
    buf, idx = io.BytesIO(), io.StringIO()
    w = csv.writer(idx)
    w.writerow(["cycle_id", "date", "time", "product", "result", "reason", "duration_s", "time_limit_s",
                "counts", "file"])
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for c in cyc:
            r = _dl_row(c)
            folder = "PASS" if r["pass"] else "FAIL"
            name = f"{folder}/{r['date']}_{r['time'].replace(':', '')}_{c['cycle_id']}.svg"
            z.writestr(name, datalog.cycle_svg(c, st.root, r["product"]))
            w.writerow([c["cycle_id"], r["date"], r["time"], r["product"], c.get("result"), r["reason"],
                        c.get("duration_s"), c.get("time_limit_s") or "",
                        " ".join(f"{datalog.short(k)}={n}" for k, n in (c.get("counts") or {}).items()), name])
        z.writestr("index.csv", "\ufeff" + idx.getvalue())
    a = f["date_from"] or (cyc[0]["started_at"][:10] if cyc else "all")
    b = f["date_to"] or (cyc[-1]["started_at"][:10] if cyc else "all")
    tag = "_".join(x for x in ("Data_Log", _pname(f["product_id"], f["variant_id"]) if f["product_id"] else None,
                               a if a == b else f"{a}_to_{b}", only) if x)
    fname = re.sub(r"[^A-Za-z0-9._-]+", "_", tag) + ".zip"
    return Response(buf.getvalue(), mimetype="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})
