"""Inspection engine v2 API: controls that are not covered by /api/live/start|finish|next, cycle history, statistics
and CSV / Excel exports. Live state reaches the page through /api/live/state (key `engine_v2`), the platform's
existing real-time mechanism (polled every 500 ms by the inspection page; events carry ids and seq numbers so a
re-delivered event never changes a count - counts come only from the engine's cycle state).
"""
import hashlib
import time

from flask import Blueprint, Response, current_app, request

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


@bp.get("/export")
def export():
    fmt = request.args.get("format", "csv")
    if fmt not in ("csv", "xlsx"):
        raise ApiError("format must be csv or xlsx")
    f = _filters()
    rep = ReportService(_store(), P().catalog)
    rows = rep.rows(**f)
    tag = f"{f['date_from'] or 'all'}_{f['date_to'] or 'all'}" + (f"_{f['product_id']}" if f["product_id"] else "")
    name = f"inspection_cycles_{tag}_{time.strftime('%H%M%S')}"
    if fmt == "csv":
        return Response(rep.csv_bytes(rows), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})
    return Response(rep.xlsx_bytes(rows),
                    mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{name}.xlsx"'})
