"""System API: status, dashboard, tasks, settings, reports, backups, health, audit, logs, bootstrap, benchmark."""
import logging
import re
import urllib.request
from datetime import datetime
from pathlib import Path

import time

from flask import Blueprint, current_app, request

from ..engine import engine_status
from ..services.evaluation import outcome_of
from .util import ApiError, body, ok, req, safe_id

bp = Blueprint("api_system", __name__, url_prefix="/api")
REPORT_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,80}\.(md|json)$")
PORTAL_SHUTDOWN_URL = "http://127.0.0.1:8000/api/packet/shutdown"
log = logging.getLogger("vision_platform.web")


def P():
    return current_app.config["VP_PLATFORM"]


def T():
    return current_app.config["VP_TASKS"]


def task_response(t):
    return ok(t.to_dict(), 202)


# ==================================================================== main portal
@bp.post("/portal/shutdown")
def portal_shutdown():
    """The operator closes the packet utility: forwarded to the main Quality Inspection Portal, which owns its lifetime.
    An explicit action only - never tied to page events, which also fire on a refresh or when changing page."""
    req_ = urllib.request.Request(PORTAL_SHUTDOWN_URL, data=b"", headers={"X-VP-Request": "1"}, method="POST")
    try:
        with urllib.request.urlopen(req_, timeout=5):
            pass
    except OSError as e:                                       # URLError / HTTPError / timeout are all OSError
        log.warning("packet shutdown not forwarded to the main portal: %s", e)
        raise ApiError("could not contact the main portal", status=502, code="portal_unavailable")
    log.info("packet shutdown request forwarded to the main portal")
    return ok({"forwarded": True})


# ==================================================================== status / dashboard
@bp.get("/status")
def status():
    p = P()
    eng_ok, eng_msg = engine_status(p.cfg)
    dep = p.models.deployed_model()
    spec = p.specialists.deployed()
    job = p.training.running_job()
    tr_ok, tr_msg = p.training.availability()
    live = current_app.config["VP_LIVE"]
    return ok({"engine": {"ok": eng_ok, "message": eng_msg}, "training_available": {"ok": tr_ok, "message": tr_msg},
               "workspace": str(p.ws.root), "deployed_model": dep and {k: dep[k] for k in ("id", "name", "version", "md5")},
               "specialist": spec and {k: spec[k] for k in ("id", "name", "md5", "status")},
               "training_job": job and {k: job[k] for k in ("id", "name", "status")},
               "live_open": live.session is not None, "camera_owner": live.camera_owner,
               "active_tasks": T().list(active_only=True), "settings_problems": p.settings_problems,
               "empty": p.is_empty(), "time": datetime.now().isoformat(timespec="seconds"),
               "restart_required": _changed_code()})


def _changed_code():
    """Backend files changed (or added) since this server started: it still runs the old code until restarted."""
    from . import code_stamp
    old = current_app.config.get("VP_CODE_STAMP") or {}
    return sorted(f for f, t in code_stamp().items() if old.get(f) != t)


@bp.get("/dashboard")
def dashboard():
    p = P()
    tasks = p.workflow.tasks()
    rows = []
    for t in tasks:
        act, lat = t["active"], t["latest"]
        rows.append({"product_id": t["product"]["id"], "product": t["product"]["name"],
                     "variant_id": t["variant"]["id"], "variant": t["variant"]["name"],
                     "active_revision": act and act["revision"],
                     "latest_revision": lat and {"revision": lat["revision"], "status": lat["status"]},
                     "model_supports_active": t["model_supports_active"], "next_step": t["next_step"],
                     "level": t["level"], "images": t["images"], "needs": t["needs"]})
    st = p.datasets.stats()
    models = p.models.list_models()
    try:
        health = p.health()
    except Exception as e:
        health = [{"level": "error", "file": "workspace", "message": f"health check failed: {e}"}]
    attention = [{"level": "error" if h["level"] == "error" else "warning", "text": f"Storage: {h['file']}: {h['message']}",
                  "link": "/reports#health"} for h in health]
    for a in p.workflow.attention():
        link = ("/models#" + a["model_id"]) if a.get("model_id") else (
            "/products#pt=" + a["packet_type_id"]) if a.get("packet_type_id") else (
            f"/products#p={a['product_id']}&v={a['variant_id']}" if a.get("product_id") else None)
        attention.append({**a, "link": link})
    latest_eval = {}
    for e in p.evaluation.list_evaluations()[:200]:
        if e["scope"]["type"] == "recipe":
            key = (e["scope"]["product_id"], e["scope"]["variant_id"])
            latest_eval.setdefault(key, {"id": e["id"], "status": outcome_of(e["acceptance"]),
                                         "passed": e["acceptance"]["passed"],
                                         "revision": e["scope"]["revision"], "at": e["finished_at"],
                                         "missing_evidence": e["acceptance"].get("missing_evidence", [])})
    for r in rows:
        r["latest_recipe_evaluation"] = latest_eval.get((r["product_id"], r["variant_id"]))
        dep = p.inspection.deployed_for(r["product_id"], r["variant_id"])[0]      # per product, not the global model
        r["deployed_model"] = dep and {k: dep[k] for k in ("id", "name", "version")}
    from ..inspection_engine.config import engine_config
    from ..inspection_engine.store import CycleStore, ReportService
    rep = ReportService(CycleStore(p.ws.root / engine_config(p.cfg)["storage"]["dir"]), p.catalog)
    day = time.strftime("%Y-%m-%d")
    cycle_rows = rep.rows(date_from=day, date_to=day)
    readiness = p.datasets.root / "readiness_latest.json"
    from ..storage import read_json_lenient
    rd = read_json_lenient(readiness)
    return ok({"tasks": rows, "attention": attention, "cycles_today": rep.summary(cycle_rows),
               "recent_cycles": cycle_rows[-8:][::-1],
               "dataset": {k: st[k] for k in ("total", "annotated", "negative", "remaining", "invalid", "boxes")},
               "readiness": rd and {"passed": rd["passed"], "checked_at": rd["checked_at"],
                                    "blockers": [c for c in rd["checks"] if c["level"] == "blocker"][:10],
                                    "warnings": [c for c in rd["checks"] if c["level"] == "warning"][:10]},
               "models": [{k: m[k] for k in ("id", "name", "version", "status", "created_at")} |
                          {"last_evaluation": m["evaluations"][-1] if m["evaluations"] else None} for m in models[:8]],
               "deployed_model_id": p.models.registry()["deployed_model_id"],
               "training_jobs": [{k: j.get(k) for k in ("id", "name", "status", "created_at", "result_model_id", "error")}
                                 for j in p.training.list_jobs()[:6]],
               "records": p.inspection.read_records(limit=8),
               "products": len(p.catalog.list_products()), "videos": len(p.datasets.list_videos())})


# ==================================================================== tasks
@bp.get("/tasks")
def tasks():
    return ok(T().list(active_only=request.args.get("active") == "1", kind=request.args.get("kind") or None))


@bp.get("/tasks/<tid>")
def task(tid):
    t = T().get(safe_id(tid, "task id"))
    if t is None:
        raise ApiError("task not found (the server may have been restarted)", status=404, code="not_found")
    return ok(t.to_dict())


@bp.post("/tasks/<tid>/cancel")
def task_cancel(tid):
    t = T().cancel(safe_id(tid, "task id"))
    if t is None:
        raise ApiError("task not found", status=404, code="not_found")
    return ok(t.to_dict())


# ==================================================================== capabilities
@bp.get("/platform/capabilities")
def capabilities():
    """What this installation can do - discovered, not assumed: task types, model adapters (with availability),
    resolved requirement profiles, the deployed model per task type and the identity specialist in use."""
    from .. import tasktypes
    from ..adapters import list_adapters
    p = P()
    spec = p.specialists.deployed()
    return ok({"task_types": tasktypes.describe(), "adapters": list_adapters(),
               "requirements": p.requirements.summary(),
               "class_profiles": {c: p.requirements.profile_of(c)[0] for c in p.catalog.class_names()},
               "deployed_by_task": p.models.deployed_ids(),
               "specialist": spec and {k: spec.get(k) for k in ("id", "name", "md5", "adapter", "status")},
               "specialist_bound_classes": sorted(p._specialist_bound()),
               "cycle": dict(p.cfg.get("cycle") or {}), "fusion": dict(p.cfg.get("fusion") or {})})


# ==================================================================== settings
@bp.get("/settings")
def settings_get():
    from ..settings import describe
    p = P()
    d = describe(p.cfg, p.ws.root)
    d["problems"] = p.settings_problems
    d["engine_root"] = str(p.cfg.engine_root)
    d["workspace"] = str(p.ws.root)
    return ok(d)


@bp.put("/settings")
def settings_put():
    from ..settings import save
    p = P()
    changes = req(body(), "changes", dict)
    return ok({"saved": save(p.cfg, p.ws, changes)})


# ==================================================================== bootstrap
@bp.post("/bootstrap")
def bootstrap_start():
    from ..bootstrap import bootstrap
    data = body()
    with_ds = req(data, "with_dataset", bool, required=False, default=False)

    def summarize(r):
        return {k: v for k, v in r.items()}
    return task_response(T().start("bootstrap", "Import POC2 baseline", bootstrap, P(), with_dataset=with_ds,
                                   summarize=summarize))


@bp.get("/bootstrap/info")
def bootstrap_info():
    from ..bootstrap import poc2_dataset_dir
    p = P()
    return ok({"empty": p.is_empty(), "dataset_available": poc2_dataset_dir(p) is not None,
               "engine_root": str(p.cfg.engine_root)})


# ==================================================================== reports
def _report_dirs():
    p = P()
    return {"reports": p.ws / "reports", "benchmarks": p.ws / "benchmarks"}


@bp.get("/reports")
def reports():
    out = []
    for kind, d in _report_dirs().items():
        if d.exists():
            for f in sorted(d.glob("*.md"), reverse=True):
                out.append({"folder": kind, "name": f.name, "kind": f.stem.split("_")[0],
                            "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds"),
                            "has_json": f.with_suffix(".json").exists()})
    return ok(sorted(out, key=lambda r: r["modified"], reverse=True))


@bp.get("/reports/<folder>/<name>")
def report(folder, name):
    d = _report_dirs().get(folder)
    if d is None or not REPORT_NAME.match(name):
        raise ApiError("invalid report reference", code="invalid_id")
    f = d / name
    if not f.exists():
        raise ApiError("report not found", status=404, code="not_found")
    text = f.read_text(encoding="utf-8")
    if name.endswith(".json"):
        import json
        return ok({"name": name, "json": json.loads(text)})
    return ok({"name": name, "markdown": text})


@bp.post("/reports/evidence")
def report_evidence():
    from ..reports import evidence_report
    model_id = req(body(), "model_id", required=False)
    return task_response(T().start("evidence", "Evidence report", evidence_report, P(),
                                   safe_id(model_id) if model_id else None,
                                   summarize=lambda r: {"path": Path(r["path"]).name, "recipes": [
                                       {"product": x["product"], "variant": x["variant"], "sufficient": x["sufficient"]}
                                       for x in r["recipes"]]}))


@bp.post("/benchmark")
def benchmark_start():
    import argparse
    from ..benchmark import run
    data = body()
    args = argparse.Namespace(model=req(data, "model_id", required=False), images=req(data, "images", int, False, 40, lo=5, hi=500),
                              video=None, camera=req(data, "camera_index", int, False, None, lo=0, hi=9),
                              with_training=req(data, "with_training", bool, False, False),
                              skip_failures=not req(data, "failure_paths", bool, False, True))
    if args.model:
        safe_id(args.model)
    if args.camera is not None:
        current_app.config["VP_LIVE"].claim("benchmark")
    live = current_app.config["VP_LIVE"]

    def run_and_release(a):
        try:
            return run(a)
        finally:
            live.release("benchmark")
    return task_response(T().start("benchmark", "CPU benchmark", run_and_release, args,
                                   summarize=lambda r: {"path": Path(r["path"]).name, "checks": r["checks"]}))


# ==================================================================== backup / health / audit / logs
def _backup_dir():
    return Path(P().cfg["backup"]["dir"])


@bp.get("/backups")
def backups():
    d = _backup_dir()
    files = sorted(d.glob("backup_*.zip"), reverse=True) if d.exists() else []
    return ok({"dir": str(d), "backups": [{"name": f.name, "bytes": f.stat().st_size,
                                           "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")}
                                          for f in files]})


@bp.post("/backups")
def backup_create():
    from ..backup import create_backup
    p = P()
    return task_response(T().start("backup", "Workspace backup", create_backup, p.ws.root, _backup_dir(),
                                   summarize=lambda r: {**r, "path": Path(r["path"]).name}))


def _backup_file(name):
    if not re.fullmatch(r"backup_\d{8}_\d{6}\.zip", name or ""):
        raise ApiError("invalid backup name", code="invalid_id")
    f = _backup_dir() / name
    if not f.exists():
        raise ApiError("backup not found", status=404, code="not_found")
    return f


@bp.post("/backups/<name>/verify")
def backup_verify(name):
    from ..backup import verify_backup
    return ok(verify_backup(_backup_file(name)))


@bp.post("/backups/<name>/restore")
def backup_restore(name):
    """Restores into a NEW folder next to the backups; switching the workspace is a deliberate manual step."""
    from ..backup import restore_backup
    f = _backup_file(name)
    target = _backup_dir() / f"restored_{datetime.now():%Y%m%d_%H%M%S}"
    return task_response(T().start("restore", f"Restore {name}", restore_backup, f, target))


@bp.get("/identity")
def identity():
    """Which platform answers on this port (run_web.py: is it THIS installation, or another program?)."""
    from pathlib import Path
    return ok({"app": "vision_platform", "code": str(Path(__file__).resolve().parent.parent.parent)})


@bp.get("/health")
def health():
    p = P()
    issues = p.health()
    return ok({"issues": issues, "settings_problems": p.settings_problems, "checked_at": datetime.now().isoformat(timespec="seconds")})


AUDIT_TYPES = {"annotation": "Annotation", "dataset": "Dataset", "augmentation": "Augmentation", "training": "Training",
               "model": "Model", "evaluation": "Model Check", "specialist": "Specialist", "verification": "Verification",
               "product": "Product", "variant": "Product", "recipe": "Recipe", "packet_type": "Recipe", "class": "Recipe",
               "requirements": "Recipe", "settings": "Settings", "report": "Report", "engine": "Engine", "data": "Workspace"}


def _audit_owners(p):
    """id -> (product_id, variant_id) for everything an audit entry can name (images, jobs, models, checks, runs)."""
    own, idx = {}, p.datasets.product_version_index()

    def by_version(v):
        try:
            r = p.datasets.version_ref(int(v), idx)
            return (r["product_id"], r["variant_id"]) if r.get("product_id") else None
        except Exception:
            return None
    for m in p.datasets.list_images(include_archived=True):
        if p.datasets.owner_of(m):
            own[m["id"]] = p.datasets.owner_of(m)
    for j in p.training.list_jobs():
        sc = j.get("dataset_scope") or {}
        o = (sc.get("product_id"), sc.get("variant_id")) if sc.get("product_id") else by_version(j.get("dataset_version"))
        if o:
            own[j["id"]] = o
    for m in p.models.list_models():
        lin = m.get("lineage") or {}
        o = own.get(lin.get("training_job_id")) or (by_version(lin["dataset_version"]) if lin.get("dataset_version") else None)
        if o:
            own[m["id"]] = o
    for e in p.evaluation.list_evaluations():
        sc = e.get("scope") or {}
        o = (sc.get("product_id"), sc.get("variant_id")) if sc.get("product_id") else (
            by_version(sc["version"]) if sc.get("type") == "dataset_version" and sc.get("version") is not None else None)
        if o:
            own[e["id"]] = o
    for t in p.catalog.list_packet_types():               # a packet type (and its class) belongs to one product
        if t.get("product_id"):
            own[t["id"]] = (t["product_id"], None)
            if t.get("class_name"):
                own.setdefault(t["class_name"], (t["product_id"], None))
    for r in p.augment_runs.list():
        if r.get("product_id"):
            own[r["id"]] = (r["product_id"], r.get("variant_id"))
    return own, by_version


def _audit_product(e, own, by_version):
    """(product_id, variant_id or None) the entry belongs to, or None for a platform-wide event."""
    ent = str(e.get("entity") or "")
    if e.get("product_id"):
        return (e["product_id"], e.get("variant_id"))
    if isinstance(e.get("product"), str) and e["product"]:
        return (e["product"], e.get("variant") if isinstance(e.get("variant"), str) else None)
    if isinstance(e.get("scope"), dict) and e["scope"].get("product_id"):
        return (e["scope"]["product_id"], e["scope"].get("variant_id"))
    if ent in own:
        return own[ent]
    if "/" in ent and e["action"].split(".")[0] in ("variant", "recipe", "verification", "dataset"):
        a, b = ent.split("/", 1)
        return (a, b)
    if e["action"].startswith("product.") and ent:
        a, _, b = ent.partition("/")
        return (a, b or None)
    m = re.match(r"aug_v(\d+)_", ent)
    v = m.group(1) if m else (e.get("dataset_version") or (e.get("version") if e["action"].startswith("dataset.") else None))
    if v is not None and not isinstance(v, (dict, list)):
        return by_version(v)
    return None


def _audit_summary(e):
    """One readable line for an operator; the full entry stays available as the diagnostic detail."""
    verb = e["action"].split(".", 1)[-1].replace("_", " ")
    kind = AUDIT_TYPES.get(e["action"].split(".")[0], e["action"].split(".")[0].replace("_", " ").title())
    extra = [str(e[k]) for k in ("status", "reason", "to", "name") if e.get(k) not in (None, "", [], {}) and not isinstance(e[k], (dict, list))]
    return f"{kind} {verb}: {e.get('entity', '')}" + (f" — {', '.join(extra)[:120]}" if extra else "")


@bp.get("/audit")
def audit():
    p = P()
    limit = req(request.args, "limit", int, False, 200, lo=1, hi=5000)
    pid, vid = request.args.get("product_id") or None, request.args.get("variant_id") or None
    etype, status = request.args.get("type") or None, (request.args.get("status") or "").lower() or None
    day_from, day_to = request.args.get("from") or None, request.args.get("to") or None
    with_platform = request.args.get("platform", "1") != "0"
    rows = p.ws.read_audit(limit=20000 if (pid or etype or status or day_from or day_to) else limit)
    own, by_version = _audit_owners(p) if rows else ({}, None)
    out = []
    for e in rows:
        o = _audit_product(e, own, by_version)
        x = dict(e, product_id=o[0] if o else None, variant_id=o[1] if o else None,
                 type=AUDIT_TYPES.get(e["action"].split(".")[0], e["action"].split(".")[0]), summary=_audit_summary(e))
        if pid and (o is None and not with_platform or o is not None and (o[0] != pid or vid and o[1] and o[1] != vid)):
            continue                                           # another product's event
        if etype and x["type"] != etype:
            continue
        if status and str(e.get("status", "")).lower() != status:
            continue
        day = str(e.get("at", ""))[:10]
        if day_from and day < day_from or day_to and day > day_to:
            continue
        out.append(x)
        if len(out) >= limit:
            break
    return ok(out)


@bp.get("/audit/types")
def audit_types():
    return ok(sorted(set(AUDIT_TYPES.values())))


@bp.get("/logs/app")
def app_log():
    level = request.args.get("level")
    recs = list(current_app.config["VP_LOG"].records)
    if level:
        recs = [r for r in recs if r["level"] == level.upper()]
    return ok(recs[::-1])
