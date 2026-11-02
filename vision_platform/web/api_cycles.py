"""Cycle-level inspection evaluation API (services/cycles.py): labelled cycles (draft -> confirmed), frozen cycle
sets, evaluation runs and reports. Ground truth is entered by a person; nothing here infers it."""
from flask import Blueprint, current_app

from .util import body, ok, req, safe_id

bp = Blueprint("api_cycles", __name__, url_prefix="/api/cycles")


def P():
    return current_app.config["VP_PLATFORM"]


def T():
    return current_app.config["VP_TASKS"]


@bp.get("/<pid>/<vid>")
def overview(pid, vid):
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    revs = [r for r in p.catalog.list_revisions(pid, vid) if r["status"] not in ("draft", "superseded")]
    rev = p.catalog.active_revision(pid, vid) or (revs[-1] if revs else None)
    placement = p.catalog.placement_rules(rev, p.cfg) if rev else {}
    return ok({**p.cycles.status(pid, vid), "labels": p.cycles.list_labels(pid, vid),
               "sets": [{k: s[k] for k in ("id", "recipe_revision", "labels", "created_at", "created_by", "note")}
                        for s in p.cycles.list_sets(pid, vid)],
               "reports": [{k: r.get(k) for k in ("id", "cycle_set", "finished_at", "acceptance")} |
                           {"model": r["manifest"]["model"]["id"], "cycles": r["metrics"]["cycles"]}
                           for r in p.cycles.list_reports(pid, vid)],
               "recipe": rev and {"revision": rev["revision"], "status": rev["status"],
                                  "packets": p.catalog.expected_counts(rev),
                                  "hidden": sorted(c for c, r in placement.items() if r["mode"] == "hidden_after_placement")},
               "videos": [{"id": v["id"], "name": v["original_name"], "true_counts": v.get("true_counts")}
                          for v in p.datasets.list_videos(pid, vid)],
               "models": [{"id": m["id"], "name": m["name"], "version": m["version"], "status": m["status"]}
                          for m in p.models.list_models() if m["status"] != "rejected" and rev and
                          not [c for c in p.catalog.expected_counts(rev) if c not in (m.get("classes") or [])]],
               "profile": p.cycles.acc})


@bp.post("/<pid>/<vid>/import-videos")
def import_videos(pid, vid):
    made = P().cycles.import_videos(safe_id(pid), safe_id(vid), req(body(), "revision", int, False))
    return ok({"created": [x["id"] for x in made]})


@bp.put("/labels")
def save_label():
    d = body()
    lab = req(d, "label", dict)
    for k in ("product_id", "variant_id"):
        safe_id(req(lab, k))
    if lab.get("id"):
        safe_id(lab["id"])
    return ok(P().cycles.save_label(lab, req(d, "reason", str, False, "")))


@bp.post("/labels/<lid>/confirm")
def confirm(lid):
    return ok(P().cycles.confirm(safe_id(lid)))


@bp.post("/<pid>/<vid>/sets")
def freeze(pid, vid):
    d = body()
    ids = [safe_id(x) for x in (d.get("label_ids") or [])] or None
    return ok(P().cycles.freeze(safe_id(pid), safe_id(vid), ids, req(d, "note", str, False, "")))


@bp.post("/sets/<sid>/evaluate")
def evaluate(sid):
    p = P()
    mid = safe_id(req(body(), "model_id"))
    t = T().start("cycle_evaluation", "Cycle-level evaluation", p.cycles.evaluate, safe_id(sid), mid,
                  summarize=lambda r: {"id": r["id"], "status": r["acceptance"]["status"]})
    return ok(t.to_dict(), 202)


@bp.get("/reports/<rid>")
def report(rid):
    return ok(P().cycles.get_report(safe_id(rid)))
