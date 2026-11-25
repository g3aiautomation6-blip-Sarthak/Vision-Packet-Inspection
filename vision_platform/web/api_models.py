"""Training, evaluation, model registry (approve / reject / deploy / rollback) and P2/P3 specialist API."""
import io
import shutil
from pathlib import Path

from flask import Blueprint, current_app, request, send_file

from ..services.inference import draw_comparison, read_image
from ..services.evaluation import outcome_of
from .util import ApiError, body, ok, req, safe_id, strip_report, upload_dir, upload_files

bp = Blueprint("api_models", __name__, url_prefix="/api")


def P():
    return current_app.config["VP_PLATFORM"]


def T():
    return current_app.config["VP_TASKS"]


# ==================================================================== training
IMGSZ = [64, 96, 128, 160, 224, 256, 320, 416, 512, 640, 800, 960]


# ==================================================================== Augment & Train (one click per product)
@bp.get("/augment/<pid>/<vid>")
def augment_status(pid, vid):
    """Originals / annotation coverage vs the minimum, the product's augmentation settings and its latest runs."""
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    runs = p.augment_runs.list(pid, vid)[:5]
    for r in runs:
        if r["status"] == "running":
            _advance(p, r["id"])
    try:
        bases = [{"label": l, "spec": s} for l, s in
                 p.training.base_options("ultralytics_detect", classes=p.datasets.variant_classes(pid, vid))]
    except Exception:
        bases = []
    try:
        unavailable = p.training.unavailable_start_weights()          # shown with the reason, never offered
    except Exception as e:
        unavailable = [{"architecture": None, "label": "start weights", "message": str(e)}]
    try:
        dg = p.datasets.split_diagnosis((pid, vid), p.augment.settings(pid, vid)["ratios"])
        evidence = {k: dg[k] for k in ("status", "test_evaluable", "qualification_possible", "experimental_possible",
                                       "smallest_action")}
    except Exception as e:
        evidence = {"status": f"unknown ({e})", "test_evaluable": False, "experimental_possible": False}
    return ok({"originals": p.augment.originals(pid, vid), "settings": p.augment.settings(pid, vid),
               "bases": bases, "evidence": evidence,                              # this product's compatible start weights (default first)
               "unavailable_bases": unavailable,
               "default_epochs": p.augment.acfg["default_epochs"],
               "presets": list(__import__("vision_platform.services.augment", fromlist=["PRESETS"]).PRESETS),
               "runs": p.augment_runs.list(pid, vid)[:5]})


@bp.put("/augment/<pid>/<vid>/settings")
def augment_settings(pid, vid):
    from ..services.augment import AugmentError
    d = body()
    try:
        return ok(P().augment.set_settings(safe_id(pid), safe_id(vid), d.get("settings") or {}, req(d, "reason")))
    except (AugmentError, ValueError, TypeError) as e:
        raise ApiError(str(e))


@bp.get("/augment/<pid>/<vid>/plan")
def augment_plan(pid, vid):
    """The automatic training plan for this PC and this product's CURRENT data (nothing starts)."""
    from ..services.training_plan import plan
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    imgs = [m for m in p.datasets.scope_images((pid, vid), owned_only=True)
            if p.datasets.status_of(m["id"]) in ("annotated", "negative")]
    tr = sum(1 for m in imgs if m.get("split") == "train")
    va = sum(1 for m in imgs if m.get("split") == "val")
    budget = req(request.args, "budget_min", float, False, None, lo=10, hi=24 * 60)
    from ..architectures import ARCH_RE
    arch = request.args.get("architecture") or None
    if arch is not None and not ARCH_RE.match(arch):
        raise ApiError(f"unknown detector architecture {arch!r}")
    out = plan(p.cfg, p.training, p.models, tr, va, p.augment.settings(pid, vid)["target_variants"], budget_min=budget,
               architecture=arch)
    out["note"] = "estimate from the current split; the run re-splits and freezes the data first"
    out["qualification"] = p.qualification.policy(pid, vid)
    return ok(out)


@bp.post("/recognition/<pid>/<vid>")
def recognition_run(pid, vid):
    """Recognition diagnostics of the product's LIVE pipeline, stage by stage, hand-held vs placed (background)."""
    p, d = P(), body()
    pid, vid = safe_id(pid), safe_id(vid)
    splits = [x for x in (d.get("splits") or ["val", "test"]) if x in ("train", "val", "test")] or ["val", "test"]
    version = req(d, "version", int, False, None, lo=1, hi=10 ** 6)
    model_id = safe_id(d["model_id"]) if d.get("model_id") else None
    t = T().start("evaluation", f"Recognition diagnostics {pid}/{vid}", p.recognition.run, pid, vid, version, splits,
                  model_id, summarize=lambda r: {"id": r["id"], "summary": r["summary"]})
    return ok(t.to_dict(), 202)


@bp.get("/recognition/<pid>/<vid>")
def recognition_list(pid, vid):
    return ok(P().recognition.list(safe_id(pid), safe_id(vid)))


@bp.get("/recognition/report/<rid>")
def recognition_report(rid):
    try:
        return ok(P().recognition.get(safe_id(rid)))
    except ValueError as e:
        raise ApiError(str(e), status=404, code="not_found")


@bp.get("/qualification/<pid>/<vid>")
def qualification_policy(pid, vid):
    return ok(P().qualification.policy(safe_id(pid), safe_id(vid)))


@bp.put("/qualification/<pid>/<vid>")
def qualification_policy_set(pid, vid):
    d = body()
    try:
        return ok(P().qualification.set_policy(safe_id(pid), safe_id(vid), d.get("policy") or {}, req(d, "reason")))
    except (ValueError, TypeError) as e:
        raise ApiError(str(e))


@bp.post("/augment/<pid>/<vid>/run")
def augment_run(pid, vid):
    """Augment & Train: validate -> split groups -> version -> augment train -> train (background); the evaluation
    on the untouched validation split follows when the training job has finished."""
    p = P()
    d = body()
    r = _aug_call(p.augment_runs.create, safe_id(pid), safe_id(vid), _base(d), experimental=bool(d.get("experimental")),
                  train_params={k: d.get(k) for k in
                  ("epochs", "imgsz", "batch", "patience", "threads", "name", "augment_target") if d.get(k) not in (None, "")},
                  auto=d.get("auto"), force=bool(d.get("force")),
                  budget_min=req(d, "budget_min", float, False, None, lo=10, hi=24 * 60))
    t = T().start("augment_train", f"Augment & Train {r['label']}", p.augment_runs.run, r["id"],
                  summarize=lambda x: {"id": x["id"], "status": x["status"]})
    return ok({"run": r, "task": t.to_dict()}, 202)


def _advance(p, rid, tasks=None):
    tm = tasks or T()

    def start_eval(r):
        tm.start("evaluation", f"Evaluate, qualify and deploy {r['label']}", p.augment_runs.finish,
                 r["id"], summarize=lambda x: {"id": x["id"], "status": x["status"]})
    try:
        return p.augment_runs.advance(rid, start_eval)
    except Exception as e:                                   # e.g. the evaluation lane is busy: next poll retries
        r = p.augment_runs.get(rid)
        if r["stages"]["evaluate"]["status"] == "running" and "still running" in str(e):
            r["stages"]["evaluate"]["status"] = "pending"
            p.augment_runs._save(r)
        return p.augment_runs.get(rid)


# ---- augmentation preview (read-only)
def _set_id(sid):
    sid = safe_id(sid)
    if not sid.startswith("aug_"):
        raise ApiError("invalid augmentation set id", code="invalid_id")
    return sid


def _aug_call(fn, *a, **k):
    from ..services.augment import AugmentError
    try:
        return fn(*a, **k)
    except AugmentError as e:
        raise ApiError(str(e))


@bp.get("/augment/<pid>/<vid>/sets")
def augment_sets(pid, vid):
    return ok(P().augment.sets(safe_id(pid), safe_id(vid)))


@bp.get("/augment/<pid>/<vid>/preview")
def augment_preview_target(pid, vid):
    """The set the preview shows: the latest run of this product variant's CURRENT dataset version (or why none)."""
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    return ok(p.augment.preview_target(pid, vid, p.augment_runs.list(pid, vid)))


@bp.get("/augment/<pid>/<vid>/sample")
def augment_sample(pid, vid):
    """Representative variants with the product's current settings, before training (nothing saved)."""
    return ok(_aug_call(P().augment.sample, safe_id(pid), safe_id(vid),
                        req(request.args, "n", int, False, 4, lo=1, hi=12), req(request.args, "k", int, False, 3, lo=1, hi=8)))


@bp.get("/augment/sets/<sid>/items")
def augment_items(sid):
    a = request.args
    return ok(_aug_call(P().augment.items, _set_id(sid), req(a, "page", int, False, 1, lo=1, hi=100000),
                        req(a, "per_page", int, False, 24, lo=1, hi=100), a.get("source") or None,
                        a.get("class") or None, a.get("status") if a.get("status") in ("valid", "warning", "invalid") else None,
                        a.get("kind") if a.get("kind") in ("full", "crop") else None))


@bp.get("/augment/sets/<sid>/items/<file>")
def augment_item(sid, file):
    return ok(_aug_call(P().augment.item, _set_id(sid), safe_id(file, "file")))


@bp.get("/augment/sets/<sid>/image/<file>")
def augment_image(sid, file):
    """A variant with the boxes of its label file (or, which=source, its original with the frozen annotation)."""
    which = "source" if request.args.get("which") == "source" else "variant"
    w = req(request.args, "w", int, False, 0, lo=0, hi=4000)
    data = _aug_call(P().augment.render, _set_id(sid), safe_id(file, "file"), which, w or None)
    return send_file(io.BytesIO(data), mimetype="image/jpeg", max_age=60)


@bp.post("/augment/sets/<sid>/recheck")
def augment_recheck(sid):
    """Re-run the quality validation on the files as they are now (originals and weights are never touched)."""
    p = P()
    sid = _set_id(sid)
    man = _aug_call(p.augment.get_set, sid)
    p.augment.write_labels(man)
    man["validation"] = p.augment.validate(man)
    from ..storage import write_json
    write_json(p.augment.root / sid / "manifest.json", man)
    return ok(man["validation"]["summary"])


@bp.post("/augment/runs/<rid>/pause")
def augment_run_pause(rid):
    """Pause the run's training; it continues later from its last epoch checkpoint (resume)."""
    d = body()
    return ok(_aug_call(P().augment_runs.pause, safe_id(rid), req(d, "reason", str, False, "paused by the operator")))


@bp.post("/augment/runs/<rid>/resume")
def augment_run_resume(rid):
    return ok(_aug_call(P().augment_runs.resume, safe_id(rid)))


@bp.get("/augment/runs/<rid>")
def augment_run_get(rid):
    p = P()
    _advance(p, safe_id(rid))
    return ok(p.augment_runs.get(safe_id(rid)))


@bp.get("/training/options")
def training_options():
    """Versions (with task type), the trainable architectures per task type and their start-weight options."""
    from ..adapters import ADAPTERS
    p = P()
    vidx = p.datasets.product_version_index()
    ok_, msg = p.training.availability()
    t = p.cfg["training"]
    archs = []
    for a in ADAPTERS.values():
        if a.trainable:
            d = a.describe()
            d["bases"] = [{"label": l, "spec": s} for l, s in p.training.base_options(a.id)] if d["available"] else []
            archs.append(d)
    return ok({"available": ok_, "message": msg, "architectures": archs,
               "bases": [{"label": l, "spec": s} for l, s in p.training.base_options("ultralytics_detect")],
               "versions": [{"version": v["version"], "ref": p.datasets.version_ref(v, vidx), "trainable": v["trainable"],
                             "images": len(v["images"]),
                             "split_counts": v["split_counts"], "classes": v["classes"], "note": v["note"],
                             "task_type": v.get("task_type") or "detection",
                             "scope": p.datasets.version_scope(v), "split_revision": v.get("split_revision")}
                            for v in reversed(p.datasets.list_versions())],
               "plan_budget": (p.cfg.get("training_plan") or {}).get("time_budget_min", 180),
               "defaults": {"epochs": t["epochs"], "imgsz": t["imgsz"], "batch": t["batch"], "patience": t["patience"],
                            "threads": p.training.default_threads()},
               "imgsz_choices": IMGSZ})


def _base(d):
    b = req(d, "base", dict)
    if b.get("type") == "model":
        return {"type": "model", "model_id": safe_id(b.get("model_id"))}
    if b.get("type") in ("weights", "transfer"):                         # checked against the offered list
        out = {"type": b["type"], "path": str(b.get("path"))}
        if b["type"] == "transfer":
            out["model_yaml"] = str(b.get("model_yaml") or "")
        return out
    raise ApiError("base must be an offered option")


@bp.post("/training/preflight")
def training_preflight():
    d = body()
    p = P()
    checks, _ = p.training.preflight(req(d, "dataset_version", int), _base(d), req(d, "adapter", required=False))
    try:
        sug = p.training.suggest_params(req(d, "dataset_version", int), req(d, "adapter", required=False))
    except Exception:
        sug = None
    return ok({"checks": checks, "ready": all(c["ok"] for c in checks),
               "blockers": sum(1 for c in checks if c["level"] == "blocker"),
               "warnings": sum(1 for c in checks if c["level"] == "warning"), "suggestions": sug})


@bp.post("/training/jobs")
def training_start():
    d = body()
    j = P().training.start(req(d, "dataset_version", int), _base(d), req(d, "epochs", int, False, None, lo=1, hi=500),
                           req(d, "imgsz", int, False, None, choices=set(IMGSZ)),
                           req(d, "batch", int, False, None, lo=1, hi=64), req(d, "patience", int, False, None, lo=0, hi=200),
                           req(d, "threads", int, False, None, lo=1, hi=64), req(d, "name", required=False),
                           adapter_id=req(d, "adapter", required=False))
    return ok(j, 201)


@bp.get("/training/jobs")
def training_jobs():
    p = P()
    return ok([{**j, "progress": p.training.progress(j["id"])} for j in p.training.list_jobs()])


@bp.get("/training/jobs/<jid>")
def training_job(jid):
    p = P()
    j = p.training.refresh(safe_id(jid))
    out = {**j, "progress": p.training.progress(jid), "log": p.training.read_log(jid, tail=400)}
    out["output_dir"] = str(p.training.job_dir(jid))
    if j.get("result_model_id"):                         # a classifier job registers a SPECIALIST, not a detector
        out["result_model"] = (p.specialists.get(j["result_model_id"]) if j.get("kind") == "verifier"
                               else p.models.get_model(j["result_model_id"]))
    return ok(out)


@bp.get("/training/jobs/<jid>/metrics")
def training_metrics(jid):
    """Per-epoch rows of the Ultralytics results.csv of this job (losses + validation metrics), when it exists."""
    import csv
    p = P()
    p.training.get_job(safe_id(jid))
    f = p.training.job_dir(jid) / "run" / "train" / "results.csv"
    if not f.exists():
        return ok([])
    with open(f, encoding="utf-8") as fh:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(fh)]
    out = []
    for r in rows:
        row = {}
        for k, v in r.items():
            try:
                row[k] = float(v)
            except ValueError:
                pass
        out.append(row)
    return ok(out)


@bp.post("/training/jobs/<jid>/resume")
def training_resume(jid):
    from ..services.training import TrainingError
    try:
        return ok(P().training.resume(safe_id(jid)))
    except TrainingError as e:
        raise ApiError(str(e), status=409, code="conflict")


@bp.post("/training/jobs/<jid>/cancel")
def training_cancel(jid):
    p = P()
    j = p.training.get_job(safe_id(jid))
    if j["status"] not in ("queued", "running"):
        raise ApiError(f"job is {j['status']}", status=409, code="conflict")
    t = T().start("training_cancel", f"Cancel {j['name']}", p.training.cancel, jid,
                  summarize=lambda r: {"status": r["status"]})
    return ok(t.to_dict(), 202)


# ==================================================================== evaluation
def _scope(d):
    s = req(d, "scope", dict)
    t = s.get("type")
    if t == "dataset_version":
        out = {"type": t, "version": int(s["version"])}
        sp = s.get("splits")
        if sp:
            if not isinstance(sp, list) or not sp or set(sp) - {"val", "test"}:
                raise ApiError("scope.splits must be a non-empty subset of [val, test]")
            out["splits"] = [x for x in ("val", "test") if x in sp]
        return out
    if t == "recipe":
        return {"type": t, "product_id": safe_id(s.get("product_id")), "variant_id": safe_id(s.get("variant_id")),
                "revision": int(s["revision"])}
    if t == "appearance":
        return {"type": t, "packet_type_id": safe_id(s.get("packet_type_id")), "rev": int(s["rev"])}
    raise ApiError("scope.type must be dataset_version, recipe or appearance")


@bp.post("/evaluations")
def evaluation_run():
    d = body()
    p = P()
    model_id = safe_id(req(d, "model_id"))
    p.models.get_model(model_id)
    spec = d.get("specialist_id", "deployed")
    spec = None if spec in (None, "none") else ("deployed" if spec == "deployed" else safe_id(spec))
    scope = _scope(d)
    t = T().start("evaluation", f"Evaluate model on {scope['type']}", p.evaluation.run, model_id, scope,
                  specialist_id=spec, include_videos=req(d, "include_videos", bool, False, True),
                  summarize=lambda r: {"id": r["id"], "status": r["acceptance"]["status"],
                                       "summary": r["acceptance"]["summary"]})
    return ok(t.to_dict(), 202)


@bp.get("/evaluations")
def evaluations():
    from ..services.simple_eval import simple_result
    p = P()
    out = []
    want = (request.args.get("product_id") or None, request.args.get("variant_id") or None)
    idx = p.datasets.product_version_index()
    for e in p.evaluation.list_evaluations():
        sc = e["scope"]
        prod = (sc.get("product_id"), sc.get("variant_id"))
        if not prod[0] and sc.get("type") == "dataset_version" and sc.get("version") is not None:
            try:
                ref = p.datasets.version_ref(int(sc["version"]), idx)
                prod = (ref["product_id"], ref["variant_id"])
            except Exception:
                prod = (None, None)
        if want[0] and prod != want:
            continue                                         # another product's evaluation
        out.append({"id": e["id"], "finished_at": e["finished_at"], "model_id": e["model_id"],
                    "product_id": prod[0], "variant_id": prod[1],
                    "simple_status": simple_result(e, p.cfg)["status"] if e["scope"].get("type") == "dataset_version" else None,
                    "model_version": e["model_version"], "scope": e["scope"], "pipeline": e.get("pipeline", "YOLO only"),
                    "specialist_id": e.get("specialist_id"),
                    "status": outcome_of(e["acceptance"]), "passed": e["acceptance"]["passed"],
                    "summary": e["acceptance"]["summary"]})
    return ok(out)


@bp.get("/evaluations/<eid>")
def evaluation(eid):
    from ..services.eval_summary import summarize
    rep = P().evaluation.get(safe_id(eid))
    out = strip_report(rep)
    p = P()
    try:
        m = p.models.get_model(rep["model_id"])
        out["simple"] = p.policy.simple_for(m, rep)          # PASS / WARNING / FAIL from this report's own metrics
        el = p.policy.eligibility(m["id"])
        out["approval"] = {k: el[k] for k in ("state", "state_text", "eligible", "approve_reason", "warnings",
                                              "requires_acknowledgement")} | {
            "model_id": m["id"], "model_status": m["status"], "is_evidence": (el.get("evidence") or {}).get("id") == rep["id"]}
    except Exception as e:                                  # an evaluation of a deleted model is still readable
        out["simple"], out["approval"] = None, {"error": str(e)}
    if (rep.get("task_type") or "detection") == "detection":
        out["operator"] = summarize(p, rep)          # plain-language view: validity / detection / inspection / approval
    return ok(out)


@bp.get("/evaluation/resolve")
def evaluation_resolve():
    """What an operator's evaluation of a product variant runs on: its dataset version, splits, compatible models."""
    from ..services.eval_summary import resolve
    return ok(resolve(P(), safe_id(request.args.get("product_id", "")), safe_id(request.args.get("variant_id", ""))))


@bp.get("/evaluations/<eid>/failures/<int:idx>/image.jpg")
def evaluation_failure_image(eid, idx):
    """Ground truth (green) vs pipeline predictions drawn on the real evaluation image."""
    import cv2
    p = P()
    e = p.evaluation.get(safe_id(eid))
    if not 0 <= idx < len(e["failures"]):
        raise ApiError("no such failure", status=404, code="not_found")
    f = e["failures"][idx]
    ann = p.datasets.get_annotation(f["image_id"])
    img = read_image(p.datasets.image_path(f["image_id"]))
    out = draw_comparison(img, ann["boxes"] if ann else [], f.get("predictions", []), p.cfg["acceptance"]["conf"])
    h, w = out.shape[:2]
    if w > 1600:
        out = cv2.resize(out, (1600, int(h * 1600 / w)), interpolation=cv2.INTER_AREA)
    okk, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return send_file(io.BytesIO(buf.tobytes()), mimetype="image/jpeg")


@bp.get("/evaluations/<eid>/images/<iid>/diagnosis.jpg")
def evaluation_image_diagnosis(eid, iid):
    """One evaluated image: correct (green), wrong class (orange, with the ground truth), missed (red), false
    positive (magenta) - drawn from the outcomes stored in the evaluation report (not re-inferred)."""
    import cv2
    from ..services.inference import draw_diagnosis
    p = P()
    e = p.evaluation.get(safe_id(eid))
    rec = next((x for x in e.get("per_image", []) if x["image_id"] == safe_id(iid)), None)
    if rec is None:
        raise ApiError("this image is not part of the evaluation (or the report predates per-image diagnosis)",
                       status=404, code="not_found")
    out = draw_diagnosis(read_image(p.datasets.image_path(rec["image_id"])), rec["outcomes"])
    h, w = out.shape[:2]
    if w > 1600:
        out = cv2.resize(out, (1600, int(h * 1600 / w)), interpolation=cv2.INTER_AREA)
    okk, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return send_file(io.BytesIO(buf.tobytes()), mimetype="image/jpeg")


@bp.get("/evaluations/<eid>/diagnosis")
def evaluation_diagnosis(eid):
    """Evidence-based failure diagnosis + guided next steps of one evaluation (read-only)."""
    return ok(P().diagnosis.diagnose(safe_id(eid)))


@bp.get("/models/<mid>/compare")
def model_compare(mid):
    """Candidate vs previous candidate vs deployed baseline on the same dataset-version scope, with lineage."""
    from flask import request
    v = request.args.get("version")
    return ok(P().diagnosis.compare(safe_id(mid), int(v) if v not in (None, "") else None))


@bp.get("/models/<mid>/lineage")
def model_lineage(mid):
    return ok(P().diagnosis.lineage(safe_id(mid)))


@bp.post("/evaluations/<eid>/p2p3-report")
def evaluation_p2p3(eid):
    from pathlib import Path

    from ..reports import p2p3_report
    r = p2p3_report(P(), safe_id(eid))
    return ok({"name": Path(r["path"]).name, "conclusion": r["conclusion"]})


# ==================================================================== registry
def _model_view(p, m, reg):
    from ..engine import live_detector_mode
    task = m.get("task_type", "detection")
    active = p.active_recipe_classes(task)
    o = m["origin"]
    to = p.policy.deployed_to(m["id"])
    dep = bool(to) or reg["deployed_by_task"].get(task) == m["id"]
    return {**m, "lifecycle": p.models.lifecycle(m, dep), "deployed": dep, "deployed_to": to,
            "missing_for_active_recipes": p.models.missing_classes(m, active),
            "live_detector_mode": live_detector_mode(p.cfg, m) if task == "detection" else "image mode only",
            "dataset_version": o.get("dataset_version"), "training_job_id": o.get("training_job_id"),
            "artifact": f"models/{m['id']}/{m['weights']}",
            "rollback_target": any(t["model"]["id"] == m["id"] for t in p.models.rollback_targets(task_type=task))}


@bp.get("/models")
def models():
    p = P()
    reg = p.models.registry()
    deployments = []
    for prod, var in p.catalog.variants():          # what Live Inspection loads for each product variant
        dm, src = p.inspection.deployed_for(prod["id"], var["id"])
        eng = (var.get("inspection_assignment") or {}).get("engine")
        deployments.append({"product_id": prod["id"], "variant_id": var["id"],
                            "label": p.catalog.variant_label(prod["id"], var["id"]), "source": src, "engine": eng,
                            "model": dm and {"id": dm["id"], "name": dm["name"], "version": dm["version"]}})
    return ok({"models": [_model_view(p, m, reg) for m in p.models.list_models()],
               "deployed_model_id": reg["deployed_model_id"], "deployed_by_task": reg["deployed_by_task"],
               "deployments": deployments, "product_deployments": list(reversed(reg.get("product_deployments", []))),
               "history": list(reversed(reg["history"])),
               "specialist_id": reg["specialist_id"], "specialist_history": list(reversed(reg["specialist_history"]))})


@bp.get("/models/<mid>")
def model(mid):
    p = P()
    m = p.models.get_model(safe_id(mid))
    evs = [{"id": e["id"], "at": e["finished_at"], "scope": e["scope"]["label"], "scope_type": e["scope"]["type"],
            "status": outcome_of(e["acceptance"]), "stored_status": e["acceptance"].get("status"),
            "rules_version": e["acceptance"].get("rules_version", 1), "warnings": e["acceptance"].get("warnings", []),
            "acceptance_profile": e["acceptance"].get("acceptance_profile"), "splits": e["scope"].get("splits"),
            "pipeline": e.get("pipeline"), "verification_candidate": bool((e.get("verification") or {}).get("candidate")),
            "simple_status": p.policy.simple_for(m, e)["status"],
            "reason": e["acceptance"].get("reason"),
            "passed": e["acceptance"]["passed"], "failures": e["acceptance"]["failures"],
            "specialist_id": e.get("specialist_id")}
           for e in p.evaluation.list_evaluations(model_id=mid)]
    return ok({**_model_view(p, m, p.models.registry()), "evaluation_reports": evs,
               "eligibility": p.policy.eligibility(m["id"])})


@bp.post("/models/<mid>/approve")
def model_approve(mid):
    """Approve immediately (the user's click). The latest Model Check, if any, is only recorded for information."""
    p = P()
    m = p.models.get_model(safe_id(mid))
    ap = p.policy.applicable(m, p.evaluation.list_evaluations(model_id=m["id"]))
    latest = ap[0] if ap else None
    if latest is not None:
        latest = {**latest, "simple": p.policy.simple_for(m, latest)}
    return ok(p.models.approve(m["id"], (body() or {}).get("reason") or "", latest))


@bp.get("/models/<mid>/eligibility")
def model_eligibility(mid):
    """The registry policy's decision (services/lifecycle.py) - what the UI shows; never computed in the browser."""
    return ok(P().policy.eligibility(safe_id(mid)))


@bp.get("/models/<mid>/diagnostics")
def model_diagnostics(mid):
    """Training vs validation curves of a trained model + their overfitting / underfitting / stability signals."""
    from ..services.diagnostics import read_curves, training_diagnosis
    p = P()
    m = p.models.get_model(safe_id(mid))
    jid = (m.get("origin") or {}).get("training_job_id")
    curves = []
    if jid:
        d = p.training.job_dir(jid)
        f = next(iter(sorted(d.glob("run/**/results.csv"))), None) if d.exists() else None
        curves = read_curves(f) if f else []
    from ..services.diagnostics import best_epoch_record
    best = best_epoch_record(m).get("epoch")
    if not curves:
        return ok({"available": False, "reason": "no training curves recorded for this model (imported, or its "
                                                  "training job folder is gone)", "curves": []})
    return ok({"available": True, "curves": curves, **training_diagnosis(curves, p.cfg, best)})


@bp.post("/models/<mid>/output-mapping")
def model_output_mapping(mid):
    p = P()
    d = body()
    mp = d.get("mapping")
    if not isinstance(mp, dict):
        raise ApiError("mapping must be an object {model output: platform class}")
    m = p.models.set_output_mapping(safe_id(mid), mp, req(d, "reason"), p.catalog.class_names())
    p.model_cache.forget(m["id"])
    return ok(m)


@bp.post("/models/<mid>/reject")
def model_reject(mid):
    p = P()
    to = p.policy.deployed_to(safe_id(mid))
    if to:
        raise ApiError("the model is deployed for " + ", ".join(x["label"] for x in to) + " - deploy another model "
                       "there first")
    return ok(p.models.reject(safe_id(mid), req(body(), "reason")))


@bp.get("/models/<mid>/deploy-targets")
def model_deploy_targets(mid):
    """Every product variant with whether this model can be deployed to IT (its own checks only) and what is
    deployed there now - each problem labelled with the check / optional feature that causes it."""
    p = P()
    m = p.models.get_model(safe_id(mid))
    out = []
    for prod, var in p.catalog.variants():
        chk = p.inspection.deployment_checks(m["id"], prod["id"], var["id"])
        cur, _ = p.inspection.deployed_for(prod["id"], var["id"])
        a = var.get("inspection_assignment") or {}
        out.append({"product_id": prod["id"], "variant_id": var["id"],
                    "label": p.catalog.variant_label(prod["id"], var["id"]), "compatible": chk["ok"],
                    "checks": chk["checks"], "warnings": chk["warnings"],
                    "problems": [f"{c['label']}: {x}" for c in chk["checks"] if not c["ok"] for x in c["messages"]],
                    "trained_for": p.inspection.trained_for(m, prod["id"], var["id"]),
                    "current": cur and {"id": cur["id"], "name": cur["name"], "version": cur["version"]},
                    "current_engine": a.get("engine")})
    out.sort(key=lambda x: (not x["trained_for"], not x["compatible"], x["label"]))
    return ok(out)


@bp.post("/models/<mid>/deploy")
def model_deploy(mid):
    p = P()
    d = body()
    live = current_app.config["VP_LIVE"]
    if live.session is not None:
        live.close()                               # the running engine holds the previous weights
    if d.get("product_id"):                        # Deploy to ONE product variant (the normal path)
        from ..services.inspection import InspectionUnavailable
        try:
            p.inspection.deploy(safe_id(mid), safe_id(req(d, "product_id")), safe_id(req(d, "variant_id")),
                                d.get("reason") or "")
        except InspectionUnavailable as e:
            raise ApiError(str(e))
        return ok(p.models.get_model(safe_id(mid)))
    return ok(p.deploy_model(safe_id(mid), req(d, "reason"), rollback=req(d, "rollback", bool, False, False)))


@bp.post("/models/import")
def model_import():
    d = body()
    uid = req(d, "upload_id")
    from ..adapters import ADAPTERS, get_adapter
    adapter = req(d, "adapter", required=False, default="ultralytics_detect", choices=set(ADAPTERS))
    ad = get_adapter(adapter)
    root, kind, files = upload_files(uid)
    weights = [f for f in files if f.suffix.lower() in ad.suffixes]
    if kind != "model" or len(weights) != 1:
        raise ApiError(f"{ad.label}: upload exactly one {'/'.join(ad.suffixes)} file"
                       + (" with its config.json" if ad.sidecar_files(Path("x.onnx")) else ""))
    name = req(d, "name", required=False, default=None)
    # the inference image size the model was trained / evaluated at (e.g. 1024 for a Kaggle YOLO11s); recorded on
    # this model only - without it the platform's inference.imgsz applies
    imgsz = req(d, "imgsz", int, required=False, default=None, lo=160, hi=1920)
    p = P()
    staged = upload_dir(uid)[0]                          # resolved here: the task thread has no app context

    def run():
        try:
            import hashlib
            from ..bootstrap import poc2_model_md5, poc2_training_sha1
            sha = None
            if hashlib.md5(weights[0].read_bytes(), usedforsecurity=False).hexdigest() == poc2_model_md5(p):
                sha = poc2_training_sha1(p)                # the POC2 detector: its training images are known
            pkg, sha = _package_files(files, sha)          # a model trained elsewhere from a platform package
            m = p.models.register(weights[0], name, {"type": "imported", "source_path": weights[0].name,
                                                     **({"package": pkg.get("package_id")} if pkg else {})},
                                  training_image_sha1=sha, adapter=adapter,
                                  lineage={k: pkg.get(k) for k in ("dataset_version", "package_id")} if pkg else None,
                                  preprocessing={"imgsz": imgsz} if imgsz else None)
            if pkg and pkg.get("experimental"):
                p.models.mark_experimental(m["id"], f"trained from package {pkg.get('package_id')}: {pkg['experimental']}")
                m = p.models.get_model(m["id"])
            return m
        finally:
            shutil.rmtree(staged, ignore_errors=True)
    t = T().start("model_import", "Import model", run,
                  summarize=lambda m: {"id": m["id"], "version": m["version"], "classes": len(m["classes"])})
    return ok(t.to_dict(), 202)


def _package_files(files, sha=None):
    """platform_package.json (package id, dataset version, provenance) and training_images.json (SHA-1 of the
    training originals) shipped with weights trained outside the platform (tools/build_kaggle_package.py)."""
    import json
    pkg = None
    for f in files:
        if f.name == "platform_package.json":
            pkg = json.loads(f.read_text(encoding="utf-8"))
        elif f.name == "training_images.json":
            sha = list(json.loads(f.read_text(encoding="utf-8")))
    return pkg, sha


# ==================================================================== specialists
@bp.get("/specialists")
def specialists():
    p = P()
    reg = p.models.registry()
    return ok({"specialists": [{**x, "in_use": x["id"] == reg["specialist_id"],
                                "rollback_target": any(h["specialist_id"] == x["id"] for h in reg["specialist_history"])}
                               for x in p.specialists.list()],
               "history": list(reversed(reg["specialist_history"]))})


@bp.post("/specialists/import")
def specialist_import():
    """adapter "poc2_p2p3" (default: a POC2-format P2/P3 ONNX) or "onnx_classifier" (any ONNX classifier +
    config.json with classes and preprocessing)."""
    from ..specialists import load_handle
    d = body()
    uid = req(d, "upload_id")
    adapter = req(d, "adapter", required=False, default="poc2_p2p3", choices={"poc2_p2p3", "onnx_classifier"})
    root, kind, files = upload_files(uid)
    onnx = [f for f in files if f.suffix.lower() == ".onnx"]
    if kind != "specialist" or len(onnx) != 1:
        raise ApiError("upload exactly one .onnx file (optionally with its config.json / metrics.json)")
    p = P()
    name = req(d, "name", required=False, default="candidate specialist")

    def validate(path):
        h = load_handle(p.cfg, {"adapter": adapter, "classes": []}, path)
        return h.available, h.status

    pid, vid = (safe_id(d["product_id"]), safe_id(req(d, "variant_id"))) if d.get("product_id") else (None, None)

    staged = upload_dir(uid)[0]                          # resolved here: the task thread has no app context

    def run():
        try:
            if pid is None:
                return p.specialists.register(onnx[0], name, {"type": "imported", "source_path": onnx[0].name},
                                              validate=validate)
            # a product identity classifier trained elsewhere (e.g. the Kaggle package): bound to its product,
            # class map + preprocessing from its config.json, EXPERIMENTAL when its crops shared capture sessions
            from ..adapters import get_adapter
            from ..services.verification import ADAPTER, PURPOSE
            pkg, _ = _package_files(files)
            ad = get_adapter(ADAPTER)
            classes = [c for c in ad.read_classes(onnx[0]) if c != (pkg or {}).get("reject_label")]
            extra = {"purpose": PURPOSE, "product_id": pid, "variant_id": vid,
                     "class_map": p.verification.class_map(pid, vid, classes),
                     "preprocessing": ad.preprocessing(onnx[0]), "crop_dataset_id": (pkg or {}).get("package_id"),
                     "dataset_version": (pkg or {}).get("dataset_version")}
            if not pkg or pkg.get("experimental"):
                extra["experimental"] = {"reason": (pkg or {}).get("experimental") or
                                         "no platform package (provenance unknown)", "at": __import__(
                                             "vision_platform.storage", fromlist=["now_iso"]).now_iso()}
            return p.specialists.register(onnx[0], name, {"type": "imported", "source_path": onnx[0].name},
                                          adapter=ADAPTER, extra=extra)
        finally:
            shutil.rmtree(staged, ignore_errors=True)
    t = T().start("specialist_import", "Register specialist", run, summarize=lambda x: {"id": x["id"], "md5": x["md5"]})
    return ok(t.to_dict(), 202)


@bp.post("/specialists/<sid>/approve")
def specialist_approve(sid):
    p = P()
    d = body()
    p.specialists.approve(safe_id(sid), req(d, "reason"), p.evaluation.get(safe_id(req(d, "evaluation_id"))))
    return ok(p.specialists.get(sid))


@bp.post("/specialists/<sid>/reject")
def specialist_reject(sid):
    p = P()
    p.specialists.reject(safe_id(sid), req(body(), "reason"))
    return ok(p.specialists.get(sid))


@bp.post("/specialists/<sid>/deploy")
def specialist_deploy(sid):
    p = P()
    d = body()
    live = current_app.config["VP_LIVE"]
    if live.session is not None:
        live.close()
    rollback = any(h["specialist_id"] == sid for h in p.models.registry()["specialist_history"])
    p.specialists.deploy(safe_id(sid), req(d, "reason"), rollback=rollback)
    return ok(p.specialists.get(sid))
