"""Product-specific identity verification API (services/verification.py): status, crop datasets, classifier
training, calibration on validation data, YOLO-only vs YOLO + classifier comparison, approval, activation /
disable / rollback. Every state shown by the page comes from these responses - nothing is assumed client-side."""
import io

from flask import Blueprint, current_app, request, send_file

from ..services.verification import PURPOSE, compare
from .util import ApiError, body, ok, req, safe_id

bp = Blueprint("api_verification", __name__, url_prefix="/api/verification")


def P():
    return current_app.config["VP_PLATFORM"]


def T():
    return current_app.config["VP_TASKS"]


_LOAD_CACHE = {}


def _loads(x):
    """(ok, error): the registered classifier file loads through its adapter (checked once per md5)."""
    key = (x["id"], x.get("md5"))
    if key not in _LOAD_CACHE:
        try:
            from ..adapters import get_adapter
            p = P()
            get_adapter(x["adapter"]).load({**x, "classes": x.get("classes") or []}, p.specialists.weights_path(x["id"]),
                                           p.cfg["inference"])
            _LOAD_CACHE[key] = (True, None)
        except Exception as e:
            _LOAD_CACHE[key] = (False, f"{type(e).__name__}: {e}")
    return _LOAD_CACHE[key]


def _clf(x):
    """Classifier for routine display (no paths / tensor internals)."""
    tm = x.get("training_metrics") or {}
    loadable, load_error = _loads(x)
    return {"id": x["id"], "dataset_version": ((x.get("origin") or {}).get("dataset_version")),
            "loadable": loadable, "load_error": load_error, "name": x["name"], "status": x["status"], "classes": x.get("classes"),
            "class_map": x.get("class_map"), "created_at": x["created_at"], "crop_dataset_id": x.get("crop_dataset_id"),
            "val": {k: (tm.get("val") or {}).get(k) for k in ("acc", "bal_acc", "per_class", "confusion")},
            "best_epoch": tm.get("best_epoch"), "epochs_trained": tm.get("epochs_trained"),
            "train_crops": tm.get("train_crops"), "val_crops": tm.get("val_crops"),
            "train_seconds": tm.get("train_seconds"), "md5": x.get("md5"), "decisions": x.get("decisions", []),
            "preprocessing": {k: (x.get("preprocessing") or {}).get(k) for k in ("imgsz", "crop_pad", "resize")}}


@bp.get("/<pid>/<vid>")
def status(pid, vid):
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    s = p.verification.status(pid, vid)
    pts = p.catalog.variant_packet_types(pid, vid)
    vcls = p.catalog.variant_classes(pid, vid)
    jobs = [j for j in p.training.list_jobs() if j.get("kind") == "verifier" and
            (j.get("product_id"), j.get("variant_id")) == (pid, vid)]
    evals = []
    for e in p.evaluation.list_evaluations():
        if e.get("specialist_id") and e.get("pipeline", "").startswith("YOLO + MobileNet"):
            evals.append(e)
    clfs = p.verification.classifiers(pid, vid)
    ids = {c["id"] for c in clfs}
    comparisons = []
    for e in evals:
        if e.get("specialist_id") not in ids:
            continue
        full = p.evaluation.get(e["id"])
        v = full.get("verification") or {}
        comparisons.append({"id": full["id"], "finished_at": full["finished_at"], "classifier_id": full["specialist_id"],
                            "splits": (full.get("scope") or {}).get("splits"), "candidate": v.get("candidate"),
                            "verdict": (v.get("comparison") or {}).get("verdict"),
                            "explanation": (v.get("comparison") or {}).get("explanation")})
    models = [{"id": m["id"], "name": m["name"], "version": m["version"], "status": m["status"]}
              for m in p.models.list_models() if m.get("task_type", "detection") == "detection" and
              m["status"] != "rejected" and not p.models.compatibility(m, vcls, "detection")]
    cals = []
    for f in sorted((p.verification.dir / "calibrations").glob("cal_*.json")):
        c = p.verification.get_calibration(f.stem)
        if c and (c["product_id"], c["variant_id"]) == (pid, vid):
            cals.append({k: c.get(k) for k in ("id", "classifier_id", "detection_model_id", "crop_dataset_id", "samples",
                                               "samples_per_class", "sufficient", "best", "created_at",
                                               "false_detections")})
    return ok({**s, "label": p.catalog.variant_label(pid, vid),
               "classes": [{"class_name": x["class_name"], "code": x["code"], "name": x.get("name")} for x in pts],
               "crop_datasets": p.verification.list_crop_datasets(pid, vid), "classifiers": [_clf(c) for c in clfs],
               "jobs": [{k: j.get(k) for k in ("id", "name", "status", "created_at", "finished_at", "result_model_id",
                                               "error", "crop_dataset_id")} | {"progress": p.training.progress(j["id"])}
                        for j in jobs],
               "calibrations": cals, "comparisons": comparisons, "detection_models": models,
               "defaults": p.cfg["verification"]["training"]})


@bp.post("/<pid>/<vid>/crop-datasets")
def build_crops(pid, vid):
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    d = body()
    classes = req(d, "classes", list)
    t = T().start("verification_crops", "Build classifier crop dataset", p.verification.build_crop_dataset, pid, vid,
                  [safe_id(c, "class") for c in classes], req(d, "dataset_version", int, False),
                  req(d, "pad", float, False, None, lo=0.0, hi=0.5), req(d, "note", str, False, ""),
                  (safe_id(d["reject_label"], "reject label") if d.get("reject_label") else None),
                  (safe_id(d["detection_model_id"]) if d.get("detection_model_id") else None),
                  req(d, "reject_min_conf", float, False, 0.1, lo=0.01, hi=0.9),
                  summarize=lambda r: {"id": r["id"], "crops": len(r["crops"]), "excluded": len(r["excluded"])})
    return ok(t.to_dict(), 202)


@bp.get("/crop-datasets/<cid>")
def crop_dataset(cid):
    ds = P().verification.get_crop_dataset(safe_id(cid))
    lim = min(int(request.args.get("limit", 400)), 2000)
    return ok({**{k: v for k, v in ds.items() if k not in ("crops", "excluded")},
               "crops": [{"i": i, "class_name": c["class_name"], "split": c["split"], "image_id": c["image_id"],
                          "session": c["session"]} for i, c in enumerate(ds["crops"][:lim])],
               "excluded": [{"i": i, "class_name": c["class_name"], "split": c["split"], "image_id": c["image_id"],
                             "reason": c["reason"]} for i, c in enumerate(ds["excluded"][:lim])],
               "total_crops": len(ds["crops"]), "total_excluded": len(ds["excluded"])})


@bp.get("/crop-datasets/<cid>/crops/<int:idx>.jpg")
def crop_jpeg(cid, idx):
    data = P().verification.crop_jpeg(safe_id(cid), idx, excluded=request.args.get("excluded") == "1")
    return send_file(io.BytesIO(data), mimetype="image/jpeg", max_age=3600)


@bp.post("/train-preflight")
def train_preflight():
    d = body()
    checks, params = P().verification.preflight(safe_id(req(d, "crop_dataset_id")), _params(d))
    return ok({"checks": checks, "params": params, "ready": all(c["ok"] for c in checks)})


TRAIN_LABELS = {"epochs": "Epochs", "patience": "Early-stop patience", "batch": "Batch",
                "imgsz": "Classifier input size (px, MobileNet crop - not the YOLO image size)", "lr": "Learning rate",
                "seed": "Seed", "gray_p": "Greyscale augmentation share (shape, not colour)",
                "lowres_p": "Low-resolution augmentation share (packet as small as the station camera sees it)"}


def _params(d):
    x = d.get("params") or {}
    out = {}
    for k, kind, lo, hi in (("epochs", int, 1, 300), ("patience", int, 1, 100), ("batch", int, 1, 256),
                            ("gray_p", float, 0.0, 1.0), ("lowres_p", float, 0.0, 1.0),
                            ("imgsz", int, 64, 448), ("lr", float, 1e-6, 1.0), ("seed", int, 0, 2 ** 31)):
        try:
            v = req(x, k, kind, False, None, lo=lo, hi=hi)
        except ApiError as e:
            raise ApiError(f"training setting '{TRAIN_LABELS[k]}': {e} (got {x.get(k)!r})", code="invalid_field")
        if v is not None:
            out[k] = v
    for k, choices in (("arch", ["mnv3l", "mnv3s"]), ("augment", ["basic", "video"])):
        v = req(x, k, str, False, None, choices=choices)
        if v is not None:
            out[k] = v
    return out


@bp.post("/train")
def train():
    d = body()
    j = P().verification.start_training(safe_id(req(d, "crop_dataset_id")), _params(d),
                                        experimental=bool(d.get("experimental")))
    return ok({"id": j["id"], "status": j["status"], "name": j["name"]}, 202)


@bp.post("/<pid>/<vid>/calibrate")
def calibrate(pid, vid):
    p = P()
    d = body()
    cid, sid, mid = (safe_id(req(d, k)) for k in ("crop_dataset_id", "classifier_id", "detection_model_id"))
    ds = p.verification.get_crop_dataset(cid)
    if (ds["product_id"], ds["variant_id"]) != (safe_id(pid), safe_id(vid)):
        raise ApiError("the crop dataset belongs to another product variant", status=409, code="conflict")
    t = T().start("verification_calibrate", "Calibrate identity verification (validation data)",
                  p.verification.calibrate, cid, sid, mid,
                  summarize=lambda c: {"id": c["id"], "samples": c["samples"], "sufficient": c["sufficient"]})
    return ok(t.to_dict(), 202)


@bp.post("/<pid>/<vid>/compare")
def compare_run(pid, vid):
    """YOLO-only vs YOLO + classifier on the product's independent TEST split (one evaluation: both pipelines on the
    same inference of the same images)."""
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    d = body()
    cal = p.verification.get_calibration(safe_id(req(d, "calibration_id")))
    if cal is None or (cal["product_id"], cal["variant_id"]) != (pid, vid):
        raise ApiError("unknown calibration for this product variant", status=404, code="not_found")
    prop = p.verification.proposal_from_calibration(cal["id"], req(d, "uncertain_policy", str, False, "uncertain",
                                                                   choices=["uncertain", "keep_detector"]),
                                                    req(d, "reject_policy", str, False, "uncertain",
                                                        choices=["uncertain", "suppress"]))
    split = req(d, "split", str, False, "test", choices=["test", "val"])
    scope = {"type": "dataset_version", "version": cal["dataset_version"], "splits": [split]}
    t = T().start("verification_compare", "Compare YOLO only vs YOLO + identity verification", p.evaluation.run,
                  cal["detection_model_id"], scope, include_videos=False, verification=prop,
                  summarize=lambda r: {"id": r["id"], "status": r["acceptance"]["status"],
                                       "verdict": ((r.get("verification") or {}).get("comparison") or {}).get("verdict")})
    return ok(t.to_dict(), 202)


@bp.get("/comparisons/<eid>")
def comparison(eid):
    r = P().evaluation.get(safe_id(eid))
    v = r.get("verification")
    if not v:
        raise ApiError("this evaluation did not run identity verification", status=404, code="not_found")
    det_bal = r.get("detector_acceptance", {}).get("detection_acceptance") or {}
    fus_bal = r.get("acceptance", {}).get("detection_acceptance") or {}
    return ok({"id": r["id"], "finished_at": r["finished_at"], "scope": r["scope"], "model_id": r["model_id"],
               "images": (r.get("summary") or {}).get("images"), "notes": r.get("notes"),
               "verification": {k: v.get(k) for k in ("mode", "candidate", "config_version", "groups", "routing",
                                                      "fusion", "uncertain_policy", "decisions", "latency_ms",
                                                      "classifier_crop_metrics", "independence", "classifier")},
               "comparison": v.get("comparison") or compare(r),
               "balance": {"yolo": det_bal.get("status"), "fused": fus_bal.get("status")},
               "map50": (r.get("map") or {}).get("map50")})


@bp.post("/classifiers/<sid>/approve")
def approve(sid):
    p = P()
    d = body()
    ev = p.evaluation.get(safe_id(req(d, "evaluation_id")))
    x = p.verification.approve_classifier(safe_id(sid), req(d, "reason"), ev)
    return ok(_clf(x))


@bp.post("/classifiers/<sid>/reject")
def reject(sid):
    p = P()
    x = p.specialists.get(safe_id(sid))
    if x.get("purpose") != PURPOSE:
        raise ApiError("not a product verification classifier", code="rejected")
    for pid_vid in [(x.get("product_id"), x.get("variant_id"))]:
        act = p.verification.active(*pid_vid)
        if act and act.get("classifier_id") == sid:
            raise ApiError("the classifier is active for its product - disable or switch verification first",
                           status=409, code="conflict")
    p.specialists.reject(sid, req(body(), "reason"))
    return ok(_clf(p.specialists.get(sid)))


@bp.post("/<pid>/<vid>/activate")
def activate(pid, vid):
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    d = body()
    prop = p.verification.proposal_from_calibration(safe_id(req(d, "calibration_id")),
                                                    req(d, "uncertain_policy", str, False, "uncertain",
                                                        choices=["uncertain", "keep_detector"]),
                                                    req(d, "reject_policy", str, False, "uncertain",
                                                        choices=["uncertain", "suppress"]))
    v = p.verification.save(pid, vid, prop, req(d, "reason"), activate=True)
    return ok(p.verification.status(pid, vid) | {"saved_version": v["version"]})


@bp.post("/<pid>/<vid>/required")
def set_required(pid, vid):
    """Product setting: inspection REQUIRES identity verification (blocks a detector it was not calibrated for) or
    may run detector-only meanwhile (default)."""
    d = body()
    return ok(P().verification.set_required(safe_id(pid), safe_id(vid), bool(d.get("required")), req(d, "reason")))


@bp.post("/<pid>/<vid>/disable")
def disable(pid, vid):
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    p.verification.disable(pid, vid, req(body(), "reason"))
    return ok(p.verification.status(pid, vid))


@bp.post("/<pid>/<vid>/rollback")
def rollback(pid, vid):
    p = P()
    pid, vid = safe_id(pid), safe_id(vid)
    d = body()
    p.verification.activate_version(pid, vid, req(d, "version", int), req(d, "reason"))
    return ok(p.verification.status(pid, vid))
