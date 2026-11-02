"""Dataset API: staged uploads, imports, image browser, annotations, readiness, versions, splits, recorded cycles."""
import time
import uuid

from flask import Blueprint, current_app, request, send_file

from ..storage import write_json
from .util import (ApiError, body, drop_upload, new_upload, ok, req, safe_id, store_upload_files, upload_dir,
                   upload_files)

bp = Blueprint("api_data", __name__, url_prefix="/api")


def P():
    return current_app.config["VP_PLATFORM"]


def T():
    return current_app.config["VP_TASKS"]


def _tags(d):
    t = req(d, "tags", dict, required=False, default={}) or {}
    out = {}
    for k in ("product_id", "variant_id"):
        if t.get(k):
            out[k] = safe_id(t[k])
    if t.get("packet_type_ids"):
        out["packet_type_ids"] = [safe_id(x) for x in t["packet_type_ids"]]
    if t.get("current_appearance") and out.get("packet_type_ids"):
        cat = P().catalog
        out["appearance"] = {x: cat.get_packet_type(x)["current_appearance"] for x in out["packet_type_ids"]}
    session = t.get("recording_session_id", t.get("group"))
    if session:
        out["group"] = str(session)[:200]
        out["recording_session_id"] = str(session)[:200]
    if t.get("note"):
        out["note"] = str(t["note"])[:500]
    return out


SPLIT_CHOICES = {"auto", "train", "val", "test"}


# ==================================================================== uploads
@bp.post("/uploads")
def upload_new():
    return ok({"upload_id": new_upload(req(body(), "kind"))}, 201)


@bp.post("/uploads/<uid>/files")
def upload_add(uid):
    files = request.files.getlist("files")
    if not files:
        raise ApiError("no files in the request")
    rel = request.form.getlist("paths")
    if rel and len(rel) != len(files):
        raise ApiError("paths and files do not match")
    saved, rejected = store_upload_files(uid, files, rel or [f.filename for f in files])
    return ok({"saved": len(saved), "rejected": rejected})


@bp.delete("/uploads/<uid>")
def upload_delete(uid):
    drop_upload(uid)
    return ok({"deleted": uid})


def _start_import(kind_label, uid, fn, *args, **kwargs):
    def run(*a, progress=None, cancel=None, **kw):          # explicit: the task manager injects these
        try:
            return fn(*a, progress=progress, cancel=cancel, **kw)
        finally:
            drop_upload_safe(uid)
    t = T().start("import", kind_label, run, *args, summarize=_import_summary, **kwargs)
    return ok(t.to_dict(), 202)


def drop_upload_safe(uid):
    import shutil
    try:
        d = P().ws.root / "tmp" / "uploads" / uid
        shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


def _import_summary(res):
    return {k: (len(v) if isinstance(v, list) and k in ("imported", "duplicates") else v)
            for k, v in res.items()} | {"errors": (res.get("errors") or [])[:50]}


@bp.post("/datasets/import/images")
def import_images():
    d = body()
    uid = req(d, "upload_id")
    root, kind, files = upload_files(uid)
    if kind != "images":
        raise ApiError("this upload is not an image upload")
    if not files:
        raise ApiError("the upload contains no accepted image files")
    return _start_import(f"Import {len(files)} image(s)", uid, P().datasets.import_images, files, _tags(d),
                         req(d, "split", required=False, default="auto", choices=SPLIT_CHOICES))


@bp.post("/datasets/import/yolo")
def import_yolo():
    d = body()
    uid = req(d, "upload_id")
    root, kind, files = upload_files(uid)
    if kind != "yolo":
        raise ApiError("this upload is not a YOLO dataset upload")
    yamls = sorted((f for f in files if f.name in ("data.yaml", "data.yml")), key=lambda f: len(f.parts))
    if not yamls:
        raise ApiError("no data.yaml in the uploaded folder")
    ds_root = yamls[0].parent
    p = P()
    variant_of = {}
    for prod, var in p.catalog.variants():
        variant_of.setdefault(prod["code"], (prod["id"], var["id"]))
    return _start_import("Import YOLO dataset", uid, p.datasets.import_yolo_dataset, ds_root, _tags(d),
                         register_unknown_classes=req(d, "register_unknown", bool, False, False),
                         product_by_manifest=variant_of)


@bp.post("/datasets/import/video-frames")
def import_video_frames():
    d = body()
    uid = req(d, "upload_id")
    root, kind, files = upload_files(uid)
    if kind != "video" or len(files) != 1:
        raise ApiError("upload exactly one video file")
    return _start_import(f"Extract frames from {files[0].name}", uid, P().datasets.import_video_frames, files[0],
                         req(d, "every_n", int, False, 15, lo=1, hi=1000), _tags(d),
                         req(d, "split", required=False, default="auto", choices=SPLIT_CHOICES),
                         req(d, "max_frames", int, False, 500, lo=1, hi=5000))


@bp.post("/datasets/videos")
def video_register():
    """Recorded packing cycle + its TRUE packet list (evaluation evidence)."""
    d = body()
    uid = req(d, "upload_id")
    root, kind, files = upload_files(uid)
    if kind != "video" or len(files) != 1:
        raise ApiError("upload exactly one video file")
    counts = req(d, "true_counts", dict)
    try:
        counts = {str(k): int(v) for k, v in counts.items() if int(v) > 0}
    except (TypeError, ValueError):
        raise ApiError("true_counts must map class names to whole numbers")
    try:
        v = P().datasets.import_video(files[0], safe_id(req(d, "product_id")), safe_id(req(d, "variant_id")), counts,
                                      req(d, "group", required=False), notes=req(d, "notes", required=False, default=""))
    finally:
        drop_upload(uid)
    return ok(v, 201)


@bp.get("/datasets/videos")
def videos():
    p = P()
    names = {(a["id"], b["id"]): f"{a['name']} / {b['name']}" for a, b in p.catalog.variants()}
    return ok([{**v, "variant_label": names.get((v.get("product_id"), v.get("variant_id")), "-")}
               for v in p.datasets.list_videos()])


@bp.post("/datasets/capture")
def capture():
    """Backend camera capture (the browser never opens the camera). Refused while live inspection owns it."""
    d = body()
    live = current_app.config["VP_LIVE"]
    frames = live.grab_frames(req(d, "camera_index", int, False, int(P().cfg["camera"]["default_index"]), lo=0, hi=9),
                              req(d, "count", int, False, 1, lo=1, hi=50),
                              req(d, "interval_ms", int, False, 500, lo=50, hi=10000) / 1000)
    tags = _tags(d)
    tags.setdefault("group", f"capture:{time.strftime('%Y%m%d_%H%M%S')}")
    tags["import_batch_id"] = "batch_" + uuid.uuid4().hex
    split = req(d, "split", required=False, default="auto", choices=SPLIT_CHOICES)
    ids = [P().datasets.add_frame(f, tags, split) for f in frames]
    return ok({"imported": ids, "group": tags["group"]}, 201)


@bp.get("/camera/snapshot.jpg")
def camera_snapshot():
    import io

    import cv2
    live = current_app.config["VP_LIVE"]
    f = live.grab_frames(req(request.args, "index", int, False, 0, lo=0, hi=9), 1)[0]
    okk, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return send_file(io.BytesIO(buf.tobytes()), mimetype="image/jpeg")


# ==================================================================== browser
def _filters():
    a = request.args
    return {"product_id": a.get("product_id") or None, "variant_id": a.get("variant_id") or None,
            "packet_type_id": a.get("packet_type_id") or None, "status": a.get("status") or None,
            "split": a.get("split") or None}


def _filtered():
    ids = [safe_id(x) for x in (request.args.get("ids") or "").split(",") if x.strip()]
    f = _filters()
    if f["product_id"] and f["variant_id"]:           # a variant's dataset = what it owns + what is shared with it
        scope_ids = {m["id"] for m in P().datasets.scope_images((safe_id(f["product_id"]), safe_id(f["variant_id"])))}
        f.update(product_id=None, variant_id=None)
        sel = scope_ids & set(ids) if ids else scope_ids
        imgs = P().datasets.list_images(**f, ids=sel)
    else:
        imgs = P().datasets.list_images(**f, ids=set(ids) if ids else None)
    if ids:                                                       # keep the caller's order (e.g. affected images)
        order = {i: k for k, i in enumerate(ids)}
        imgs = sorted(imgs, key=lambda m: order.get(m["id"], 1e9))
    q = (request.args.get("q") or "").strip().lower()
    if q:
        imgs = [m for m in imgs if q in m["original_name"].lower() or q in (m.get("group") or "").lower()]
    ds = P().datasets
    # review lists never mix object annotation with packet tags or inspection-case labels:
    #   issues=1 / review=defect   the BOXES need work (unannotated, invalid, wrong class, negative with tags, ...)
    #   review=tags                packet tags list a packet without a box (add that one box, or match the tags)
    review = request.args.get("review") or ("defect" if request.args.get("issues") == "1" else "")
    if review in ("defect", "tags"):
        imgs = [m for m in imgs if ds.review_category(m) == review]
    case = request.args.get("case") or ""
    if case == "unlabelled":
        imgs = [m for m in imgs if not m.get("scenario")]
    elif case == "labelled":
        imgs = [m for m in imgs if m.get("scenario")]
    elif case == "cycle":
        imgs = [m for m in imgs if m.get("inspection_cycle")]
    elif case:
        imgs = [m for m in imgs if m.get("scenario") == case]
    return imgs


def _row(ds, m):
    a = ds.get_annotation(m["id"])
    counts = {}
    for b in (a or {}).get("boxes", []):
        counts[b["class_name"]] = counts.get(b["class_name"], 0) + 1
    return {"id": m["id"], "name": m["original_name"], "width": m["width"], "height": m["height"],
            "split": m["split"], "group": m.get("group"), "status": a["status"] if a else "unannotated",
            "revision": a["revision"] if a else None, "boxes": len((a or {}).get("boxes", [])), "class_counts": counts,
            "product_id": m.get("product_id"), "variant_id": m.get("variant_id"), "source": m["source"],
            "scenario": m.get("scenario"), "inspection_cycle": m.get("inspection_cycle"),
            "review": ds.review_category(m, a) if a else "defect"}


@bp.get("/datasets/images")
def images():
    ds = P().datasets
    imgs = _filtered()
    if request.args.get("ids_only") == "1":
        return ok({"ids": [m["id"] for m in imgs], "total": len(imgs)})
    off = req(request.args, "offset", int, False, 0, lo=0)
    lim = req(request.args, "limit", int, False, 120, lo=1, hi=1000)
    return ok({"total": len(imgs), "offset": off, "items": [_row(ds, m) for m in imgs[off:off + lim]],
               "stats": ds.stats(imgs)})


@bp.get("/datasets/images/<iid>")
def image(iid):
    p = P()
    ds = p.datasets
    m = ds.get_meta(safe_id(iid))
    a = ds.get_annotation(iid)
    expected = []
    if m.get("product_id") and m.get("variant_id"):
        try:
            r = p.catalog.active_revision(m["product_id"], m["variant_id"]) or \
                p.catalog.latest_revision(m["product_id"], m["variant_id"])
            expected = list(p.catalog.expected_counts(r)) if r else []
        except Exception:
            expected = []
    in_versions = [v["version"] for v in ds.list_versions() if any(x["id"] == iid for x in v["images"])]
    from ..services import box_suggestions
    sug = None if a else box_suggestions.get(ds, iid)     # an aid for an UNANNOTATED image only - never saved by itself
    return ok({"meta": m, "annotation": a, "diagnosis": ds.label_diagnosis(m, a), "suggestion": sug,
               "issues": ds.annotation_issues(m, a) if a else [],
               "incomplete": ds.completeness_issues(m, a) if a else [], "history": len(ds.annotation_history(iid)),
               "expected_classes": expected, "in_versions": in_versions})


@bp.get("/datasets/images/<iid>/file")
def image_file(iid):
    path = P().datasets.image_path(safe_id(iid))
    return send_file(path, max_age=3600)


@bp.get("/datasets/images/<iid>/thumb")
def image_thumb(iid):
    t = P().datasets.thumbnail(safe_id(iid))
    if t is None:
        raise ApiError("cannot read image", status=422, code="unreadable")
    return send_file(t, mimetype="image/jpeg", max_age=86400)


@bp.get("/datasets/split/diagnosis")
def split_diagnosis():
    """Independent evidence of a product variant: per class images / instances / independent units, issues and the
    smallest data action (read-only, the split planner's own view)."""
    a = request.args
    ratios = {k: int(a.get(k)) for k in ("train", "val", "test") if a.get(k) not in (None, "")} or None
    try:
        gap = float(a["burst_gap_s"]) if a.get("burst_gap_s") not in (None, "") else None
    except ValueError:
        raise ApiError("burst_gap_s must be a number")
    grouping = None if gap is None else {"capture_burst_s": gap}
    return ok(P().datasets.split_diagnosis((safe_id(a.get("product_id") or ""), safe_id(a.get("variant_id") or "")),
                                           ratios, int(a.get("seed") or 0), grouping))


@bp.post("/datasets/images/tags")
def images_tags():
    d = body()
    ids = [safe_id(x) for x in req(d, "ids", list)]
    changes = req(d, "changes", dict)
    allowed = {"product_id", "variant_id", "packet_type_ids", "split", "note", "group",
               "recording_session_id", "scenario", "inspection_cycle"}
    clean = {k: v for k, v in changes.items() if k in allowed}
    if not clean:
        raise ApiError("nothing to change")
    P().datasets.update_tags(ids, **clean)
    return ok({"updated": len(ids)})


@bp.post("/datasets/images/sync-tags")
def images_sync_tags():
    """Make the packet tags of the given images match their boxes (metadata only - no box is changed)."""
    d = body()
    ids = [safe_id(x) for x in req(d, "ids", list)]
    return ok(P().datasets.sync_tags_to_boxes(ids, req(d, "reason")))


@bp.get("/datasets/images/<iid>/usage")
def image_usage(iid):
    """Where an image is used (frozen versions, trained models, evaluations) - shown before deleting it."""
    return ok(P().datasets.image_usage(safe_id(iid)))


@bp.post("/datasets/images/delete")
def images_delete():
    """PERMANENT deletion (image, metadata, annotation + revisions, label + revisions, thumbnail). Refused for images
    in a frozen dataset version; images a model was trained on need confirm_lineage."""
    d = body()
    ids = [safe_id(x) for x in req(d, "ids", list)]
    return ok(P().datasets.delete_images(ids, confirm_lineage=req(d, "confirm_lineage", bool, False, False)))


@bp.post("/datasets/images/archive")
def images_archive():
    """Remove images from the working dataset WITHOUT deleting anything (archived=false restores them)."""
    d = body()
    ids = [safe_id(x) for x in req(d, "ids", list)]
    archived = req(d, "archived", bool, False, True)
    return ok(P().datasets.archive_images(ids, req(d, "reason", required=archived, default=""), archived))


# ==================================================================== annotations
@bp.put("/annotations/<iid>")
def annotation_save(iid):
    d = body()
    boxes = req(d, "boxes", list, required=False, default=[])
    clean = []
    for b in boxes:
        if not isinstance(b, dict):
            raise ApiError("invalid box")
        try:
            clean.append({"class_name": str(b["class_name"]), "x1": float(b["x1"]), "y1": float(b["y1"]),
                          "x2": float(b["x2"]), "y2": float(b["y2"]),
                          **({"held": True} if b.get("held") is True else {})})   # 'in hand' (key G) is kept
        except (KeyError, TypeError, ValueError):
            raise ApiError("every box needs class_name, x1, y1, x2, y2")
    ds = P().datasets
    exp = d.get("expected_revision")
    a = ds.save_annotation(safe_id(iid), clean, negative=req(d, "negative", bool, False, False),
                           expected_revision=None if exp is None else int(exp))
    m = ds.get_meta(iid)
    return ok({"annotation": a, "incomplete": ds.completeness_issues(m, a), "history": len(ds.annotation_history(iid))})


@bp.get("/annotations/<iid>/history")
def annotation_history(iid):
    return ok(P().datasets.annotation_history(safe_id(iid)))


# ==================================================================== readiness / versions / split
def _scope(d):
    """The product variant a dataset operation is for ((product_id, variant_id) or None = legacy workspace-wide,
    which the service refuses once two variants have data)."""
    pid, vid = d.get("product_id") or None, d.get("variant_id") or None
    if bool(pid) != bool(vid):
        raise ApiError("choose a product AND its variant")
    return (safe_id(pid), safe_id(vid)) if pid else None


def _latest_path(p, task, scope=None):
    base = "readiness_latest.json" if task == "detection" else f"readiness_latest_{task}.json"
    if scope:
        base = f"readiness_latest_{scope[0]}__{scope[1]}" + ("" if task == "detection" else f"_{task}") + ".json"
    return p.datasets.root / base


def _task(d):
    from ..tasktypes import TASK_TYPES
    t = req(d, "task_type", required=False, default="detection", choices=set(TASK_TYPES))
    from ..tasktypes import require_supported
    try:
        require_supported(t)
    except ValueError as e:
        raise ApiError(str(e), code="unsupported")
    return t


@bp.post("/datasets/readiness")
def readiness():
    p = P()
    d = body()
    task, scope = _task(d), _scope(d)
    classes = p.datasets.variant_classes(*scope) if scope else p.workflow.training_classes(task)

    def run():
        rep = p.datasets.readiness(classes, *p.workflow.readiness_context(task), task_type=task, scope=scope)
        write_json(_latest_path(p, task, scope), rep)
        return rep
    t = T().start("readiness", "Dataset readiness check", run)
    return ok(t.to_dict(), 202)


@bp.get("/datasets/readiness/latest")
def readiness_latest():
    """The last readiness report + whether the dataset changed since (labels, tags, splits, groups, classes)."""
    from ..storage import read_json_lenient
    p = P()
    rep = read_json_lenient(_latest_path(p, _task(dict(request.args)), _scope(request.args)))
    if rep is None:
        return ok(None)
    current = p.datasets.state_fingerprint()
    rep["stale"] = rep.get("fingerprint") != current
    return ok(rep)


@bp.get("/datasets/versions/<int:n>/integrity")
def version_integrity(n):
    """Integrity audit of a frozen version: annotations, class map, balance, evaluation instances, duplicates and
    source leakage across splits (services/integrity.py)."""
    from ..services.integrity import version_integrity as audit
    p = P()
    return ok(audit(p.datasets, p.catalog, p.cfg, n))


@bp.get("/datasets/version-labels")
def version_labels():
    """{platform version number: {product_version, product_id, variant_id, label}} - every page shows the
    product-scoped number (e.g. 'Kit A v4') instead of the platform-wide one."""
    return ok(P().datasets.version_refs())


@bp.get("/datasets/versions")
def versions():
    """Dataset versions (of one product variant when product_id + variant_id are given), each with its scope."""
    ds = P().datasets
    scope = _scope(request.args)
    vs = ds.versions_of(scope) if scope else ds.list_versions()
    idx = ds.product_version_index()
    return ok([{k: v[k] for k in ("version", "created_at", "created_by", "note", "classes", "trainable", "split_counts")}
               | {"ref": ds.version_ref(v, idx), "images": len(v["images"]), "task_type": v.get("task_type") or "detection",
                  "scope": ds.version_scope(v), "split_revision": v.get("split_revision"),
                  "blockers": [c["message"] for c in v["readiness"]["checks"] if c["level"] == "blocker"]}
               for v in reversed(vs)])


@bp.post("/datasets/versions")
def version_create():
    p = P()
    d = body()
    note = req(d, "note", required=False, default="")
    task, scope = _task(d), _scope(d)
    t = T().start("version", "Create dataset version", p.datasets.create_version, p.workflow.training_classes(task),
                  note, *p.workflow.readiness_context(task), task_type=task, scope=scope,
                  summarize=lambda v: {"version": v["version"], "images": len(v["images"]), "trainable": v["trainable"],
                                       "task_type": v.get("task_type"), "scope": v.get("scope")})
    return ok(t.to_dict(), 202)


@bp.post("/datasets/split/plan")
def split_plan():
    d = body()
    ratios = req(d, "ratios", dict)
    g = d.get("grouping") or {}
    grouping = {"recorded": bool(g.get("recorded", True)), "video_frames": bool(g.get("video_frames", True)),
                "capture_burst_s": req(g, "capture_burst_s", float, False, None, lo=0, hi=3600)}
    if grouping["capture_burst_s"] is None:
        grouping.pop("capture_burst_s")
    t = T().start("split", "Split preview", P().datasets.plan_split, ratios, req(d, "seed", int, False, 0, lo=0, hi=10 ** 6),
                  scope=_scope(d), grouping=grouping)
    return ok(t.to_dict(), 202)


@bp.post("/datasets/split/apply")
def split_apply():
    d = body()
    return ok(P().datasets.apply_split(safe_id(req(d, "plan_id")), req(d, "confirm_overwrite", bool, False, False),
                                       req(d, "persist_groups", bool, False, True)))


@bp.post("/datasets/cleanup/plan")
def cleanup_plan():
    """PREVIEW of a variant cleanup: keep only the chosen classes, remove unannotated / other-class-only images."""
    d = body()
    return ok(P().cleanup.plan(safe_id(req(d, "product_id")), safe_id(req(d, "variant_id")), req(d, "keep", list),
                               req(d, "include_untagged", bool, False, False)))


@bp.post("/datasets/cleanup/apply")
def cleanup_apply():
    """Apply a previewed cleanup (verified workspace backup first) as a background task."""
    d = body()
    p = P()
    t = T().start("version", "Dataset cleanup", p.cleanup.apply, req(d, "plan_id"), req(d, "reason"),
                  summarize=lambda r: {k: r[k] for k in ("images_after", "boxes_after", "deleted_images",
                                                         "removed_from_dataset", "stripped_images", "deleted_classes",
                                                         "zero_in_split", "report_path", "tagged_untagged_images")}
                  | {"backup": r["backup"]["path"]})
    return ok(t.to_dict(), 202)


@bp.post("/datasets/remap/plan")
def remap_plan():
    d = body()
    return ok(P().datasets.plan_class_remap(req(d, "source"), req(d, "target")))


@bp.post("/datasets/remap/apply")
def remap_apply():
    return ok(P().datasets.apply_class_remap(req(body(), "plan_id")))


@bp.get("/labels/<iid>")
def label_get(iid):
    p = P()
    iid = safe_id(iid)
    p.datasets.get_meta(iid)
    return ok({"label": p.datasets.get_label(iid), "history": len(p.datasets.label_history(iid))})


@bp.put("/labels/<iid>")
def label_put(iid):
    """Classification label of an image (new revision; expected_revision guards concurrent edits)."""
    from ..services.datasets import AnnotationConflict
    p = P()
    d = body()
    exp = d.get("expected_revision")
    try:
        rec = p.datasets.save_label(safe_id(iid), req(d, "label"), int(exp) if exp is not None else None)
    except AnnotationConflict as e:
        raise ApiError(str(e), status=409, code="conflict")
    return ok({"label": rec, "history": len(p.datasets.label_history(iid))})


@bp.post("/datasets/groups/plan")
def groups_plan():
    d = body()
    return ok(P().datasets.plan_capture_groups(req(d, "gap_s", float, False, 15.0, lo=1, hi=3600),
                                               req(d, "only_ungrouped", bool, False, True)))


@bp.post("/datasets/groups/apply")
def groups_apply():
    return ok(P().datasets.apply_capture_groups(req(body(), "plan_id")))


@bp.get("/datasets/split/revisions")
def split_revisions():
    return ok(list(reversed(P().datasets.list_split_revisions(_scope(request.args)))))


@bp.post("/datasets/images/share")
def images_share():
    """Explicit sharing of images with another product variant (reasoned); remove=true ends a share."""
    d = body()
    pid, vid = safe_id(req(d, "product_id")), safe_id(req(d, "variant_id"))
    return ok(P().datasets.share_images([safe_id(x) for x in req(d, "ids", list)], pid, vid, req(d, "reason"),
                                        remove=bool(d.get("remove"))))


@bp.get("/datasets/summary")
def summary():
    p = P()
    return ok({"training_classes": p.workflow.training_classes(), "stats": p.datasets.stats(),
               "packet_types": [{k: x[k] for k in ("id", "code", "name", "class_name", "current_appearance")}
                                for x in p.catalog.list_packet_types()]})


@bp.get("/uploads/<uid>")
def upload_info(uid):
    d, kind = upload_dir(uid)
    root, _, files = upload_files(uid)
    return ok({"kind": kind, "files": len(files)})
