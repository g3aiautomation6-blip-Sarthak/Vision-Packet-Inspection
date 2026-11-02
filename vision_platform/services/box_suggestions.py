"""Box SUGGESTIONS for unannotated images - an annotation aid, never an annotation.

    datasets/main/suggestions/<image_id>.json   {box, detector_conf, model_id, model_md5, class_name, class_source}

* the BOX comes from a detector (the highest-confidence detection of any class - localisation only);
* the CLASS comes only from the image's import tag (exactly one packet type tagged on the image = the operator's
  declaration of what was photographed); a model's class prediction is NEVER used as a label;
* the annotation editor pre-fills the suggestion UNSAVED - it becomes an annotation only when a person checks /
  adjusts it and presses Save (the saved annotation records that user); an annotated image never shows one.
"""
from pathlib import Path

from ..storage import now_iso, read_json, write_json


def _dir(datasets):
    return Path(datasets.root) / "suggestions"


def get(datasets, image_id):
    return read_json(_dir(datasets) / f"{image_id}.json")


def tag_class(datasets, catalog, meta):
    """The single packet class tagged on the image (its import batch), else None."""
    pts = {x["id"]: x["class_name"] for x in catalog.list_packet_types()}
    tags = {pts.get(t) for t in meta.get("packet_type_ids") or [] if pts.get(t)}
    return tags.pop() if len(tags) == 1 else None


def suggest(p, image_ids, model_id, min_conf=0.10, progress=None):
    """Write suggestions for the UNANNOTATED images among image_ids. Returns counts and the images without a box."""
    from .inference import read_image
    model = p.models.get_model(model_id)
    det = p.model_cache.get(model_id)
    out = {"suggested": 0, "no_detection": [], "skipped_annotated": 0, "no_single_tag": []}
    for k, iid in enumerate(image_ids):
        if progress:
            progress(k, len(image_ids))
        m = p.datasets.get_meta(iid)
        if p.datasets.status_of(iid) != "unannotated":
            out["skipped_annotated"] += 1
            continue
        cls = tag_class(p.datasets, p.catalog, m)
        if cls is None:
            out["no_single_tag"].append(iid)
        img = read_image(p.datasets.root / "images" / m["file"])
        ds = [d for d in det.predict(img, conf=min_conf) if d["conf"] >= min_conf]
        if not ds:
            out["no_detection"].append(iid)
            continue
        d = max(ds, key=lambda x: x["conf"])
        x1, y1, x2, y2 = [round(float(v), 1) for v in d["box"]]
        write_json(_dir(p.datasets) / f"{iid}.json", {
            "image_id": iid, "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, "detector_conf": round(float(d["conf"]), 4),
            "detector_class_ignored": d["class_name"], "model_id": model_id, "model_md5": model.get("md5"),
            "class_name": cls, "class_source": "import tag" if cls else None, "created_at": now_iso(),
            "note": "suggestion only - check / adjust the box and the class, then Save"})
        out["suggested"] += 1
    return out

