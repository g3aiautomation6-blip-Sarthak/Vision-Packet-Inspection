"""Archive (never delete) the annotated images of chosen classes of one product variant, with a backup and a manifest,
so a new dataset version is built without them. Restorable: datasets.archive_images(ids, reason, archived=False).

    python tools/archive_classes.py <pid> <vid> <class>[,<class>...] "<reason>" [--apply]

Without --apply: dry run (lists what would be archived). With --apply:
  1. backup: every metadata + annotation file of the product variant -> workspace/backups/<name>/ (sha256 manifest)
  2. archive the images whose annotation contains one of the classes (reason, user, time recorded per image)
  3. manifest: image id, file, sha1, annotation revision + boxes, the dataset versions and crop datasets that used it
"""
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv, p=None):
    import os
    os.chdir(ROOT)
    pid, vid, classes, reason = argv[0], argv[1], set(argv[2].split(",")), argv[3]
    apply = "--apply" in argv
    if p is None:
        from vision_platform.core import Platform
        p = Platform()
    ds = p.datasets
    imgs = ds.scope_images((pid, vid), owned_only=True)
    pick = []
    for m in imgs:
        a = ds.get_annotation(m["id"]) or {}
        if ds.status_of(m["id"]) == "annotated" and {b["class_name"] for b in a.get("boxes") or []} & classes:
            pick.append((m, a))
    versions = {v["version"]: {it["id"] for it in v["images"]} for v in ds.versions_of((pid, vid))}
    crops = {}
    for f in sorted((p.verification.dir / "crop_datasets").glob("cds_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if (d.get("product_id"), d.get("variant_id")) == (pid, vid):
            crops[d["id"]] = {c["image_id"] for c in d.get("crops") or []}
    rows = [{"image_id": m["id"], "file": m["file"], "original_name": m.get("original_name"), "sha1": m["sha1"],
             "annotation_revision": a.get("revision"), "boxes": a.get("boxes"),
             "dataset_versions": sorted(v for v, ids in versions.items() if m["id"] in ids),
             "crop_datasets": sorted(c for c, ids in crops.items() if m["id"] in ids)} for m, a in pick]
    per = {c: sum(1 for r in rows if c in {b["class_name"] for b in r["boxes"]}) for c in sorted(classes)}
    print(json.dumps({"product": f"{pid}/{vid}", "images_to_archive": len(rows), "per_class": per}, indent=1))
    if not apply:
        print("dry run - nothing changed (add --apply)")
        return rows
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bdir = p.ws.root / "backups" / f"archive_{pid}_{'_'.join(sorted(classes))}_{stamp}"
    files = {}
    for m in imgs:
        for sub, name in (("meta", f"{m['id']}.json"), ("annotations", f"{m['id']}.json")):
            src = ds.root / sub / name
            if src.exists():
                dst = bdir / sub / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                files[f"{sub}/{name}"] = hashlib.sha256(dst.read_bytes()).hexdigest()
    (bdir / "BACKUP_MANIFEST.json").write_text(json.dumps({"created": stamp, "reason": "before archiving " +
                                                           ", ".join(sorted(classes)), "files": files}, indent=1),
                                              encoding="utf-8")
    ds.archive_images([r["image_id"] for r in rows], reason)
    man = {"created": stamp, "product": f"{pid}/{vid}", "classes": sorted(classes), "reason": reason,
           "archived_images": len(rows), "per_class": per, "backup": str(bdir), "images": rows,
           "restore": "datasets.archive_images(ids, reason, archived=False) - or copy the backup files back"}
    out = p.ws.root / "reports" / f"archive_{pid}_{'_'.join(sorted(classes))}_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("backup", bdir, "| manifest", out)
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
