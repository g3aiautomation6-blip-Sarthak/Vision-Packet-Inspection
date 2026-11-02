"""Product-scoped dataset import: the same image file can belong to several products, each with its OWN record.

  * duplicates are judged inside the selected product variant only (own + explicitly shared images);
  * a file already in another product is imported as a new, independent record - own id, annotation, split, history,
    dataset versions and training image list - referencing the SAME stored file (never copied twice);
  * existing records keep their ids and annotations; deleting one product's record never removes another's file.

Run:  python -m pytest tests/test_product_scoped_import.py -q
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _product(p, name, classes):
    prod = p.catalog.add_product(name)
    pid, vid = prod["id"], prod["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in classes]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    return {"pid": pid, "vid": vid, "classes": [x["class_name"] for x in pts], "pts": [x["id"] for x in pts]}


def _files(tmp_path, n, tag="f"):
    out = []
    for i in range(n):
        img = np.random.randint(0, 255, (120, 160, 3), np.uint8)
        cv2.putText(img, f"{tag}{i}", (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        f = tmp_path / f"{tag}_{i}.png"
        cv2.imwrite(str(f), img)
        out.append(f)
    return out


def _import(p, prod, files, split="auto"):
    return p.datasets.import_images(files, {"product_id": prod["pid"], "variant_id": prod["vid"],
                                            "packet_type_ids": prod["pts"]}, split)


def _box(cls, x=10):
    return [{"class_name": cls, "x1": x, "y1": 10, "x2": x + 40, "y2": 60}]


def test_same_image_into_two_products_and_reimport_skips_only_in_that_product(platform, tmp_path):
    p = platform
    a, b = _product(p, "Kit A", ["A1", "A2"]), _product(p, "Kit B", ["B1", "B2"])
    files = _files(tmp_path, 6)
    ra = _import(p, a, files)
    assert len(ra["imported"]) == 6 and not ra["duplicates"] and ra["also_in_other_products"] == 0
    stored = sorted(x.name for x in (p.datasets.root / "images").iterdir())
    rb = _import(p, b, files)                                         # same files, another product
    assert len(rb["imported"]) == 6 and not rb["duplicates"] and rb["also_in_other_products"] == 6
    assert sorted(x.name for x in (p.datasets.root / "images").iterdir()) == stored    # stored once, no copies
    assert not set(ra["imported"]) & set(rb["imported"])             # separate records
    for ia, ib in zip(ra["imported"], rb["imported"]):
        assert p.datasets.image_path(ia) == p.datasets.image_path(ib)
        assert p.datasets.get_meta(ia)["sha1"] == p.datasets.get_meta(ib)["sha1"]
        assert p.datasets.owner_of(p.datasets.get_meta(ia)) == (a["pid"], a["vid"])
        assert p.datasets.owner_of(p.datasets.get_meta(ib)) == (b["pid"], b["vid"])
    rb2 = _import(p, b, files)                                        # genuine duplicates in B
    assert not rb2["imported"] and sorted(rb2["duplicates"]) == sorted(rb["imported"])
    ra2 = _import(p, a, files[:2] + _files(tmp_path, 1, "new"))       # partly duplicates in A
    assert len(ra2["imported"]) == 1 and len(ra2["duplicates"]) == 2
    assert {len(p.datasets.scope_images((x["pid"], x["vid"]))) for x in (a, b)} == {7, 6}


def test_annotations_splits_versions_and_training_records_stay_independent(platform, tmp_path):
    p = platform
    a, b = _product(p, "Kit A", ["A1", "A2"]), _product(p, "Kit B", ["B1", "B2"])
    ids = {}
    for split, n in (("train", 4), ("val", 3), ("test", 3)):
        files = _files(tmp_path, n, split)
        ids[("a", split)] = _import(p, a, files, split)["imported"]
        ids[("b", split)] = _import(p, b, files, split)["imported"]
    for split in ("train", "val", "test"):                            # the same pictures, labelled per product
        for ia, ib in zip(ids[("a", split)], ids[("b", split)]):
            p.datasets.save_annotation(ia, _box(a["classes"][0]) + _box(a["classes"][1], 80))
            p.datasets.save_annotation(ib, _box(b["classes"][1], 20))
    ia, ib = ids[("a", "train")][0], ids[("b", "train")][0]
    assert [x["class_name"] for x in p.datasets.get_annotation(ia)["boxes"]] == a["classes"]
    assert [x["class_name"] for x in p.datasets.get_annotation(ib)["boxes"]] == [b["classes"][1]]
    p.datasets.save_annotation(ib, [], negative=True,                 # editing B never touches A
                               expected_revision=p.datasets.get_annotation(ib)["revision"])
    assert p.datasets.get_annotation(ib)["status"] == "negative"
    assert len(p.datasets.get_annotation(ia)["boxes"]) == 2
    p.datasets.update_tags([ids[("b", "val")][0]], split="test")     # split per product
    assert p.datasets.get_meta(ids[("a", "val")][0])["split"] == "val"
    assert p.datasets.get_meta(ids[("b", "val")][0])["split"] == "test"
    va = p.datasets.create_version(None, "A", scope=(a["pid"], a["vid"]))
    vb = p.datasets.create_version(None, "B", scope=(b["pid"], b["vid"]))
    ida, idb = {x["id"] for x in va["images"]}, {x["id"] for x in vb["images"]}
    assert ida and idb and not ida & idb
    assert set(va["classes"]) == set(a["classes"]) and set(vb["classes"]) == set(b["classes"])
    assert {x["id"] for x in va["images"] if x["split"] == "val"} == set(ids[("a", "val")])
    assert len([x for x in vb["images"] if x["split"] == "val"]) == 2                 # one moved to test in B only
    ta = p.training.training_images_for(va, None)                     # each model's training images = its own split
    tb = p.training.training_images_for(vb, None)
    assert ta == sorted({p.datasets.get_meta(i)["sha1"] for i in ids[("a", "train")]})
    assert len(tb) == len(ids[("b", "train")])


def test_existing_records_kept_and_deleting_one_products_record_keeps_the_file(platform, tmp_path):
    p = platform
    a, b = _product(p, "Kit A", ["A1"]), _product(p, "Kit B", ["B1"])
    files = _files(tmp_path, 2)
    ia = _import(p, a, files)["imported"]
    p.datasets.save_annotation(ia[0], _box(a["classes"][0]))
    sha = p.datasets.get_meta(ia[0])["sha1"]
    assert ia[0] == f"img_{sha[:12]}"                                  # the first record keeps the historical id
    ib = _import(p, b, files)["imported"]
    assert ib[0].startswith(f"img_{sha[:12]}_")
    assert p.datasets.get_annotation(ia[0])["boxes"][0]["class_name"] == a["classes"][0]    # untouched
    assert p.datasets.get_annotation(ib[0]) is None                                         # B starts unannotated
    f = p.datasets.image_path(ia[0])
    p.datasets.delete_images([ib[0]])                                  # B's record goes, A's file stays
    assert f.exists() and p.datasets.get_meta(ia[0]) and p.datasets.get_annotation(ia[0])
    p.datasets.reload()                                                # survives a restart (records on disk)
    assert p.datasets.get_meta(ia[0])["sha1"] == sha and ib[0] not in {m["id"] for m in p.datasets.list_images()}
    p.datasets.delete_images([ia[0]])                                  # last reference -> file removed
    assert not f.exists()


def test_any_number_of_configured_products(platform, tmp_path):
    p = platform
    prods = [_product(p, f"Product {k}", [f"X{k}"]) for k in range(4)]
    files = _files(tmp_path, 3)
    for k, pr in enumerate(prods):
        r = _import(p, pr, files)
        assert len(r["imported"]) == 3 and r["also_in_other_products"] == (3 if k else 0)
    vid = p.catalog.add_variant(prods[0]["pid"], "Large")["variants"][-1]["id"]   # a second variant of a product
    r = p.datasets.import_images(files, {"product_id": prods[0]["pid"], "variant_id": vid})
    assert len(r["imported"]) == 3 and not r["duplicates"]
    r = p.datasets.import_images(files, {"product_id": prods[0]["pid"], "variant_id": vid})
    assert not r["imported"] and len(r["duplicates"]) == 3
    assert len({m["id"] for m in p.datasets.list_images()}) == len(p.datasets.list_images())


def test_import_message_reports_the_real_numbers():
    js = (ROOT / "vision_platform/web/static/js/datasets.js").read_text(encoding="utf-8")
    assert "skipped as duplicates in this product/variant" in js and "also_in_other_products" in js
    assert "not added: the same file is already in" not in js
