"""Object annotation, packet tags and inspection-case labels are three separate things (no review loop).

  * "boxes need work" lists only real annotation defects (unannotated, invalid, wrong class, ...);
  * "tags list a packet without a box" is a tag / box difference: add just that one box, or make the tags match
    the boxes (metadata only - no box is redrawn); packets configured hidden-after-placement are never "missing";
  * inspection-case labels (complete / missing / duplicate / partial / undetermined) never touch the boxes and are
    never required for detector evaluation.
Run:  python -m pytest tests/test_review_workflow.py -q
"""
import pytest

from test_evaluation_gates import Model, _model
from test_services import FakeCache, make_catalog, write_images
from test_web_api import j, post, web  # noqa: F401  (fixture)

A = ("PK_A", 10, 10, 60, 60)
Bx = ("PK_B", 80, 20, 150, 100)


def _put(c, url, data):
    return c.put(url, json=data, headers={"X-VP-Request": "1"})


def _imgs(c, q):
    return j(c.get(f"/api/datasets/images?{q}&limit=500"))["data"]


def test_review_lists_never_ask_to_reannotate_annotated_images(web, tmp_path):
    app, c, p = web
    cat, a, b, pid, vid = make_catalog(p)
    both = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    ok = write_images(p, tmp_path, 2, lambda i: [A, Bx], {**both, "group": "o"}, "train")
    stale = write_images(p, tmp_path, 3, lambda i: [A], {**both, "group": "s"}, "val")        # tagged B, no B box
    # an image whose saved box is invalid (outside the image) - a real defect
    bad = write_images(p, tmp_path, 1, lambda i: [A], {**both, "packet_type_ids": [a["id"]], "group": "x"}, "val")
    f = p.datasets.root / "annotations" / f"{bad[0]}.json"
    import json
    d = json.loads(f.read_text(encoding="utf-8")); d["boxes"][0]["x2"] = 99999
    f.write_text(json.dumps(d), encoding="utf-8"); p.datasets.reload()
    assert {x["id"] for x in _imgs(c, "review=defect")["items"]} == set(bad)          # only the real defect
    assert {x["id"] for x in _imgs(c, "issues=1")["items"]} == set(bad)               # annotation page link too
    assert {x["id"] for x in _imgs(c, "review=tags")["items"]} == set(stale)
    rows = {x["id"]: x for x in _imgs(c, "")["items"]}
    assert rows[ok[0]]["review"] is None and rows[stale[0]]["review"] == "tags" and rows[bad[0]]["review"] == "defect"
    # packet B is placed out of view: a tag without a box is expected, not a gap
    cat.set_packet_type_placement(b["id"], "hidden_after_placement", "inside the product")
    assert _imgs(c, "review=tags")["total"] == 0
    cat.set_packet_type_placement(b["id"], "visible", "back to visible")
    # "make tags match boxes": metadata only - annotations / revisions / frozen versions untouched
    v = p.datasets.create_version(["PK_A", "PK_B"])
    revs = {i: p.datasets.get_annotation(i)["revision"] for i in stale}
    r = post(c, "/api/datasets/images/sync-tags", {"ids": stale, "reason": "B is not in these photos"})
    assert r.status_code == 200 and j(r)["data"]["changed"] == 3
    assert all(p.datasets.get_meta(i)["packet_type_ids"] == [a["id"]] for i in stale)
    assert all(p.datasets.get_annotation(i)["revision"] == revs[i] for i in stale)
    assert p.datasets.get_version(v["version"]) == v
    assert _imgs(c, "review=tags")["total"] == 0
    assert post(c, "/api/datasets/images/sync-tags", {"ids": stale}).status_code == 400          # reason required


def test_add_one_missing_box_keeps_other_boxes_history_and_frozen_version(web, tmp_path):
    app, c, p = web
    cat, a, b, pid, vid = make_catalog(p)
    both = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    iid = write_images(p, tmp_path, 1, lambda i: [A], {**both, "group": "w"}, "val")[0]   # B visible, box forgotten
    write_images(p, tmp_path, 1, lambda i: [A, Bx], {**both, "group": "t"}, "train")
    v = p.datasets.create_version(["PK_A", "PK_B"])
    assert _imgs(c, "review=tags")["items"][0]["id"] == iid
    ann = j(c.get(f"/api/datasets/images/{iid}"))["data"]["annotation"]
    boxes = ann["boxes"] + [{"class_name": "PK_B", "x1": 80, "y1": 20, "x2": 150, "y2": 100}]
    r = _put(c, f"/api/annotations/{iid}", {"boxes": boxes, "expected_revision": ann["revision"]})
    assert r.status_code == 200, r.get_json()
    now = p.datasets.get_annotation(iid)
    assert now["revision"] == 2 and [x["class_name"] for x in now["boxes"]] == ["PK_A", "PK_B"]
    assert now["boxes"][0] == ann["boxes"][0]                                          # the other box is untouched
    assert [h["revision"] for h in p.datasets.annotation_history(iid)] == [1]
    snap = p.datasets.version_annotation(next(x for x in p.datasets.get_version(v["version"])["images"]
                                              if x["id"] == iid))
    assert snap["revision"] == 1 and len(snap["boxes"]) == 1                         # frozen version unchanged
    assert _imgs(c, "review=tags")["total"] == 0                                     # no longer listed
    # a stale editor (old expected_revision) cannot overwrite the new revision
    assert _put(c, f"/api/annotations/{iid}", {"boxes": ann["boxes"], "expected_revision": 1}).status_code == 409


def test_inspection_case_labels_are_independent_of_boxes_and_optional(web, tmp_path):
    app, c, p = web
    cat, a, b, pid, vid = make_catalog(p)
    both = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    train = write_images(p, tmp_path, 3, lambda i: [A, Bx], {**both, "group": "t"}, "train")
    imgs = write_images(p, tmp_path, 4, lambda i: [A] if i % 2 else [Bx], {**both, "group": "e"}, "val")
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
    cat.submit(pid, vid, 1)
    v = p.datasets.create_version(["PK_A", "PK_B"])
    m = _model(p, tmp_path, [p.datasets.get_meta(i)["sha1"] for i in train])
    p.evaluation.models = FakeCache(Model(p))
    # no label anywhere: detector evaluation runs, cycle metrics are unavailable
    rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)
    assert rep["per_class"]["PK_A"]["gt"] == 2 and rep["summary"]["cycle_metrics"]["available"] is False
    assert _imgs(c, "case=unlabelled")["total"] == 7 and _imgs(c, "case=labelled")["total"] == 0
    # label two images (one as "undetermined"), group two others as one cycle - no box changes
    revs = {i: p.datasets.get_annotation(i)["revision"] for i in imgs}
    assert post(c, "/api/datasets/images/tags", {"ids": imgs[:1], "changes": {"scenario": "missing"}}).status_code == 200
    assert post(c, "/api/datasets/images/tags", {"ids": imgs[1:2], "changes": {"scenario": "undetermined"}}).status_code == 200
    assert post(c, "/api/datasets/images/tags", {"ids": imgs[2:4], "changes": {"inspection_cycle": "c-1"}}).status_code == 200
    assert all(p.datasets.get_annotation(i)["revision"] == revs[i] for i in imgs)
    assert _imgs(c, "case=labelled")["total"] == 2 and _imgs(c, "case=undetermined")["total"] == 1
    assert _imgs(c, "case=cycle")["total"] == 2
    rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)
    cov = rep["summary"]["inspection_cases"]
    assert cov["image_cases"] == 1 and cov["image_cycles"] == 1 and cov["hidden_undetermined"] == 1
    assert rep["summary"]["cycle_metrics"]["available"] is True and rep["summary"]["verdict_cases"] == 2
    assert rep["per_class"]["PK_A"]["gt"] == 2                                       # detector layer unchanged


def test_hidden_packet_absence_never_means_placed(platform, tmp_path):
    """P6-like packet hidden after placement: an image without it is never judged complete by itself."""
    p = platform
    cat, a, b, pid, vid = make_catalog(p)
    cat.set_packet_type_placement(b["id"], "hidden_after_placement", "inside the product")
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    train = write_images(p, tmp_path, 3, lambda i: [A, Bx], {**tags, "group": "t"}, "train")
    finals = write_images(p, tmp_path, 2, lambda i: [A], {**tags, "group": "f"}, "val")
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
    cat.submit(pid, vid, 1)
    v = p.datasets.create_version(["PK_A", "PK_B"])
    m = _model(p, tmp_path, [p.datasets.get_meta(i)["sha1"] for i in train])
    p.evaluation.models = FakeCache(Model(p))
    rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)
    s = rep["summary"]
    assert s["inspection_cases"]["hidden_undetermined"] == 2 and s["verdicts"]["TP_PASS"] == 0
    assert s["image_level"]["gt_undetermined"] == 2 and s["image_level"]["gt_pass"] == 0
    assert p.datasets.label_diagnosis(p.datasets.get_meta(finals[0]),
                                      p.datasets.get_annotation(finals[0]))["category"] == "ok"
    with pytest.raises(Exception):
        p.datasets.update_tags(finals[:1], scenario="placed")                       # unknown label refused
