"""Label completeness / validity regression tests (readiness checks + inline repair through the web API).

The four concepts are kept separate: annotation status, label validity, label completeness (every TAGGED packet has a
box of its class) and confirmed negatives. Uses the real on-disk dataset format (meta + annotations + history).

Run:  python -m pytest tests/test_label_completeness.py -q
"""
import json

import pytest

from test_services import make_catalog, write_images
from test_web_api import j, post, put, wait_task, web  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def strict_tag_rule(platform):
    """These tests cover the CONFIGURED strict rule (readiness.tags_require_boxes: true - a tagged packet needs a box
    of its class). The default (false) only warns; see tests/test_annotation_control.py."""
    platform.cfg["readiness"]["tags_require_boxes"] = True
    yield


def _check(rep, name):
    return next(c for c in rep["checks"] if c["check"] == name)


def _setup(p, tmp_path):
    cat, a, b, pid, vid = make_catalog(p)                  # P1 -> class PK_A, P2 -> class PK_B
    return a, b


def _one(p, tmp_path, tags, boxes, split="train"):
    ids = write_images(p, tmp_path, 1, lambda i: boxes, {"group": f"g{len(p.datasets.list_images())}", **tags}, split)
    return ids[0]


def test_valid_tags_with_matching_boxes(platform, tmp_path):
    p = platform
    a, b = _setup(p, tmp_path)
    iid = _one(p, tmp_path, {"packet_type_ids": [a["id"], b["id"]]}, [("PK_A", 10, 10, 60, 60), ("PK_B", 70, 10, 150, 90)])
    d = p.datasets.label_diagnosis(p.datasets.get_meta(iid), p.datasets.get_annotation(iid))
    assert d["complete"] and d["category"] == "ok" and d["missing"] == [] and d["expected"] == ["PK_A", "PK_B"]
    rep = p.datasets.readiness(["PK_A", "PK_B"])
    c = _check(rep, "label completeness")
    assert c["status"] == "PASS" and c["count"] == 0 and c["images"] == [] and c["action"] == ""
    assert rep["usable_images"] == 1 and rep["fingerprint"] == p.datasets.state_fingerprint()


def test_tag_without_box_is_blocked_with_actionable_record(platform, tmp_path):
    p = platform
    a, b = _setup(p, tmp_path)
    iid = _one(p, tmp_path, {"packet_type_ids": [a["id"], b["id"]]}, [("PK_A", 10, 10, 60, 60)])
    d = p.datasets.label_diagnosis(p.datasets.get_meta(iid), p.datasets.get_annotation(iid))
    assert not d["complete"] and d["category"] == "missing_box" and d["missing"] == ["PK_B"] and d["actual"] == {"PK_A": 1}
    c = _check(p.datasets.readiness(["PK_A", "PK_B"]), "label completeness")
    assert c["status"] == "BLOCKED" and c["level"] == "blocker" and c["count"] == 1 and c["images"] == [iid]
    rec = c["details"][0]
    assert rec["id"] == iid and rec["name"].endswith(".png") and "PK_B" in rec["explanation"] and c["action"]
    # the annotation itself is still a VALID annotation (validity and completeness are separate checks)
    assert _check(p.datasets.readiness(["PK_A", "PK_B"]), "label validity")["status"] == "PASS"
    # nothing was changed automatically
    assert p.datasets.get_annotation(iid)["revision"] == 1 and p.datasets.get_meta(iid)["packet_type_ids"] == [a["id"], b["id"]]


def test_wrong_class_name_or_mapping(platform, tmp_path):
    p = platform
    a, b = _setup(p, tmp_path)
    # the production case: image tagged P2 (PK_B) but its single box was saved with class PK_A
    mis = _one(p, tmp_path, {"packet_type_ids": [b["id"]]}, [("PK_A", 10, 10, 60, 60)])
    d = p.datasets.label_diagnosis(p.datasets.get_meta(mis), p.datasets.get_annotation(mis))
    assert d["category"] == "class_mismatch" and d["missing"] == ["PK_B"] and d["unexpected"] == ["PK_A"]
    assert "labelled PK_A" in d["explanation"]
    # a tag that points to a packet type that does not exist (broken id mapping)
    unk = _one(p, tmp_path, {"packet_type_ids": [a["id"]]}, [("PK_A", 10, 10, 60, 60)])
    m = p.datasets.get_meta(unk)
    m["packet_type_ids"] = [a["id"], "pt_gone"]
    d = p.datasets.label_diagnosis(m, p.datasets.get_annotation(unk))
    assert d["category"] == "unknown_tag" and d["unknown_tags"] == ["pt_gone"] and not d["complete"]
    # a saved box whose class name is not a known class (edited outside the platform) -> invalid, not "incomplete"
    bad = _one(p, tmp_path, {"packet_type_ids": [a["id"]]}, [("PK_A", 10, 10, 60, 60)])
    f = p.datasets.root / "annotations" / f"{bad}.json"
    ann = json.loads(f.read_text(encoding="utf-8"))
    ann["boxes"][0]["class_name"] = "pk_a"
    f.write_text(json.dumps(ann), encoding="utf-8")
    p.datasets.reload()                                              # re-read from disk, as after a restart
    rep = p.datasets.readiness(["PK_A", "PK_B"])
    v, c = _check(rep, "label validity"), _check(rep, "label completeness")
    assert v["status"] == "BLOCKED" and v["images"] == [bad] and v["details"][0]["category"] == "invalid"
    assert c["status"] == "BLOCKED" and c["images"] == [mis] and "class mismatch" in c["message"]
    assert bad not in c["images"]                                    # each image is reported once, under its real cause


def test_confirmed_negative_with_zero_boxes(platform, tmp_path):
    p = platform
    a, b = _setup(p, tmp_path)
    neg = _one(p, tmp_path, {"packet_type_ids": []}, [])
    ann = p.datasets.get_annotation(neg)
    assert ann["status"] == "negative" and ann["boxes"] == []
    d = p.datasets.label_diagnosis(p.datasets.get_meta(neg), ann)
    assert d["complete"] and d["category"] == "ok"
    rep = p.datasets.readiness(["PK_A", "PK_B"])
    assert _check(rep, "label completeness")["status"] == "PASS" and _check(rep, "label validity")["status"] == "PASS"
    assert rep["usable_images"] == 1
    # a "negative" that is tagged as showing a packet contradicts itself -> flagged (never silently accepted)
    p.datasets.update_tags([neg], packet_type_ids=[a["id"]])
    d = p.datasets.label_diagnosis(p.datasets.get_meta(neg), p.datasets.get_annotation(neg))
    assert d["category"] == "negative_with_tags" and not d["complete"]
    # untagged boxes are a warning only (tag consistency), not a completeness blocker
    extra = _one(p, tmp_path, {"packet_type_ids": [a["id"]]}, [("PK_A", 10, 10, 60, 60), ("PK_B", 70, 10, 150, 90)])
    rep = p.datasets.readiness(["PK_A", "PK_B"])
    t = _check(rep, "tag consistency")
    assert t["status"] == "WARNING" and t["images"] == [extra] and extra not in _check(rep, "label completeness")["images"]


def test_stale_readiness_detected(web, tmp_path):
    app, c, p = web
    a, b = _setup(p, tmp_path)
    iid = _one(p, tmp_path, {"packet_type_ids": [a["id"]]}, [("PK_A", 10, 10, 60, 60)])
    assert j(c.get("/api/datasets/readiness/latest"))["data"] is None
    assert wait_task(c, post(c, "/api/datasets/readiness"))["status"] == "done"
    assert j(c.get("/api/datasets/readiness/latest"))["data"]["stale"] is False
    r = put(c, f"/api/annotations/{iid}", {"boxes": [{"class_name": "PK_A", "x1": 12, "y1": 10, "x2": 60, "y2": 60}],
                                          "expected_revision": 1})
    assert r.status_code == 200
    assert j(c.get("/api/datasets/readiness/latest"))["data"]["stale"] is True        # labels changed
    wait_task(c, post(c, "/api/datasets/readiness"))
    assert j(c.get("/api/datasets/readiness/latest"))["data"]["stale"] is False
    post(c, "/api/datasets/images/tags", {"ids": [iid], "changes": {"packet_type_ids": [a["id"], b["id"]]}})
    assert j(c.get("/api/datasets/readiness/latest"))["data"]["stale"] is True        # tags changed


def test_repair_saved_then_readiness_recalculated(web, tmp_path):
    app, c, p = web
    a, b = _setup(p, tmp_path)
    good = _one(p, tmp_path, {"packet_type_ids": [a["id"]]}, [("PK_A", 10, 10, 60, 60)])
    mis = [_one(p, tmp_path, {"packet_type_ids": [b["id"]]}, [("PK_A", 20, 20, 90, 90)]) for _ in range(2)]
    wait_task(c, post(c, "/api/datasets/readiness"))
    rep = j(c.get("/api/datasets/readiness/latest"))["data"]
    ck = _check(rep, "label completeness")
    assert ck["status"] == "BLOCKED" and sorted(ck["images"]) == sorted(mis) and not rep["passed"]
    # affected images can be listed in the reported order (the editor's ?ids= list)
    lst = j(c.get(f"/api/datasets/images?ids={','.join(ck['images'])}&ids_only=1"))["data"]["ids"]
    assert lst == ck["images"]
    # the image endpoint explains the problem
    d = j(c.get(f"/api/datasets/images/{mis[0]}"))["data"]
    assert d["diagnosis"]["category"] == "class_mismatch" and d["incomplete"]
    # repair the first image: relabel PK_A -> PK_B through the normal annotation endpoint (new revision)
    box = {**d["annotation"]["boxes"][0], "class_name": "PK_B"}
    r = j(put(c, f"/api/annotations/{mis[0]}", {"boxes": [box], "expected_revision": 1}))["data"]
    assert r["annotation"]["revision"] == 2 and r["history"] == 1 and r["incomplete"] == []
    old = p.datasets.annotation_history(mis[0])
    assert len(old) == 1 and old[0]["boxes"][0]["class_name"] == "PK_A"                # history preserved
    assert j(c.get("/api/datasets/readiness/latest"))["data"]["stale"] is True        # not "fixed" before the re-run
    wait_task(c, post(c, "/api/datasets/readiness"))
    rep = j(c.get("/api/datasets/readiness/latest"))["data"]
    ck = _check(rep, "label completeness")
    assert ck["images"] == [mis[1]] and ck["count"] == 1 and rep["stale"] is False
    # the second image: its tag was the wrong part -> correct the tags (explicit user action), labels untouched
    post(c, "/api/datasets/images/tags", {"ids": [mis[1]], "changes": {"packet_type_ids": [a["id"]]}})
    wait_task(c, post(c, "/api/datasets/readiness"))
    rep = j(c.get("/api/datasets/readiness/latest"))["data"]
    assert _check(rep, "label completeness")["status"] == "PASS"
    assert p.datasets.get_annotation(mis[1])["revision"] == 1 and p.datasets.get_annotation(good)["revision"] == 1


def test_split_and_duplicate_checks_list_records(platform, tmp_path):
    p = platform
    a, b = _setup(p, tmp_path)
    ids = write_images(p, tmp_path, 2, lambda i: [("PK_A", 10, 10, 60, 60)], {"group": "sess", "packet_type_ids": [a["id"]]},
                       "train")
    ids += write_images(p, tmp_path, 1, lambda i: [("PK_A", 10, 10, 60, 60)], {"group": "sess", "packet_type_ids": [a["id"]]},
                        "val")
    s = _check(p.datasets.readiness(["PK_A"]), "split integrity")
    assert s["status"] != "PASS" and s["count"] == 1 and s["details"][0]["group"] == "sess"
    assert sorted(sum(s["details"][0]["splits"].values(), [])) == sorted(ids) and s["action"]
    assert {m["split"] for m in p.datasets.list_images()} == {"train", "val"}       # reported, never silently moved


def test_all_issues_resolved_makes_dataset_trainable(platform, tmp_path):
    """Completeness is the ONLY blocker here: while the mislabelled images exist the dataset is not ready and a
    frozen version is not trainable; after the (explicit) repairs it passes with the unchanged thresholds."""
    p = platform
    a, b = _setup(p, tmp_path)
    both = {"packet_type_ids": [a["id"], b["id"]]}
    full = lambda i: [("PK_A", 10, 10, 60, 60), ("PK_B", 70, 10, 150, 90)]                 # noqa: E731
    write_images(p, tmp_path, 4, full, {"group": "s1", **both}, "train")
    write_images(p, tmp_path, 2, full, {"group": "s2", **both}, "val")
    write_images(p, tmp_path, 2, full, {"group": "s3", **both}, "test")
    mis = write_images(p, tmp_path, 3, lambda i: [("PK_A", 10, 10, 60, 60), ("PK_A", 70, 10, 150, 90)],
                       {"group": "s4", **both}, "train")                                    # PK_B box labelled PK_A
    cfg_before = json.dumps(p.cfg["readiness"], sort_keys=True)
    rep = p.datasets.readiness(["PK_A", "PK_B"])
    blockers = [c["check"] for c in rep["checks"] if c["status"] == "BLOCKED"]
    # before the repair the incomplete s4 images are excluded, so both classes have train boxes from ONE capture
    # session only (s1) -> below the session TARGET of the "standard" profile: a warning, not a blocker
    assert set(blockers) == {"label completeness"} and not rep["passed"]
    assert _check(rep, "capture sessions")["status"] == "WARNING"
    assert {d["category"] for d in _check(rep, "label completeness")["details"]} == {"missing_box"}
    v = p.datasets.create_version(["PK_A", "PK_B"], "before repair")
    assert not v["trainable"] and not set(mis) & {x["id"] for x in v["images"]}           # never frozen as complete
    for iid in mis:
        ann = p.datasets.get_annotation(iid)
        boxes = [dict(ann["boxes"][0]), {**ann["boxes"][1], "class_name": "PK_B"}]
        p.datasets.save_annotation(iid, boxes, expected_revision=ann["revision"])
        assert len(p.datasets.annotation_history(iid)) == 1
    rep = p.datasets.readiness(["PK_A", "PK_B"])
    assert rep["passed"] and _check(rep, "label completeness")["status"] == "PASS"
    assert json.dumps(p.cfg["readiness"], sort_keys=True) == cfg_before                    # thresholds untouched
    v2 = p.datasets.create_version(["PK_A", "PK_B"], "after repair")
    assert v2["trainable"] and set(mis) <= {x["id"] for x in v2["images"]}


def test_status_reports_restart_required(web):
    app, c, p = web
    assert j(c.get("/api/status"))["data"]["restart_required"] == []
    stamp = app.config["VP_CODE_STAMP"]
    f = next(k for k in stamp if k.endswith("services/datasets.py"))
    stamp[f] -= 10                                       # as if datasets.py was edited after the server started
    assert j(c.get("/api/status"))["data"]["restart_required"] == [f]
