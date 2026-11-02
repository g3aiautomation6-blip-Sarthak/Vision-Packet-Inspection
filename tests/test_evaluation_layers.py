"""Detector evaluation vs image-level rule check vs inspection-cycle evaluation (three separate layers).

Regression for eval_20261014_154301_6babf9: all 99 held-out images were partial (no image shows the whole recipe),
so there was no inspection-cycle case - correct - but the per-image recipe check had disappeared with it. Now:
  * Layer A (detector, per class) is always reported,
  * the IMAGE-LEVEL rule check covers every image with a recipe (partial included) as a diagnostic,
  * inspection-cycle verdicts come only from labelled / full-arrangement images, image cycles and recorded cycles.
Synthetic images, scripted predictors (SIMULATED).

Run:  python -m pytest tests/test_evaluation_layers.py -q
"""
from test_cycle_inspection import _pin_task
from test_evaluation_gates import Model, _model
from test_services import FakeCache, make_catalog, write_images
from test_web_api import j, post, web  # noqa: F401  (fixture)
from vision_platform.services.inference import read_image
from vision_platform.services.rules import FAIL, PASS

A = ("PK_A", 10, 10, 60, 60)
Bx = ("PK_B", 80, 20, 150, 100)


def _setup(p, tmp_path, n_partial=8, n_full=0):
    cat, a, b, pid, vid = make_catalog(p)
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    train = write_images(p, tmp_path, 3, lambda i: [A, Bx], {**tags, "group": "t"}, "train")
    partial = write_images(p, tmp_path, n_partial, lambda i: [A] if i % 2 == 0 else [Bx],         # one packet each
                           {**tags, "group": "p"}, "val")
    full = write_images(p, tmp_path, n_full, lambda i: [A, Bx], {**tags, "group": "f"}, "test") if n_full else []
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
    cat.submit(pid, vid, 1)
    v = p.datasets.create_version(["PK_A", "PK_B"])
    sha = [p.datasets.get_meta(i)["sha1"] for i in train]
    return cat, pid, vid, v, partial, full, sha


def _run(p, m, v):
    return p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)


def test_all_partial_images_detector_metrics_and_image_level_without_cycle_cases(platform, tmp_path):
    p = platform
    cat, pid, vid, v, partial, full, sha = _setup(p, tmp_path)
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(Model(p))
    rep = _run(p, m, v)
    s = rep["summary"]
    # Layer A: valid per-class detection metrics although no inspection cycle exists
    assert rep["per_class"]["PK_A"]["gt"] == 4 and rep["per_class"]["PK_B"]["gt"] == 4
    assert rep["per_class"]["PK_A"]["recall"] == 1.0 and rep["per_class"]["PK_B"]["precision"] == 1.0
    assert rep["layer_a"]["map"]["per_class"]["PK_A"]["map50"] == 1.0
    # image-level rule check: NONZERO - every image with a recipe (all FAIL: one packet missing; pipeline agrees)
    il = s["image_level"]
    assert il["images"] == 8 and il["gt_fail"] == 8 and il["agree"] == 8 and il["right_reason"] == 8
    assert il["false_pass"] == 0 and il["agreement"] == 1.0
    assert rep["inspection"]["image_level"]["images"] == 8
    # zero inspection-cycle cases: reported as such, no cycle verdict invented, no cycle gate decides anything
    assert s["inspection_cases"]["partial_images"] == 8 and s["verdict_cases"] == 0 and s["verdict_accuracy"] is None
    gates = rep["acceptance"]["gates"]
    assert not [g for g in gates if g["gate"] in ("recipe verdict accuracy", "false PASS verdicts")]
    sc = [g for g in gates if g["gate"].startswith("inspection scenario")]
    assert len(sc) == 3 and all(g["status"] == "warning" and "insufficient evidence" in g["detail"] for g in sc)
    # the outcome comes from the detector gates (here: everything met, small sample -> warnings) - never a cycle claim
    assert rep["acceptance"]["status"] == "PASS_WITH_WARNINGS" and rep["acceptance"]["passed"]
    assert "image-level" in rep["inspection"]["note"].lower()
    # cycle-level metrics are explicitly UNAVAILABLE (not "0 correct", not "accuracy None")
    cm = s["cycle_metrics"]
    assert cm["available"] is False and "no valid inspection case" in cm["reason"]
    assert "cycle-level metrics UNAVAILABLE" in rep["acceptance"]["summary"]


def test_image_level_false_pass_is_reported_but_is_not_a_cycle_verdict(platform, tmp_path):
    p = platform
    cat, pid, vid, v, partial, full, sha = _setup(p, tmp_path, n_partial=6)
    m = _model(p, tmp_path, sha)
    ghost = partial[0]                                  # a false PK_B on one partial image completes the recipe

    def fn(mm, ps):
        return ps + ([{"class_name": "PK_B", "conf": 0.8, "box": [100, 40, 140, 90]}] if mm["id"] == ghost else [])
    p.evaluation.models = FakeCache(Model(p, fn))
    rep = _run(p, m, v)
    il = rep["summary"]["image_level"]
    assert il["false_pass"] == 1 and il["false_pass_images"][0]["image_id"] == ghost
    assert rep["summary"]["verdicts"]["FALSE_PASS"] == 0 and rep["summary"]["verdict_cases"] == 0   # not a cycle
    g = next(x for x in rep["acceptance"]["gates"] if x["gate"].startswith("image-level false PASS"))
    assert g["status"] == "warning" and g["level"] == "recommended"
    row = next(f for f in rep["failures"] if f["image_id"] == ghost)
    assert row["image_level"] and row["gt_verdict"] == FAIL and row["pred_verdict"] == PASS
    assert row["issues"][0].startswith("IMAGE-LEVEL rule check")


def test_explicit_scenario_labels_make_inspection_cases(web, tmp_path):
    app, c, p = web
    cat, pid, vid, v, partial, full, sha = _setup(p, tmp_path, n_partial=6, n_full=4)
    # 2 partial images labelled as missing-packet cases, 1 full image labelled "partial" (not a case), 1 conflict:
    # a partial image labelled "complete" (its annotations say PK_B is absent)
    r = post(c, "/api/datasets/images/tags", {"ids": partial[:2], "changes": {"scenario": "missing"}})
    assert r.status_code == 200, r.get_json()
    post(c, "/api/datasets/images/tags", {"ids": full[:1], "changes": {"scenario": "partial"}})
    post(c, "/api/datasets/images/tags", {"ids": partial[2:3], "changes": {"scenario": "complete"}})
    assert post(c, "/api/datasets/images/tags", {"ids": partial[:1], "changes": {"scenario": "maybe"}}).status_code == 400
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(Model(p))
    rep = _run(p, m, v)
    cov = rep["summary"]["inspection_cases"]
    assert cov["image_cases"] == 2 + 3                    # 2 labelled missing + 3 unlabelled full arrangements
    assert cov["partial_images"] == 3 + 1                 # 3 unlabelled partial + 1 full labelled "partial"
    assert [x["image_id"] for x in cov["label_conflicts"]] == partial[2:3]
    vd = rep["summary"]["verdicts"]
    assert vd["TP_PASS"] == 3 and vd["TN_FAIL"] == 2 and rep["summary"]["verdict_cases"] == 5
    I = rep["inspection"]
    assert I["missing_packet"]["cases"] == 2 and I["missing_packet"]["right_reason"] == 2
    assert I["complete_accepted"]["cases"] == 3 and I["duplicate_packet"]["evidence"].startswith("insufficient")
    # the image-level check still covers all 10 images
    assert rep["summary"]["image_level"]["images"] == 10
    # labels are cleared with an empty value
    post(c, "/api/datasets/images/tags", {"ids": partial[:3], "changes": {"scenario": ""}})
    assert all(p.datasets.get_meta(i).get("scenario") is None for i in partial[:3])


def test_image_level_matches_image_inspection(platform, tmp_path):
    p = platform
    cat, pid, vid, v, partial, full, sha = _setup(p, tmp_path, n_partial=5, n_full=4)
    drop = set(full[:2])
    ghost = partial[0]

    def fn(mm, ps):
        ps = [x for x in ps if not (mm["id"] in drop and x["class_name"] == "PK_B")]
        return ps + ([{"class_name": "PK_B", "conf": 0.8, "box": [100, 40, 140, 90]}] if mm["id"] == ghost else [])
    model = Model(p, fn)
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(model)
    p.inspection.models = FakeCache(model)
    rep = _run(p, m, v)
    _pin_task(p, cat.get_revision(pid, vid, 1), p.models.get_model(m["id"]))
    rows = {f["image_id"]: f for f in rep["failures"] if f.get("kind") == "image"}
    for i in partial + full:
        img = read_image(p.datasets.root / "images" / p.datasets.get_meta(i)["file"])
        got = p.inspection.inspect_image(pid, vid, img, record=False)["result"]
        row = rows.get(i)
        expect = row["pred_verdict"] if row and row.get("pred_verdict") else (PASS if i in full else FAIL)
        if i in full and i not in drop and row is None:
            expect = PASS
        assert got == expect, (i, got, row and row["issues"])
    il = rep["summary"]["image_level"]
    assert il["images"] == 9 and il["false_pass"] == 1 and il["false_fail"] == 2


def test_hidden_packet_ground_truth_comes_from_explicit_labels_only(platform, tmp_path):
    """A packet hidden after placement is invisible in a correct final photo: its absence in the annotations proves
    nothing. Unlabelled -> undetermined (not judged); "complete" -> a person states it was placed; "missing" -> the
    hidden packet is the missing one (every visible packet annotated)."""
    p = platform
    cat, a, b, pid, vid = make_catalog(p)
    cat.set_packet_type_placement(b["id"], "hidden_after_placement", "placed inside the product")
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    train = write_images(p, tmp_path, 3, lambda i: [A, Bx], {**tags, "group": "t"}, "train")
    finals = write_images(p, tmp_path, 6, lambda i: [A], {**tags, "group": "f"}, "val")   # PK_B not visible
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
    cat.submit(pid, vid, 1)
    p.datasets.update_tags(finals[:2], scenario="complete")
    p.datasets.update_tags(finals[2:4], scenario="missing")
    v = p.datasets.create_version(["PK_A", "PK_B"])
    m = _model(p, tmp_path, [p.datasets.get_meta(i)["sha1"] for i in train])
    p.evaluation.models = FakeCache(Model(p))
    rep = _run(p, m, v)
    cov, s = rep["summary"]["inspection_cases"], rep["summary"]
    assert cov["image_cases"] == 4 and cov["hidden_undetermined"] == 2 and not cov["label_conflicts"]
    # the pipeline never sees PK_B in a final photo -> UNVERIFIABLE -> UNCERTAIN for all four (never PASS / FAIL)
    assert s["verdicts"]["UNCERTAIN"] == 4 and s["verdicts"]["FALSE_PASS"] == 0
    assert rep["inspection"]["complete_accepted"]["cases"] == 2 and rep["inspection"]["missing_packet"]["cases"] == 2
    il = s["image_level"]
    assert il["images"] == 6 and il["gt_undetermined"] == 2 and il["judged"] == 4
