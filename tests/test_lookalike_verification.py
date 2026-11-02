"""Look-alike identity verification regressions (YOLO detects, a product classifier verifies the identity of a
configured group of look-alike classes - e.g. two packets that YOLO confuses), on the synthetic but real pipeline of
test_verification (scripted detector + genuine ONNX colour classifier).

  * a class outside the group (the "P1" of a product) is detected exactly as by YOLO alone;
  * confusions inside the group are corrected in BOTH directions, boxes / counts unchanged;
  * the classifier's class mapping is by NAME (its own output order may differ from the product's);
  * ambiguous evidence -> UNCERTAIN (never a confident wrong class) and the inspection cannot PASS;
  * YOLO-only behaviour without a configuration; candidate tests may use a CANDIDATE classifier without activating it.

Run:  python -m pytest tests/test_lookalike_verification.py -q
"""
import cv2

from test_evaluation_gates import Model
from test_services import FakeCache, register_fake_model
from test_verification import BLUE, RED, calibrated_proposal, kit, register_clf


def _swap(p, swap_ab, swap_ba, A, B):
    def fn(m, ps):
        out = []
        for x in ps:
            if m["id"] in swap_ab and x["class_name"] == A:
                x = {**x, "class_name": B, "conf": 0.55}
            elif m["id"] in swap_ba and x["class_name"] == B:
                x = {**x, "class_name": A, "conf": 0.55}
            out.append(x)
        return out
    return Model(p, fn)


def test_outside_class_untouched_and_both_confusion_directions_corrected(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    clf = register_clf(p, tmp_path, pid, vid, [A, B], [RED, BLUE])
    det = register_fake_model(p, tmp_path, [A, B, C], "det")
    t = ids["test"]
    p.evaluation.models = FakeCache(_swap(p, set(t[:2]), set(t[2:4]), A, B))
    scope = {"type": "dataset_version", "version": v["version"], "splits": ["test"]}
    rep = p.evaluation.run(det["id"], scope, include_videos=False,
                           verification=calibrated_proposal(p, pid, vid, [A, B], clf, det["id"]))
    cd, cf = rep["confusion_detector"], rep["confusion"]
    assert cd[A].get(B) == 2 and cd[B].get(A) == 2                      # YOLO alone: both directions confused
    assert not cf[A].get(B) and not cf[B].get(A)                        # verified: none left
    assert rep["per_class"][C] == rep["per_class_detector"][C] == {**rep["per_class"][C], "tp": 6, "fp": 0, "fn": 0}
    pe = {(x["truth"], x["predicted"]): (x["yolo"], x["fused"]) for x in rep["verification"]["comparison"]["pair_errors"]}
    assert pe == {(A, B): (2, 0), (B, A): (2, 0)}
    n_det = sum(len(x["outcomes"]) for x in rep["per_image"])
    assert n_det == 18 and rep["verification"]["decisions"]["CORRECTED"] == 4


def test_class_mapping_is_by_name_not_output_index(platform, tmp_path):
    """The classifier lists its outputs as [B, A]: identities still map by name."""
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    clf = register_clf(p, tmp_path, pid, vid, [B, A], [BLUE, RED], tag="rev")
    assert clf["classes"] == [B, A]
    h, info = p.verification.handle_for(pid, vid, {**p.verification.normalize(pid, vid, calibrated_proposal(
        p, pid, vid, [A, B], clf, "det")), "version": None})
    assert info["error"] is None
    img = cv2.imread(str(p.datasets.image_path(ids["test"][0])))
    lab, probs = h.classify_box(img, [10, 20, 60, 80])                  # the red (A) packet
    assert lab == A and probs[A] > 0.9
    final, trace, n, err = h.apply(None, img, [{"class_name": B, "conf": 0.55, "box": [10, 20, 60, 80]}])
    assert final[0]["class_name"] == A and trace[0]["verification"] == "CORRECTED"


def test_ambiguous_evidence_is_uncertain_and_blocks_a_silent_pass(platform, tmp_path):
    from vision_platform.services.cycle_state import image_verdict
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    clf = register_clf(p, tmp_path, pid, vid, [A, B], [RED, BLUE])
    h, _ = p.verification.handle_for(pid, vid, {**p.verification.normalize(pid, vid, calibrated_proposal(
        p, pid, vid, [A, B], clf, "det", mi=0.8)), "version": None})
    img = cv2.imread(str(p.datasets.image_path(ids["test"][0])))
    cv2.rectangle(img, (10, 20), (35, 80), RED, -1)
    cv2.rectangle(img, (35, 20), (60, 80), BLUE, -1)                    # half / half: genuinely ambiguous
    det = [{"class_name": A, "conf": 0.55, "box": [10, 20, 60, 80]}, {"class_name": B, "conf": 0.9, "box": [80, 20, 130, 80]},
           {"class_name": C, "conf": 0.9, "box": [150, 20, 190, 80]}]
    final, trace, n, err = h.apply(None, img, det)
    assert trace[0]["verification"] == "UNCERTAIN" and final[0]["class_name"] == A and final[0]["identity_uncertain"]
    assert [f["box"] for f in final] == [d["box"] for d in det] and len(final) == 3          # nothing invented / moved
    assert trace[2]["verification"] == "NOT_ROUTED"                                           # C never touched
    v = image_verdict({A: 1, B: 1, C: 1}, final, {"min_confidence": 0.4, "fail_on_unexpected": False})
    assert v["result"] == "UNCERTAIN" and v["counts"] == {A: 1, B: 1, C: 1}


def test_yolo_only_without_configuration_and_candidate_test_with_candidate_classifier(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in p.catalog.variant_packet_types(pid, vid)]) \
        if not p.catalog.list_revisions(pid, vid) else None
    clf = register_clf(p, tmp_path, pid, vid, [A, B], [RED, BLUE])                       # CANDIDATE classifier
    det = register_fake_model(p, tmp_path, [A, B, C], "det")
    other = register_fake_model(p, tmp_path, [A, B, C], "other-det")
    swap = set(ids["val"][:3])
    p.evaluation.models = FakeCache(_swap(p, swap, set(), A, B))
    pv = p.verification
    pv.model_cache = p.evaluation.models
    ds = pv.build_crop_dataset(pid, vid, [A, B])
    cal = pv.calibrate(ds["id"], clf["id"], det["id"])
    # no configuration: production and candidate tests run YOLO only
    assert pv.status(pid, vid)["mode"] == "YOLO only"
    base = {"source": "candidate_test", "model_id": det["id"], "revision": 1}
    st = p.inspection.task_status(pid, vid, base)
    assert st["verification"]["mode"] == "YOLO only" and st["live_ready"]
    # explicit candidate classifier in a candidate test: used, labelled, never activated
    st = p.inspection.task_status(pid, vid, {**base, "verification_calibration": cal["id"]})
    assert st["live_ready"], st["live_blockers"]
    assert st["verification"]["mode"].startswith("YOLO + MobileNet verification (CANDIDATE")
    assert any("CANDIDATE classifier" in x for x in st["demonstration_reasons"])
    assert p.specialists.get(clf["id"])["status"] == "candidate" and pv.config(pid, vid)["versions"] == []
    # the calibration belongs to another detector -> refused, never silently mixed
    st = p.inspection.task_status(pid, vid, {**base, "model_id": other["id"], "verification_calibration": cal["id"]})
    assert any("calibration was made for detection model" in b for b in st["live_blockers"])
    # a production (non-candidate) selection cannot carry a candidate classifier
    import pytest
    from vision_platform.services.inspection import InspectionUnavailable
    with pytest.raises(InspectionUnavailable, match="only be used in a candidate test"):
        p.inspection.task_status(pid, vid, {"model_id": det["id"], "verification_calibration": cal["id"]})
    # image inspection in the candidate test really uses it: the swapped val image is corrected
    p.inspection.models = p.evaluation.models
    img = cv2.imread(str(p.datasets.image_path(sorted(swap)[0])))
    r = p.inspection.inspect_image(pid, vid, img, record=False, sel={**base, "verification_calibration": cal["id"]})
    assert r["result"] == "PASS" and any(t.get("verification") == "CORRECTED" for t in r["trace"])
    r0 = p.inspection.inspect_image(pid, vid, img, record=False, sel=base)                # YOLO only: wrong
    assert r0["result"] == "FAIL"


def test_verifier_handles_satisfy_poc2_live_engine_interface(platform, tmp_path):
    """POC2's live engine calls specialist_info() (latency() + size) on whatever specialist the pipeline holds -
    it failed with "'ProductVerifierHandle' object has no attribute 'latency'" and stopped the live camera."""
    from types import SimpleNamespace

    from vision_platform.pipeline_adapter import engine_modules
    from vision_platform.specialists import GenericSpecialistHandle
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    clf = register_clf(p, tmp_path, pid, vid, [A, B], [RED, BLUE])
    h, _ = p.verification.handle_for(pid, vid, {**p.verification.normalize(pid, vid, calibrated_proposal(
        p, pid, vid, [A, B], clf, "det")), "version": None})
    g = GenericSpecialistHandle(p.cfg, p.specialists.get(clf["id"]), p.specialists.weights_path(clf["id"]))
    img = cv2.imread(str(p.datasets.image_path(ids["test"][0])))
    h.apply(None, img, [{"class_name": A, "conf": 0.6, "box": [10, 20, 60, 80]}])
    g.apply(None, img, [{"class_name": A, "conf": 0.6, "box": [10, 20, 60, 80]}], [], {A: A, B: B})
    info = engine_modules(p.cfg).pipeline.InspectionPipeline.specialist_info
    for handle in (h, g):
        r = info(SimpleNamespace(specialist=handle, specialist_status=handle.status, specialist_errors=0))
        assert r["enabled"] and r["imgsz"] == 32 and r["latency"]["calls"] == 1 and r["latency"]["mean_ms"] >= 0


def test_comparison_separates_misses_corrections_and_newly_introduced_errors(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    t = ids["test"]
    det = register_fake_model(p, tmp_path, [A, B, C], "det")
    scope = {"type": "dataset_version", "version": v["version"], "splits": ["test"]}
    # YOLO: 2 A->B confusions + 1 missed B; a correct classifier fixes the confusions, never the miss
    def fn(m, ps):
        if m["id"] in t[:2]:
            return [{**x, "class_name": B, "conf": 0.55} if x["class_name"] == A else x for x in ps]
        if m["id"] == t[2]:
            return [x for x in ps if x["class_name"] != B]
        return ps
    p.evaluation.models = FakeCache(Model(p, fn))
    good = register_clf(p, tmp_path, pid, vid, [A, B], [RED, BLUE], tag="good")
    c = p.evaluation.run(det["id"], scope, include_videos=False,
                         verification=calibrated_proposal(p, pid, vid, [A, B], good, det["id"]))["verification"]["comparison"]
    oa, ob = (next(r for r in c["classes"] if r["class"] == k)["objects"] for k in (A, B))
    assert (oa["yolo_misclassified"], oa["fused_misclassified"], oa["corrected"], oa["introduced"]) == (2, 0, 2, 0)
    assert (ob["yolo_missed"], ob["fused_missed"]) == (1, 1)                  # a miss is never "fixed"
    assert c["objects"]["corrected"] == 2 and c["objects"]["introduced"] == 0 and c["verdict"] == "improved"
    assert next(r for r in c["classes"] if r["class"] == A)["fused_f1"] > next(r for r in c["classes"] if r["class"] == A)["yolo_f1"]
    # a classifier wired the wrong way round: it "corrects" correct detections -> newly introduced errors
    p.evaluation.models = FakeCache(Model(p, lambda m, ps: [{**x, "conf": 0.55} for x in ps]))
    wrong = register_clf(p, tmp_path, pid, vid, [A, B], [BLUE, RED], tag="wrong")
    c = p.evaluation.run(det["id"], scope, include_videos=False,
                         verification=calibrated_proposal(p, pid, vid, [A, B], wrong, det["id"]))["verification"]["comparison"]
    assert c["objects"]["introduced"] > 0 and c["verdict"] == "regression"
