"""Explicit "not a packet" outcome of the identity classifier (reject label from the detector's OWN false detections)
and the evaluation diagnostics that explain per-frame metrics: threshold recommendation (validation only), recall per
capture unit, localisation-tolerant matching, box-convention suspects and false detections on background images.

Run:  python -m pytest tests/test_reject_and_diagnostics.py -q
"""
import threading

import numpy as np
import pytest

from test_evaluation_gates import Model
from test_services import FakeCache, register_fake_model
from test_verification import BLUE, GREEN, RED, colour_onnx, kit, write_scenes
from vision_platform.services import diagnostics as DG
from vision_platform.services import verification as VS
from vision_platform.services.verification import VerificationError
from vision_platform.specialists import CallTimes

REJ = "not_a_packet"
F = {"w_det": 1.0, "w_spec": 1.0, "min_identity_conf": 0.5, "min_classifier_conf": 0.6}


def ghost_detector(p, cls, box=(0, 0, 40, 12), conf=0.5):
    """The ground truth plus one false detection on the noisy corner (no annotated box there)."""
    return Model(p, lambda m, ps: ps + [{"class_name": cls, "conf": conf, "box": list(box)}])


class FakeClassifier:
    def __init__(self, probs):
        self.probs = probs

    def classify_crops(self, img, boxes):
        return [np.array(self.probs, np.float32) for _ in boxes]


def handle(labels, probs, reject_policy="uncertain"):
    h = object.__new__(VS.ProductVerifierHandle)
    h.groups, h.group_of = [labels[:2]], {c: 0 for c in labels[:2]}
    h.routing, h.fusion = {"strategy": "group"}, dict(F)
    h.uncertain_policy, h.reject_label, h.reject_policy = "uncertain", REJ, reject_policy
    h.lock, h.predictor, h.labels, h.timer = threading.Lock(), FakeClassifier(probs), labels, CallTimes()
    return h


# ==================================================================== crop dataset with a reject label
def test_reject_crops_are_the_detectors_false_detections_in_the_same_split(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    det = register_fake_model(p, tmp_path, [A, B, C], "det")
    p.verification.model_cache = FakeCache(ghost_detector(p, A))
    with pytest.raises(VerificationError, match="detection model"):
        p.verification.build_crop_dataset(pid, vid, [A, B], reject_label=REJ)
    with pytest.raises(VerificationError, match="packet class"):
        p.verification.build_crop_dataset(pid, vid, [A, B], reject_label=C, detection_model_id=det["id"])
    ds = p.verification.build_crop_dataset(pid, vid, [A, B], reject_label=REJ, detection_model_id=det["id"])
    assert VS.labels_of(ds) == [A, B, REJ] and ds["class_map"][-1]["reject"] is True
    assert ds["counts"]["train"][REJ] == 6 and ds["counts"]["val"][REJ] == 6 and ds["counts"]["test"][REJ] == 6
    rej = [c for c in ds["crops"] if c["class_name"] == REJ]
    by_id = {it["id"]: it["split"] for it in v["images"]}
    assert all(c["source"] == "detector false detection" and c["split"] == by_id[c["image_id"]] for c in rej)
    # the annotated packets themselves never become reject crops (they overlap an annotation)
    assert all(c["box"] == [0.0, 0.0, 40.0, 12.0] for c in rej)
    _, rows = p.verification.manifest_for_training(ds["id"])
    assert {r["label"] for r in rows if r["id"] in {c["id"] for c in rej}} == {2}
    assert {r["split"] for r in rows} == {"train", "val"}                              # test never handed over


def test_reject_label_classifier_is_compatible_with_its_group_only(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    from vision_platform.adapters import get_adapter
    f = colour_onnx(tmp_path / "clf_rej", [A, B, REJ], [RED, BLUE, (128, 128, 128)])
    rec = p.specialists.register(f, "rej classifier", {"type": "test"}, adapter=VS.ADAPTER,
                                 extra={"purpose": VS.PURPOSE, "product_id": pid, "variant_id": vid,
                                        "class_map": p.verification.class_map(pid, vid, [A, B]), "reject_label": REJ,
                                        "preprocessing": get_adapter(VS.ADAPTER).preprocessing(f)})
    assert p.verification.classifier_problems(rec, pid, vid, [A, B], for_activation=False) == []
    no_rej = dict(rec, reject_label=None)                                  # the extra output must be declared
    assert any("class map" in x for x in p.verification.classifier_problems(no_rej, pid, vid, [A, B], False))


# ==================================================================== decision
def test_rejected_crop_is_flagged_or_suppressed_never_forced_into_a_packet_class():
    labels = ["A", "B", REJ]
    d = [{"class_name": "A", "conf": 0.7, "box": [0, 0, 10, 10]}]
    final, trace, n, err = handle(labels, [0.1, 0.1, 0.8]).apply(None, None, d)
    assert trace[0]["verification"] == VS.REJECTED and final[0]["identity_uncertain"] is True
    assert final[0]["class_name"] == "A" and final[0]["conf"] == 0.7            # box / existence unchanged
    final, trace, _, _ = handle(labels, [0.1, 0.1, 0.8], "suppress").apply(None, None, d)
    assert final[0]["conf"] == 0.0 and trace[0]["final_conf"] == 0.0 and trace[0]["verification"] == VS.REJECTED
    final, trace, _, _ = handle(labels, [0.9, 0.05, 0.05]).apply(None, None, d)  # a packet: normal decision
    assert trace[0]["verification"] == VS.VERIFIED and not final[0].get("identity_uncertain")
    final, trace, _, _ = handle(labels, [0.3, 0.2, 0.5]).apply(None, None, d)    # reject below min_classifier_conf
    assert trace[0]["verification"] != VS.REJECTED
    assert not VS.is_rejected({"A": 0.2, "B": 0.7, REJ: 0.65}, ["A", "B"], REJ, 0.6)   # a class still wins
    assert not VS.is_rejected({"A": 0.1, "B": 0.1}, ["A", "B"], None, 0.6)              # no reject label


def test_calibration_counts_flagged_false_detections_and_rejected_packets():
    s = [{"det": "A", "conf": 0.6, "truth": None, "probs": {"A": 0.1, "B": 0.1, REJ: 0.8}, "competitor": False},
         {"det": "A", "conf": 0.6, "truth": None, "probs": {"A": 0.7, "B": 0.1, REJ: 0.2}, "competitor": False},
         {"det": "A", "conf": 0.6, "truth": "A", "probs": {"A": 0.1, "B": 0.1, REJ: 0.8}, "competitor": False},
         {"det": "B", "conf": 0.6, "truth": "A", "probs": {"A": 0.9, "B": 0.05, REJ: 0.05}, "competitor": False}]
    r = VS.VerificationService.simulate(s, ["A", "B"], {"strategy": "group"}, F, REJ)
    assert r["false_detections"] == 2 and r["false_rejected"] == 1
    assert r["n"] == 2 and r["rejected_true"] == 1 and r["uncertain"] == 1 and r["corrected"] == 1 and r["wrong"] == 0
    plain = VS.VerificationService.simulate(s, ["A", "B"], {"strategy": "group"}, F)
    assert plain["false_rejected"] == 0 and plain["rejected_true"] == 0


# ==================================================================== diagnostics
def test_threshold_recommendation_only_from_validation():
    rows = [{"conf": t, "tp": tp, "fp": fp, "fn": 20 - tp, "precision": tp / (tp + fp), "recall": tp / 20,
             "f1": 2 * tp / (2 * tp + fp + 20 - tp), "operating_point": t == 0.4}
            for t, tp, fp in ((0.1, 16, 10), (0.25, 15, 2), (0.4, 8, 0))]
    sw = {"classes": {"P": rows}, "iou": 0.5}
    assert DG.threshold_recommendation(sw, ["test"])["available"] is False
    assert DG.threshold_recommendation(sw, ["val", "test"])["available"] is False
    rec = DG.threshold_recommendation(sw, ["val"])["classes"]["P"]
    assert rec["conf"] == 0.25 and rec["f1"] > rec["operating_f1"] and rec["sufficient"]
    few = DG.threshold_recommendation({"classes": {"P": [dict(r, tp=r["tp"] // 4, fn=1) for r in rows]}}, ["val"])
    assert few["classes"]["P"]["sufficient"] is False


def test_unit_weighted_recall_counts_each_capture_session_once():
    static = [{"image_id": f"s{i}", "session": "static", "detector_outcomes": [{"gt": "P", "outcome": "missed"}]}
              for i in range(40)]
    held = [{"image_id": f"h{i}", "session": f"hand{i}", "detector_outcomes": [{"gt": "P", "outcome": "correct"}]}
            for i in range(4)]
    r = DG.unit_weighted_recall(static + held)["P"]
    assert r["units"] == 5 and r["instances"] == 44
    assert r["frame_weighted_recall"] == round(4 / 44, 4) and r["unit_weighted_recall"] == 0.8


def test_box_convention_flags_a_unit_drawn_differently():
    ratios = {"P3": {"bag_session": [0.5, 0.55, 0.52, 0.5, 0.56], "s1": [0.95] * 6, "s2": [1.02] * 6},
              "P1": {"s1": [0.9] * 3}}
    r = DG.box_convention(ratios)
    assert [(s["class"], s["unit"]) for s in r["suspects"]] == [("P3", "bag_session")]
    assert "LARGER" in r["suspects"][0]["reading"] and r["suspects"][0]["other_units_median"] == 0.985


def test_evaluation_reports_background_false_detections_and_the_new_diagnostics(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    write_scenes(p, tmp_path, 3, "val", {"product_id": pid, "variant_id": vid, "group": "session_val"},
                 lambda i: [])                                                 # confirmed background-only images
    v = p.datasets.create_version(None, "with negatives", scope=(pid, vid))
    det = register_fake_model(p, tmp_path, [A, B, C], "det")
    p.evaluation.models = FakeCache(ghost_detector(p, A, conf=0.9))
    rep = p.evaluation.run(det["id"], {"type": "dataset_version", "version": v["version"], "splits": ["val"]},
                           include_videos=False)
    dg = rep["diagnostics"]
    ng = dg["negative_images"]
    assert ng["negative_images"] == 3 and ng["with_false_detection"] == 3 and ng["false_detections_per_class"] == {A: 3}
    assert dg["threshold_recommendation"]["available"] is True
    assert set(dg["unit_weighted_recall"]) == {A, B, C} and dg["unit_weighted_recall"][A]["units"] == 1
    assert dg["box_convention"]["suspects"] == []                              # detector boxes == annotations
    assert dg["localisation_tolerant"]["per_class"][B]["recall"] == 1.0
    test = p.evaluation.run(det["id"], {"type": "dataset_version", "version": v["version"], "splits": ["test"]},
                            include_videos=False)
    assert test["diagnostics"]["threshold_recommendation"]["available"] is False   # never tuned on test
    assert test["diagnostics"]["negative_images"]["note"]                           # none measured: said so


def test_crop_independence_is_not_verified_for_inferred_sessions(platform, tmp_path):
    """A planner-derived group (capture-time / video-name inference) is NOT a recorded session: the crop dataset must
    not report its independence as verified."""
    from vision_platform.storage import write_json
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    assert p.verification.build_crop_dataset(pid, vid, [A, B])["independence"]["verified"] is True   # recorded
    for i in ids["val"]:
        m = dict(p.datasets.get_meta(i), group_source="derived")
        write_json(p.datasets.root / "meta" / f"{i}.json", m)
        p.datasets._meta[i] = m
    ind = p.verification.build_crop_dataset(pid, vid, [A, B])["independence"]
    assert ind["verified"] is False and ind["crops_without_session"] == 12 and "not recorded" in ind["note"]


def test_a_leaky_crop_dataset_trains_only_as_an_experimental_classifier_that_can_never_be_approved(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    p.datasets.update_tags([ids["test"][0]], group="session_train")             # a session in train AND test
    p.datasets.create_version(None, "leak", scope=(pid, vid))
    ds = p.verification.build_crop_dataset(pid, vid, [A, B])
    assert ds["independence"]["session_leakage"]
    checks, _ = p.verification.preflight(ds["id"])
    assert not next(c for c in checks if c["check"] == "session independence")["ok"]       # production: refused
    checks, _ = p.verification.preflight(ds["id"], experimental=True)
    c = next(c for c in checks if c["check"] == "session independence")
    assert c["ok"] and c["message"].startswith("EXPERIMENTAL")
    from vision_platform.adapters import get_adapter
    f = colour_onnx(tmp_path / "clf_exp", [A, B], [RED, BLUE])
    rec = p.specialists.register(f, "exp classifier", {"type": "test"}, adapter=VS.ADAPTER,
                                 extra={"purpose": VS.PURPOSE, "product_id": pid, "variant_id": vid,
                                        "class_map": p.verification.class_map(pid, vid, [A, B]),
                                        "preprocessing": get_adapter(VS.ADAPTER).preprocessing(f),
                                        "experimental": {"reason": "shared sessions"}})
    with pytest.raises(VerificationError, match="EXPERIMENTAL"):
        p.verification.approve_classifier(rec["id"], "looks good", {"id": "x"})


def test_the_job_view_of_a_finished_classifier_job_shows_its_classifier(platform, tmp_path):
    """Regression: GET /api/training/jobs/<id> of a finished verifier job failed with 'unknown model' (its result is a
    specialist, not a detection model)."""
    from vision_platform.storage import new_id, write_json
    from vision_platform.web import create_app
    p = platform
    client = create_app(p, testing=True).test_client()
    f = colour_onnx(tmp_path / "clf_job", ["A", "B"], [RED, BLUE])
    from vision_platform.adapters import get_adapter
    rec = p.specialists.register(f, "job classifier", {"type": "test"}, adapter=VS.ADAPTER,
                                 extra={"purpose": VS.PURPOSE, "preprocessing": get_adapter(VS.ADAPTER).preprocessing(f)})
    jid = new_id("train")
    (p.training.dir / jid).mkdir(parents=True)
    write_json(p.training.dir / jid / "job.json", {"id": jid, "kind": "verifier", "status": "completed", "pid": None,
                                                    "name": "x", "result_model_id": rec["id"]})
    r = client.get(f"/api/training/jobs/{jid}").get_json()
    assert r["ok"] and r["data"]["result_model"]["id"] == rec["id"]
