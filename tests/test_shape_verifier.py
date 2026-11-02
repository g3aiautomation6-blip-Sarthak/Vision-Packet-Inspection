"""OpenCV shape verification (services/shape_verifier.py) and its fusion inside the product identity verifier:
feature extraction on synthetic packets with known geometry, invalid crops, the single-feature guards, decision
fusion, configuration validation, and the verifier handle end to end (classifier stub + real shape check)."""
import json
import math

import cv2
import numpy as np
import pytest

from vision_platform.services import shape_verifier as sv
from vision_platform.services.cycle_state import identity_gate
from vision_platform.services.verification import UNCERTAIN, VERIFIED, ProductVerifierHandle


def scene(kind, angle=0.0, size=(480, 640), seed=0):
    """Light background, a skin-coloured 'hand', a black packet: 'bar' (long body) or 'pair' (compact body + ring)."""
    rng = np.random.default_rng(seed)
    img = np.full((*size, 3), 205, np.uint8)
    img = np.clip(img.astype(int) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    cv2.ellipse(img, (320, 300), (200, 120), 0, 0, 360, (95, 130, 185), -1)          # hand (BGR, saturated skin)
    c = (320, 240)
    if kind == "bar":
        pts = cv2.boxPoints((c, (220, 60), angle)).astype(np.int32)
        cv2.fillPoly(img, [pts], (25, 25, 28))
        for k in range(-90, 100, 20):                                               # ribs (texture)
            dx, dy = k * math.cos(math.radians(angle)), k * math.sin(math.radians(angle))
            cv2.circle(img, (int(c[0] + dx), int(c[1] + dy)), 4, (60, 60, 62), -1)
    else:
        pts = cv2.boxPoints(((290, 240), (110, 75), angle)).astype(np.int32)
        cv2.fillPoly(img, [pts], (25, 25, 28))
        cv2.circle(img, (400, 240), 32, (25, 25, 28), -1)
        cv2.circle(img, (400, 240), 13, (205, 205, 205), -1)                         # separate nut / ring
    return cv2.GaussianBlur(img, (3, 3), 0)


BOX = [160, 150, 480, 330]


def test_features_of_known_shapes_and_rotation_invariance():
    bar = sv.measure(scene("bar"), BOX)
    pair = sv.measure(scene("pair"), BOX)
    assert bar["status"] == pair["status"] == sv.VALID
    fb, fp = bar["features"], pair["features"]
    assert abs(fb["elongation"] - math.log(220 / 60)) < 0.25                        # measured, not the box's aspect
    assert fb["parts"] == 1 and fp["parts"] == 2 and fp["parts_share"] > 0.15
    assert fb["elongation"] > fp["elongation"]
    rot = sv.measure(scene("bar", angle=35), [130, 110, 510, 370])["features"]      # rotated packet, larger box
    assert abs(rot["elongation"] - fb["elongation"]) < 0.25
    assert abs(rot["solidity"] - fb["solidity"]) < 0.1
    # the hand is not part of the dark object (dark AND near-neutral)
    assert fb["body_size"] < 0.6


def test_invalid_crops_are_reported_not_measured():
    img = scene("bar")
    for box, why in (([10, 10, 20, 20], "smaller"), ([700, 10, 800, 50], "outside"), ([5, 5, 5, 40], "empty")):
        m = sv.measure(img, box)
        assert m["status"] == sv.INVALID_CROP and why in " ".join(m["reasons"])
    blank = np.full((480, 640, 3), 200, np.uint8)
    assert "blank" in " ".join(sv.measure(blank, BOX)["reasons"])
    blurred = cv2.GaussianBlur(scene("bar"), (61, 61), 30)
    assert sv.measure(blurred, BOX)["status"] == sv.INVALID_CROP
    assert sv.measure(None, BOX)["reasons"] == ["source image unreadable"]


def _profile(tmp_path=None):
    samples = []
    for i in range(14):
        for kind, cls in (("bar", "A"), ("pair", "B")):
            m = sv.measure(scene(kind, angle=(i * 13) % 50 - 25, seed=i), [130, 110, 510, 370])
            assert m["status"] == sv.VALID
            samples.append({"class_name": cls, "features": m["features"]})
    prof = sv.build_profile(samples, ["A", "B"], "synthetic", {"split": "train"})
    if tmp_path is not None:
        (tmp_path / "synthetic.json").write_text(json.dumps(prof), encoding="utf-8")
    return prof


def test_profile_supports_and_contradicts_with_robust_guards():
    prof = _profile()
    v = sv.ShapeVerifier(prof, veto_below=0.1)
    bar = sv.measure(scene("bar", angle=10, seed=99), [130, 110, 510, 370])
    assert v.evaluate(bar, "A")["status"] == sv.SUPPORTS
    r = v.evaluate(bar, "B")
    assert r["status"] == sv.CONTRADICTS and r["looks_like"] == "A" and "also without" in r["reasons"][0]
    assert v.evaluate(bar, "C")["status"] == sv.INCONCLUSIVE                        # not in the profile
    # ONE feature at the other class's value cannot contradict an otherwise consistent crop
    one = {**bar, "features": {**bar["features"], "parts": prof["stats"]["B"]["parts"]["median"] + 3}}
    assert v.evaluate(one, "A")["status"] != sv.CONTRADICTS
    # colour alone decides nothing: red is weight 0 by default, a red patch leaves the probabilities unchanged
    red = {**bar, "features": {**bar["features"], "red_share": 0.5}}
    assert v.evaluate(red, "A")["probs"] == v.evaluate(bar, "A")["probs"]
    # too few geometric measurements -> no verdict
    sparse = {**bar, "features": {k: (x if k in ("elongation", "solidity") else None) for k, x in bar["features"].items()}}
    assert v.evaluate(sparse, "B")["status"] == sv.INCONCLUSIVE
    with pytest.raises(sv.ShapeProfileError):
        sv.build_profile([{"class_name": "A", "features": bar["features"]}], ["A"], "x", {})


def test_fusion_only_confirms_or_withdraws():
    sup = {"status": sv.SUPPORTS, "reasons": ["ok"]}
    assert sv.fuse("VERIFIED", "A", sup) == ("CONFIRMED_A", "shape supports - ok")
    assert sv.fuse("KEPT", "A", sup, labels={"A": "P-A"})[0] == "CONFIRMED_P-A"
    assert sv.fuse("UNCERTAIN", "A", sup)[0] == "UNCERTAIN"                          # shape never creates identity
    assert sv.fuse("VERIFIED", "A", {"status": sv.CONTRADICTS, "reasons": ["looks like B"]})[0] == "UNCERTAIN"
    assert sv.fuse("VERIFIED", "A", {"status": sv.INVALID_CROP, "reasons": ["blurred"]})[0] == sv.INVALID_CROP
    inc = {"status": sv.INCONCLUSIVE, "reasons": ["?"]}
    assert sv.fuse("VERIFIED", "A", inc)[0] == "CONFIRMED_A"
    assert sv.fuse("VERIFIED", "A", inc, require_support=True)[0] == "UNCERTAIN"


def test_config_validation():
    assert sv.normalize_config(None, ["A"]) == {"enabled": False}
    ok = sv.normalize_config({"enabled": True, "profile": "p1", "veto_below": 0.05}, ["A"])
    assert ok["veto_below"] == 0.05 and ok["min_valid_features"] == 6 and not ok["require_support"]
    for bad in ({"profile": "../x"}, {"profile": ""}, {"profile": "p", "veto_below": 0.9},
                {"profile": "p", "min_valid_features": 1}):
        with pytest.raises(sv.ShapeProfileError):
            sv.normalize_config({"enabled": True, **bad}, ["A"])


class StubClassifier:
    """Classifier stand-in: always 'A' with high confidence (the shape check must be able to withdraw it)."""
    names = ["A", "B"]

    def classify_crops(self, img, boxes):
        return [np.array([0.97, 0.03]) for _ in boxes]


def _handle(tmp_path, shape, cfg=None):
    version = {"version": 1, "groups": [{"classes": ["A", "B"]}], "routing": {"strategy": "group"},
               "fusion": {"w_det": 1.0, "w_spec": 2.0, "min_identity_conf": 0.5, "min_classifier_conf": 0.5},
               "shape": shape}
    h = ProductVerifierHandle(cfg or {"inference": {}, "verification": {}}, version,
                              {"adapter": "none", "name": "stub", "id": "stub"}, tmp_path / "none.onnx", tmp_path)
    h.predictor, h.labels = StubClassifier(), ["A", "B"]
    return h


def test_verifier_handle_shape_vote_end_to_end(tmp_path):
    _profile(tmp_path)
    shape = {"enabled": True, "profile": "synthetic", "veto_below": 0.1, "min_valid_features": 6}
    h = _handle(tmp_path, shape)
    assert h.shape is not None and h.shape_error is None and "on" in h.shape_status
    det = [{"class_name": "A", "conf": 0.9, "box": [130, 110, 510, 370]}]
    final, trace, n, err = h.apply(None, scene("bar", seed=7), det)                   # classifier A, shape A
    assert final[0]["verification"] == VERIFIED and trace[0]["shape"]["outcome"] == "CONFIRMED_A"
    final, trace, n, err = h.apply(None, scene("pair", seed=7), det)                  # classifier A, shape B
    assert trace[0]["verification"] == UNCERTAIN and final[0]["identity_uncertain"]
    assert final[0]["class_name"] == "A" and final[0]["conf"] == 0.9               # box / existence untouched
    assert "OpenCV shape disagrees" in trace[0]["verify_reason"]
    final, trace, _, _ = h.apply(None, np.full((480, 640, 3), 200, np.uint8), det)   # nothing to measure
    assert trace[0]["shape"]["outcome"] == sv.INVALID_CROP and trace[0]["verification"] == UNCERTAIN
    # the shape check off (per product, or by the platform master switch): the classifier result stands
    for h2 in (_handle(tmp_path, {"enabled": False}),
               _handle(tmp_path, shape, {"inference": {}, "verification": {"shape_verification": False}})):
        assert h2.shape is None and h2.apply(None, scene("pair", seed=7), det)[0][0]["verification"] == VERIFIED
    # configured but missing profile: reported (the service then blocks the configuration), never silently skipped
    h3 = _handle(tmp_path, {**shape, "profile": "missing"})
    assert h3.shape is None and "not found" in h3.shape_error


def test_a_track_only_shape_uncertain_is_never_counted():
    """Cycle side: a track whose every judged detection the shape check withdrew (UNCERTAIN) is not placed; one
    verified detection among them is (the existing temporal identity rules decide the rest)."""
    assert identity_gate({"identity": {"UNCERTAIN": 6}}) == (False, "UNCERTAIN")
    assert identity_gate({"identity": {"UNCERTAIN": 4, "VERIFIED": 2}}) == (True, None)
    assert identity_gate({"identity": {}}) == (True, None)                          # no verifier: unchanged
