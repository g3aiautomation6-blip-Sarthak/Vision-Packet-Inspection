"""Products added later get "seen" detection (what the model confirms in view is counted); the frozen product keeps
placement detection with exactly its settings.

Run:  python -m pytest tests/test_inspection_engine_new_products.py -q
"""
import json
from pathlib import Path

from vision_platform.config import load_config
from vision_platform.inspection_engine.config import engine_config, engine_for_variant
from vision_platform.inspection_engine.contracts import Det
from vision_platform.inspection_engine.engine import InspectionEngine

A, B = "A_new", "B_new"
SEEN = {"placement": {"mode": "seen", "infer_hidden_placement": False}, "identity": {"window": 10, "min_votes": 5, "min_share": 0.7}}
FROZEN_FILE = Path(__file__).parent / "data" / "frozen_3_6kw_engine_settings.json"


def engine(tmp_path, required, placement_mode=True):
    cfg = engine_config({"inspection_engine": {**(SEEN if placement_mode else {}), "release": {"automatic_pass": True}}})
    e = InspectionEngine(cfg, "p", "v", {"revision": 1, "required": required, "fail_on_unexpected": True, "min_confidence": 0.5},
                         tmp_path / "s", auto_complete_s=None)
    e.start(0.0)
    return e


def run(e, t, frames, *packets):
    """frames frames at 10 fps; each packet (class, x at the first frame, x step per frame, conf)."""
    for i in range(frames):
        dets = [Det((x + dx * i, 300.0, x + dx * i + 120, 420.0), c, conf) for c, x, dx, conf in packets]
        e.process_detections(dets, t + i * 0.1, (1920, 1080))
    return t + frames * 0.1


def result(e, t):
    return e.finish(t)["cycle"]


def test_a_moving_packet_counts_without_ever_being_still(tmp_path):
    e = engine(tmp_path, {A: 1})
    t = run(e, 0.0, 10, (A, 100, 60, 0.9))
    assert e.snapshot()["cycle"]["counts"] == {A: 1}
    assert result(e, t)["result"] == "PASS"


def test_placement_mode_still_needs_the_packet_to_be_still(tmp_path):
    e = engine(tmp_path, {A: 1}, placement_mode=False)
    t = run(e, 0.0, 10, (A, 100, 60, 0.9))
    assert e.snapshot()["cycle"]["counts"].get(A, 0) == 0
    assert result(e, t)["result"] == "FAIL"


def test_same_packet_back_in_view_elsewhere_is_no_duplicate(tmp_path):
    e = engine(tmp_path, {A: 1})
    t = run(e, 0.0, 10, (A, 100, 0, 0.9))
    t = run(e, t, 40)                                     # out of view long enough to lose its track
    t = run(e, t, 40, (A, 1500, 0, 0.9))
    c = result(e, t)
    assert c["counts"] == {A: 1} and not c["duplicates"] and c["result"] == "PASS"


def test_two_packets_seen_together_are_a_duplicate(tmp_path):
    e = engine(tmp_path, {A: 1})
    t = run(e, 0.0, 50, (A, 100, 0, 0.9), (A, 1200, 0, 0.9))
    c = result(e, t)
    assert c["duplicates"] == [A] and c["result"] == "FAIL"


def test_quantity_two_may_come_one_after_the_other(tmp_path):
    e = engine(tmp_path, {A: 2})
    t = run(e, 0.0, 10, (A, 100, 0, 0.9))
    t = run(e, t, 120)                                    # the first went into the box, out of view
    t = run(e, t, 10, (A, 800, 0, 0.9))
    c = result(e, t)
    assert c["counts"] == {A: 2} and c["result"] == "PASS"


def test_a_fleeting_box_is_not_counted(tmp_path):
    e = engine(tmp_path, {A: 1, B: 1})
    t = run(e, 0.0, 3, (B, 900, 0, 0.9))
    t = run(e, t, 30)
    t = run(e, t, 10, (A, 100, 0, 0.9))
    c = result(e, t)
    assert c["counts"] == {A: 1} and c["missing"] == {B: 1} and c["result"] == "FAIL"


def test_uncertain_never_passes(tmp_path):
    e = engine(tmp_path, {A: 1})
    t = run(e, 0.0, 60, (A, 100, 0, 0.4))                 # seen for 6 s, always below the recipe's confidence
    c = result(e, t)
    assert not c["counts"].get(A) and c["result"] == "FAIL"


def test_an_unrequired_packet_seen_fails(tmp_path):
    e = engine(tmp_path, {A: 1})
    t = run(e, 0.0, 50, (A, 100, 0, 0.9), (B, 1200, 0, 0.9))
    c = result(e, t)
    assert c["unexpected"] == [B] and c["result"] == "FAIL"


def test_split_evidence_settled_under_a_new_track_clears_its_warning(tmp_path):
    e = engine(tmp_path, {A: 1, B: 1})
    t = 0.0
    for i in range(50):                                   # the same packet read A / B for 5 s: reported unresolved
        e.process_detections([Det((100.0, 300.0, 220.0, 420.0), B if i % 2 else A, 0.9)], t + i * 0.1, (1920, 1080))
    t += 5.0
    assert [u for u in e.snapshot()["cycle"]["unknown"]]
    t = run(e, t, 25)                                     # covered long enough to lose its track
    t = run(e, t, 10, (A, 100, 0, 0.9))                   # the same spot under a new track
    t = run(e, t, 20, (A, 100, 0, 0.9), (B, 1200, 0, 0.9))   # the other packet settles it
    c = result(e, t)
    assert c["counts"] == {A: 1, B: 1} and not c["unknown"] and c["result"] == "PASS"


def test_new_products_get_seen_detection_and_listed_ones_keep_theirs():
    cfg = {"inspection_engine": {"default_engine": "v2", "variants": {"old/std": "legacy", "own/std": "v2"},
                                 "new_product_settings": SEEN, "variant_settings": {"tuned/std": {"auto_complete_s": 1.0}}}}
    assert engine_for_variant(cfg, "new", "std") == "v2" and engine_for_variant(cfg, "old", "std") == "legacy"
    assert engine_config(cfg, variant="new/std")["placement"]["mode"] == "seen"
    for v in ("old/std", "own/std", "tuned/std"):
        assert engine_config(cfg, variant=v)["placement"]["mode"] == "placed"
    assert engine_for_variant({}, "new", "std") == "legacy"          # no configuration: nothing changes silently


def test_real_config_routes_each_product():
    cfg = load_config()
    assert engine_for_variant(cfg, "3_6kw", "standard") == "v2"
    assert engine_for_variant(cfg, "kw", "standard") == "legacy"
    assert engine_for_variant(cfg, "added_later", "standard") == "v2"
    new = engine_config(cfg, variant="added_later/standard")
    assert new["placement"]["mode"] == "seen" and not new["size_checks"]
    assert new["recognition"]["lookalike_classifier"]["mode"] == "disabled" and not new["recognition"]["no_identity_in_hand"]


def test_frozen_product_settings_unchanged():
    """3.6 kW detection is frozen by the customer (2026-11-03): change this file only on their request."""
    now = json.loads(json.dumps(engine_config(load_config(), variant="3_6kw/standard")))
    for k in ("variants", "variant_settings", "default_engine", "new_product_settings"):
        now.pop(k)
    now.pop("profiles", None)          # model + classifier choices (inspection page dropdown), not detection settings
    now.pop("box", None)               # cycle-to-cycle flow (2026-11-27: automatic next cycle on request), not detection
    frozen = json.loads(FROZEN_FILE.read_text(encoding="utf-8"))
    frozen.pop("box", None)
    assert now == frozen


def test_added_product_runs_seen_detection_through_the_live_session(tmp_path):
    """A product in neither `variants` nor `variant_settings`: the real session, stand-in model, moving packets."""
    import time
    import types

    import numpy as np

    from vision_platform.inspection_engine.live_session import LiveSessionV2

    class Model:
        names, cfg = [A, B], {"imgsz": 640}
        x = 100

        def predict(self, frame, conf, iou=0.5, agnostic=True):
            self.x += 15                                  # both packets keep moving, never still
            return [{"box": [self.x, 100, self.x + 120, 220], "class_name": A, "conf": 0.9},
                    {"box": [self.x, 500, self.x + 120, 620], "class_name": B, "conf": 0.9}]

    svc = types.SimpleNamespace(
        cfg={"inspection_engine": {"default_engine": "v2", "new_product_settings": SEEN, "release": {"automatic_pass": True}}},
        ws=types.SimpleNamespace(root=tmp_path / "ws", audit=lambda *a, **k: None),
        models=types.SimpleNamespace(get=lambda mid: Model()), config_fingerprint=lambda st: "fp")
    assert engine_for_variant(svc.cfg, "added", "std") == "v2"
    s = LiveSessionV2(svc, {"product": {"id": "added", "name": "Added"}, "variant": {"id": "std", "name": "Std"},
                            "revision": {"revision": 1, "rules": {"min_confidence": 0.5, "fail_on_unexpected": True, "auto_finish_s": 0.2}},
                            "model": {"id": "m", "name": "m", "version": 1, "md5": "x"}, "expected": {A: 1, B: 1}, "selection": {}})
    try:
        assert not s.blockers and s.specialist_health["mode"] == "disabled" and s.ecfg["placement"]["mode"] == "seen"
        s.start_inspection()
        frame = np.zeros((720, 1280, 3), np.uint8)
        end = time.time() + 5
        while time.time() < end and not s.snapshot()["platform"]["result"]:
            s.submit(frame)
            time.sleep(0.02)
        cycle = s.snapshot()["engine_v2"]["cycle"]
        assert cycle["result"] == "PASS" and cycle["counts"] == {A: 1, B: 1}
    finally:
        s.close()
