"""Cycle logic per product workflow (services/cycle_state.py), driven by a scripted tracker at ~3 AI frames per second:

  hand_presentation (kW): every packet is shown in the hand, identified, put into the product and disappears ->
      counted once when its CONFIRMED presentation disappears; occlusions, tracker id changes, presented-not-placed,
      placed-before-confirmation, duplicates, wrong packets, fixed scene objects, next-cycle reset;
  standard (3.6 kW): P1-P5 stay visible, P6 is hidden after placement - unchanged behaviour.
"""
from types import SimpleNamespace

import pytest

from vision_platform.config import load_config
from vision_platform.engine import _ensure_path
from vision_platform.services.catalog import CatalogError, validate_cycle_rules
from vision_platform.services.cycle_state import (CycleState, HIDDEN, PLACED_HIDDEN, VISIBLE)

_ensure_path(load_config())
import packet_vision.products as products  # noqa: E402

NAMES = list(products.CLASS_NAMES[:6])          # six engine class names stand in for P1..P6
DT = 0.33                                        # one AI frame


def rules(**kw):
    return validate_cycle_rules({"workflow": "hand_presentation", **kw})


def place(mode=HIDDEN, classes=NAMES):
    return {c: {"mode": mode, "min_conf": 0.6, "min_frames": 2} for c in classes}


class Sim:
    """Scripted tracker: objects appear / move / vanish; the engine's lock comes after 2 confident frames."""

    def __init__(self, cycle_rules, placement=None, expected=None):
        self.st = CycleState(expected or {c: 1 for c in NAMES}, placement or place(), 5, cycle_rules=cycle_rules)
        self.t, self.objs, self.cycle = 0.0, {}, 1
        self.pipe = SimpleNamespace(cycle=SimpleNamespace(cycle_id=1), tracker=SimpleNamespace(
            objects=self.objs, dropped_ids=[], covisible_frames=lambda a, b: 0))

    def frame(self, visible):
        """visible: {track id: (class index, conf, box)} for this AI frame."""
        self.t = round(self.t + DT, 3)
        for oid, (k, conf, box) in visible.items():
            o = self.objs.get(oid)
            if o is None:
                o = self.objs[oid] = SimpleNamespace(id=oid, status="TENTATIVE", locked_cls=None, locked_conf=0.0,
                                                    n=0, leading=None)
            o.n += conf >= 0.6
            o.last_seen, o.last_cls, o.last_conf, o.box = self.t, k, conf, box
            if o.n >= 2:
                o.status, o.locked_cls, o.locked_conf = "LOCKED", k, conf
            o.leading = (lambda k=k, c=conf: (k, 1.0, c))
        self.st.observe(self.pipe, self.t)

    def run(self, seconds, visible=None):
        for _ in range(max(1, round(seconds / DT))):
            self.frame(visible or {})

    def present(self, oid, k, seconds=3.0, box=(800, 400, 1100, 700), conf=0.85):
        self.run(seconds, {oid: (k, conf, list(box))})

    def next_cycle(self):
        self.cycle += 1
        self.pipe.cycle.cycle_id = self.cycle
        self.objs.clear()

    def verdict(self):
        return self.st.verdict(self.pipe, False, final=True)


def all_six(sim, start=1):
    for i in range(6):
        sim.present(start + i, i)
        sim.run(1.5)                                         # put into the product: out of view


def test_six_packets_presented_and_placed_pass_each_counted_once():
    s = Sim(rules())
    s.run(1.0)                                               # empty carton
    all_six(s)
    v = s.verdict()
    assert v["result"] == "PASS" and v["detected"] == {c: 1 for c in NAMES}
    assert all(p["presentation_state"] == PLACED_HIDDEN for p in v["placements"])
    assert all(p["placed_at"] is not None for p in v["placements"])


def test_empty_carton_and_hand_only_count_nothing():
    s = Sim(rules())
    s.run(4.0)                                               # empty carton: no detection
    s.frame({9: (0, 0.3, [100, 100, 300, 300])})            # one weak flicker on the hand
    s.run(2.0)
    v = s.verdict()
    assert v["result"] != "PASS" and v["detected"] == {} and set(v["missing"]) == set(NAMES)
    assert not any(c.startswith("UNCONFIRMED") for c in v["reason_codes"])    # a flicker is not a placement


def test_packet_held_still_is_counted_once_when_it_leaves():
    s = Sim(rules())
    s.present(1, 0, seconds=8.0)                             # held still for 8 s
    s.run(2.0)
    v = Sim.verdict(s)
    assert v["detected"] == {NAMES[0]: 1}


def test_occlusion_and_tracker_id_change_never_make_two_packets():
    s = Sim(rules())
    box = [800, 400, 1100, 700]
    s.present(1, 0, 2.0, box)
    s.run(1.5)                                               # hidden by the hand > hide_after_s: placed ...
    s.present(1, 0, 1.0, box)                                # ... but the same track returns at the same place
    s.run(0.4)
    s.present(2, 0, 1.0, [810, 410, 1110, 710])              # tracker gives it a NEW id at the same place
    s.run(2.0)                                               # now really put away
    v = s.verdict()
    assert v["detected"] == {NAMES[0]: 1}
    assert any(p.get("continues") == 1 and p.get("merged_into") == 1 for p in v["placements"])   # track 2 = same packet


def test_next_packet_at_the_same_spot_with_the_same_tracker_id_is_another_packet():
    """Seen in the kW production video: the tracker kept one id for P5 and the P4 shown at the same spot 3 s later."""
    s = Sim(rules(), expected={NAMES[4]: 1, NAMES[3]: 1})
    s.present(1, 4)                                          # P5, confirmed
    s.run(3.0)                                               # placed
    s.present(1, 3)                                          # SAME track id, same spot: P4
    s.run(1.5)
    v = s.verdict()
    assert v["result"] == "PASS" and v["detected"] == {NAMES[4]: 1, NAMES[3]: 1}


def test_duplicate_packet_presented_twice_is_a_duplicate():
    s = Sim(rules())
    all_six(s)
    s.present(20, 2)                                         # a second P3 is presented and placed
    s.run(1.5)
    v = s.verdict()
    assert v["result"] == "FAIL" and v["detected"][NAMES[2]] == 2 and any("DUPLICATE" in c for c in v["reason_codes"])


def test_wrong_packet_presented_leaves_the_expected_one_missing():
    s = Sim(rules(), expected={c: 1 for c in NAMES[:5]})     # recipe without the 6th class
    for i in range(4):
        s.present(1 + i, i)
        s.run(1.5)
    s.present(9, 5)                                          # wrong packet instead of the 5th
    s.run(1.5)
    v = s.verdict()
    assert v["result"] == "FAIL" and NAMES[4] in v["missing"]


def test_presented_but_not_placed_is_not_counted():
    s = Sim(rules())
    for i in range(5):
        s.present(1 + i, i)
        s.run(1.5)
    s.present(6, 5, 2.0)                                     # P6 shown, still in view when the cycle ends
    v = s.verdict()
    assert v["result"] != "PASS" and NAMES[5] not in v["detected"]
    assert any(c.startswith("NOT_PLACED") for c in v["reason_codes"])


def test_placed_before_identity_confirmed_never_passes():
    s = Sim(rules())
    for i in range(5):
        s.present(1 + i, i)
        s.run(1.5)
    box = [800, 400, 1100, 700]
    for conf in (0.7, 0.5, 0.5):                             # clearly a packet, but only ONE confident frame:
        s.frame({6: (5, conf, box)})                         # never locked / confirmed ...
    s.run(2.0)                                               # ... and gone into the product
    v = s.verdict()
    assert v["result"] != "PASS" and any(c.startswith("UNCONFIRMED_PLACEMENT") for c in v["reason_codes"])


def test_partly_occluded_packet_without_confirmation_is_uncertain_not_counted():
    s = Sim(rules())
    s.run(1.0, {1: (0, 0.45, [800, 400, 1100, 700])})        # mostly covered: weak, never confirmed
    s.run(2.0)
    v = s.verdict()
    assert NAMES[0] not in v["detected"] and v["result"] != "PASS"


def test_fixed_scene_object_is_never_counted():
    s = Sim(rules(), expected={NAMES[2]: 1})
    s.present(1, 2, seconds=25.0, box=[290, 10, 400, 170])   # e.g. a carton-flap corner taken for a packet
    s.run(2.0)                                               # covered when the carton is closed
    v = s.verdict()
    assert v["detected"] == {} and v["result"] != "PASS" and any("NOT_A_PRESENTATION" in c for c in v["reason_codes"])


def test_next_cycle_starts_from_nothing():
    s = Sim(rules())
    all_six(s)
    assert s.verdict()["result"] == "PASS"
    s.next_cycle()
    s.run(1.0)
    v = s.verdict()
    assert v["detected"] == {} and v["result"] != "PASS"


def test_standard_workflow_visible_p1_p5_and_hidden_p6_unchanged():
    """3.6 kW: P1-P5 stay visible on the inverter, P6 is confirmed then hidden - PASS, P6 kept after it vanished."""
    pl = {**place(VISIBLE, NAMES[:5]), **place(HIDDEN, NAMES[5:])}
    s = Sim(None, placement=pl)
    s.present(6, 5, 2.0, [100, 100, 400, 300])               # P6 confirmed, then hidden
    s.run(1.0)
    vis = {i + 1: (i, 0.85, [500 + 150 * i, 400, 640 + 150 * i, 520]) for i in range(5)}
    s.run(3.0, vis)                                          # P1-P5 placed and visible
    v = s.verdict()
    assert v["result"] == "PASS" and v["detected"] == {c: 1 for c in NAMES}
    assert "presentation_state" not in v["placements"][0] and "workflow" not in v["cycle_flags"]


def test_workflow_settings_are_validated():
    assert validate_cycle_rules({})["workflow"] == "standard"
    for bad in ({"workflow": "magic"}, {"workflow": "hand_presentation", "hide_after_s": 0.0},
                {"hide_after_s": 5, "continuation_s": 1}):
        with pytest.raises(CatalogError):
            validate_cycle_rules(bad)
