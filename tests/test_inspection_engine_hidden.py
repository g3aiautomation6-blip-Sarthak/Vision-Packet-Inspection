"""Hidden placement inference + re-placement of a counted packet (inspection engine v2).

Real case (kw_test_videos/test-2.mp4): P1 slid into the top slot is never visible to the detector there; P5 counted
while held still in the palm was put into the top slot 5.5 s later (one physical packet, two tracks).
Run:  python -m pytest tests/test_inspection_engine_hidden.py -q
"""
from test_inspection_engine import Det, closed, make, packet, run, waving

HIDDEN = {"placement": {"stable_s": 0.8, "unresolved_after_s": 4.0, "reassociate_s": 3.0,
                        "infer_hidden_placement": True, "hidden_confirm_s": 2.0}}


def to_edge(cls, t_in, t_out, size=150, conf=0.9):
    """Carried out of the view: moves from the centre to the left frame edge, gone at t_out."""
    def at(t):
        if t < t_in or t >= t_out:
            return None
        cx = 900 - (900 - 40) * (t - t_in) / (t_out - t_in)
        return Det((cx - size / 2, 500 - size / 2, cx + size / 2, 500 + size / 2), cls, conf)
    return at


def test_confirmed_packet_vanishing_inside_the_box_is_inferred_placed(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    run(e, [waving("P1_3.6kw", 0.5, 3.0)], 8)
    s = closed(e, 8.5)
    assert s["cycle"]["counts"] == {"P1_3.6kw": 1} and s["cycle"]["result"] == "PASS"
    ev = [x for x in e.store.events() if x["type"] == "packet.transfer_confirmed"]
    assert len(ev) == 1 and ev[0]["data"]["inferred"]
    assert "hidden placement" in s["cycle"]["reason"]


def test_hidden_inference_is_off_by_default(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1})
    e.start(0.0)
    run(e, [waving("P1_3.6kw", 0.5, 3.0)], 8)
    assert closed(e, 8.5)["cycle"]["result"] == "FAIL"


def test_packet_carried_out_at_the_frame_edge_is_not_inferred(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    run(e, [to_edge("P1_3.6kw", 0.5, 3.0)], 8)
    s = closed(e, 8.5)
    assert s["cycle"]["counts"] == {} and s["cycle"]["result"] == "FAIL"


def test_lookalike_is_never_inferred_from_the_hand(tmp_path):
    e = make(tmp_path, required={"P2_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    run(e, [waving("P2_3.6kw", 0.5, 3.0)], 8)
    assert closed(e, 8.5)["cycle"]["counts"] == {}


def test_lost_then_seen_again_is_not_a_hidden_placement(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    run(e, [waving("P1_3.6kw", 0.5, 3.0), to_edge("P1_3.6kw", 4.0, 6.0)], 10)   # back in view 1 s later, carried out
    assert closed(e, 10.5)["cycle"]["counts"] == {}


def test_counted_packet_replaced_elsewhere_is_one_packet(tmp_path):
    """Counted where it was held, then (5 s later) put 450 px away: same physical packet, no duplicate."""
    over = {"placement": {**HIDDEN["placement"], "reassociate_s": 8.0}}
    e = make(tmp_path, required={"P5_3.6kw": 1}, over=over)
    e.start(0.0)
    run(e, [packet("P5_3.6kw", 0.5, 1.5, t_hide=4.0, y=600, size=400),
            packet("P5_3.6kw", 8.5, 9.0, y=150, size=400)], 14)
    s = closed(e, 14.5)
    assert s["cycle"]["duplicates"] == [] and s["cycle"]["result"] == "PASS", s["cycle"]


def test_relabelled_object_is_not_a_hidden_placement(tmp_path):
    """test-1: the detector called P3-in-hand 'P1' for a while; the P1 track ended because the P3 track took the
    same object - nothing vanished, so no P1 may be inferred."""
    e = make(tmp_path, required={"P1_3.6kw": 1, "P3_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    p1 = waving("P1_3.6kw", 0.5, 3.0)
    p3_same_spot = lambda t: (p1(2.9) and Det(p1(2.9).box, "P3_3.6kw", 0.9)) if 3.0 <= t < 7.0 else None
    run(e, [p1, p3_same_spot], 10)
    assert "P1_3.6kw" not in closed(e, 10.5)["cycle"]["counts"]


def test_other_packet_passing_later_does_not_cancel_hidden_placement(tmp_path):
    """Live (WebRTC) test-2: P1 vanished into the top slot; 1.5 s later the operator's hand with P5 passed over the
    same spot - P1 is still hidden there (only an immediate relabel or P1 itself re-appearing cancels)."""
    e = make(tmp_path, required={"P1_3.6kw": 1, "P5_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    p1 = waving("P1_3.6kw", 0.5, 3.0)
    spot = p1(2.9).box
    p5_over = lambda t: Det(spot, "P5_3.6kw", 0.9) if 4.5 <= t < 5.5 else None   # lost ~4.5 (occlusion 1.5 s)
    run(e, [p1, p5_over], 9)
    assert closed(e, 9.5)["cycle"]["counts"].get("P1_3.6kw") == 1


# ------------------------------------------------------------------ physical packets (live: label flips on one spot)
SIX = {f"P{i}_3.6kw": 1 for i in range(1, 7)}


def still(labels, x, y, t0, t1=None, size=150, conf=0.7):
    """A packet lying still at (x, y); its label cycles through `labels` frame by frame (detector flicker)."""
    def at(t):
        if t < t0 or (t1 is not None and t >= t1):
            return None
        return Det((x - size / 2, y - size / 2, x + size / 2, y + size / 2), labels[int(round(t * 10)) % len(labels)], conf)
    return at


def test_label_flips_on_one_spot_are_one_packet_not_duplicates(tmp_path):
    """5bb51a47: one packet read P1 / P2 / P3 while lying still was counted three times."""
    e = make(tmp_path, required=SIX, over=HIDDEN)
    e.start(0.0)
    pk = [still(["P1_3.6kw"], 300, 200, 0.5), still(["P2_3.6kw"], 800, 200, 0.5), still(["P4_3.6kw"], 1300, 200, 0.5),
          still(["P5_3.6kw"], 300, 700, 0.5), still(["P6_3.6kw"], 800, 700, 0.5),
          still(["P1_3.6kw", "P2_3.6kw", "P3_3.6kw"], 1300, 700, 0.5)]
    s = run(e, pk, 6)
    assert s["cycle"]["duplicates"] == [] and s["cycle"]["counts"] == SIX, s["cycle"]
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["corrections"] >= 0


def test_auto_correction_moves_the_count_when_the_label_settles(tmp_path):
    """Read P1 first (counted), then its real identity: the count moves, no duplicate."""
    e = make(tmp_path, required={"P1_3.6kw": 1, "P3_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    first = lambda t: Det((225, 125, 375, 275), "P1_3.6kw" if t < 2.5 else "P3_3.6kw", 0.7) if t >= 0.5 else None
    s = run(e, [first], 2.4)
    assert s["cycle"]["counts"] == {"P1_3.6kw": 1}
    s = run(e, [first], 8, t0=2.5)
    assert s["cycle"]["counts"] == {"P3_3.6kw": 1} and s["cycle"]["duplicates"] == [], s["cycle"]
    assert any(x["type"] == "packet.identity_corrected" for x in e.store.events())


def test_two_real_packets_of_one_identity_are_a_duplicate(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1, "P2_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    s = run(e, [still(["P1_3.6kw"], 300, 200, 0.5), still(["P1_3.6kw"], 1300, 700, 0.5)], 6)
    assert s["cycle"]["duplicates"] == ["P1_3.6kw"] and s["cycle"]["counts"] == {"P1_3.6kw": 1}
    assert closed(e, 6.5)["cycle"]["result"] == "FAIL"


def test_no_duplicate_is_reported_before_the_packet_has_settled(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1, "P2_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    pk = [still(["P1_3.6kw"], 300, 200, 0.5), lambda t: Det((1225, 625, 1375, 775), "P1_3.6kw" if t < 2.3 else "P2_3.6kw", 0.7) if t >= 0.5 else None]
    seen = []
    t = 0.0
    while t <= 5:
        e.process_detections([d for d in (p(t) for p in pk) if d is not None], t, (1920, 1080))
        seen.append(list(e.snapshot()["cycle"]["duplicates"]))
        t = round(t + 0.1, 4)
    assert not any(seen), seen                                                 # never flashes a false duplicate
    assert e.snapshot()["cycle"]["counts"] == {"P1_3.6kw": 1, "P2_3.6kw": 1}


def test_new_packet_placed_on_the_same_spot_later_is_another_packet(tmp_path):
    """test-1 / test-2 flow: packets are shown at the same place one after another, many seconds apart."""
    e = make(tmp_path, required={"P4_3.6kw": 1, "P5_3.6kw": 1}, over=HIDDEN)
    e.start(0.0)
    s = run(e, [still(["P5_3.6kw"], 900, 500, 0.5, 3.0), still(["P4_3.6kw"], 900, 500, 8.0)], 13)
    assert s["cycle"]["counts"] == {"P4_3.6kw": 1, "P5_3.6kw": 1}, s["cycle"]
