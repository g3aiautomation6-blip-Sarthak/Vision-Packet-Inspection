"""Cycle-level inspection evaluation (services/cycles.py) for products with different packet counts and visibility
rules. The comparison / metrics / acceptance logic is exercised with a scripted engine (`runner`) that returns
verdicts exactly like live_engine.run_video_cycle; the real engine is used by the slow test.

Run:  python -m pytest tests/test_cycle_evaluation.py -q
"""
import cv2
import numpy as np
import pytest

from test_web_api import j, post, web  # noqa: F401  (fixture)
from vision_platform.services.cycles import CycleError
from vision_platform.services.rules import evaluate_counts


def _product(p, codes, hidden=()):
    pr = p.catalog.add_product(f"Cycle kit {len(codes)}")
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in codes]
    for x in pts:
        if x["code"] in hidden:
            p.catalog.set_packet_type_placement(x["id"], "hidden_after_placement", "placed inside the product")
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    p.catalog.submit(pid, vid, 1)
    return pid, vid, {x["code"]: x["class_name"] for x in pts}


def _video(p, tmp_path, pid, vid, counts, name):
    f = tmp_path / f"{name}.mp4"
    w = cv2.VideoWriter(str(f), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    for k in range(6):                     # the name is drawn in: distinct, deterministic content per video (videos
        img = np.full((48, 64, 3), k * 40, np.uint8)        # are de-duplicated by sha256; hash() is per-process)
        cv2.putText(img, name, (1, 30), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        w.write(img)
    w.release()
    return p.datasets.import_video(f, pid, vid, counts)


def _verdict(req, detected, rules, unverifiable=None):
    v = evaluate_counts(req, detected, rules["fail_on_unexpected"], unverifiable=unverifiable)
    return {**v, "lock_events": []}


def _labels(p, tmp_path, pid, vid, cls, scenarios):
    """scenarios: {name: present counts}; videos imported with person-labelled counts, drafts confirmed."""
    for name, counts in scenarios.items():
        _video(p, tmp_path, pid, vid, counts, name)
    drafts = p.cycles.import_videos(pid, vid)
    assert drafts and all(d["status"] == "draft" and "derived" in d["provenance"]["final_result"] for d in drafts)
    return {d["source"]["name"].split(".")[0]: p.cycles.confirm(d["id"]) for d in drafts}


def test_labels_are_validated_against_the_recipe_and_never_inferred(platform, tmp_path):
    p = platform
    pid, vid, c = _product(p, ["A", "B", "H"], hidden=["H"])
    v = _video(p, tmp_path, pid, vid, {c["A"]: 1, c["B"]: 1, c["H"]: 1}, "full")
    base = {"product_id": pid, "variant_id": vid, "recipe_revision": 1,
            "source": {"type": "video", "video_id": v["id"], "sha256": v.get("sha256")},
            "expected": {c["A"]: {"present": 1}, c["B"]: {"present": 0}, c["H"]: {"present": 1, "placed": "yes"}}}
    lab = p.cycles.save_label({**base, "final_result": "PASS"})                 # B absent but "PASS": contradiction
    assert any("contradicts" in x for x in lab["problems"])
    with pytest.raises(CycleError, match="contradicts"):
        p.cycles.confirm(lab["id"])
    lab = p.cycles.save_label({**base, "final_result": "UNCERTAIN"})
    assert any("UNCERTAIN is not ground truth" in x for x in lab["problems"])
    bad = {**base, "final_result": "FAIL", "expected": {**base["expected"], c["A"]: {"present": 1, "placed": "yes"}}}
    assert any("only be labelled for packets hidden" in x for x in p.cycles.save_label(bad)["problems"])
    ok_ = p.cycles.save_label({**base, "final_result": "FAIL"})
    assert ok_["problems"] == [] and p.cycles.confirm(ok_["id"])["status"] == "confirmed"
    assert p.cycles.status(pid, vid)["confirmed"] == 1


def test_cycle_metrics_outcomes_and_acceptance(platform, tmp_path):
    p = platform
    pid, vid, c = _product(p, ["A", "B", "H"], hidden=["H"])
    A, B, H = c["A"], c["B"], c["H"]
    full = {A: 1, B: 1, H: 1}
    labs = _labels(p, tmp_path, pid, vid, c, {
        "ok1": full, "ok2": full, "missB": {A: 1, B: 0, H: 1}, "dupA": {A: 2, B: 1, H: 1}, "hidden": full})
    # the hidden packet's placement is labelled for the "hidden" cycle (a person saw it placed)
    h = labs["hidden"]
    h = p.cycles.save_label({**h, "expected": {**h["expected"], H: {"present": 1, "placed": "yes"}}}, "placement seen")
    p.cycles.confirm(h["id"])
    s = p.cycles.freeze(pid, vid)
    rev = p.catalog.get_revision(pid, vid, 1)
    req, rules = p.catalog.expected_counts(rev), rev["rules"]
    name = {x["id"]: x["source"]["name"].split(".")[0] for x in p.cycles.list_labels(pid, vid)}
    script = {"ok1": _verdict(req, full, rules),
              "ok2": _verdict(req, {A: 1, B: 0, H: 1}, rules),                  # engine misses B -> false FAIL
              "missB": _verdict(req, {A: 1, B: 1, H: 1}, rules),               # B counted though absent -> FALSE PASS
              "dupA": _verdict(req, {A: 2, B: 1, H: 1}, rules),                # duplicate caught
              "hidden": _verdict(req, {A: 1, B: 1}, rules, unverifiable={H: 1})}   # placement not confirmed
    from vision_platform.services.models import ModelRegistry  # noqa: F401
    m = p.models.register(tmp_path / "w.pt" if (tmp_path / "w.pt").write_bytes(b"x" * 64) else None, "m", {"type": "trained"},
                          classes=[A, B, H])
    rep = p.cycles.evaluate(s["id"], m["id"], runner=lambda cid, truth: script[name[cid]])
    o = rep["metrics"]["outcomes"]
    assert (o["CORRECT_PASS"], o["CORRECT_FAIL"], o["FALSE_PASS"], o["FALSE_FAIL"], o["INCOMPLETE_EVIDENCE"]) == (1, 1, 1, 1, 1)
    by = {name[r["cycle"]]: r for r in rep["cycles"]}
    assert by["missB"]["outcome"] == "FALSE_PASS" and "labelled 0, engine counted 1" in " ".join(by["missB"]["explanation"])
    assert by["dupA"]["duplicate_caught"] == [A] and rep["metrics"]["duplicate_detection"] == {"labelled": 1, "caught": 1}
    assert rep["metrics"]["missing_detection"] == {"labelled": 1, "caught": 0}
    assert by["hidden"]["outcome"] == "INCOMPLETE_EVIDENCE" and by["hidden"]["placement"][H]["correct"] is False
    assert rep["metrics"]["hidden_placement"] == {"labelled": 1, "correct": 0, "classes": [H]}
    assert rep["metrics"]["false_pass_rate"] == 0.5 and rep["metrics"]["per_packet"][B]["missed"] == 1
    assert rep["acceptance"]["status"] == "FAIL" and "false PASS" in rep["acceptance"]["reason"]
    assert rep["acceptance"]["profile"] == "cycle_decision_v1" and rep["manifest"]["fingerprint"]
    assert set(rep["manifest"]["label_hashes"]) == set(s["labels"])
    # frozen labels cannot be edited; a second product with another packet count uses the same engine
    with pytest.raises(CycleError, match="frozen cycle set"):
        p.cycles.save_label({**labs["ok1"]}, "edit")
    q, qv, qc = _product(p, ["X", "Y"])
    _labels(p, tmp_path, q, qv, qc, {f"q{k}": {qc["X"]: 1, qc["Y"]: 1} for k in range(5)})
    qs = p.cycles.freeze(q, qv)
    qrev = p.catalog.get_revision(q, qv, 1)
    m2 = p.models.register(tmp_path / "w2.pt" if (tmp_path / "w2.pt").write_bytes(b"y" * 64) else None, "m2",
                           {"type": "trained"}, classes=list(qc.values()))
    good = p.cycles.evaluate(qs["id"], m2["id"], runner=lambda cid, t: _verdict(
        p.catalog.expected_counts(qrev), {qc["X"]: 1, qc["Y"]: 1}, qrev["rules"]))
    assert good["acceptance"]["status"] == "PASS" and good["metrics"]["cycle_accuracy"] == 1.0


def test_not_evaluated_insufficient_and_incompatible(platform, tmp_path):
    p = platform
    pid, vid, c = _product(p, ["A", "B"])
    assert p.cycles.status(pid, vid)["evaluation"].startswith("NOT EVALUATED")
    with pytest.raises(CycleError, match="no confirmed"):
        p.cycles.freeze(pid, vid)
    _labels(p, tmp_path, pid, vid, c, {"one": {c["A"]: 1, c["B"]: 1}})
    s = p.cycles.freeze(pid, vid)
    rev = p.catalog.get_revision(pid, vid, 1)
    m = p.models.register(tmp_path / "w.pt" if (tmp_path / "w.pt").write_bytes(b"z" * 64) else None, "m",
                          {"type": "trained"}, classes=list(c.values()))
    r = p.cycles.evaluate(s["id"], m["id"], runner=lambda cid, t: _verdict(p.catalog.expected_counts(rev),
                                                                          {c["A"]: 1, c["B"]: 1}, rev["rules"]))
    assert r["acceptance"]["status"] == "INSUFFICIENT_EVIDENCE"
    other = p.models.register(tmp_path / "o.pt" if (tmp_path / "o.pt").write_bytes(b"o" * 64) else None, "o",
                              {"type": "trained"}, classes=[c["A"]])
    with pytest.raises(CycleError, match="cannot detect"):
        p.cycles.evaluate(s["id"], other["id"], runner=lambda cid, t: {})


def test_cycle_api_overview_and_flow(web, tmp_path):
    app, cl, p = web
    pid, vid, c = _product(p, ["A", "B"])
    d = j(cl.get(f"/api/cycles/{pid}/{vid}"))["data"]
    assert d["labels"] == [] and d["evaluation"].startswith("NOT EVALUATED") and d["recipe"]["revision"] == 1
    _video(p, tmp_path, pid, vid, {c["A"]: 1, c["B"]: 1}, "api")
    r = j(post(cl, f"/api/cycles/{pid}/{vid}/import-videos", {}))["data"]
    assert len(r["created"]) == 1
    assert j(post(cl, f"/api/cycles/labels/{r['created'][0]}/confirm", {}))["data"]["status"] == "confirmed"
    s = j(post(cl, f"/api/cycles/{pid}/{vid}/sets", {"note": "first"}))["data"]
    assert s["labels"] == r["created"]
