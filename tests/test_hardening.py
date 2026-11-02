"""Hardening tests (fast; need the POC2 engine code but no ML model):
  * generic live engine on the REAL POC2 InspectionPipeline (ByteTrack + identity logic) through PlatformDetector
    with a scripted model that has a NEW class: quantities > 1, missing, duplicate, unexpected, uncertain, blockers
  * UNCERTAIN is never PASS; image-mode rules == live-mode rules
  * CSV records: create, append, daily rotation, torn-row recovery, schema change, write failure
  * corrupted / missing local files, workspace health
  * backup / verify / tamper detection / restore
  * specialist registry: baseline adopt, candidate approval only with a passing pipeline evaluation, rollback
  * group-aware splits, split-integrity blocker, near-duplicate leakage
  * evidence: a recipe without held-out duplicate / complete cases is BLOCKED, never verified
  * safe startup on an empty or damaged workspace

Run:  python -m pytest tests/test_hardening.py -q
"""
import json
from datetime import datetime as _dt

import cv2
import numpy as np
import pytest

from vision_platform.engine import engine_status
from vision_platform.services.rules import PASS, FAIL, UNCERTAIN, evaluate_counts, uncertain_counts

pytestmark = pytest.mark.skipif(not engine_status(__import__("vision_platform.config", fromlist=["x"]).load_config())[0],
                                reason="POC2 engine not available")


# ==================================================================== rules
def test_uncertain_never_pass_and_failures_dominate():
    exp = {"A": 2}
    assert evaluate_counts(exp, {"A": 2})["result"] == PASS
    assert evaluate_counts(exp, {"A": 2}, uncertain={"A": 1})["result"] == UNCERTAIN
    assert evaluate_counts(exp, {"A": 2}, blockers=["specialist unavailable"])["result"] == UNCERTAIN
    r = evaluate_counts(exp, {"A": 1}, uncertain={"A": 1})          # the shortfall is unresolved, not definite
    assert r["result"] == UNCERTAIN and not r["missing"] and any("UNCERTAIN" in x for x in r["reasons"])
    r = evaluate_counts(exp, {}, uncertain={"A": 1})                # one definitely missing beyond the unresolved one
    assert r["result"] == FAIL and r["missing"] == {"A": 1} and any("UNCERTAIN" in x for x in r["reasons"])
    assert evaluate_counts({"A": 1, "B": 1}, {"A": 2}, uncertain={"B": 1})["result"] == FAIL   # duplicate: definite
    assert evaluate_counts(exp, {"A": 2}, uncertain={"B": 3})["result"] == PASS      # off-recipe: not uncertain
    dets = [{"class_name": "A", "conf": 0.45}, {"class_name": "A", "conf": 0.2}]
    assert uncertain_counts(dets, 0.5, 0.15) == {"A": 1}


def test_max_covisible_set():
    from vision_platform.services.live_engine import max_covisible_set
    cov = {(1, 2): 9, (1, 3): 9, (2, 3): 9, (3, 4): 9}
    f = lambda a, b: cov.get((min(a, b), max(a, b)), 0)
    assert max_covisible_set([1, 2, 3, 4], f, 5) == 3
    assert max_covisible_set([1, 4], f, 5) == 1           # never seen together: fragments of ONE packet
    assert max_covisible_set([], f, 5) == 0


# ==================================================================== generic live engine (real POC2 pipeline)
class ScriptedModel:
    """Stands in for a trained YOLO model with a NEW class list (incl. 'PK_NEW')."""

    def __init__(self, names):
        self.names = names
        self.record = {"id": "scripted", "name": "scripted", "version": 1, "md5": "0" * 32, "classes": names}
        self.cfg = {"imgsz": 640, "min_conf": 0.25, "nms_iou": 0.5, "agnostic_nms": True}
        self.next = []

    def predict(self, frame, conf=None):
        return [dict(d) for d in self.next]


def _engine(platform, expected, rules=None, names=("P5_SHARED", "PK_NEW", "PK_OTHER")):
    from vision_platform.services.live_engine import build_pipeline
    rules = {"min_confidence": 0.5, "fail_on_unexpected": False, "auto_finish_s": 0, **(rules or {})}
    m = ScriptedModel(list(names))
    model = {"id": "scripted", "name": "scripted", "version": 1, "classes": list(names), "md5": "0" * 32}
    pipe, blockers, mode = build_pipeline(platform.cfg, model, "unused.pt", m, expected, rules, require_start=False)
    assert mode.startswith("platform detector")
    return pipe, m, rules, blockers


def _run(pipe, m, frames, dets, t0=0.0):
    frame = np.zeros((480, 640, 3), np.uint8)
    for k in range(frames):
        m.next = dets
        pipe.process(frame, t0 + k / 10)
    return t0 + frames / 10


def box(x, y, cls, conf=0.9):
    return {"class_name": cls, "conf": conf, "box": [x, y, x + 60, y + 60]}


def _verdict(platform, pipe, expected, rules, blockers=()):
    from vision_platform.services.live_engine import recipe_verdict
    pipe.finish_inspection()
    return recipe_verdict(pipe, expected, rules, {}, platform.cfg["live"], blockers)


def test_live_quantity_two_new_class_pass(platform):
    exp = {"PK_NEW": 2, "P5_SHARED": 1}
    pipe, m, rules, bl = _engine(platform, exp)
    _run(pipe, m, 15, [box(50, 50, "PK_NEW"), box(300, 50, "PK_NEW"), box(50, 300, "P5_SHARED")])
    v = _verdict(platform, pipe, exp, rules, bl)
    assert v["result"] == PASS and v["detected"]["PK_NEW"] == 2, v


def test_live_quantity_missing_and_duplicate(platform):
    exp = {"PK_NEW": 3}
    pipe, m, rules, _ = _engine(platform, exp)
    _run(pipe, m, 15, [box(50, 50, "PK_NEW"), box(300, 50, "PK_NEW")])
    v = _verdict(platform, pipe, exp, rules)
    assert v["result"] == FAIL and v["missing"] == {"PK_NEW": 1}
    exp1 = {"PK_NEW": 1}
    pipe, m, rules, _ = _engine(platform, exp1)
    _run(pipe, m, 15, [box(50, 50, "PK_NEW"), box(300, 50, "PK_NEW")])
    v = _verdict(platform, pipe, exp1, rules)
    assert v["result"] == FAIL and v["duplicates"] == {"PK_NEW": 1}
    assert v["engine_result"] == FAIL                    # POC2's own duplicate rule agrees for quantity 1


def test_live_repeated_packet_is_not_counted_twice(platform):
    """One packet that leaves and comes back (new track id, never seen together) stays ONE packet."""
    exp = {"PK_NEW": 2}
    pipe, m, rules, _ = _engine(platform, exp)
    t = _run(pipe, m, 10, [box(50, 50, "PK_NEW")])
    t = _run(pipe, m, 40, [], t)                          # gone for 4 s
    _run(pipe, m, 10, [box(400, 300, "PK_NEW")], t)       # re-appears elsewhere
    v = _verdict(platform, pipe, exp, rules)
    assert v["result"] == FAIL and v["detected"].get("PK_NEW", 0) == 1, v


def test_live_unexpected_and_uncertain(platform):
    exp = {"PK_NEW": 1}
    pipe, m, rules, _ = _engine(platform, exp, {"fail_on_unexpected": True})
    _run(pipe, m, 15, [box(50, 50, "PK_NEW"), box(300, 300, "PK_OTHER")])
    v = _verdict(platform, pipe, exp, rules)
    assert v["result"] == FAIL and "PK_OTHER" in v["unexpected"]
    # a weak, never-confirmed track of a short recipe class -> reported as UNCERTAIN (and FAIL: it is missing)
    exp2 = {"PK_NEW": 1, "P5_SHARED": 1}
    pipe, m, rules, _ = _engine(platform, exp2)
    _run(pipe, m, 15, [box(50, 50, "P5_SHARED"), box(300, 50, "PK_NEW", 0.3)])
    v = _verdict(platform, pipe, exp2, rules)
    assert v["result"] in (FAIL, UNCERTAIN) and v["result"] != PASS


def test_live_blocker_prevents_pass(platform):
    exp = {"PK_NEW": 1}
    pipe, m, rules, _ = _engine(platform, exp)
    _run(pipe, m, 15, [box(50, 50, "PK_NEW")])
    v = _verdict(platform, pipe, exp, rules, ["P2/P3 specialist unavailable"])
    assert v["result"] == UNCERTAIN


def test_live_model_without_recipe_class_is_refused(platform):
    from vision_platform.services.live_engine import EngineBuildError, build_pipeline
    m = ScriptedModel(["P5_SHARED"])
    with pytest.raises(EngineBuildError):
        build_pipeline(platform.cfg, {"id": "s", "name": "s", "version": 1, "classes": ["P5_SHARED"]}, "x.pt", m,
                       {"PK_NEW": 1}, {"min_confidence": 0.5, "fail_on_unexpected": False, "auto_finish_s": 0})


def test_frozen_classes_untouched_by_extension(platform):
    from packet_vision.products import CLASS_NAMES, NUM_CLASSES
    from vision_platform.pipeline_adapter import ensure_classes
    first = list(CLASS_NAMES[:NUM_CLASSES])
    ensure_classes(platform.cfg, ["PK_ZZZ"])
    assert CLASS_NAMES[:NUM_CLASSES] == first and NUM_CLASSES == 12 and "PK_ZZZ" in CLASS_NAMES


# ==================================================================== CSV records
def _status(platform):
    from vision_platform.services.catalog import CatalogService  # noqa: F401
    rev = {"revision": 1, "rules": {"min_confidence": 0.5}}
    return {"product": {"name": "P"}, "variant": {"name": "V"}, "revision": rev,
            "model": {"id": "m", "version": 1, "md5": "x"}, "specialist": None}


V = {"result": PASS, "reasons": [], "expected": {"A": 1}, "detected": {"A": 1}, "missing": {}, "duplicates": {},
     "unexpected": {}, "uncertain": {}}


def test_csv_create_append_rotation_torn_row(platform, monkeypatch):
    import vision_platform.services.inspection as insp
    svc = platform.inspection
    svc.append_record("image", _status(platform), V, "a.jpg")
    svc.append_record("image", _status(platform), {**V, "result": FAIL}, "b.jpg")
    day = _dt.now().strftime("%Y-%m-%d")
    path = platform.ws / "records" / day / "inspection_records.csv"
    assert len(svc.read_records()) == 2
    with open(path, "ab") as fh:                         # crash mid-row: no line ending
        fh.write(b"2026-01-01 00:00:00,image,P,V,1,m,1,x,-,c.jpg,PA")
    svc.append_record("image", _status(platform), V, "d.jpg")
    rows = svc.read_records()
    assert [r["Source"] for r in rows if r["Source"] != "c.jpg"][0] == "d.jpg" and len(rows) == 3
    from vision_platform.backup import health
    assert any("incomplete CSV" in h["message"] for h in health(platform.ws.root))

    class Tomorrow(_dt):
        @classmethod
        def now(cls, tz=None):
            return _dt(2099, 1, 2, 8, 0, 0)
    monkeypatch.setattr(insp, "datetime", Tomorrow)
    svc.append_record("image", _status(platform), V, "e.jpg")
    assert (platform.ws / "records" / "2099-01-02" / "inspection_records.csv").exists()
    assert svc.read_records("2099-01-02")[0]["Source"] == "e.jpg"


def test_csv_schema_change_and_write_failure(platform, tmp_path):
    from vision_platform.services.inspection import RecordWriteError
    svc = platform.inspection
    day = _dt.now().strftime("%Y-%m-%d")
    old = platform.ws / "records" / day / "inspection_records.csv"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text("Timestamp,Result\n2026-01-01 00:00:00,PASS\n", encoding="utf-8")
    svc.append_record("image", _status(platform), V, "x.jpg")
    assert (old.parent / "inspection_records_v2.csv").exists() and old.read_text().count("\n") == 2
    blocked = tmp_path / "rec"
    blocked.write_text("a file where the folder should be")
    svc.records_dir = blocked
    with pytest.raises(RecordWriteError):
        svc.append_record("image", _status(platform), V, "y.jpg")


# ==================================================================== corrupted files, health, startup
def test_corrupted_files_are_skipped_and_reported(platform, tmp_path):
    cat = platform.catalog
    cat.add_product("Good product")
    bad = platform.ws / "catalog" / "products" / "broken.json"
    bad.write_text("{ half written", encoding="utf-8")
    w = tmp_path / "w.pt"
    w.write_bytes(b"x")
    m = platform.models.register(w, "m", {"type": "imported"}, classes=["A"])
    (platform.ws / "models" / m["id"] / "model.json").write_text("{", encoding="utf-8")
    assert [p["name"] for p in cat.list_products()] == ["Good product"]
    assert platform.models.list_models() == []
    issues = platform.health()
    assert sum(1 for i in issues if "unreadable JSON" in i["message"]) == 2
    from vision_platform.core import Platform
    Platform(platform.cfg)                               # startup on a damaged workspace does not crash


def test_missing_weights_and_dangling_pointer_reported(platform, tmp_path):
    w = tmp_path / "w.pt"
    w.write_bytes(b"x")
    m = platform.models.register(w, "m", {"type": "imported"}, classes=["A"])
    (platform.ws / "models" / m["id"] / "weights.pt").unlink()
    reg = platform.ws / "models" / "registry.json"
    reg.write_text(json.dumps({"deployed_model_id": "model_gone", "history": []}), encoding="utf-8")
    msgs = [i["message"] for i in platform.health()]
    assert "model weights missing" in msgs and any("model_gone" in x for x in msgs)


# ==================================================================== backup / restore
def test_backup_verify_tamper_restore(platform, tmp_path):
    import zipfile
    from vision_platform.backup import create_backup, restore_backup, verify_backup
    platform.catalog.add_product("Backed up product")
    w = tmp_path / "w.pt"
    w.write_bytes(b"weights")
    platform.models.register(w, "m", {"type": "imported"}, classes=["A"])
    (platform.ws / "datasets" / "main" / "thumbs" / "t.jpg").write_bytes(b"thumb")       # excluded (regenerable)
    r = create_backup(platform.ws.root, tmp_path / "bk")
    assert r["verified"] and verify_backup(r["path"])["ok"]
    with zipfile.ZipFile(r["path"]) as z:
        assert not any("thumbs" in n for n in z.namelist())
    target = tmp_path / "restored"
    out = restore_backup(r["path"], target)
    assert out["verified"]
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    import os
    os.environ["POC_PLATFORM_WORKSPACE"] = str(target)
    q = Platform(load_config())
    assert [p["name"] for p in q.catalog.list_products()] == ["Backed up product"]
    assert len(q.models.list_models()) == 1 and q.health() == []
    with pytest.raises(RuntimeError):
        restore_backup(r["path"], target)                # never overwrite an existing workspace
    # tamper: change one byte of a stored file -> verification fails, restore refused
    t2 = tmp_path / "tampered.zip"
    with zipfile.ZipFile(r["path"]) as zi, zipfile.ZipFile(t2, "w") as zo:
        for n in zi.namelist():
            data = zi.read(n)
            if n.endswith("weights.pt"):
                data = b"tampered"
            zo.writestr(n, data)
    assert not verify_backup(t2)["ok"]
    with pytest.raises(RuntimeError):
        restore_backup(t2, tmp_path / "r2")


# ==================================================================== specialist registry
def test_specialist_registry_lifecycle(platform, tmp_path):
    from vision_platform.services.models import ModelError
    sp = platform.specialists
    a = tmp_path / "base.onnx"
    a.write_bytes(b"baseline-onnx")
    base = sp.register(a, "baseline", {"type": "poc2_baseline"}, status="baseline")
    sp.adopt_baseline(base["id"], "POC2 production component")
    assert sp.deployed()["id"] == base["id"]
    b = tmp_path / "cand.onnx"
    b.write_bytes(b"candidate-onnx")
    cand = sp.register(b, "candidate", {"type": "imported"})
    with pytest.raises(ModelError):
        sp.deploy(cand["id"], "untested")                # a candidate is never used without approval
    with pytest.raises(ModelError):
        sp.approve(cand["id"], "ok", {"specialist_id": base["id"], "acceptance": {"passed": True}, "id": "e"})
    with pytest.raises(ModelError):
        sp.approve(cand["id"], "ok", {"specialist_id": cand["id"], "acceptance": {"passed": False}, "id": "e"})
    sp.approve(cand["id"], "passed pipeline evaluation", {"specialist_id": cand["id"],
                                                          "acceptance": {"passed": True}, "id": "e1"})
    sp.deploy(cand["id"], "better P3 recall")
    with pytest.raises(ModelError):
        sp.reject(cand["id"], "in use")
    sp.deploy(base["id"], "roll back", rollback=True)
    assert sp.deployed()["id"] == base["id"]
    assert sp.weights_path(base["id"]).read_bytes() == b"baseline-onnx"          # baseline unchanged, recoverable
    assert [h["action"] for h in platform.models.registry()["specialist_history"]] == ["adopt", "deploy", "rollback"]
    d = sp.get(cand["id"])["decisions"][0]
    assert d["by"] and d["at"] and d["reason"]


# ==================================================================== splits, leakage, evidence
def _img(tmp_path, name, seed, noise=0):
    rng = np.random.default_rng(seed)
    img = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 6)
    if noise:
        img = np.clip(img.astype(int) + rng.integers(-noise, noise + 1, img.shape), 0, 255).astype(np.uint8)
    f = tmp_path / name
    cv2.imwrite(str(f), img)
    return f


def test_group_split_integrity_and_near_duplicates(platform, tmp_path):
    ds = platform.datasets
    files = [_img(tmp_path, f"g{i}.png", i) for i in range(6)]
    ids = ds.import_images(files, {"group": "video_A"}, "auto")["imported"]
    assert len({ds.get_meta(i)["split"] for i in ids}) == 1                    # one recording -> one split
    ds.update_tags(ids[:1], split="train")
    ds.update_tags(ids[1:2], split="test")
    for i in ids:
        ds.save_annotation(i, [], negative=True, expected_revision=None)
    rep = ds.readiness([])
    si = next(c for c in rep["checks"] if c["check"] == "split integrity")
    assert si["level"] == "warning" and si["scope"] == "evaluation" and "LEAKAGE" in si["message"]   # detected
    platform.cfg["readiness"]["block_split_leakage"] = True
    assert next(c for c in ds.readiness([])["checks"] if c["check"] == "split integrity")["level"] == "blocker"
    platform.cfg["readiness"]["block_split_leakage"] = False
    a = _img(tmp_path, "orig.png", 99)
    b = _img(tmp_path, "nearcopy.png", 99, noise=2)
    ia = ds.import_images([a], {}, "train")["imported"][0]
    ib = ds.import_images([b], {}, "test")["imported"][0]
    near = ds.near_duplicates()
    assert (ib, ia) in [(x[0], x[1]) for x in near]


def test_recipe_without_scenario_evidence_is_blocked(platform, tmp_path):
    from vision_platform.services.catalog import CatalogError
    from test_services import FakeCache, FakeModel, box_both, make_catalog, register_fake_model, write_images
    cat, a, b, pid, vid = make_catalog(platform)
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    write_images(platform, tmp_path, 4, box_both, tags, "val")               # complete boxes only
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
    cat.submit(pid, vid, 1)
    platform.evaluation.models = FakeCache(FakeModel(platform))
    m = register_fake_model(platform, tmp_path, ["PK_A", "PK_B"])
    rep = platform.evaluation.run(m["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    assert rep["acceptance"]["status"] == "INSUFFICIENT_EVIDENCE" and not rep["acceptance"]["passed"]
    assert {"held-out missing-object case 0/1", "held-out duplicate-object case 0/1"} <= set(rep["acceptance"]["missing_evidence"])
    assert not rep["acceptance"]["failures"]                                  # the model itself was perfect
    with pytest.raises(CatalogError):
        cat.verify(pid, vid, 1, rep)


def test_video_import_refuses_empty_and_unknown(platform, tmp_path):
    from vision_platform.services.datasets import DatasetError
    cat = platform.catalog
    prod = cat.add_product("X")
    a = cat.add_packet_type("P1", "x", "PK_A", product_id=prod["id"])
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(DatasetError):
        platform.datasets.import_video(empty, prod["id"], prod["variants"][0]["id"], {"PK_A": 1})
    vid = tmp_path / "ok.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(5):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    with pytest.raises(DatasetError):
        platform.datasets.import_video(vid, prod["id"], prod["variants"][0]["id"], {"UNKNOWN": 1})
    v = platform.datasets.import_video(vid, prod["id"], prod["variants"][0]["id"], {"PK_A": 2})
    assert v["frames"] == 5 and v["true_counts"] == {"PK_A": 2} and a


def test_open_source_failures():
    from vision_platform.services.inspection import InspectionUnavailable, open_source
    with pytest.raises(InspectionUnavailable):
        open_source(camera_index=9)
    with pytest.raises(InspectionUnavailable):
        open_source(video_path="does_not_exist.mp4")


def test_atomic_write_survives_transient_windows_lock(tmp_path):
    """Windows refuses os.replace while another handle has the destination open (indexer / antivirus / a reader
    thread). write_json must retry and still produce the complete new document."""
    import threading
    from vision_platform.storage import read_json, write_json
    f = tmp_path / "doc.json"
    write_json(f, {"v": 1})
    fh = open(f, "rb")                                       # a reader holding the file
    threading.Timer(0.3, fh.close).start()
    write_json(f, {"v": 2})
    assert read_json(f) == {"v": 2}
    assert not list(tmp_path.glob(".*.tmp"))                 # no temp file left behind
