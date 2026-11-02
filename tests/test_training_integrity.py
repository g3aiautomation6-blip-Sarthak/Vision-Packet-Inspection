"""Training integrity across products: start weights, class maps, held-out independence and evaluation visibility.

Regression for model v13 of the 3.6 kW product (fine-tuned from a model of ANOTHER product whose lineage had already
seen the validation / test images; P2 never detected, P3 false positives, P6 silently missing from Model Check) -
tested generically with synthetic products of different class counts and names (nothing hard-coded).

Run:  python -m pytest tests/test_training_integrity.py -q
"""
import json
import os
from pathlib import Path

import pytest

from test_split_grouping import _add
from vision_platform.services.eval_integrity import integrity_flags
from vision_platform.services.simple_eval import simple_result

ROOT = Path(__file__).resolve().parent.parent
YOLO_START = ROOT / "assets" / "base_weights" / "yolov8n.pt"


def _kit(p, tmp_path, name, codes, n=6):
    pr = p.catalog.add_product(name)
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in codes]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    cls = [x["class_name"] for x in pts]
    for i in range(n):
        _add(p, tmp_path, pid, vid, f"{pid}_{i}.png", cls, split=("train", "train", "train", "val", "test", "train")[i % 6],
             group=f"{pid}_g{i}")
    return pid, vid, cls


def _approved_model(p, tmp_path, classes, name, seen_sha1=(), base_id=None, dataset_version=None):
    w = tmp_path / f"{name}.pt"
    w.write_bytes(name.encode() * 50)                              # not a readable checkpoint: classes as given
    m = p.models.register(w, name, {"type": "trained"}, classes=classes, training_image_sha1=sorted(seen_sha1),
                          lineage={"base_model_id": base_id, "dataset_version": dataset_version})
    m["status"] = "approved"
    p.models._save(m)
    return {"type": "model", "model_id": m["id"]}


PRODUCTS = [("Kit with two", ["X1", "X2"]), ("Kit with four", [f"Q{i}" for i in range(1, 5)])]


@pytest.fixture(params=PRODUCTS, ids=["2-classes", "4-classes"])
def kits(request, platform, tmp_path):
    """The product under test + another product with a different class map."""
    p = platform
    mine = _kit(p, tmp_path, request.param[0], request.param[1])
    other = _kit(p, tmp_path, "Other kit", ["Z1", "Z2", "Z3"])
    return p, mine, other


# ---------------------------------------------------------------- start weights
def test_a_model_of_another_product_is_never_offered_or_accepted(kits, tmp_path, monkeypatch):
    p, (pid, vid, cls), (opid, ovid, ocls) = kits
    foreign = _approved_model(p, tmp_path, ocls, "foreign")
    own = _approved_model(p, tmp_path, cls, "own")
    offered = p.training.base_options("ultralytics_detect", classes=p.datasets.variant_classes(pid, vid))
    ids = [s.get("model_id") for _, s in offered]
    assert foreign["model_id"] not in ids and own["model_id"] in ids
    assert offered[0][1]["type"] == "weights" or not any(s["type"] == "weights" for _, s in offered)  # clean default
    probs = p.training.base_compatibility(foreign, cls)
    assert probs and "other classes" in probs[0] and "never learned" in probs[0] and ocls[0] in probs[0]
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    checks, _ = p.training.preflight(v["version"], foreign)
    c = next(x for x in checks if x["check"] == "start weights compatibility")
    assert c["level"] == "blocker" and "other classes" in c["message"]
    from vision_platform.services.augment import AugmentError
    with pytest.raises(AugmentError, match="other classes"):
        p.augment_runs.create(pid, vid, foreign)
    assert not p.augment_runs.list(pid, vid)                                      # nothing split / augmented
    # the API offers this product's bases only
    from vision_platform.web import create_app
    c = create_app(p).test_client()
    bases = c.get(f"/api/augment/{pid}/{vid}").get_json()["data"]["bases"]
    assert foreign["model_id"] not in [b["spec"].get("model_id") for b in bases]


def test_a_base_whose_lineage_saw_validation_or_test_images_is_blocked(kits, tmp_path):
    p, (pid, vid, cls), _ = kits
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    val_test = [it["sha1"] for it in v["images"] if it["split"] in ("val", "test")]
    train = [it["sha1"] for it in v["images"] if it["split"] == "train"]
    grand = _approved_model(p, tmp_path, cls, "grandparent", seen_sha1=val_test)
    parent = _approved_model(p, tmp_path, cls, "parent", seen_sha1=val_test + train, base_id=grand["model_id"])
    clean = _approved_model(p, tmp_path, cls, "clean", seen_sha1=train)
    probs = p.training.base_compatibility(parent, cls, v)
    assert probs and "validation" in probs[0] and "not be independent" in probs[0].replace("no longer be", "not be")
    assert p.training.base_compatibility(clean, cls, v) == []
    checks, _ = p.training.preflight(v["version"], parent)
    assert next(x for x in checks if x["check"] == "start weights compatibility")["level"] == "blocker"
    checks, _ = p.training.preflight(v["version"], clean)
    assert next(x for x in checks if x["check"] == "start weights compatibility")["level"] == "ok"


@pytest.mark.skipif(not YOLO_START.exists(), reason="offline YOLO start weights not available")
def test_weights_whose_own_class_names_differ_are_not_registered(platform):
    from vision_platform.services.models import ModelError
    with pytest.raises(ModelError, match="output the classes"):
        platform.models.register(YOLO_START, "mismatch", {"type": "trained"}, classes=["A1", "A2"])


# ---------------------------------------------------------------- evaluation visibility
def _report(classes, det, pipe=None, annotated=None, usable=None, excluded=None, splits=("test",)):
    return {"task_type": "detection", "scope": {"type": "dataset_version", "version": 1, "splits": list(splits)},
            "per_class_detector": det, "per_class": pipe if pipe is not None else det,
            "class_coverage": {"classes": classes, "annotated": annotated or {}, "usable": usable or {}} if annotated is not None else {},
            "excluded": excluded or {}, "map": {"map50": 0.7}, "summary": {"images": 66},
            "dataset_integrity": {"independence": "unverified"}}


def _pc(gt, tp, fp):
    return {"gt": gt, "tp": tp, "fp": fp, "fn": gt - tp, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / gt if gt else None}


@pytest.mark.parametrize("classes", [["A1", "A2", "A3"], [f"K{i}" for i in range(1, 7)]], ids=["3", "6"])
def test_flags_name_every_hidden_problem(classes, platform):
    look, other, hidden = classes[1], classes[0], classes[-1]       # P2-like, P3-like, P6-like (generic, distinct)
    det = {c: _pc(19, 19, 0) for c in classes[:-1]}
    det[look] = _pc(19, 0, 0)                                      # never detected
    det[other] = _pc(19, 19, 19)                                   # its instances turn up as this class
    pipe = {c: _pc(19, 19, 0) for c in classes[:-1]}               # the specialist "fixes" both
    rep = _report(classes, det, pipe, annotated={**{c: 19 for c in classes[:-1]}, hidden: 47},
                  usable={c: 19 for c in classes[:-1]}, excluded={"used_for_training": 47})
    model = {"classes": classes[:-1], "training_metrics": {"best_epoch": {"mAP50": 0.976}}}
    flags = integrity_flags(rep, model, cfg=platform.cfg)
    codes = {(f["code"], f["class"]) for f in flags}
    assert ("model_missing_class", hidden) in codes                                   # the model cannot output it
    assert ("not_evaluated", hidden) in codes                                         # and it is not hidden silently
    assert next(f for f in flags if f["code"] == "not_evaluated")["level"] == "error"
    assert "all 47 annotated" in next(f for f in flags if f["code"] == "not_evaluated")["message"]
    assert ("never_detected", look) in codes
    assert ("specialist_changes", look) in codes and ("specialist_changes", other) in codes
    assert ("validation_gap", None) in codes
    s = simple_result({**rep, "integrity_flags": flags}, platform.cfg)
    assert s["status"] == "WARNING" and s["warnings"][0].startswith(tuple(f["message"][:20] for f in flags if f["level"] == "error"))
    assert any(hidden in w for w in s["warnings"])


def test_no_test_instances_is_a_warning_and_perfect_small_sets_are_suspicious(platform):
    classes = ["B1", "B2"]
    det = {"B1": _pc(3, 3, 0)}
    rep = _report(classes, det, annotated={"B1": 3}, usable={"B1": 3})
    flags = integrity_flags(rep, {"classes": classes}, cfg=platform.cfg)
    nb = next(f for f in flags if f["code"] == "not_evaluated")
    assert nb["class"] == "B2" and nb["level"] == "warning" and "no annotated instance" in nb["message"]
    assert any(f["code"] == "suspicious_perfect" for f in flags)


def test_lineage_flags_from_the_registry(kits, tmp_path):
    p, (pid, vid, cls), (_, _, ocls) = kits
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    val = [it["sha1"] for it in v["images"] if it["split"] == "val"]
    base = _approved_model(p, tmp_path, ocls, "foreign base", seen_sha1=val)
    w = tmp_path / "child.pt"
    w.write_bytes(b"child" * 50)
    child = p.models.register(w, "child", {"type": "trained"}, classes=cls,
                              lineage={"base_model_id": base["model_id"], "dataset_version": v["version"]})
    flags = integrity_flags(_report(cls, {c: _pc(5, 5, 0) for c in cls}), child, p.models, p.datasets, p.cfg)
    codes = {f["code"] for f in flags}
    assert {"base_other_classes", "base_saw_validation"} <= codes


# ---------------------------------------------------------------- the real regression case (read-only, if present)
REAL_WS = ROOT / "workspace"


@pytest.mark.skipif(not (REAL_WS / "models" / "model_v013_af952c" / "model.json").exists()
                    or not (REAL_WS / "evaluations" / "eval_20261023_104625_7b99d6.json").exists(),
                    reason="the model v13 workspace is not present")
def test_model_v13_report_shows_its_real_defects(monkeypatch):
    """Read-only: nothing is written to the real workspace."""
    monkeypatch.setenv("POC_PLATFORM_WORKSPACE", str(REAL_WS))
    from vision_platform.config import load_config
    from vision_platform.services.datasets import DatasetService  # noqa: F401  (import check)
    from vision_platform.core import Platform
    before = {f: f.stat().st_mtime for f in (REAL_WS / "models" / "model_v013_af952c").iterdir()}
    p = Platform(load_config())
    m = p.models.get_model("model_v013_af952c")
    rep = json.loads((REAL_WS / "evaluations" / "eval_20261023_104625_7b99d6.json").read_text(encoding="utf-8"))
    s = p.policy.simple_for(m, rep)
    codes = {(f["code"], f["class"]) for f in s["integrity_flags"]}
    p2, p6 = m["classes"][1], m["classes"][5]
    assert ("never_detected", p2) in codes and ("not_evaluated", p6) in codes
    assert ("base_other_classes", None) in codes and ("base_saw_validation", None) in codes
    v19 = p.datasets.get_version(m["lineage"]["dataset_version"])
    assert p.training.base_compatibility({"type": "model", "model_id": m["lineage"]["base_model_id"]}, v19["classes"], v19)
    assert {f: f.stat().st_mtime for f in (REAL_WS / "models" / "model_v013_af952c").iterdir()} == before


# ---------------------------------------------------------------- the exported files themselves
def test_job_records_the_export_and_refuses_shifted_class_ids(kits, monkeypatch, tmp_path):
    from test_augment_train import _no_subprocess
    from vision_platform.services.training import TrainingError
    p, (pid, vid, cls), _ = kits
    _no_subprocess(monkeypatch, p)
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    job = p.training.start(v["version"], {"type": "weights", "path": __file__}, epochs=2)
    ex = job["export_check"]
    assert ex["names"] == cls and ex["bad_ids"] == 0 and not ex["absent_in_train"]
    assert all(ex["instances"]["train"][c] > 0 for c in cls) and ex["label_files"]["val"] >= 1
    assert job["base_record"]["type"] == "weights" and job["params"]["epochs"] == 2
    data = Path(job["data_yaml"]).parent
    (data / "data.yaml").write_text((data / "data.yaml").read_text(encoding="utf-8").replace(cls[0], "WRONG"), encoding="utf-8")
    with pytest.raises(TrainingError, match="differ from the dataset's class map"):
        p.training._export_check(data / "data.yaml", cls)
    lab = next((data / "labels" / "train").glob("*.txt"))
    (data / "data.yaml").write_text((data / "data.yaml").read_text(encoding="utf-8").replace("WRONG", cls[0]), encoding="utf-8")
    lab.write_text(f"{len(cls) + 3} 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(TrainingError, match="outside"):
        p.training._export_check(data / "data.yaml", cls)


def test_a_multi_product_base_that_knows_every_class_is_transfer_learning_not_blocked(kits, tmp_path):
    """e.g. the POC2 detector (classes of several products) as start weights for one of them: allowed, with a note."""
    p, (pid, vid, cls), (_, _, ocls) = kits
    multi = _approved_model(p, tmp_path, list(reversed(cls)) + ocls, "multi-product")
    assert p.training.base_compatibility(multi, cls) == []
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    checks, _ = p.training.preflight(v["version"], multi)
    comp = [x for x in checks if x["check"] == "start weights compatibility"]
    assert [x["level"] for x in comp] == ["ok", "warning"] and "rebuilt" in comp[1]["message"]
    offered = [s.get("model_id") for _, s in p.training.base_options("ultralytics_detect", classes=cls)]
    assert multi["model_id"] in offered
