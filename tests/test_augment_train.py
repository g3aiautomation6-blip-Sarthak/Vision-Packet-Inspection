"""Augment & Train (services/augment.py): originals validated -> groups split -> version -> TRAIN-only augmentation
-> training export -> evaluation on the untouched validation split. Generic products / classes (nothing hard-coded).

Run:  python -m pytest tests/test_augment_train.py -q
"""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_services import FakeCache, FakeModel
from test_split_grouping import _add, _product
from vision_platform.services.augment import PRESETS, AugmentError, transform

ROOT = Path(__file__).resolve().parent.parent
GEOM_ONLY = {**PRESETS["standard"], "brightness": 0, "contrast": 0, "hue": 0, "saturation": 0, "blur_p": 0, "noise_p": 0}


# ---------------------------------------------------------------- the transformation itself
@pytest.mark.parametrize("seed", range(8))
def test_boxes_follow_the_object(seed):
    img = np.zeros((240, 320, 3), np.uint8)
    img[80:150, 100:190] = 255                                  # the "packet"
    box = [{"class_name": "K1", "x1": 100, "y1": 80, "x2": 190, "y2": 150}]
    r1 = transform(img, box, np.random.default_rng(seed), GEOM_ONLY)
    if r1 is None:
        return                                                  # redrawn by the caller; never a wrong label
    out, boxes, ops = r1
    ys, xs = np.nonzero(out[..., 0] > 128)
    b = boxes[0]
    assert b["class_name"] == "K1"
    assert abs(xs.min() - b["x1"]) <= 3 and abs(xs.max() - b["x2"]) <= 3, (ops, b)
    assert abs(ys.min() - b["y1"]) <= 3 and abs(ys.max() - b["y2"]) <= 3, (ops, b)


def test_box_at_the_border_is_never_cut_off():
    img = np.zeros((200, 200, 3), np.uint8)
    box = [{"class_name": "K1", "x1": 0, "y1": 0, "x2": 60, "y2": 60}]
    p = {**GEOM_ONLY, "translate": 0.2, "rotate": 15}
    results = [transform(img, box, np.random.default_rng(s), p) for s in range(40)]
    assert any(r is None for r in results)                      # samples that would cut the packet are rejected
    for r in results:
        if r is not None:
            b = r[1][0]
            assert b["x2"] - b["x1"] >= 4 and b["y2"] - b["y1"] >= 4


def test_flip_only_when_the_preset_allows_it():
    img = np.zeros((100, 100, 3), np.uint8)
    box = [{"class_name": "K1", "x1": 10, "y1": 10, "x2": 30, "y2": 30}]
    assert not any((transform(img, box, np.random.default_rng(s), PRESETS["standard"]) or (0, 0, {"hflip": 0}))[2]["hflip"]
                   for s in range(20))


# ---------------------------------------------------------------- data helpers
@pytest.fixture
def data(platform, tmp_path):
    """A product with 12 recording sessions x 2 images (all classes in each) + a second product sharing nothing."""
    p = platform
    pid, vid, cls = _product(p, ["K1", "K2"])
    for g in range(12):
        for k in range(2):
            _add(p, tmp_path, pid, vid, f"s{g}_{k}.png", cls, group=f"session{g}")
    p.augment.set_settings(pid, vid, {"min_original_images": 20, "multiplier": 3}, "test product: small dataset")
    return p, pid, vid, cls


def test_minimum_counts_unique_annotated_originals(data, tmp_path):
    p, pid, vid, cls = data
    o = p.augment.originals(pid, vid)
    assert (o["originals"], o["annotated"], o["minimum"], o["ok"]) == (24, 24, 20, True)
    p.augment.set_settings(pid, vid, {"min_original_images": 30}, "raise the bar")
    o = p.augment.originals(pid, vid)
    assert not o["ok"] and o["shortfall"] == 6 and "6 more annotated ORIGINAL" in o["message"]
    # an unannotated original counts as original, not as annotated
    f = tmp_path / "plain.png"
    cv2.imwrite(str(f), np.random.randint(0, 255, (80, 120, 3), np.uint8))
    p.datasets.import_images([f], {"product_id": pid, "variant_id": vid}, "train")
    o2 = p.augment.originals(pid, vid)
    assert (o2["originals"], o2["annotated"]) == (25, 24) and o2["coverage"] == round(24 / 25, 3)


def test_augment_train_only_lineage_reproducible_and_no_leakage(data):
    p, pid, vid, cls = data
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, seed=0, scope=(pid, vid))
    p.datasets.apply_split(plan["id"], confirm_overwrite=True)
    v = p.datasets.create_version(None, "aug test", scope=(pid, vid))
    man = p.augment.generate(v["version"], pid, vid)
    train = {it["id"] for it in v["images"] if it["split"] == "train"}
    held = {it["id"] for it in v["images"] if it["split"] != "train"}
    assert held and man["generated_full"] == man["requested_full"] == 3 * len(train) and man["val_test_augmented"] == 0
    assert man["generated"] == man["generated_full"] + man["generated_crops"] and man["generated_crops"] > 0
    for o in man["outputs"]:
        assert o["source_image_id"] in train and o["source_image_id"] not in held        # train only
        assert (o["product_id"], o["variant_id"], o["dataset_version"], o["split"]) == (pid, vid, v["version"], "train")
        assert o["ops"] and o["seed"] and {b["class_name"] for b in o["boxes"]} <= set(cls)
        src = p.datasets.version_annotation(next(it for it in v["images"] if it["id"] == o["source_image_id"]))
        if o["kind"] == "full":                                                         # every packet of the scene
            assert sorted(b["class_name"] for b in o["boxes"]) == sorted(b["class_name"] for b in src["boxes"])
        else:                                                                           # its packet (+ whole neighbours)
            assert o["parent_box"]["class_name"] in [b["class_name"] for b in o["boxes"]]
    shas = [o["sha1"] for o in man["outputs"]]
    assert len(set(shas)) == len(shas)                                                    # deduplicated
    assert not set(shas) & {it["sha1"] for it in v["images"]}                             # never an original
    assert len(p.datasets.scope_images((pid, vid))) == 24                                 # dataset unchanged
    assert p.augment.originals(pid, vid)["originals"] == 24                               # augmented never counts
    # reproducible: the same version + settings + seed give the same set, byte for byte
    import shutil
    shutil.rmtree(p.augment.root / man["id"])
    again = p.augment.generate(v["version"], pid, vid)
    assert again["id"] == man["id"] and [o["sha1"] for o in again["outputs"]] == shas


def test_product_isolation(data, tmp_path):
    p, pid, vid, cls = data
    from test_product_deployment import _product as named_product
    q = named_product(p, "Second kit", ["Q1"])
    assert p.augment.settings(q[0], q[1])["multiplier"] == 10                             # its own defaults
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, seed=0, scope=(pid, vid))
    p.datasets.apply_split(plan["id"], confirm_overwrite=True)
    v = p.datasets.create_version(None, "iso", scope=(pid, vid))
    with pytest.raises(AugmentError, match="another product"):
        p.augment.generate(v["version"], q[0], q[1])
    with pytest.raises(AugmentError):
        p.augment.set_settings(pid, vid, {"multiplier": 99}, "too many")


def _no_subprocess(monkeypatch, p):
    """Training is started as a separate process: replaced by an idle stand-in (the export is what is tested)."""
    import vision_platform.services.training as tr

    class Idle:
        pid = os.getpid()

        def poll(self):
            return None
    monkeypatch.setattr(tr.subprocess, "Popen", lambda *a, **k: Idle())
    monkeypatch.setattr(p.training, "preflight", lambda *a, **k: ([], Path(__file__)))
    from vision_platform.services import training_plan as tplan    # the plan never depends on this PC's free RAM
    monkeypatch.setattr(tplan, "hardware", lambda: {"logical_cores": 16, "physical_cores": 10, "ram_total_gb": 16.0,
                                                    "ram_available_gb": 8.0, "cuda": False, "torch": "2.x+cpu"})


def test_one_click_run_split_version_augment_train_evaluate(data, monkeypatch, tmp_path):
    p, pid, vid, cls = data
    _no_subprocess(monkeypatch, p)
    before = {f.name for f in (p.ws.root / "models").iterdir()}
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, {"epochs": 1})
    r = p.augment_runs.run(r["id"])
    st = r["stages"]
    assert [st[s]["status"] for s in ("validate", "split", "version", "augment", "train")] == \
        ["done", "done", "done", "done", "running"], json.dumps(st, default=str)[:800]
    counts, aug = st["version"]["counts"], st["augment"]
    assert counts["test"] > 0 and counts["val"] > 0 and aug["val"] == counts["val"] and aug["test"] == counts["test"]
    job = p.training.get_job(r["job_id"])
    data_dir = Path(job["data_yaml"]).parent
    n_train = len(list((data_dir / "images" / "train").iterdir()))
    n_val = len(list((data_dir / "images" / "val").iterdir()))
    assert n_train == counts["train"] + aug["generated"] and n_val == counts["val"]       # val untouched
    assert job["augmentation"]["set_id"] == aug["set_id"] and job["augmentation"]["augmented_train"] == aug["generated"]
    assert not (data_dir / "images" / "test").exists()                                    # test never exported
    val_files = {f.name for f in (data_dir / "images" / "val").iterdir()}
    assert not any("__a" in f for f in val_files)                                         # no variant in val
    # training finished -> evaluation on the untouched VALIDATION split (once)
    w = tmp_path / "trained.pt"
    w.write_bytes(b"trained" * 10)
    m = p.models.register(w, "aug-trained", {"type": "trained", "dataset_version": r["dataset_version"]}, classes=cls)
    jj = p.training.get_job(r["job_id"])
    jj.update(status="completed", result_model_id=m["id"])
    from vision_platform.storage import write_json
    write_json(p.training.job_dir(r["job_id"]) / "job.json", jj)
    p.evaluation.models = FakeCache(FakeModel(p))
    r = p.augment_runs.advance(r["id"], lambda run: p.augment_runs.evaluate(run["id"]))
    # validation, then the untouched test split, then qualification; this product has no submitted recipe and the
    # weights are a placeholder, so a qualified model is NOT deployed (the deployment verification refuses it)
    assert r["stages"]["evaluate"]["status"] == "done" and r["stages"]["test"]["status"] == "done"
    assert r["status"] in ("done", "qualified", "not_qualified"), r.get("outcome")
    if r["status"] == "qualified":
        assert r["stages"]["deploy"]["status"] == "failed" and "submitted recipe" in r["stages"]["deploy"]["message"]
    rep = p.evaluation.get(r["stages"]["evaluate"]["evaluation_id"])
    assert rep["scope"]["splits"] == ["val"] and rep["simple"]["metrics"]                 # genuine metrics
    assert p.augment_runs.advance(r["id"], lambda run: pytest.fail("evaluated twice"))["status"] == r["status"]
    assert before <= {f.name for f in (p.ws.root / "models").iterdir()}                  # nothing removed


def test_run_stops_with_the_reason_when_originals_are_short(data):
    p, pid, vid, cls = data
    p.augment.set_settings(pid, vid, {"min_original_images": 100}, "default minimum")
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})
    r = p.augment_runs.run(r["id"])
    assert r["status"] == "failed" and r["stages"]["validate"]["status"] == "failed"
    assert "76 more annotated ORIGINAL" in r["stages"]["validate"]["message"]
    assert r["stages"]["split"]["status"] == "pending"                                    # nothing else ran


def test_poc2_assets_untouched_by_augmentation():
    for f, md5 in (("detector_v2/best.pt", "0bdaab8de851aa7d7d76a6ad551333dc"),
                   ("p2_p3_specialist_v2/model.onnx", "699dae30817c17c2e5a4256c8ce8c7c7")):
        path = ROOT / "engine" / "poc2" / "models" / f
        if path.exists():
            assert hashlib.md5(path.read_bytes()).hexdigest() == md5
