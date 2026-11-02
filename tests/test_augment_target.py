"""Augment & Train for practical CPU training: a TARGET number of generated variants per run (default 750), the
per-image count derived from the actual training originals (capped), train-only, 50 default epochs that are the
epochs the worker trains, and runs that a later settings change never alters.

Run:  python -m pytest tests/test_augment_target.py -q
"""
import json
from pathlib import Path

import pytest

from test_augment_train import _no_subprocess
from test_split_grouping import _add, _product
from vision_platform.services.augment import per_image_counts
from vision_platform.storage import write_json


# ---------------------------------------------------------------- the target calculation (different dataset sizes)
@pytest.mark.parametrize("n, target, cap, total, lo, hi", [
    (10, 750, 10, 100, 10, 10),          # few originals: the per-image cap limits the total (target not reached)
    (290, 750, 10, 750, 2, 3),           # 750 / 290 = 2.59 -> 170 images get 3, 120 get 2
    (750, 750, 10, 750, 1, 1),
    (1000, 750, 10, 750, 0, 1),          # many originals: 750 of them get one variant, the rest none
    (290, 0, 10, 0, 0, 0),               # target 0 = no augmentation
    (100, 750, 3, 300, 3, 3),            # a lower cap
])
def test_counts_for_dataset_sizes(n, target, cap, total, lo, hi):
    ids = [f"img_{i:05d}" for i in range(n)]
    c = per_image_counts(ids, target, cap, seed=0)
    assert sum(c.values()) == total and min(c.values()) == lo and max(c.values()) == hi
    assert sum(c.values()) <= target                                         # never more than the target
    if (n, target) == (290, 750):
        assert sum(1 for v in c.values() if v == 3) == 750 - 2 * 290
    assert per_image_counts(ids, target, cap, seed=0) == c                   # reproducible
    if 0 < target < n * cap and target % n:
        assert per_image_counts(ids, target, cap, seed=1) != c               # the seed picks the remainder


@pytest.fixture
def data(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, ["K1", "K2"])
    for g in range(12):
        for k in range(2):
            _add(p, tmp_path, pid, vid, f"s{g}_{k}.png", cls, group=f"session{g}")
    return p, pid, vid, cls


def _version(p, pid, vid):
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, seed=0, scope=(pid, vid))
    p.datasets.apply_split(plan["id"], confirm_overwrite=True)
    return p.datasets.create_version(None, "target test", scope=(pid, vid))


def test_defaults_and_preserved_settings(data):
    p, pid, vid, cls = data
    s = p.augment.settings(pid, vid)
    assert (s["target_variants"], s["multiplier"]) == (750, 10) and p.augment.acfg["default_epochs"] == 50
    # settings saved before the target existed keep their value (now the per-image maximum)
    write_json(p.augment._settings_path(pid, vid), {"multiplier": 4, "preset": "conservative", "seed": 3})
    s = p.augment.settings(pid, vid)
    assert (s["target_variants"], s["multiplier"], s["preset"], s["seed"]) == (750, 4, "conservative", 3)


def test_generation_follows_the_target_and_stays_in_train(data):
    p, pid, vid, cls = data
    p.augment.set_settings(pid, vid, {"min_original_images": 20, "target_variants": 20, "multiplier": 3}, "small")
    v = _version(p, pid, vid)
    train = [it for it in v["images"] if it["split"] == "train"]
    man = p.augment.generate(v["version"], pid, vid)
    assert man["requested"] == min(20, 3 * len(train)) and man["generated"] <= man["requested"] <= 20
    assert man["target_variants"] == 20 and man["per_image"]["max"] <= 3
    assert {o["source_image_id"] for o in man["outputs"]} <= {it["id"] for it in train}  # train only
    assert man["val_test_augmented"] == 0
    per, per_packet = {}, {}
    for o in man["outputs"]:
        if o["kind"] == "full":                       # the per-image maximum bounds FULL-FRAME variants
            per[o["source_image_id"]] = per.get(o["source_image_id"], 0) + 1
        else:                                         # packet crops: at most crops_per_packet of each packet
            k = (o["source_image_id"], o["parent_box"]["index"])
            per_packet[k] = per_packet.get(k, 0) + 1
    assert max(per.values()) <= 3
    assert not per_packet or max(per_packet.values()) <= p.augment.settings(pid, vid)["crops_per_packet"]
    assert man["settings"]["target_variants"] == 20 and man["settings"]["seed"] == 0     # reproducibility metadata


def _run(p, pid, vid, params, monkeypatch):
    _no_subprocess(monkeypatch, p)
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, params, auto=False)   # manual mode
    return r


@pytest.mark.parametrize("params, epochs", [({}, 50), ({"epochs": 23}, 23)])
def test_epochs_default_50_and_user_choice_reach_the_job(data, monkeypatch, params, epochs):
    p, pid, vid, cls = data
    p.augment.set_settings(pid, vid, {"min_original_images": 20, "target_variants": 30}, "small")
    r = _run(p, pid, vid, params, monkeypatch)
    assert r["train_params"]["epochs"] == epochs                              # stored with the run (shown)
    r = p.augment_runs.run(r["id"])
    job = p.training.get_job(r["job_id"])
    tr = r["stages"]["train"]
    assert job["params"]["epochs"] == epochs == tr["params"]["epochs"] == tr["requested_params"]["epochs"]
    # separate counts: originals, generated variants, effective training images
    a = job["augmentation"]
    assert tr["original_train"] == a["original_train"] and tr["augmented_train"] == a["augmented_train"]
    assert tr["effective_train"] == a["original_train"] + a["augmented_train"]
    data_dir = Path(job["data_yaml"]).parent
    assert len(list((data_dir / "images" / "train").iterdir())) == tr["effective_train"]
    assert len(list((data_dir / "images" / "val").iterdir())) == r["stages"]["version"]["counts"]["val"]


def test_a_settings_change_never_alters_a_started_run_or_job(data, monkeypatch):
    p, pid, vid, cls = data
    p.augment.set_settings(pid, vid, {"min_original_images": 20, "target_variants": 30, "multiplier": 2}, "run")
    r = _run(p, pid, vid, {"epochs": 7}, monkeypatch)
    p.augment.set_settings(pid, vid, {"target_variants": 5, "multiplier": 1}, "changed while the run starts")
    r = p.augment_runs.run(r["id"])
    man = p.augment.get_set(r["stages"]["augment"]["set_id"])
    assert man["settings"]["target_variants"] == 30 and man["settings"]["multiplier"] == 2   # the run's snapshot
    job_file = p.training.job_dir(r["job_id"]) / "job.json"
    before = json.loads(job_file.read_text(encoding="utf-8"))["params"]
    p.augment.set_settings(pid, vid, {"target_variants": 999}, "changed during training")
    assert json.loads(job_file.read_text(encoding="utf-8"))["params"] == before == {**before, "epochs": 7}


def test_panel_shows_counts_and_epochs_separately():
    js = (Path(__file__).resolve().parent.parent / "vision_platform/web/static/js/training.js").read_text(encoding="utf-8")
    assert 'id="a-target"' in js and "AUG.default_epochs" in js
    assert "tr.original_train" in js and "tr.augmented_train" in js and "tr.effective_train" in js
    assert "tr.params.epochs" in js and "tr.progress.epochs" in js
