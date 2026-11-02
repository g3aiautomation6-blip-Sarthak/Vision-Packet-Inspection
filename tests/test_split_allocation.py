"""Group-level split ALLOCATION (datasets.allocate_units / plan_split / apply_split): whole independent units to
train / val / test as close to the ratios as unit sizes allow, class-aware, never an empty requested split shown
as a success.

Root cause of the bug (0.1KW: 205 / 59 / 0 for 70 / 15 / 15): the remaining units were assigned in a random order
to the split with the largest ABSOLUTE image deficit - train's large target always wins, so small held-out splits
starve; and an infeasible three-way split (classes present in only one independent unit) was shown like a result.

Run:  python -m pytest tests/test_split_allocation.py -q
"""
import hashlib

import cv2
import numpy as np
import pytest

from test_split_grouping import _add, _product
from vision_platform.services.datasets import DatasetError, allocate_units

R = {"train": 70, "val": 15, "test": 15}


def _pct(feas):
    tot = sum(feas["images"].values())
    return {s: 100 * n / tot for s, n in feas["images"].items()}


# ---------------------------------------------------------------- the allocator itself
def test_old_failure_shape_now_gets_a_test_split():
    # many small units seen before one big one: the old greedy filled train with the small ones, then gave the big
    # one to train as well (largest absolute deficit) -> test 0
    sizes = [5, 6, 4, 7, 5, 6, 200, 8, 9]
    cls = [{"A": 1}] * len(sizes)
    where, f = allocate_units(sizes, cls, R)
    assert f["status"] == "ok" and all(f["images"][s] > 0 for s in R)
    assert where[sizes.index(200)] == "train"


@pytest.mark.parametrize("seed", range(5))
def test_ratios_close_to_70_15_15_with_many_units(seed):
    rng = np.random.default_rng(seed)
    sizes = [int(x) for x in rng.integers(3, 30, 40)]
    cls = [{c: 1 for c in ("A", "B", "C") if rng.random() < 0.7} or {"A": 1} for _ in sizes]
    where, f = allocate_units(sizes, cls, R)
    p = _pct(f)
    assert f["status"] == "ok"
    assert abs(p["train"] - 70) <= 4 and abs(p["val"] - 15) <= 4 and abs(p["test"] - 15) <= 4, p


def test_class_representation_and_single_unit_classes_stay_in_train():
    sizes = [50, 10, 10, 10, 10, 10, 40]
    cls = [{"A": 1, "B": 1}, {"A": 1}, {"A": 1}, {"B": 1}, {"B": 1}, {"C": 1}, {"A": 1, "B": 1}]
    where, f = allocate_units(sizes, cls, R)
    held = {s: {c for i, cs in enumerate(cls) if where[i] == s for c in cs} for s in R}
    assert {"A", "B"} <= held["val"] and {"A", "B"} <= held["test"] and {"A", "B", "C"} <= held["train"]
    assert where[5] == "train"                                  # C is in one unit: never held out
    assert f["status"] == "limited" and any(m.startswith("C: in 1 independent unit") for m in f["messages"])


def test_too_few_units_is_reported_not_hidden():
    where, f = allocate_units([30, 20], [{"A": 1}, {"A": 1}], R)
    assert f["status"] == "insufficient" and (f["images"]["test"] == 0 or f["images"]["val"] == 0)
    assert any("only 2 independent unit(s) for 3 splits" in m for m in f["messages"])
    # the 0.1KW shape: 3 units, two classes each in ONE unit -> no unit can be held out for test
    where, f = allocate_units([153, 59, 52], [{"P2": 148, "P3": 99}, {"P3": 59}, {"P1": 52}], R)
    assert where == ["train", "val", "train"] and f["status"] == "insufficient"
    assert any(m.startswith("test: no independent unit can be held out") and "P1" in m and "P2" in m
               for m in f["messages"])
    # a two-way split of the same data is possible (and says which classes cannot be validated)
    where, f = allocate_units([153, 59, 52], [{"P2": 148, "P3": 99}, {"P3": 59}, {"P1": 52}],
                              {"train": 85, "val": 15, "test": 0})
    assert f["status"] == "limited" and f["images"]["val"] == 59


# ---------------------------------------------------------------- end to end: preview -> apply
def _dataset(p, tmp_path, n_groups=20, per_group=3, codes=("A1", "B2", "C3")):
    pid, vid, cls = _product(p, list(codes))
    groups = {}
    for g in range(n_groups):
        cs = [c for k, c in enumerate(cls) if (g + k) % 3 != 2] or cls[:1]     # each class in ~2/3 of the groups
        groups[f"session{g}"] = [_add(p, tmp_path, pid, vid, f"g{g}_{k}.png", cs, group=f"session{g}")
                                 for k in range(per_group + g % 3)]
    return pid, vid, cls, groups


def test_plan_70_15_15_groups_intact_classes_represented_and_apply_equals_preview(platform, tmp_path):
    p = platform
    pid, vid, cls, groups = _dataset(p, tmp_path)
    plan = p.datasets.plan_split(R, seed=7, scope=(pid, vid))
    ps, total = plan["summary"]["per_split"], sum(len(v) for v in groups.values())
    assert plan["feasibility"]["status"] == "ok" and not plan["coverage"]["empty_splits"]
    for s, want in R.items():
        assert ps[s]["images"] > 0 and abs(100 * ps[s]["images"] / total - want) <= 6, ps
        assert ps[s]["groups"] >= 1
    assert sum(ps[s]["groups"] for s in R) == len(groups)                     # groups = independent units
    for c in cls:                                                             # every class in every split
        assert all(plan["summary"]["per_class"][c][s] > 0 for s in R), plan["summary"]["per_class"]
    again = p.datasets.plan_split(R, seed=7, scope=(pid, vid))               # same seed -> same allocation
    a1 = p.datasets._plans[plan["id"]]["assignment"]
    assert p.datasets._plans[again["id"]]["assignment"] == a1
    p.datasets.apply_split(plan["id"])
    for g, ids in groups.items():
        splits = {p.datasets.get_meta(i)["split"] for i in ids}
        assert len(splits) == 1, (g, splits)                                 # a group never spans splits
        assert all(p.datasets.get_meta(i)["split"] == a1[i] for i in ids)    # applied == previewed


def test_near_duplicates_stay_together(platform, tmp_path):
    p = platform
    pid, vid, cls, groups = _dataset(p, tmp_path, n_groups=12)
    base = np.random.randint(0, 255, (80, 120, 3), np.uint8)
    dup_ids = []
    for k in range(4):                                                        # near-identical photos, no group
        f = tmp_path / f"near_{k}.png"
        img = base.copy()
        img[0, 0] = (k * 7) % 255                                             # different file, same picture
        cv2.imwrite(str(f), img)
        iid = p.datasets.import_images([f], {"product_id": pid, "variant_id": vid}, "train")["imported"][0]
        p.datasets.save_annotation(iid, [{"class_name": cls[0], "x1": 5, "y1": 5, "x2": 30, "y2": 40}],
                                   expected_revision=None)
        dup_ids.append(iid)
    plan = p.datasets.plan_split(R, seed=1, scope=(pid, vid), grouping={"capture_burst_s": 0})
    a = p.datasets._plans[plan["id"]]["assignment"]
    assert len({a[i] for i in dup_ids}) == 1 and plan["units_merged_by_near_duplicates"] >= 3
    assert plan["leakage"]["near_duplicate_pairs_across_splits"] == 0


def test_too_few_groups_preview_reports_and_apply_refuses_and_version_kept(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, ["X1", "X2"])
    a = [_add(p, tmp_path, pid, vid, f"a{k}.png", cls, group="only-session-a") for k in range(6)]
    b = [_add(p, tmp_path, pid, vid, f"b{k}.png", cls[:1], group="only-session-b") for k in range(3)]
    v = p.datasets.create_version(cls, "before", scope=(pid, vid))
    vf = p.datasets.root / "versions" / f"v{v['version']:04d}.json"
    h = hashlib.md5(vf.read_bytes()).hexdigest()
    before = {i: p.datasets.get_meta(i)["split"] for i in a + b}
    plan = p.datasets.plan_split(R, seed=0, scope=(pid, vid))
    f = plan["feasibility"]
    assert f["status"] == "insufficient" and plan["coverage"]["empty_splits"]
    assert any("independent unit" in m for m in plan["warnings"])
    with pytest.raises(DatasetError, match="independent source unit"):
        p.datasets.apply_split(plan["id"])
    assert {i: p.datasets.get_meta(i)["split"] for i in a + b} == before     # nothing written
    assert hashlib.md5(vf.read_bytes()).hexdigest() == h                     # frozen version untouched
