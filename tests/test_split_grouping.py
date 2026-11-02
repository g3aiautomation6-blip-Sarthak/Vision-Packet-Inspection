"""Grouped, leakage-free splitting (datasets.plan_split / apply_split / create_version) for any product.

  * frames of one video and capture bursts (images seconds apart) without a recorded session become DERIVED source
    groups and stay whole; recorded groups always win;
  * the plan reports grouping, expected evaluation coverage, algorithm and seed; a plan that leaves a requested
    split empty is refused; nothing is written before apply;
  * apply records derived groups (marked derived); a NEW version carries the split manifest; existing versions are
    byte-identical; the integrity audit then shows no source spanning splits.

Run:  python -m pytest tests/test_split_grouping.py -q
"""
import hashlib

import cv2
import numpy as np
import pytest

from vision_platform.services.datasets import DatasetError
from vision_platform.services.integrity import version_integrity


def _product(p, codes):
    pr = p.catalog.add_product("Grouped kit")
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in codes]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    return pid, vid, [x["class_name"] for x in pts]


def _add(p, tmp_path, pid, vid, name, classes, split="train", group=None):
    img = np.random.randint(0, 255, (80, 120, 3), np.uint8)       # distinct content: not near-duplicates
    f = tmp_path / name
    cv2.imwrite(str(f), img)
    tags = {"product_id": pid, "variant_id": vid, **({"group": group} if group else {})}
    iid = p.datasets.import_images([f], tags, split)["imported"][0]
    p.datasets.save_annotation(iid, [{"class_name": c, "x1": 5 + 30 * k, "y1": 5, "x2": 30 + 30 * k, "y2": 40}
                                     for k, c in enumerate(classes)], expected_revision=None)
    return iid


def _sources(p, tmp_path, pid, vid, cls, n=10):
    """n videos (3 frames each) + n capture bursts (3 photos, 2 s apart) + n recorded sessions, all classes."""
    ids = {}
    for s in range(n):
        ids[f"video{s}"] = [_add(p, tmp_path, pid, vid, f"line{s}_frame_{k:05d}.png", cls) for k in range(3)]
        ids[f"burst{s}"] = [_add(p, tmp_path, pid, vid, f"WIN_202601{s + 10:02d}_10_00_{2 * k:02d}_Pro.png", cls)
                            for k in range(3)]
        ids[f"rec{s}"] = [_add(p, tmp_path, pid, vid, f"img_{s}_{k}.png", cls, group=f"session{s}") for k in range(3)]
    return ids


def test_derived_groups_stay_whole_and_new_version_is_recorded(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, ["A1", "B2", "C3", "D4"])                      # arbitrary names / count
    ids = _sources(p, tmp_path, pid, vid, cls)
    v_old = p.datasets.create_version(cls, "before", scope=(pid, vid))
    vf = p.datasets.root / "versions" / f"v{v_old['version']:04d}.json"
    old_hash = hashlib.md5(vf.read_bytes()).hexdigest()
    plan = p.datasets.plan_split({"train": 60, "val": 20, "test": 20}, seed=3, scope=(pid, vid))
    g = plan["grouping"]
    assert g["derived_groups"] == 20 and g["images_in_derived_groups"] == 60 and g["images_with_recorded_group"] == 30
    assert plan["leakage"]["groups_spanning_splits"] == 0 and plan["units"] == 30
    assert plan["coverage"]["need"] >= 1 and "classes" in plan["coverage"] and plan["based_on_version"] == v_old["version"]
    assert all(p.datasets.get_meta(i).get("group") is None for i in ids["video0"])   # nothing written yet
    rev = p.datasets.apply_split(plan["id"], confirm_overwrite=True)
    assert rev["groups_recorded"] == 60 and rev["algorithm"].startswith("group-level") and rev["seed"] == 3
    m = p.datasets.get_meta(ids["burst0"][0])
    assert m["group"].startswith("burst:") and m["group_source"] == "derived"
    assert p.datasets.get_meta(ids["rec0"][0])["group"] == "session0"               # recorded group untouched
    for key, members in ids.items():                                                  # every source in ONE split
        assert len({p.datasets.get_meta(i)["split"] for i in members}) == 1, key
    v_new = p.datasets.create_version(cls, "grouped", scope=(pid, vid))
    sm = v_new["split_manifest"]
    assert sm["revision"] == rev["revision"] and sm["seed"] == 3 and sm["grouping"]["capture_burst_s"] == 15.0
    assert hashlib.md5(vf.read_bytes()).hexdigest() == old_hash                      # old version untouched
    it = version_integrity(p.datasets, p.catalog, p.cfg, v_new["version"])
    assert it["independence"] == "verified" and not it["leakage"]
    assert any(f["check"] == "derived source groups" for f in it["findings"])


def test_grouping_is_configurable_and_missing_metadata_stays_unverified(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, ["X", "Y"])
    for s in range(6):
        for k in range(3):
            _add(p, tmp_path, pid, vid, f"WIN_202602{s + 10:02d}_09_00_{k:02d}_Pro.png", cls)
    for s in range(6):
        _add(p, tmp_path, pid, vid, f"no_time_{s}.png", cls)                         # no capture time at all
    on = p.datasets.plan_split({"train": 60, "val": 20, "test": 20}, scope=(pid, vid))
    off = p.datasets.plan_split({"train": 60, "val": 20, "test": 20}, scope=(pid, vid),
                                grouping={"video_frames": False, "capture_burst_s": 0})
    assert on["grouping"]["derived_groups"] == 6 and off["grouping"]["derived_groups"] == 0
    assert on["units"] == 12 and off["units"] == 24 and on["grouping"]["images_without_any_group"] == 6
    p.datasets.apply_split(on["id"], confirm_overwrite=True)
    v = p.datasets.create_version(cls, "", scope=(pid, vid))
    it = version_integrity(p.datasets, p.catalog, p.cfg, v["version"])
    assert it["independence"] == "unverified", (it["leakage"], it["findings"])


def test_a_plan_that_empties_a_split_is_refused(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, ["Q", "R"])
    for k in range(8):                                     # ONE capture burst: one independent source only
        _add(p, tmp_path, pid, vid, f"WIN_20260301_08_00_{k:02d}_Pro.png", cls)
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, scope=(pid, vid))
    assert plan["units"] == 1 and plan["coverage"]["empty_splits"] and "independent" in plan["warnings"][0]
    with pytest.raises(DatasetError, match="independent source unit"):
        p.datasets.apply_split(plan["id"], confirm_overwrite=True)


def test_two_previews_in_the_same_second_never_collide(platform, tmp_path):
    """Plan ids were md5(seed, ratios, count, 1-second time): a second preview replaced the first silently."""
    p = platform
    pid, vid, cls = _product(p, ["M", "N"])
    for s in range(6):
        _add(p, tmp_path, pid, vid, f"src_{s}.png", cls, group=f"g{s}")
    a = p.datasets.plan_split({"train": 60, "val": 20, "test": 20}, scope=(pid, vid))
    b = p.datasets.plan_split({"train": 60, "val": 20, "test": 20}, scope=(pid, vid), grouping={"capture_burst_s": 0})
    assert a["id"] != b["id"] and p.datasets._plans[a["id"]]["grouping"]["capture_burst_s"] == 15.0
