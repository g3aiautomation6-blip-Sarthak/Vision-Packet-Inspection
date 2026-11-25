"""Product-scoped dataset versions and product-scoped data across the workflow pages.

  * every product variant has its OWN version sequence (v1, v2, ...) - the platform-wide internal number stays the
    stable key every stored reference uses (jobs, models, evaluations, augmentation sets);
  * allocation is concurrency-safe (in-process lock + a cross-process lock file + O_EXCL version files);
  * existing (legacy) versions are numbered per product once, without rewriting any version file;
  * training jobs, Model Check history, the audit trail and duplicate-run protection follow the selected product.

Run:  python -m pytest tests/test_product_isolation.py -q
"""
import json
import threading
from pathlib import Path

import pytest

from test_augment_train import _no_subprocess
from test_split_grouping import _add

ROOT = Path(__file__).resolve().parent.parent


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


@pytest.fixture
def two(platform, tmp_path):
    p = platform
    return p, _kit(p, tmp_path, "Kit Alpha", ["A1", "A2"]), _kit(p, tmp_path, "Kit Beta", ["B1"])


def _client(p):
    from vision_platform.web import create_app
    c = create_app(p).test_client()
    c.environ_base["HTTP_X_VP_REQUEST"] = "1"
    return c


def _data(r):
    assert r.status_code == 200, r.get_json()
    return r.get_json()["data"]


def test_stats_check_each_variants_classes_once_and_still_find_foreign_boxes(two, monkeypatch):
    p, (pa, va, _), (pb, vb, cls_b) = two
    calls = []
    real = p.datasets.variant_classes
    monkeypatch.setattr(p.datasets, "variant_classes", lambda *a: calls.append(a) or real(*a))
    s = p.datasets.stats()
    assert s["total"] == 12 and s["invalid"] == 0
    assert sorted(calls) == sorted([(pa, va), (pb, vb)])                  # not once per image: each call touches the disk
    alpha = p.datasets.list_images(product_id=pa)[0]["id"]
    p.datasets.get_annotation(alpha)["boxes"][0]["class_name"] = cls_b[0]  # another product's class on an Alpha image
    assert p.datasets.stats()["invalid"] == 1


# ---------------------------------------------------------------- independent sequences
def test_each_product_has_its_own_version_sequence(two):
    p, (pa, va, _), (pb, vb, _) = two
    order = [(pa, va), (pa, va), (pb, vb), (pa, va), (pb, vb)]
    made = [p.datasets.create_version(None, f"n{i}", scope=sc) for i, sc in enumerate(order)]
    assert [v["version"] for v in made] == [1, 2, 3, 4, 5]                            # internal key: unique, stable
    assert [v["product_version"] for v in made] == [1, 2, 1, 3, 2]                    # per product: v1, v2, ...
    refs = [p.datasets.version_ref(v["version"]) for v in made]
    assert [(r["product_id"], r["short"]) for r in refs] == [(pa, "v1"), (pa, "v2"), (pb, "v1"), (pa, "v3"), (pb, "v2")]
    assert refs[3]["label"].endswith("v3") and "Alpha" in refs[3]["label"] and "Beta" in refs[4]["label"]
    # the API used by the dropdowns: only the selected product's versions, labelled with ITS numbers
    c = _client(p)
    labels = _data(c.get("/api/datasets/version-labels"))
    assert labels["4"]["short"] == "v3" and labels["5"]["short"] == "v2"
    opts = _data(c.get("/api/training/options"))
    mine = [v for v in opts["versions"] if v["ref"]["product_id"] == pb]
    assert sorted(v["ref"]["product_version"] for v in mine) == [1, 2]


def test_concurrent_creation_never_reuses_a_number(two):
    """Two Platform instances on ONE workspace (= two server processes) creating versions at the same time."""
    p, (pa, va, _), (pb, vb, _) = two
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    q = Platform(load_config(readiness=p.cfg["readiness"], acceptance=p.cfg["acceptance"], evidence=p.cfg["evidence"]))
    assert q.ws.root == p.ws.root
    out, errors = [], []

    def make(plat, sc, k):
        try:
            for i in range(k):
                out.append(plat.datasets.create_version(None, "race", scope=sc))
        except Exception as e:                                                        # pragma: no cover
            errors.append(e)
    ts = [threading.Thread(target=make, args=(x, sc, 3)) for x in (p, q) for sc in ((pa, va), (pb, vb))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors, errors
    assert sorted(v["version"] for v in out) == list(range(1, 13))                   # 12 distinct internal numbers
    for sc in ((pa, va), (pb, vb)):
        pvs = sorted(v["product_version"] for v in out if (v["scope"]["product_id"], v["scope"]["variant_id"]) == sc)
        assert pvs == [1, 2, 3, 4, 5, 6], (sc, pvs)                                   # no gap, no duplicate
    files = list((p.datasets.root / "versions").glob("v*.json"))
    assert len(files) == 12 and not (p.datasets.root / "versions" / ".allocate.lock").exists()


def test_stale_lock_from_a_crashed_process_is_recovered(two):
    import os
    import time
    p, (pa, va, _), _ = two
    p.datasets.create_version(None, "first", scope=(pa, va))
    lock = p.datasets.root / "versions" / ".allocate.lock"
    lock.write_text("crashed")
    old = time.time() - 600
    os.utime(lock, (old, old))
    assert p.datasets.create_version(None, "after crash", scope=(pa, va))["product_version"] == 2


# ---------------------------------------------------------------- migration of existing versions
def test_legacy_versions_are_numbered_per_product_without_rewriting_them(two):
    p, (pa, va, _), (pb, vb, _) = two
    for sc in [(pa, va), (pb, vb), (pa, va), (pa, va), (pb, vb)]:
        p.datasets.create_version(None, "legacy", scope=sc)
    vdir = p.datasets.root / "versions"
    for f in vdir.glob("v*.json"):                                                    # make them look pre-migration
        d = json.loads(f.read_text(encoding="utf-8"))
        d.pop("product_version", None)
        d.pop("label", None)
        f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    (vdir / "product_versions.json").unlink(missing_ok=True)
    before = {f.name: f.read_bytes() for f in vdir.glob("v*.json")}
    idx = p.datasets.product_version_index()
    assert idx == {"1": 1, "2": 1, "3": 2, "4": 3, "5": 2}                           # creation order, per product
    assert {f.name: f.read_bytes() for f in vdir.glob("v*.json")} == before          # history never rewritten
    assert (vdir / "product_versions.json").exists()
    assert p.datasets.version_ref(4)["short"] == "v3" and p.datasets.get_version(4)["version"] == 4
    assert any(e["action"] == "dataset.version_index" for e in p.ws.read_audit(50))
    # stable: a second call changes nothing; a new version continues after the highest number of ITS product
    assert p.datasets.product_version_index() == idx
    nv = p.datasets.create_version(None, "new", scope=(pb, vb))
    assert (nv["version"], nv["product_version"]) == (6, 3)
    assert {f.name: f.read_bytes() for f in vdir.glob("v*.json") if f.name in before} == before


# ---------------------------------------------------------------- training references the product version
def test_training_job_records_the_product_version(two, monkeypatch, tmp_path):
    p, (pa, va, _), (pb, vb, _) = two
    _no_subprocess(monkeypatch, p)
    p.datasets.create_version(None, "a1", scope=(pa, va))
    vb1 = p.datasets.create_version(None, "b1", scope=(pb, vb))
    job = p.training.start(vb1["version"], {"type": "weights", "path": __file__}, epochs=7)
    ref = job["dataset_version_ref"]
    assert (ref["version"], ref["product_version"], ref["product_id"]) == (2, 1, pb)
    assert job["name"] == f"Candidate from {ref['label']}" and job["params"]["epochs"] == 7


def test_a_second_augment_and_train_run_is_refused(two, monkeypatch):
    p, (pa, va, _), (pb, vb, _) = two
    from vision_platform.services.augment import AugmentError
    r = p.augment_runs.create(pa, va, {"type": "weights", "path": __file__}, {"epochs": 3})
    assert r["status"] == "running" and r["train_params"]["epochs"] == 3
    with pytest.raises(AugmentError, match="already running for this product"):
        p.augment_runs.create(pa, va, {"type": "weights", "path": __file__})
    c = _client(p)
    res = c.post(f"/api/augment/{pa}/{va}/run", json={"base": {"type": "weights", "path": __file__}})
    assert res.status_code == 400 and "already running" in res.get_json()["error"]["message"]
    assert len(p.augment_runs.list(pa, va)) == 1                                       # no duplicate record


# ---------------------------------------------------------------- Model Check history and audit trail per product
def test_evaluations_and_audit_are_filtered_by_product(two):
    p, (pa, va, _), (pb, vb, _) = two
    va1 = p.datasets.create_version(None, "a1", scope=(pa, va))
    vb1 = p.datasets.create_version(None, "b1", scope=(pb, vb))
    from vision_platform.storage import write_json
    edir = p.ws.root / "evaluations"
    edir.mkdir(exist_ok=True)
    base = {"finished_at": "2026-10-23T10:00:00", "model_id": "m", "model_version": 1,
            "acceptance": {"passed": False, "summary": "x", "checks": []}, "metrics": {}}
    write_json(edir / "eval_a.json", {**base, "id": "eval_a", "scope": {"type": "dataset_version", "version": va1["version"]}})
    write_json(edir / "eval_b.json", {**base, "id": "eval_b", "scope": {"type": "dataset_version", "version": vb1["version"]}})
    c = _client(p)
    all_ = _data(c.get("/api/evaluations"))
    assert {e["id"] for e in all_} >= {"eval_a", "eval_b"}
    only_b = _data(c.get(f"/api/evaluations?product_id={pb}&variant_id={vb}"))
    assert [e["id"] for e in only_b] == ["eval_b"] and only_b[0]["product_id"] == pb
    # audit: events attributed to their product (versions, catalog, images) - never another product's
    ev = _data(c.get(f"/api/audit?product_id={pa}&variant_id={va}&platform=0&limit=2000"))
    assert ev and all(e["product_id"] == pa for e in ev)
    assert all(e["summary"] for e in ev)
    ev_b = _data(c.get(f"/api/audit?product_id={pb}&platform=0&limit=2000"))
    assert ev_b and all(e["product_id"] == pb for e in ev_b)
    assert not {json.dumps(e, sort_keys=True) for e in ev} & {json.dumps(e, sort_keys=True) for e in ev_b}
    assert all(e["type"] == "Dataset" for e in _data(c.get(f"/api/audit?product_id={pa}&type=Dataset&platform=0")))
    assert _data(c.get("/api/audit?from=2999-01-01")) == []


def test_settings_are_grouped_and_values_preserved(platform):
    c = _client(platform)
    s = _data(c.get("/api/settings"))
    groups = {f["group"] for f in s["editable"]}
    assert groups == {"Camera", "Training defaults", "Training resources", "Storage and backups"}
    before = {f["key"]: f["value"] for f in s["editable"]}
    r = c.put("/api/settings", json={"changes": {"training.batch": before["training.batch"] + 1}})
    assert r.status_code == 200
    after = {f["key"]: f["value"] for f in _data(c.get("/api/settings"))["editable"]}
    assert after["training.batch"] == before["training.batch"] + 1
    assert {k: v for k, v in after.items() if k != "training.batch"} == {k: v for k, v in before.items() if k != "training.batch"}
