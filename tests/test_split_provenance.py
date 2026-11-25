"""Recording provenance, independent splitting and honest limited-data handling - generic products / classes.

  * single-packet, multi-packet, mixed-class and repeated-class images are annotated and exported as YOLO lines;
  * an import batch is never a recording session; recorded sessions and video frames always stay together, also
    with burst gap 0; missing capture metadata = single-image units, reported as such;
  * near-identical images are merged only when they show the SAME packets (whole-frame hashes of different packets
    held against one background collide - the 2 kW failure);
  * the split diagnosis explains per class images / instances / independent units / units per split and the
    smallest action; a class captured in one session makes production qualification impossible;
  * an experimental run exists only on explicit request: temporal hold-out inside sessions, no test, the model is
    marked experimental and can never be approved; a normal run stops at the split with the diagnosis.

Run:  python -m pytest tests/test_split_provenance.py -q
"""
import cv2
import numpy as np
import pytest

from test_augment_train import _no_subprocess
from test_qualified_workflow import _complete, _go
from test_services import FakeCache, FakeModel
from vision_platform.services import training_plan as tplan
from vision_platform.services.models import ModelError


def _product(p, codes=("A1", "A2", "A3")):
    pr = p.catalog.add_product("Provenance kit")
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in codes]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    return pid, vid, [x["class_name"] for x in pts]


def _img(tmp_path, name, seed, base=None):
    rng = np.random.default_rng(seed)
    img = base.copy() if base is not None else rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    if base is not None:                                     # a near-identical frame: tiny noise only
        img = np.clip(img.astype(int) + rng.integers(-2, 3, img.shape), 0, 255).astype(np.uint8)
    f = tmp_path / name
    cv2.imwrite(str(f), img)
    return f, img


def _import(p, pid, vid, files, group=None):
    tags = {"product_id": pid, "variant_id": vid, **({"group": group} if group else {})}
    return p.datasets.import_images(files, tags, "train")["imported"]


def _box(c, k=0, k2=None):
    x = 5 + 40 * k
    return {"class_name": c, "x1": x, "y1": 5, "x2": x + 30, "y2": 40}


def _ann(p, ids, boxes):
    for i in ids:
        p.datasets.save_annotation(i, boxes, expected_revision=None)


def _ts(n):   # a Windows Camera file name with a capture time (minute n)
    return f"WIN_20261026_{10 + n // 60:02d}_{n % 60:02d}_00_Pro.png"


# ---------------------------------------------------------------- annotation: zero / one / many objects per image
def test_single_multi_and_repeated_packets_are_annotated_and_exported(platform, tmp_path):
    p = platform
    pid, vid, (a, b, c) = _product(p)
    files = [_img(tmp_path, f"img{i}.png", i)[0] for i in range(4)]
    ids = _import(p, pid, vid, files)
    p.datasets.save_annotation(ids[0], [_box(a)], expected_revision=None)                     # one packet
    p.datasets.save_annotation(ids[1], [_box(a, 0), _box(b, 1), _box(c, 2)], expected_revision=None)   # three classes
    p.datasets.save_annotation(ids[2], [_box(b, 0), _box(b, 1)], expected_revision=None)      # same class twice
    p.datasets.save_annotation(ids[3], [], negative=True, expected_revision=None)              # nothing visible
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    out, n = p.datasets.export_yolo(v["version"], tmp_path / "yolo", splits=("train", "val", "test"))
    order = v["classes"]
    lines = {i: (tmp_path / "yolo" / "labels" / "train" / f"{p.datasets.get_meta(i)['file'].rsplit('.', 1)[0]}.txt")
             .read_text().split("\n") for i in ids}
    ids_of = lambda i: sorted(int(x.split()[0]) for x in lines[i] if x.strip())   # noqa: E731
    assert ids_of(ids[0]) == [order.index(a)]
    assert ids_of(ids[1]) == sorted(order.index(x) for x in (a, b, c))
    assert ids_of(ids[2]) == [order.index(b)] * 2
    assert ids_of(ids[3]) == []
    d = p.datasets.split_diagnosis((pid, vid))
    assert d["classes"][b]["instances"] == 3 and d["classes"][b]["images"] == 2
    assert d["classes"][a]["multi_packet_images"] == 1


# ---------------------------------------------------------------- provenance -> independent units
def test_import_batch_is_not_a_session_and_sessions_videos_stay_together(platform, tmp_path):
    p = platform
    pid, vid, (a, b, c) = _product(p)
    batch = [_img(tmp_path, _ts(10 * k), 10 + k)[0] for k in range(6)]          # 6 photos, 10 minutes apart
    ids = _import(p, pid, vid, batch)                                             # imported TOGETHER
    batch_ids = {p.datasets.get_meta(i).get("import_batch_id") for i in ids}
    assert len(batch_ids) == 1 and next(iter(batch_ids))                         # one import batch
    assert all(p.datasets.get_meta(i).get("recording_session_id") is None for i in ids)
    _ann(p, ids, [_box(a)])
    sess = [_img(tmp_path, f"s{k}.png", 50 + k)[0] for k in range(4)]
    sid = _import(p, pid, vid, sess, group="session one")                         # one recorded session
    assert {p.datasets.get_meta(i).get("recording_session_id") for i in sid} == {"session one"}
    assert next(iter(batch_ids)) != p.datasets.get_meta(sid[0]).get("import_batch_id")
    _ann(p, sid, [_box(b)])
    frames = [_img(tmp_path, f"clip_frame_{k:04d}.png", 80 + k)[0] for k in range(5)]
    fid = _import(p, pid, vid, frames)                                            # frames of one video
    _ann(p, fid, [_box(c)])
    for gap in (15, 0):                                                           # burst gap 0 keeps sessions / videos
        plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, scope=(pid, vid),
                                     grouping={"capture_burst_s": gap})
        assert plan["units"] == 6 + 1 + 1, gap
    d = p.datasets.split_diagnosis((pid, vid))
    assert d["classes"][a]["independent_units"] == 6                              # separate photos stay separate
    assert d["classes"][b]["unit_kinds"] == {"recorded session": 1}
    assert d["classes"][c]["unit_kinds"] == {"video": 1}
    assert all(p.datasets.get_meta(i).get("group") in (None, "") for i in ids)    # no session invented at import


def test_capture_burst_groups_photos_seconds_apart_and_missing_time_is_single(platform, tmp_path):
    p = platform
    pid, vid, (a, b, c) = _product(p)
    burst = [_img(tmp_path, f"WIN_20261026_10_31_{s:02d}_Pro.png", 100 + s)[0] for s in range(0, 10, 1)]
    bid = _import(p, pid, vid, burst)
    _ann(p, bid, [_box(a)])
    loose = [_img(tmp_path, f"photo_{k}.png", 200 + k)[0] for k in range(3)]       # no capture time anywhere
    lid = _import(p, pid, vid, loose)
    _ann(p, lid, [_box(b)])
    d = p.datasets.split_diagnosis((pid, vid))
    assert d["classes"][a]["independent_units"] == 1 and d["classes"][a]["unit_kinds"] == {"time-gap burst": 1}
    assert d["classes"][b]["unit_kinds"] == {"single image": 3}                   # independence unverified, reported
    d0 = p.datasets.split_diagnosis((pid, vid), grouping={"capture_burst_s": 0})
    assert d0["classes"][a]["independent_units"] == 10                            # gap 0 = no burst grouping ...
    assert d0["classes"][a]["unit_kinds"] == {"single image": 10}                 # ... and says so


def test_preview_and_readiness_share_derived_groups_and_list_unverified_images(platform, tmp_path):
    p = platform
    pid, vid, (a, b, c) = _product(p)
    files = [_img(tmp_path, f"WIN_20261026_10_31_{s:02d}_Pro.png", 300 + s)[0] for s in (0, 2, 4)]
    ids = _import(p, pid, vid, files)
    _ann(p, ids, [_box(a)])
    p.datasets.update_tags([ids[0]], split="train")
    p.datasets.update_tags(ids[1:], split="val")

    plan = p.datasets.plan_split({"train": 70, "val": 30, "test": 0}, scope=(pid, vid))
    assert plan["grouping"]["images_with_recorded_group"] == 0
    assert plan["grouping"]["images_without_recorded_session"] == 3
    assert {x["id"] for x in plan["grouping"]["unverified_images"]} == set(ids)
    assert plan["independent_units_by_class"][a]["total"] == 1
    assert plan["leakage"]["groups_spanning_splits"] == 0

    report = p.datasets.readiness([a], scope=(pid, vid))
    integrity = next(x for x in report["checks"] if x["check"] == "split integrity")
    assert integrity["level"] == "warning" and integrity["count"] == 1
    groups = next(x for x in report["checks"] if x["check"] == "recording groups")
    assert groups["level"] == "warning"
    assert set(groups["images"]) == set(ids[1:])
    diagnosis = p.datasets.split_diagnosis((pid, vid), {"train": 70, "val": 30, "test": 0})
    assert diagnosis["classes"][a]["independent_units"] == 1
    assert diagnosis["provenance"]["unverified_image_count"] == 3
    assert {x["id"] for x in diagnosis["provenance"]["unverified_images"]} == set(ids)


def test_recording_session_id_is_authoritative_when_group_is_missing(platform, tmp_path):
    p = platform
    pid, vid, (a, b, c) = _product(p)
    files = [_img(tmp_path, f"photo_{k}.png", 200 + k)[0] for k in range(3)]
    ids = _import(p, pid, vid, files)
    p.datasets.update_tags(ids[:2], recording_session_id="session-one")
    p.datasets.update_tags([ids[2]], recording_session_id="session-two")
    _ann(p, ids, [_box(a)])
    d = p.datasets.split_diagnosis((pid, vid))
    assert p.datasets.session_of(p.datasets.get_meta(ids[0])) == "session-one"
    assert d["classes"][a]["independent_units"] == 2
    assert d["classes"][a]["unit_kinds"] == {"recorded session": 2}


def test_near_duplicates_merge_only_when_they_show_the_same_packets(platform, tmp_path):
    p = platform
    pid, vid, (a, b, c) = _product(p)
    f0, base = _img(tmp_path, "base.png", 1)
    f1, _ = _img(tmp_path, "same_packet.png", 2, base)                           # near-identical, same packet
    f2, _ = _img(tmp_path, "other_packet.png", 3, base)                          # near-identical, ANOTHER packet
    i0, i1, i2 = _import(p, pid, vid, [f0, f1, f2])
    p.datasets.save_annotation(i0, [_box(a)], expected_revision=None)
    p.datasets.save_annotation(i1, [_box(a)], expected_revision=None)
    p.datasets.save_annotation(i2, [_box(b)], expected_revision=None)
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, scope=(pid, vid), grouping={"capture_burst_s": 0})
    assert plan["units"] == 2 and plan["near_duplicates_not_merged_different_packets"] == 2
    p.datasets.update_tags([i0], split="train")
    p.datasets.update_tags([i1, i2], split="test")
    near = {x[0] for x in p.datasets.near_duplicates(p.datasets.scope_images((pid, vid)))}
    assert near == {i1}                                                           # the other packet is no leakage


# ---------------------------------------------------------------- the diagnosis and honest limits
def _sessions(p, tmp_path, pid, vid, cls, per_class):
    k = 0
    for c, n in zip(cls, per_class):
        for s in range(n):
            files = [_img(tmp_path, f"{c}_{s}_{j}.png", 1000 + k * 10 + j)[0] for j in range(4)]
            _ann(p, _import(p, pid, vid, files, group=f"{c} session {s}"), [_box(c)])
            k += 1


def test_a_class_from_one_session_makes_qualification_impossible_and_says_why(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p)
    _sessions(p, tmp_path, pid, vid, cls, (4, 4, 1))
    d = p.datasets.split_diagnosis((pid, vid))
    issue = [i for i in d["issues"] if i["kind"] == "insufficient_groups"]
    assert [i["class"] for i in issue] == [cls[2]] and "2 more separate session" in issue[0]["action"]
    assert not d["test_evaluable"] and not d["qualification_possible"] and d["experimental_possible"]
    assert d["status"].startswith("experimental training only")
    chk = next(c for c in p.datasets.readiness(cls, scope=(pid, vid))["checks"] if c["check"] == "independent evaluation")
    assert chk["level"] == "warning" and cls[2] in chk["message"]


def test_enough_sessions_give_every_class_independent_val_and_test(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p)
    _sessions(p, tmp_path, pid, vid, cls, (5, 5, 5))
    d = p.datasets.split_diagnosis((pid, vid))
    assert d["qualification_possible"] and d["status"] == "ready for production qualification"
    for c in cls:
        per = d["classes"][c]["units_per_split"]
        assert per["train"] >= 1 and per["val"] >= 1 and per["test"] >= 1, (c, per)


def test_time_gaps_alone_never_establish_independent_evaluation(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p)
    ids = []
    for k, minute in enumerate((0, 20, 40)):
        f = _img(tmp_path, f"WIN_20261026_10_{minute:02d}_00_Pro.png", 800 + k)[0]
        iid = _import(p, pid, vid, [f])[0]
        _ann(p, [iid], [_box(c, j) for j, c in enumerate(cls)])
        ids.append(iid)
    d = p.datasets.split_diagnosis((pid, vid))
    assert d["plan"]["units"] == 3
    assert not d["test_evaluable"] and not d["qualification_possible"]
    assert d["status"] == "trainable, but capture-session independence is unverified"
    assert all(d["classes"][c]["unverified_units"] == 3 for c in cls)


def test_session_corrections_are_recorded(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p)
    ids = _import(p, pid, vid, [_img(tmp_path, f"x{k}.png", k)[0] for k in range(2)])
    p.datasets.update_tags(ids, group="morning session")
    p.datasets.update_tags(ids[:1], group="afternoon session")
    m = p.datasets.get_meta(ids[0])
    assert m["group"] == "afternoon session" and m["group_source"] == "manual"
    assert [h["to"] for h in m["group_history"]] == ["morning session", "afternoon session"]
    p.datasets.update_tags(ids[:1], group=None)
    assert p.datasets.get_meta(ids[0])["group"] is None and p.datasets.get_meta(ids[0])["group_history"][-1]["to"] is None


# ---------------------------------------------------------------- Augment & Train: blocked / experimental
@pytest.fixture
def limited(platform, tmp_path, monkeypatch):
    p = platform
    _no_subprocess(monkeypatch, p)
    monkeypatch.setattr(tplan, "hardware", lambda: {"logical_cores": 16, "physical_cores": 10, "ram_total_gb": 16.0,
                                                    "ram_available_gb": 8.0, "cuda": False, "torch": "2.x+cpu"})
    pid, vid, cls = _product(p)
    for c in cls:                                        # every class in ONE continuous session of 8 photos
        files = [_img(tmp_path, f"WIN_20261026_10_{cls.index(c) * 5:02d}_{s:02d}_Pro.png", 300 + cls.index(c) * 20 + s)[0]
                 for s in range(8)]
        _ann(p, _import(p, pid, vid, files), [_box(c)])
    p.augment.set_settings(pid, vid, {"min_original_images": 10, "target_variants": 0, "multiplier": 0}, "test")
    fake = FakeModel(p)
    p.evaluation.models = p.inspection.models = FakeCache(fake)
    return p, pid, vid, cls


def test_missing_evidence_restricts_qualification_not_training(limited, tmp_path):
    """The normal Augment & Train on data without verified sessions TRAINS - as EXPERIMENTAL, never qualified."""
    p, pid, vid, cls = limited
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})     # NOT asked to be experimental
    r = p.augment_runs.run(r["id"])
    assert r["stages"]["split"]["status"] == "done" and r["stages"]["train"]["status"] == "running"
    assert r["experimental"] and "qualification is not possible" in r["experimental_auto"]
    assert all(not str(m.get("recording_session_id") or "") for m in p.datasets.scope_images((pid, vid)))  # nothing invented
    m = _complete(p, r, tmp_path, "auto")
    r = _go(p, r["id"])
    assert r["status"] == "experimental" and r["stages"]["qualify"]["status"] == "skipped"
    assert p.models.lifecycle(p.models.get_model(m["id"])) == "EXPERIMENTAL"
    with pytest.raises(ModelError, match="EXPERIMENTAL"):
        p.models.approve(m["id"])


def test_experimental_run_is_marked_everywhere_and_never_approvable(limited, tmp_path):
    p, pid, vid, cls = limited
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, experimental=True)
    r = p.augment_runs.run(r["id"])
    assert r["stages"]["train"]["status"] == "running", r["stages"]["split"]
    v = p.datasets.get_version(r["dataset_version"])
    assert v["split_manifest"]["experimental"] and "EXPERIMENTAL" in v["split_manifest"]["algorithm"]
    # test = the LATEST frames of each session (temporal hold-out), flagged same-session - never independent
    assert v["split_manifest"]["experimental_test"] == "same_session"
    for c in cls:
        mine = sorted((it for it in v["images"] if p.datasets.version_annotation(it)["boxes"][0]["class_name"] == c),
                      key=lambda it: p.datasets.get_meta(it["id"])["original_name"])
        order = [it["split"] for it in mine]
        assert "test" in order and order == sorted(order, key=["train", "val", "test"].index), order
    for c in cls:                                                                 # validation = later frames of each session
        vals = [it for it in v["images"] if it["split"] == "val"
                and p.datasets.version_annotation(it)["boxes"][0]["class_name"] == c]
        assert vals
    m = _complete(p, r, tmp_path, "exp")
    r = _go(p, r["id"])
    assert r["status"] == "experimental" and "training fit only" in r["outcome"]
    assert r["stages"]["test"]["status"] == "done" and r["stages"]["deploy"]["status"] == "skipped"
    assert "NOT independent" in r["experimental_report"]["test_kind"]
    assert p.models.get_model(m["id"])["experimental"]
    with pytest.raises(ModelError, match="EXPERIMENTAL"):
        p.models.approve(m["id"])
    rep = p.evaluation.get(r["stages"]["evaluate"]["evaluation_id"])
    from vision_platform.services.eval_integrity import integrity_flags
    codes = {f["code"] for f in integrity_flags(rep, p.models.get_model(m["id"]), p.models, p.datasets, p.cfg)}
    assert {"experimental_split", "experimental_model"} <= codes


# ---------------------------------------------------------------- experimental training: safe, honest, never production
def test_experimental_same_session_validation_is_scored_and_reported_as_not_independent(limited, tmp_path):
    p, pid, vid, cls = limited
    r = _go_exp(p, pid, vid, tmp_path)
    assert r["experimental_validation"] == "same_session" and "NOT independent" in r["experimental_mode"]
    rep = p.evaluation.get(r["stages"]["evaluate"]["evaluation_id"])
    assert rep["summary"]["images"] > 0                                           # scored, not silently emptied
    assert rep["excluded"]["same_session_kept_not_independent"] == rep["summary"]["images"]
    assert any("same capture sessions" in n for n in rep["notes"])
    xr = r["experimental_report"]
    assert xr["validation_kind"].startswith("same-session") and {c["class"] for c in xr["validation"]} == set(cls)
    assert all(c["instances"] > 0 for c in xr["validation"]) and "session" in xr["data_needed"]
    assert any("NOT" in x or "SAME" in x for x in xr["limitations"])


def _go_exp(p, pid, vid, tmp_path):
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, experimental=True)
    r = p.augment_runs.run(r["id"])
    assert r["stages"]["train"]["status"] == "running", r["stages"]["split"]
    _complete(p, r, tmp_path, "exp")
    return _go(p, r["id"])


def test_experimental_uses_independent_validation_when_every_class_has_two_sessions(platform, tmp_path, monkeypatch):
    p = platform
    _no_subprocess(monkeypatch, p)
    pid, vid, cls = _product(p)
    _sessions(p, tmp_path, pid, vid, cls, (2, 2, 2))                               # 2 sessions: no honest test
    p.augment.set_settings(pid, vid, {"min_original_images": 10, "target_variants": 0, "multiplier": 0}, "test")
    p.evaluation.models = p.inspection.models = FakeCache(FakeModel(p))
    assert not p.datasets.split_diagnosis((pid, vid))["test_evaluable"]
    r = _go_exp(p, pid, vid, tmp_path)
    assert r["experimental_validation"] == "independent" and r["status"] == "experimental"
    v = p.datasets.get_version(r["dataset_version"])
    by = {}
    for it in v["images"]:
        by.setdefault(p.datasets.get_meta(it["id"])["group"], set()).add(it["split"])
    assert all(len(s) == 1 for s in by.values())                                  # no session on both sides
    rep = p.evaluation.get(r["stages"]["evaluate"]["evaluation_id"])
    assert "same_session_kept_not_independent" not in rep["excluded"]              # normal held-out rules
    assert r["experimental_report"]["validation_kind"].startswith("independent")


def test_experimental_is_refused_when_a_production_split_exists(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p)
    _sessions(p, tmp_path, pid, vid, cls, (4, 4, 4))
    from vision_platform.services.augment import AugmentError
    with pytest.raises(AugmentError, match="production split"):
        p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, experimental=True)


def test_an_independent_test_of_an_earlier_version_stays_untouched(platform, tmp_path, monkeypatch):
    p = platform
    _no_subprocess(monkeypatch, p)
    pid, vid, cls = _product(p)
    _sessions(p, tmp_path, pid, vid, cls[:2] + [cls[2]], (4, 4, 0))                 # A, B: honest split; C: none yet
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, scope=(pid, vid))
    p.datasets.apply_split(plan["id"], confirm_overwrite=True)
    v1 = p.datasets.create_version(None, "honest A/B", scope=(pid, vid))
    test_ids = {it["id"] for it in v1["images"] if it["split"] == "test"}
    assert test_ids and p.datasets.protected_test_images((pid, vid)) == test_ids
    files = [_img(tmp_path, f"c_only_{j}.png", 9000 + j)[0] for j in range(6)]     # C arrives: one session only
    _ann(p, _import(p, pid, vid, files, group="C session 0"), [_box(cls[2])])
    p.augment.set_settings(pid, vid, {"min_original_images": 10, "target_variants": 0, "multiplier": 0}, "test")
    p.evaluation.models = p.inspection.models = FakeCache(FakeModel(p))
    r = _go_exp(p, pid, vid, tmp_path)
    v = p.datasets.get_version(r["dataset_version"])
    assert {it["id"] for it in v["images"] if it["split"] == "test"} == test_ids    # still test, never trained on
    job = p.training.get_job(r["job_id"])
    assert not ({p.datasets.get_meta(i)["sha1"] for i in test_ids} &
                set(__import__("json").loads((p.training.job_dir(job["id"]) / "training_images.json").read_text())))
    assert r["status"] == "experimental", (r.get("outcome"), {k: r["stages"][k] for k in ("evaluate", "test", "qualify")})
    assert r["stages"]["test"]["status"] == "done" and r["experimental_report"]["test"]
    m = p.models.get_model(r["model_id"])
    assert m["experimental"] and m["status"] == "candidate"                       # never approved / deployed
    assert not p.models.registry().get("product_deployments")


def test_experimental_run_keeps_the_memory_safeguard(limited, monkeypatch):
    p, pid, vid, cls = limited
    monkeypatch.setattr(tplan, "hardware", lambda: {"logical_cores": 16, "physical_cores": 10, "ram_total_gb": 16.0,
                                                    "ram_available_gb": 2.5, "cuda": False, "torch": "2.x+cpu"})
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, experimental=True)
    r = p.augment_runs.run(r["id"])
    assert r["status"] == "failed" and "not enough free memory" in r["outcome"] and not p.training.list_jobs()


# ---------------------------------------------------------------- canonical provenance + trainable allocation
def test_canonical_and_legacy_session_fields_are_one_provenance_and_survive_versioning(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p)
    a = p.datasets.import_images([_img(tmp_path, "c0.png", 1)[0]], {"product_id": pid, "variant_id": vid,
                                                                    "recording_session_id": "S-canonical"}, "train")["imported"]
    b = _import(p, pid, vid, [_img(tmp_path, "l0.png", 2)[0]], group="S-legacy")
    for i, key in ((a[0], "S-canonical"), (b[0], "S-legacy")):
        m = p.datasets.get_meta(i)
        assert p.datasets._session_key(m) == key and p.datasets._has_recorded_session(m)
    _ann(p, a + b, [_box(cls[0])])
    p.datasets.create_version(None, "v", scope=(pid, vid))
    assert p.datasets._session_key(p.datasets.get_meta(a[0])) == "S-canonical"        # unchanged by versioning


def test_a_persisted_planner_burst_is_never_a_recorded_session(platform, tmp_path):
    p = platform
    pid, vid, (a, b, c) = _product(p)
    for k, cl in enumerate((a, b, c)):
        for s in range(3):                         # 3 bursts per class, an hour apart; photos 1 s apart inside
            files = [_img(tmp_path, f"WIN_20261026_{9 + k:02d}_{10 * s:02d}_{j:02d}_Pro.png", 5000 + 100 * k + 10 * s + j)[0]
                     for j in range(4)]
            _ann(p, _import(p, pid, vid, files), [_box(cl)])
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, scope=(pid, vid))
    p.datasets.apply_split(plan["id"], confirm_overwrite=True)                   # persists the derived bursts
    metas = p.datasets.scope_images((pid, vid))
    assert all(str(m.get("group") or "").startswith("burst:") and m["group_source"] == "derived" for m in metas),         [(m.get("group"), m.get("group_source"), m["split"]) for m in metas][:4]
    assert not any(m.get("recording_session_id") for m in metas)                 # canonical field stays empty
    assert not any(p.datasets._has_recorded_session(m) for m in metas)
    d = p.datasets.split_diagnosis((pid, vid))
    assert d["provenance"]["unverified_image_count"] == len(metas)               # inferred, reported as such
    assert any(i["kind"] == "weak_group_metadata" for i in d["issues"]) and not d["qualification_possible"]


def test_video_frames_are_known_provenance_and_stay_together(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p)
    frames = [_img(tmp_path, f"run_frame_{k:04d}.png", 700 + k)[0] for k in range(6)]
    ids = p.datasets.import_images(frames, {"product_id": pid, "variant_id": vid, "group": "video:run.mp4:abc"},
                                   "train", source="video_frames")["imported"]
    _ann(p, ids, [_box(cls[0]), _box(cls[1], 1)])
    d = p.datasets.split_diagnosis((pid, vid))
    assert d["provenance"]["video_images"] == 6 and d["provenance"]["unverified_image_count"] == 0
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, scope=(pid, vid))
    assert plan["units"] == 1                                                     # one video = one unit


def test_a_class_keeps_most_of_its_instances_for_training(platform, tmp_path):
    """A big photo session + two tiny video units: the big session must not go to test with 3 frames left to train."""
    p = platform
    pid, vid, (a, b, c) = _product(p)
    _ann(p, _import(p, pid, vid, [_img(tmp_path, f"big_{k}.png", 3000 + k)[0] for k in range(30)], group="big session"),
         [_box(a)])
    for n in range(2):
        _ann(p, _import(p, pid, vid, [_img(tmp_path, f"v{n}_{k}.png", 3100 + 10 * n + k)[0] for k in range(2)],
                        group=f"video {n}"), [_box(a)])
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, scope=(pid, vid))
    per = plan["summary"]["per_class"][a]
    assert per["train"] >= 30 and per["val"] == 2 and per["test"] == 2, per


# ---------------------------------------------------------------- dataset errors stay errors; failures are recoverable
def test_unknown_provenance_with_enough_units_gets_an_untouched_group_aware_test(platform, tmp_path, monkeypatch):
    p = platform
    _no_subprocess(monkeypatch, p)
    pid, vid, cls = _product(p)
    for k, c in enumerate(cls):                               # 4 bursts per class, hours apart: inferred units only
        for s_ in range(4):
            files = [_img(tmp_path, f"WIN_20261026_{8 + s_:02d}_{10 * k:02d}_{j:02d}_Pro.png", 7000 + 100 * k + 10 * s_ + j)[0]
                     for j in range(4)]
            _ann(p, _import(p, pid, vid, files), [_box(c)])
    p.augment.set_settings(pid, vid, {"min_original_images": 10, "target_variants": 0, "multiplier": 0}, "test")
    p.evaluation.models = p.inspection.models = FakeCache(FakeModel(p))
    d = p.datasets.split_diagnosis((pid, vid))
    assert not d["qualification_possible"] and d["experimental_possible"]          # provenance unverified
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})
    r = p.augment_runs.run(r["id"])
    assert r["experimental_validation"] == "inferred_sessions"
    v = p.datasets.get_version(r["dataset_version"])
    by = {}
    for it in v["images"]:
        by.setdefault(p.datasets.get_meta(it["id"])["group"], set()).add(it["split"])
    assert all(len(x) == 1 for x in by.values()) and any(it["split"] == "test" for it in v["images"])
    _complete(p, r, tmp_path, "inf")
    r = _go(p, r["id"])
    xr = r["experimental_report"]
    assert r["status"] == "experimental" and xr["test"] and "UNVERIFIED" in xr["validation_kind"]
    assert all("f1" in row for row in xr["validation"]) and xr["validation_confusion"] is not None


def test_missing_class_and_invalid_annotations_are_actionable_errors(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p)
    _sessions(p, tmp_path, pid, vid, cls[:2], (2, 2))                              # the recipe's third class: no data
    d = p.datasets.split_diagnosis((pid, vid))
    miss = [i for i in d["issues"] if i["kind"] == "missing_class"]
    assert [i["class"] for i in miss] == [cls[2]] and not d["experimental_possible"]
    from vision_platform.services.augment import AugmentError
    p.augment.set_settings(pid, vid, {"min_original_images": 4, "target_variants": 0, "multiplier": 0}, "test")
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})
    r = p.augment_runs.run(r["id"])
    assert r["status"] == "failed" and cls[2] in (r["stages"]["split"].get("message") or "")
    # an annotation that is not valid for the product is a dataset error, never silently trained
    i = p.datasets.scope_images((pid, vid))[0]["id"]
    from vision_platform.storage import write_json
    a = p.datasets.get_annotation(i)
    write_json(p.datasets.root / "annotations" / f"{i}.json", {**a, "boxes": [{**a["boxes"][0], "class_name": "NOT_MINE"}]})
    p.datasets.reload()
    rep = p.datasets.readiness(cls, scope=(pid, vid))
    chk = next(c for c in rep["checks"] if c["check"] == "label validity")
    assert chk["level"] == "blocker" and i in chk["images"] and not rep["passed"]


def test_a_resource_failure_is_retried_once_with_half_the_batch_and_never_touches_deployment(limited, tmp_path):
    p, pid, vid, cls = limited
    before = p.models.registry().get("product_deployments", [])
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, {"batch": 8})
    r = p.augment_runs.run(r["id"])
    from vision_platform.storage import write_json
    j = p.training.get_job(r["job_id"])
    j.update(status="failed", error="stopped safely: free RAM fell below 0.6 GB", termination={"kind": "resource"})
    write_json(p.training.job_dir(j["id"]) / "job.json", j)
    r = _go(p, r["id"])
    assert len(r["attempts"]) == 2 and "retry with batch 4" in r["attempts"][1]["reason"]
    assert p.training.get_job(r["job_id"])["params"]["batch"] == 4
    j = p.training.get_job(r["job_id"])                                           # the retry fails the same way
    j.update(status="failed", error="stopped safely: free RAM", termination={"kind": "resource"})
    write_json(p.training.job_dir(j["id"]) / "job.json", j)
    r = _go(p, r["id"])
    assert r["status"] == "failed" and len(r["attempts"]) == 2                    # bounded: no endless retries
    assert p.models.registry().get("product_deployments", []) == before           # deployment untouched


def test_a_resource_retry_starts_exactly_one_job_under_concurrent_polls_and_stale_saves(limited, tmp_path):
    """Regression (2 kW, 2026-10-27): one memory-floor stop started THREE retry workers within 13 s - the run driver,
    the UI poll and API reads all advanced the run and a stale copy overwrote the retry's job id."""
    import threading
    from vision_platform.storage import write_json
    p, pid, vid, cls = limited
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, {"batch": 8})
    r = p.augment_runs.run(r["id"])
    j = p.training.get_job(r["job_id"])
    stale = p.augment_runs.get(r["id"])                                # a poller's copy from before the retry
    j.update(status="failed", error="stopped safely: free RAM fell below 0.6 GB", termination={"kind": "resource"})
    write_json(p.training.job_dir(j["id"]) / "job.json", j)
    jobs0 = {x["id"] for x in p.training.list_jobs()}
    ts = [threading.Thread(target=lambda: p.augment_runs.advance(r["id"], lambda _r: None)) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    new = {x["id"] for x in p.training.list_jobs()} - jobs0
    assert len(new) == 1                                               # one retry, whoever polls
    retry = new.pop()
    write_json(p.augment_runs.dir / f"{r['id']}.json", stale)          # a stale save loses the new job id ...
    for _ in range(3):
        p.augment_runs.advance(r["id"], lambda _r: None)
    assert {x["id"] for x in p.training.list_jobs()} - jobs0 == {retry}  # ... and still no second retry
    assert p.augment_runs.get(r["id"])["job_id"] == retry
    from vision_platform.services.training import TrainingError
    with pytest.raises(TrainingError, match="another training job is running"):
        p.training.start(r["dataset_version"], {"type": "weights", "path": __file__})


def test_pause_keeps_the_checkpoint_is_never_auto_resumed_and_resume_continues_the_same_job(limited, monkeypatch):
    from vision_platform.services.augment import AugmentError
    from vision_platform.services.training import TrainingError
    from vision_platform.storage import write_json
    p, pid, vid, cls = limited
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})
    r = p.augment_runs.run(r["id"])
    jd = p.training.job_dir(r["job_id"])
    j = p.training.get_job(r["job_id"])
    write_json(jd / "job.json", {**j, "status": "running"})
    monkeypatch.setattr(p.training, "refresh", lambda jid: p.training.get_job(jid))
    with pytest.raises(AugmentError, match="no epoch has finished"):            # nothing to keep yet
        p.augment_runs.pause(r["id"])
    assert p.augment_runs.get(r["id"])["status"] == "running"                     # refused pause: unchanged

    def worker_stops(jid, wait_s=20.0):                                         # the worker records "cancelled"
        x = p.training.get_job(jid)
        write_json(p.training.job_dir(jid) / "job.json", {**x, "status": "cancelled"})
        return x
    monkeypatch.setattr(p.training, "cancel", worker_stops)
    (jd / "run" / "train" / "weights").mkdir(parents=True, exist_ok=True)
    (jd / "run" / "train" / "weights" / "last.pt").write_bytes(b"epoch checkpoint")
    r = p.augment_runs.pause(r["id"], "end of the day")
    j = p.training.get_job(r["job_id"])
    assert r["status"] == "paused" and r["stages"]["train"]["status"] == "paused"
    assert j["status"] == "interrupted" and j["termination"]["kind"] == "paused"
    assert (jd / "run" / "train" / "weights" / "last.pt").exists()
    jobs0 = {x["id"] for x in p.training.list_jobs()}
    for _ in range(3):                                                          # pollers: no auto-resume / retry
        assert p.augment_runs.advance(r["id"], lambda _r: None)["status"] == "paused"
    assert {x["id"] for x in p.training.list_jobs()} == jobs0
    with pytest.raises(AugmentError, match="paused"):                           # no second run for the product
        p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})
    spawned = []
    monkeypatch.setattr(p.training, "_spawn", lambda d, job, params: spawned.append(job["id"]) or job)
    r = p.augment_runs.resume(r["id"])
    assert r["status"] == "running" and spawned == [j["id"]]                      # the SAME job continues
    assert p.training.get_job(j["id"])["resume_from"].endswith("last.pt") and r["pauses"][-1]["resumed_at"]
    with pytest.raises(AugmentError, match="only a paused run"):
        p.augment_runs.resume(r["id"])


def test_an_interrupted_training_resumes_automatically_from_its_checkpoint(limited, monkeypatch):
    p, pid, vid, cls = limited
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})
    r = p.augment_runs.run(r["id"])
    jd = p.training.job_dir(r["job_id"])
    (jd / "run" / "train" / "weights").mkdir(parents=True, exist_ok=True)
    (jd / "run" / "train" / "weights" / "last.pt").write_bytes(b"checkpoint")
    from vision_platform.storage import write_json
    j = p.training.get_job(r["job_id"])
    j.update(status="interrupted", error="the training process is no longer running")
    write_json(jd / "job.json", j)
    monkeypatch.setattr(p.training, "refresh", lambda jid: p.training.get_job(jid))
    r = _go(p, r["id"])
    j = p.training.get_job(r["job_id"])
    assert r["status"] == "running" and r["recoveries"] and j["status"] == "running" and j["resume_from"]
    for _ in range(2):                                    # bounded: after two resumes the run stops honestly
        j = p.training.get_job(r["job_id"]); j.update(status="interrupted"); write_json(jd / "job.json", j)
        r = _go(p, r["id"])
    assert r["status"] == "failed" and len(p.training.get_job(r["job_id"])["resumes"]) == 2


def test_an_experimental_split_equal_to_the_working_split_is_still_recorded_as_experimental(limited, tmp_path):
    p, pid, vid, cls = limited
    plan = p.datasets.plan_experimental_split((pid, vid))
    p.datasets.apply_split(plan["id"], confirm_overwrite=True)                    # working split = experimental split
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})
    r = p.augment_runs.run(r["id"])
    assert p.datasets.get_version(r["dataset_version"])["split_manifest"]["experimental"]
    _complete(p, r, tmp_path, "same")
    r = _go(p, r["id"])
    assert r["status"] == "experimental" and r["experimental_report"]["validation"]


def test_the_products_saved_augmentation_target_is_used_and_reduced_only_to_fit_the_budget(platform, monkeypatch):
    p = platform
    monkeypatch.setattr(tplan, "hardware", lambda: {"logical_cores": 16, "physical_cores": 10, "ram_total_gb": 16.0,
                                                    "ram_available_gb": 8.0, "cuda": False, "torch": "2.x+cpu"})
    assert tplan.plan(p.cfg, p.training, p.models, 300, 100, 450, budget_min=180)["augment_target"] == 0   # not saved
    pl = tplan.plan(p.cfg, p.training, p.models, 300, 100, 450, budget_min=180, product_configured=True)
    assert pl["augment_target"] == 450 and pl["params"]["epochs"] >= 30
    tight = tplan.plan(p.cfg, p.training, p.models, 300, 100, 450, budget_min=60, product_configured=True)
    assert tight["augment_target"] < 450 and any("reduced" in x for x in tight["reasons"])
    # the operator's epochs are kept - and the plan never claims they fit a budget they exceed
    mine = tplan.plan(p.cfg, p.training, p.models, 300, 100, 450, overrides={"epochs": 100}, budget_min=60,
                      product_configured=True)
    assert mine["params"]["epochs"] == 100 and mine["augment_target"] == 450
    assert not any("100 epochs fit the 60-minute budget with them" in x for x in mine["reasons"])
    assert any("of the 100 epochs fit" in x for x in mine["reasons"])


def test_training_contains_every_capture_kind_it_is_evaluated_on(platform, tmp_path):
    p = platform
    pid, vid, (a, b, c) = _product(p)
    for n in range(2):                                    # two workflow videos with all packets
        frames = [_img(tmp_path, f"wf{n}_frame_{k:04d}.png", 4000 + 50 * n + k)[0] for k in range(6)]
        ids = p.datasets.import_images(frames, {"product_id": pid, "variant_id": vid, "group": f"video:wf{n}.mp4:x"},
                                       "train", source="video_frames")["imported"]
        _ann(p, ids, [_box(a), _box(b, 1), _box(c, 2)])
    _sessions(p, tmp_path, pid, vid, (a, b, c), (3, 3, 3))  # bigger photo sessions per packet
    plan = p.datasets.plan_split({"train": 70, "val": 30, "test": 0}, scope=(pid, vid))
    full = p.datasets._plans[plan["id"]]
    video_splits = {full["assignment"][m["id"]] for m in p.datasets.scope_images((pid, vid))
                    if str(m.get("group", "")).startswith("video:")}
    assert "train" in video_splits                        # never only photos in training while videos are judged


def test_a_run_interrupted_while_preparing_is_closed_at_startup_and_never_blocks_the_product(limited):
    """Regression (kw, 2026-10-28): the server stopped while a run was still preparing (no training job yet); the run
    stayed 'running' forever and blocked every new run of the product."""
    from vision_platform.web import create_app, start_run_driver
    p, pid, vid, cls = limited
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})       # prepared nothing: no job
    app = create_app(p)
    start_run_driver(app, interval=3600)
    app.config["VP_RUN_DRIVER_STOP"].set()
    x = p.augment_runs.get(r["id"])
    assert x["status"] == "failed" and "interrupted before training started" in x["outcome"]
    assert p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})["status"] == "running"


def test_startup_recovery_never_closes_a_run_another_live_process_is_preparing(limited):
    """Regression (kw, 2026-10-28): a second server started next to the first closed the run the first one was still
    preparing - which then trained anyway on a run recorded as failed."""
    import os
    from vision_platform.web import create_app, start_run_driver
    p, pid, vid, cls = limited
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})
    p.augment_runs._save({**p.augment_runs.get(r["id"]), "prepared_by": {"pid": os.getppid()}})   # alive elsewhere
    app = create_app(p)
    start_run_driver(app, interval=3600)
    app.config["VP_RUN_DRIVER_STOP"].set()
    assert p.augment_runs.get(r["id"])["status"] == "running"                       # untouched
    p.augment_runs._save({**p.augment_runs.get(r["id"]), "prepared_by": {"pid": 2 ** 22 + 7}})   # no such process
    app = create_app(p)
    start_run_driver(app, interval=3600)
    app.config["VP_RUN_DRIVER_STOP"].set()
    assert p.augment_runs.get(r["id"])["status"] == "failed"


def test_a_second_launcher_does_not_start_a_second_server(monkeypatch):
    import run_web
    monkeypatch.setattr(run_web, "already_running", lambda port, host="127.0.0.1": True)
    started = []
    monkeypatch.setattr(run_web, "make_server", lambda *a, **k: started.append(a))
    from vision_platform.exit_codes import ALREADY_RUNNING      # nothing was started: never 0 (VAPT checkpoint 5)
    assert run_web.main(["--no-browser"]) == ALREADY_RUNNING and not started


def test_a_qualified_run_on_the_same_data_is_reused_even_when_created_in_the_same_second(platform):
    """Regression (flaky in the full suite): two finished runs on identical data created in the same second - the
    unqualified one could be picked and the run reported 'unchanged' instead of reusing the qualified model."""
    from vision_platform.storage import write_json
    p = platform
    base = {"product_id": "x", "variant_id": "y", "created_at": "2026-10-29T10:00:00", "content_key": "K",
            "stages": {}}
    write_json(p.augment_runs.dir / "augtrain_b.json", {**base, "id": "augtrain_b", "status": "not_qualified",
                                                         "model_id": "m_weak"})
    write_json(p.augment_runs.dir / "augtrain_a.json", {**base, "id": "augtrain_a", "status": "done",
                                                         "model_id": "m_good", "qualification": {"qualified": True}})
    for _ in range(5):
        assert p.augment_runs._previous_same_data({"id": "new", "product_id": "x", "variant_id": "y"}, "K")["id"] == \
            "augtrain_a"
