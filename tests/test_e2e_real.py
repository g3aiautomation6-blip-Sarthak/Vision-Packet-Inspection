"""End-to-end on REAL data: POC2 detector, POC2 P2/P3 MobileNet ONNX specialist, POC2 annotated dataset, the POC2
production videos, CPU training, the POC2 live engine.

Run:  python -m pytest tests/test_e2e_real.py -q -s        (~10 min on CPU; skipped if POC2 assets are missing)

Two parts, on the same workspace:
  1. HONEST STATUS with the DEFAULT criteria of platform_config.yaml (nothing relaxed): full-pipeline evaluation,
     POC2 regression on all recorded cycles, P2/P3 analysis, evidence audit. The expected, measured outcome is that
     the POC2 model is NOT approvable (P1 / P2_36_54KW / P3_36_54KW below 0.90) and every recipe is BLOCKED by missing
     evidence (no duplicate-packet case anywhere, no held-out P6 / complete case for 10 kW).
  2. MECHANISM tests (prefix test_m*) with an explicitly labelled MECHANISM config: relaxed thresholds and no
     duplicate-case requirement, ONLY to exercise approve / deploy / release / live / training / rollback with real
     artifacts. They prove the controls work; they say nothing about model quality.
"""
import hashlib
import os
import time
from pathlib import Path

import pytest

from vision_platform.bootstrap import POC2_DATASET, POC2_MODEL, bootstrap
from vision_platform.config import load_config
from vision_platform.core import Platform
from vision_platform.services.catalog import ACTIVE, APP_VERIFIED, SUPERSEDED, CatalogError
from vision_platform.services.inference import read_image
from vision_platform.services.inspection import InspectionUnavailable

pytestmark = pytest.mark.slow
ENGINE = Path(os.environ.get("POC2_DATA_ROOT") or Path(__file__).resolve().parents[1] / "engine" / "poc2")
if not (ENGINE / POC2_MODEL).exists() or not (ENGINE / POC2_DATASET / "data.yaml").exists():
    pytest.skip("POC2 model / dataset not available", allow_module_level=True)

MECHANISM = {"acceptance": {"min_class_precision": 0.60, "min_class_recall": 0.60, "min_eval_instances_per_class": 3},
             "evidence": {"require_duplicate_case": False, "min_heldout_instances_per_class": 5,
                          "min_heldout_instances_high_risk": 10}}
STATE = {}


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    w = tmp_path_factory.mktemp("e2e_ws")
    os.environ["POC_PLATFORM_WORKSPACE"] = str(w)
    p = Platform(load_config())
    out = bootstrap(p, with_dataset=True)
    assert out["dataset"]["imported"] == 1380 and out["dataset"]["errors"] == 0
    assert out["videos"] == 8 and any("10kw_test02" in r for r in out["videos_refused"])     # 0-byte file refused
    # one dataset version PER PRODUCT (a version never mixes products): v1 = 3.6 kW, v2 = 5.4 kW, v3 = 10 kW
    by_code = {x["code"]: (x["id"], x["variants"][0]["id"]) for x in p.catalog.list_products()}
    for n, code in enumerate(("3.6kw", "5.4kw", "10kw"), 1):
        v = p.datasets.create_version(None, f"POC2 baseline {code}", *p.workflow.readiness_context(), scope=by_code[code])
        assert v["version"] == n and v["scope"]["product_id"] == by_code[code][0]
        assert v["trainable"], [c["message"] for c in v["readiness"]["checks"] if c["level"] == "blocker"]
    return w


@pytest.fixture(scope="module")
def P(ws):
    os.environ["POC_PLATFORM_WORKSPACE"] = str(ws)
    return Platform(load_config())                       # DEFAULT criteria


@pytest.fixture(scope="module")
def M(ws):
    os.environ["POC_PLATFORM_WORKSPACE"] = str(ws)
    return Platform(load_config(**MECHANISM))            # MECHANISM criteria (see module docstring)


def ids(p):
    return {x["code"]: (x["id"], x["variants"][0]["id"]) for x in p.catalog.list_products()}


def missing_case_ids(p, pid, vid):
    """Held-out images of the variant that show every recipe packet but one (e.g. the P1-P5 arrangement photos):
    the images a person labels as 'missing' inspection cases (partial images are not cases by themselves)."""
    rev = p.catalog.list_revisions(pid, vid)[0]
    exp = set(p.catalog.expected_counts(rev))
    out = []
    for m in p.datasets.list_images(product_id=pid, variant_id=vid):
        if m["split"] == "train":
            continue
        shown = {b["class_name"] for b in (p.datasets.get_annotation(m["id"]) or {}).get("boxes", [])}
        if shown <= exp and len(exp - shown) == 1:
            out.append(m["id"])
    return out


def poc2_model(p):
    return [m for m in p.models.list_models() if m["name"].startswith("YOLOv8n V2")][-1]


# ==================================================================== part 1: honest status, default criteria
def test_01_baseline_registered_unchanged(P):
    m = poc2_model(P)
    assert m["status"] == "candidate" and P.models.deployed_model() is None
    spec = P.specialists.deployed()
    assert spec["status"] == "baseline" and spec["md5"] == "699dae30817c17c2e5a4256c8ce8c7c7"      # POC2 onnx_md5
    assert hashlib.md5((ENGINE / "models/p2_p3_specialist_v2/model.onnx").read_bytes()).hexdigest() == spec["md5"]


def test_02_adapter_equals_poc2_pipeline_on_real_images(P):
    """The platform's still-image pipeline must give exactly what POC2's own pipeline gives."""
    import copy
    from packet_vision.config import load_config as pv_config
    from packet_vision.pipeline import InspectionPipeline
    from vision_platform.pipeline_adapter import run_pipeline_on_image
    pid, vid = ids(P)["3.6kw"]
    imgs = [m for m in P.datasets.list_images(product_id=pid, split="val")][:25]
    pipe = InspectionPipeline(pv_config(**{"detector.weights": str(P.models.weights_path(poc2_model(P)["id"]))}))
    pipe.apply_configuration(product="3.6kW")
    handle, _ = P.evaluation.specialist_handle("deployed")
    n_applied = 0
    for m in imgs:
        img = read_image(P.datasets.image_path(m["id"]))
        dets = pipe.detector.detect(img)
        ref = copy.deepcopy(dets)
        pipe._apply_specialist(img, ref)
        mine, info = run_pipeline_on_image(P.cfg, img, [{"class_name": d.name, "conf": d.conf, "box": d.box.tolist()}
                                                        for d in dets], handle, list(pipe.required_packets),
                                           model=poc2_model(P))           # POC2's own model: POC2 semantics
        n_applied += info["specialist_applied"]
        assert [(d.name, round(d.conf, 5)) for d in ref] == [(x["class_name"], round(x["conf"], 5)) for x in mine]
    assert n_applied > 0                                  # the specialist really ran


def _p6_hidden(p, hidden=True):
    """POC2's production behaviour, as CONFIGURATION: P6 is placed inside the product, then hidden (recorded cycles,
    live). The still-image mechanism tests keep the default (visible): a photo cannot show a hidden placement."""
    pt = next(x for x in p.catalog.list_packet_types() if x["code"] == "P6")
    p.catalog.set_packet_type_placement(pt["id"], "hidden_after_placement" if hidden else "visible",
                                        "test: POC2 production P6 rule" if hidden else "test: still-image cases")


def test_03_full_pipeline_evaluation_default_criteria(P):
    m = poc2_model(P)
    _p6_hidden(P)                                             # recorded cycles: P6 disappears into the product
    ev = P.evaluation.run(m["id"], {"type": "dataset_version", "version": 1})
    STATE["eval"] = ev["id"]
    print("\nPIPELINE", ev["acceptance"], "\nDETECTOR", ev["detector_acceptance"]["failures"])
    print("P2/P3 origins", ev["p2p3"]["error_origins"])
    assert ev["pipeline"].startswith("YOLO + P2/P3 specialist")
    # honest, per product (3.6 kW data only, unchanged thresholds): never a clean PASS of the default criteria;
    # FAIL / INSUFFICIENT_EVIDENCE, or PASS_WITH_WARNINGS that cannot be approved without acknowledging them
    assert ev["acceptance"]["status"] in ("FAIL", "INSUFFICIENT_EVIDENCE", "PASS_WITH_WARNINGS"), ev["acceptance"]
    print("3.6 kW-only evaluation of the POC2 detector:", ev["acceptance"]["status"], ev["acceptance"].get("warnings"))
    assert ev["layer_a"]["map"]["map50"] is not None and ev["inspection"]["verdict_cases"] > 0
    pc, pd = ev["per_class"], ev["per_class_detector"]
    assert pc["P3_36_54KW"]["recall"] > pd["P3_36_54KW"]["recall"]                   # the specialist helps ...
    assert pc["P2_36_54KW"]["precision"] > pd["P2_36_54KW"]["precision"]
    y, f = ev["p2p3"]["yolo"], ev["p2p3"]["final"]
    assert f["P3"]["P2"] < y["P3"]["P2"]                                             # ... P3 read as P2 drops
    assert ev["summary"]["verdicts"]["FALSE_PASS"] == 0
    # POC2 regression (8 recorded cycles), each judged with ITS product's version (videos of the version's product)
    vids = {v["name"]: v for v in ev["videos"]}
    assert set(vids) == {"3.6kw_01.mp4", "3.6kw_02.mp4", "3.6kw_03.mp4"}               # 3.6 kW only
    assert vids["3.6kw_03.mp4"]["role"] == "held_out" and vids["3.6kw_03.mp4"]["predicted"] == "PASS"
    for ver in (2, 3):
        e = P.evaluation.run(m["id"], {"type": "dataset_version", "version": ver})
        assert e["versions"]["dataset_scope"]["source"] == "recorded"
        vids.update({v["name"]: v for v in e["videos"]})
    v54 = vids["5.4kw_test03.mp4"]
    assert v54["role"] == "held_out" and v54["predicted"] == "FAIL"
    assert any("MISSING: P1" in r for r in v54["reasons"]) and any("DUPLICATE PACKET: P2" in r for r in v54["reasons"])
    for n in ("3.6kw_01.mp4", "3.6kw_02.mp4", "5.4kw_test01.mp4", "5.4kw_test02.mp4", "10kw_test01.mp4",
              "10kw_test03.mp4"):
        assert vids[n]["role"] == "training" and vids[n]["predicted"] == "PASS" and vids[n]["engine_result"] == "PASS"
    _p6_hidden(P, False)
    assert ev["simple"]["check"] in ("GOOD", "NEEDS ATTENTION", "INSUFFICIENT DATA")   # Model Check: informational
    assert P.models.get_model(m["id"])["status"] == "candidate"                         # the check changes nothing
    from vision_platform.reports import p2p3_report
    r = p2p3_report(P, ev["id"])
    assert Path(r["path"]).exists()
    print("P2/P3 conclusion:", r["conclusion"])


def test_04_evidence_report_identifies_gaps(P):
    from vision_platform.reports import evidence_report
    r = evidence_report(P, poc2_model(P)["id"])
    by = {x["product"]: x for x in r["recipes"]}
    assert all(not x["sufficient"] for x in r["recipes"])
    ten = {i["item"]: i for i in by["Inverter 10 kW"]["items"]}
    assert ten["P6_SHARED held-out boxes"]["have"] == 0 and not ten["held-out complete case (PASS path)"]["ok"]
    assert all(not {i["item"]: i for i in x["items"]}["held-out duplicate-object case"]["ok"] for x in r["recipes"])
    assert r["excluded_as_seen_by_model"]["near_duplicate_of_training"] > 0          # leakage found + excluded
    print("\nevidence report:", r["path"])


def test_05_recipe_blocked_by_missing_evidence(P):
    pid, vid = ids(P)["3.6kw"]
    ev = P.evaluation.run(poc2_model(P)["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    print("\n3.6kW recipe (default):", ev["acceptance"])
    assert ev["acceptance"]["status"] in ("INSUFFICIENT_EVIDENCE", "FAIL") and not ev["acceptance"]["passed"]
    assert any("duplicate" in x for x in ev["acceptance"]["missing_evidence"])
    with pytest.raises(CatalogError):
        P.catalog.verify(pid, vid, 1, ev)


# ==================================================================== part 2: mechanism tests (labelled config)
def test_m06_approve_and_deploy(M):
    m = poc2_model(M)
    ev = M.evaluation.run(m["id"], {"type": "dataset_version", "version": 1}, include_videos=False)
    assert ev["acceptance"]["passed"], ev["acceptance"]
    M.models.approve(m["id"], "MECHANISM TEST (relaxed thresholds)", ev)
    M.deploy_model(m["id"], "mechanism test deployment")
    pid, vid = ids(M)["3.6kw"]
    M.inspection.deploy(m["id"], pid, vid, "mechanism test: deploy to 3.6 kW")      # Model Registry -> Deploy
    assert M.inspection.deployed_for(pid, vid)[0]["id"] == m["id"]
    STATE["md5"] = hashlib.md5(M.models.weights_path(m["id"]).read_bytes()).hexdigest()
    d = M.models.get_model(m["id"])["decisions"]
    assert [x["action"] for x in d] == ["approve", "deploy", "deploy"] and all(x["by"] and x["at"] and x["reason"] for x in d)


def test_m07_release_and_inspect_image(M):
    pid, vid = ids(M)["3.6kw"]
    dep = M.models.deployed_model()
    miss = missing_case_ids(M, pid, vid)
    assert miss
    M.datasets.update_tags(miss, scenario="missing")              # labelled by a person (here: the test)
    ev = M.evaluation.run(dep["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    assert ev["summary"]["inspection_cases"]["image_cases"] >= len(miss)
    print("\n3.6kW recipe (mechanism):", ev["acceptance"])
    assert ev["acceptance"]["passed"]
    M.catalog.verify(pid, vid, 1, ev)
    M.catalog.release(pid, vid, 1, dep["id"])
    img = [m for m in M.datasets.list_images(product_id=pid, split="val")][0]
    res = M.inspection.inspect_image(pid, vid, read_image(M.datasets.image_path(img["id"])), img["original_name"])
    assert res["result"] in ("PASS", "FAIL", "UNCERTAIN") and res["record_error"] is None
    assert M.inspection.read_records()[0]["Specialist MD5"] == M.specialists.deployed()["md5"]


def test_m08_live_engine_quantities_and_adapter_path(M):
    from vision_platform.services.live_engine import run_video_cycle
    pid, vid = ids(M)["3.6kw"]
    dep = M.models.deployed_model()
    video = [v for v in M.datasets.list_videos(pid, vid) if v["original_name"] == "3.6kw_03.mp4"][0]
    rev = M.catalog.active_revision(pid, vid)
    exp = M.catalog.expected_counts(rev)
    _p6_hidden(M)                                          # P6 disappears into the product (configured, not a default)
    pl = M.catalog.placement_rules(rev, M.cfg)
    args = (M.cfg, dep, M.models.weights_path(dep["id"]), M.model_cache.get(dep["id"]),
            M.datasets.video_path(video["id"]))
    spec = M.specialists.weights_path(M.specialists.deployed()["id"])
    base = run_video_cycle(*args, exp, rev["rules"], {}, spec, placement=pl)
    adapted = run_video_cycle(*args, exp, rev["rules"], {}, spec, force_adapter=True, placement=pl)
    assert base["result"] == "PASS" and adapted["result"] == "PASS" and adapted["detector_mode"].startswith("platform")
    two = dict(exp, P5_SHARED=2)                          # quantity 2 recipe on a video that holds ONE P5
    q2 = run_video_cycle(*args, two, rev["rules"], {}, spec, placement=pl)
    assert q2["result"] == "FAIL" and q2["missing"] == {"P5_SHARED": 1}
    # live session through the GUI service path (records, verdict) - this test covers the LEGACY live engine; the
    # platform config may route the variant to inspection engine v2 (tested in tests/test_inspection_engine*.py)
    ie = M.inspection.cfg.setdefault("inspection_engine", {})
    saved_variants, ie["variants"] = ie.get("variants"), {}
    saved_default, ie["default_engine"] = ie.get("default_engine"), "legacy"
    live = M.inspection.open_live(pid, vid)
    try:
        with pytest.raises(InspectionUnavailable):
            M.inspection.open_live(pid, vid)
        frames = []
        live.on_frame = lambda f: frames.append(1)
        live.start_inspection()
        live.start_source(video_path=M.datasets.video_path(video["id"]))
        t0 = time.time()
        while live.source_running and time.time() - t0 < 60:
            time.sleep(0.5)
        v = live.finish()
        print("\nlive 3.6kw_03:", v["result"], v["reasons"], live.snapshot()["stats"])
        assert v["result"] == "PASS" and frames and v["record_error"] is None
        rows = [r for r in M.inspection.read_records() if r["Mode"] == "live"]
        assert rows and "-PL-" in rows[0]["Engine Cycle ID"]
    finally:
        M.inspection.close_live()
        ie["variants"], ie["default_engine"] = saved_variants, saved_default
        _p6_hidden(M, False)


def test_m08b_cycle_evaluation_with_the_real_engine(M):
    """Cycle-level evaluation (services/cycles.py) through the REAL live engine on the recorded 3.6kw cycles whose
    packet lists were labelled when they were imported: drafts -> confirmed -> frozen set -> run_video_cycle."""
    pid, vid = ids(M)["3.6kw"]
    dep = M.models.deployed_model()
    vids = [v for v in M.datasets.list_videos(pid, vid) if v.get("true_counts")]
    assert vids
    drafts = M.cycles.import_videos(pid, vid)
    for d in drafts:
        assert d["status"] == "draft" and not d["problems"], d["problems"]
        M.cycles.confirm(d["id"])
    s = M.cycles.freeze(pid, vid, [d["id"] for d in drafts], "e2e")
    rep = M.cycles.evaluate(s["id"], dep["id"])
    print(chr(10) + "cycle evaluation:", rep["acceptance"], {k: v for k, v in rep["metrics"].items() if k in ("cycles", "outcomes", "cycle_accuracy")})
    for r in rep["cycles"]:
        print("  ", r["cycle"], r.get("truth"), "->", r.get("predicted"), r["outcome"], r.get("explanation") or r.get("error"))
    assert rep["metrics"]["cycles"] == len(drafts) and rep["metrics"]["errors"] == 0
    by = {M.cycles.get_label(r["cycle"])["source"]["name"]: r for r in rep["cycles"]}
    if "3.6kw_03.mp4" in by:                                   # the same cycle m08 judges PASS
        assert by["3.6kw_03.mp4"]["outcome"] == "CORRECT_PASS"
    assert rep["manifest"]["model"]["md5"] == dep["md5"] and rep["acceptance"]["profile"] == "cycle_decision_v1"


def test_m09_new_packet_keeps_production(M):
    cat = M.catalog
    pid, vid = ids(M)["3.6kw"]
    pt = cat.add_packet_type("P9", "Packet P9 (new gland)", "P9_NEW", product_id=pid)
    r1 = cat.active_revision(pid, vid)
    rows = [{"slot": x["slot"], "packet_type_id": x["packet_type_id"], "expected_qty": x["expected_qty"]}
            for x in r1["packets"]] + [{"slot": "P9", "packet_type_id": pt["id"], "expected_qty": 2}]
    r2 = cat.create_revision(pid, vid, rows, r1["rules"], "new_packet", "P9 x2 added")
    cat.submit(pid, vid, r2["revision"])
    assert any(n["kind"] == "retrain" for n in M.workflow.revision_needs(cat.get_revision(pid, vid, r2["revision"])))
    assert cat.active_revision(pid, vid)["revision"] == r1["revision"]
    from vision_platform.services.live_engine import EngineBuildError, build_pipeline
    dep = M.models.deployed_model()
    with pytest.raises(EngineBuildError):                 # configuration alone never creates model capability
        build_pipeline(M.cfg, dep, M.models.weights_path(dep["id"]), M.model_cache.get(dep["id"]),
                       cat.expected_counts(cat.get_revision(pid, vid, r2["revision"])), r1["rules"])


def test_m10_appearance_change_existing_model(M):
    cat = M.catalog
    pt = cat.packet_type_by_class("P5_SHARED")
    cat.add_appearance_revision(pt["id"], "label print changed (test arrangement)")
    # ARRANGE: real held-out P5 images stand in for photos of the new appearance (no labels are generated)
    for m in M.datasets.list_images(packet_type_id=pt["id"], split="val")[:25]:
        M.datasets.update_tags([m["id"]], appearance={**(m.get("appearance") or {}), pt["id"]: 2})
    dep = M.models.deployed_model()
    ev = M.evaluation.run(dep["id"], {"type": "appearance", "packet_type_id": pt["id"], "rev": 2})
    assert ev["acceptance"]["passed"]
    cat.set_appearance_status(pt["id"], 2, APP_VERIFIED, "existing model meets criteria", ev["id"], dep["id"])


def test_m11_training_under_live_load_never_touches_production(M):
    dep = M.models.deployed_model()
    j = M.training.start(1, {"type": "model", "model_id": dep["id"]}, epochs=1, imgsz=160, batch=16, name="1-epoch")
    t0 = time.time()
    while M.training.refresh(j["id"])["status"] in ("queued", "running") and time.time() - t0 < 900:
        time.sleep(3)
    j = M.training.get_job(j["id"])
    assert j["status"] == "completed", M.training.read_log(j["id"], 30)
    cand = M.models.get_model(j["result_model_id"])
    assert cand["status"] == "candidate" and M.models.deployed_model()["id"] == dep["id"]
    ev = M.evaluation.run(cand["id"], {"type": "dataset_version", "version": 1}, include_videos=False)
    assert not ev["acceptance"]["passed"] and ev["simple"]["check"] != "GOOD"           # Model Check: informational
    assert M.models.get_model(cand["id"])["status"] == "candidate"
    M.models.reject(cand["id"], "1-epoch candidate below criteria")
    n = len(M.models.list_models())
    j2 = M.training.start(1, {"type": "model", "model_id": dep["id"]}, epochs=3, imgsz=160, batch=16, name="cancel me")
    t0 = time.time()
    while not M.training.progress(j2["id"]).get("phase") and time.time() - t0 < 120:
        time.sleep(1)
    assert M.training.cancel(j2["id"])["status"] == "cancelled" and len(M.models.list_models()) == n
    assert hashlib.md5(M.models.weights_path(dep["id"]).read_bytes()).hexdigest() == STATE["md5"]


def test_m12_rollback(M):
    first = M.models.deployed_model()
    m2 = M.models.register(M.models.weights_path(first["id"]), "YOLOv8n V2 re-release", {"type": "imported"},
                           training_image_sha1=M.models.training_image_sha1(first["id"]))
    ev = M.evaluation.run(m2["id"], {"type": "dataset_version", "version": 1}, include_videos=False)
    M.models.approve(m2["id"], "re-release", ev)
    pid, vid = ids(M)["3.6kw"]
    M.inspection.deploy(m2["id"], pid, vid, "deploy re-release")                     # Model Registry -> Deploy
    st = M.inspection.task_status(pid, vid)
    assert st["model"]["id"] == m2["id"] and any("verified with another model" in w for w in st["warnings"])
    M.inspection.deploy(first["id"], pid, vid, "roll back")                         # rollback = deploy the earlier one
    assert M.inspection.deployed_for(pid, vid)[0]["id"] == first["id"]
    assert [h["model_id"] for h in M.models.registry()["product_deployments"]][-2:] == [m2["id"], first["id"]]


def test_m13_backup_restore_real_workspace(M, tmp_path):
    from vision_platform.backup import create_backup, restore_backup
    r = create_backup(M.ws.root, tmp_path / "bk")
    out = restore_backup(r["path"], tmp_path / "restored")
    os.environ["POC_PLATFORM_WORKSPACE"] = out["restored_to"]
    q = Platform(load_config())
    assert q.models.deployed_model()["id"] == M.models.deployed_model()["id"]
    assert q.specialists.deployed()["md5"] == M.specialists.deployed()["md5"]
    assert len(q.datasets.list_images()) == 1380 and len(q.datasets.list_videos()) == 8
    assert q.health() == []
    os.environ["POC_PLATFORM_WORKSPACE"] = str(M.ws.root)
    print(f"\nbackup {r['bytes'] / 2 ** 20:.0f} MB, {r['files']} files")
