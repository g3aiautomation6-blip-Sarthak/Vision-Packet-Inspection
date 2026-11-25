"""Inspection engines: the proven POC2 pipeline (demonstration) and platform-trained models, selected explicitly.

Fast tests use a temporary workspace and POC2's real code / product table (skipped when the engine is absent).
`slow` tests load POC2's real weights and real images / recorded cycles and compare the platform's POC2 engine with
POC2 run standalone.

Run:  python -m pytest tests/test_engines.py -q            (fast)
      python -m pytest tests/test_engines.py -q -m slow    (real POC2 weights and data)
"""
import os
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from test_web_api import j, post, web  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parent.parent
ENGINE = Path(os.environ.get("POC2_DATA_ROOT") or Path(__file__).resolve().parents[1] / "engine" / "poc2")
POC2_MD5 = {"detector": "0bdaab8de851aa7d7d76a6ad551333dc", "specialist": "699dae30817c17c2e5a4256c8ce8c7c7"}


@pytest.fixture
def eng_ok(platform):
    from vision_platform.engine import engine_status
    ok, msg = engine_status(platform.cfg)
    if not ok:
        pytest.skip(f"POC2 engine unavailable: {msg}")
    return platform


def _import(p):
    from vision_platform import engines
    return {r["poc2_product"]: r for r in engines.import_poc2_products(p, "test: POC2 product configurations")}


# 1. each POC2 variant resolves to POC2's own mapping (read independently from packet_vision.products)
def test_poc2_variants_resolve_to_poc2_mapping(eng_ok):
    from packet_vision.products import PRODUCTS
    from vision_platform import engines
    p = eng_ok
    rep = _import(p)
    assert set(rep) == set(PRODUCTS)                                       # every product of POC2's table, no other
    for key, packets in PRODUCTS.items():
        r = rep[key]
        rev = p.catalog.get_revision(r["product_id"], r["variant_id"], r["revision"])
        assert rev["status"] == "pending_verification"                    # never ACTIVE by the import
        cm = engines.class_map(p.catalog, rev, engines.POC2)
        by_slot = {x["slot"]: cm[x["class_name"]] for x in rev["packets"]}
        assert by_slot == packets, (key, by_slot)                          # P1..Pn -> POC2 class, exactly
        assert sum(x["expected_qty"] for x in rev["packets"]) == len(packets)
        st = p.inspection.task_status(r["product_id"], r["variant_id"], {"engine": "poc2", "revision": r["revision"]})
        assert not [b for b in st["blockers"] if "compatible" in b], st["blockers"]
        hid = [x["class_name"] for x in rev["packets"] if st["placement"][x["class_name"]]["mode"] ==
               "hidden_after_placement"]
        assert [cm[c] for c in hid] == list(engines.poc2_info(p.cfg)["hidden_classes"])   # from POC2's hidden-packet rule
    again = _import(p)                                                     # idempotent
    assert all(not r["created"] and not r["changes"] for r in again.values())


def test_import_maps_existing_product_by_packet_code_and_never_activates(eng_ok):
    """An existing product (own class names, numeric slots) only gets mappings; nothing else changes."""
    from packet_vision.products import PRODUCTS
    from vision_platform import engines
    p = eng_ok
    key = next(iter(PRODUCTS))
    cat = p.catalog
    prod = cat.add_product("Mine", code=key.lower().replace(".", "_"))
    pid, vid = prod["id"], prod["variants"][0]["id"]
    pts = {s: cat.add_packet_type(s, f"packet {s}", f"{s}_MINE", product_id=pid) for s in PRODUCTS[key]}
    r1 = cat.create_revision(pid, vid, [{"slot": s[1:], "packet_type_id": pt["id"]} for s, pt in pts.items()])
    rep = _import(p)[key]
    assert not rep["created"] and rep["product_id"] == pid
    rev = cat.get_revision(pid, vid, r1["revision"])
    assert rev["status"] == "draft" and cat.active_revision(pid, vid) is None
    cm = engines.class_map(cat, rev, engines.POC2)
    assert {c: cm[c] for c in cm} == {f"{s}_MINE": PRODUCTS[key][s] for s in PRODUCTS[key]}


# 2. the engine uses POC2's own files, verified
def test_poc2_engine_paths_and_md5_from_poc2_config(eng_ok):
    from vision_platform import engines
    info = engines.poc2_info(eng_ok.cfg)
    assert Path(info["detector"]["path"]) == (ENGINE / "models/yolo_v2/best.pt").resolve()
    assert Path(info["specialist"]["path"]).resolve() == (ENGINE / "models/p2_p3_specialist_v2/model.onnx").resolve()
    assert info["detector"]["md5"] == POC2_MD5["detector"] and info["specialist"]["md5"] == POC2_MD5["specialist"]
    rec = engines.poc2_record(eng_ok.cfg)
    assert rec["md5"] == POC2_MD5["detector"] and rec["classes"] == engines.poc2_classes(eng_ok.cfg)
    assert "registry" not in rec.get("status", "") or "not a registry model" in rec["status"]


# 4. unsupported combinations fail safely - never a PASS
def test_unsupported_combinations_are_refused(eng_ok, tmp_path):
    from vision_platform.services.inspection import InspectionUnavailable
    p = eng_ok
    rep = _import(p)
    r = next(iter(rep.values()))
    pid, vid = r["product_id"], r["variant_id"]
    cat = p.catalog
    unknown = cat.add_packet_type("PX", "unknown to POC2", "PX_NOT_POC2", product_id=pid)
    rev = cat.get_revision(pid, vid, r["revision"])
    nr = cat.create_revision(pid, vid, [{"packet_type_id": x["packet_type_id"]} for x in rev["packets"]] +
                             [{"packet_type_id": unknown["id"]}])
    img = np.zeros((240, 320, 3), np.uint8)
    # a draft revision is refused
    st = p.inspection.task_status(pid, vid, {"engine": "poc2", "revision": nr["revision"]})
    assert any("DRAFT" in b for b in st["blockers"]) and not st["image_ready"]
    cat.submit(pid, vid, nr["revision"])
    st = p.inspection.task_status(pid, vid, {"engine": "poc2", "revision": nr["revision"]})
    assert any("no poc2 class mapping for PX_NOT_POC2" in b for b in st["blockers"])
    with pytest.raises(InspectionUnavailable):
        p.inspection.inspect_image(pid, vid, img, "x", record=False, sel={"engine": "poc2", "revision": nr["revision"]})
    # a mapping to a class POC2 does not have
    cat.set_packet_type_engine_class(unknown["id"], "poc2", "NOT_A_POC2_CLASS", "test")
    st = p.inspection.task_status(pid, vid, {"engine": "poc2", "revision": nr["revision"]})
    assert any("has no output" in b for b in st["blockers"])
    # two recipe packets on one engine class (counts would merge)
    cat.set_packet_type_engine_class(unknown["id"], "poc2", next(iter(st["class_map"].values())), "test")
    st = p.inspection.task_status(pid, vid, {"engine": "poc2", "revision": nr["revision"]})
    assert any("map to one engine class" in b for b in st["blockers"])
    # platform engine without a deployed model: refused - and NOT silently replaced by the POC2 engine
    st = p.inspection.task_status(pid, vid, {"engine": "platform", "revision": r["revision"]})
    assert any("deployed" in b for b in st["blockers"]) and st["engine"] == "platform" and st["model"] is None
    with pytest.raises(InspectionUnavailable):
        p.inspection.task_status(pid, vid, {"engine": "nonsense"})


def test_poc2_engine_unavailable_is_reported_not_substituted(eng_ok, monkeypatch):
    from vision_platform import engines
    p = eng_ok
    r = next(iter(_import(p).values()))
    monkeypatch.setattr(engines, "poc2_info", lambda cfg: {"available": False, "error": "POC2 detector weights not "
                                                           "found: (test)"})
    st = p.inspection.task_status(r["product_id"], r["variant_id"], {"engine": "poc2", "revision": r["revision"]})
    assert st["blockers"] == ["POC2 detector weights not found: (test)"] and st["model"] is None


# 5. POC2 mode and platform mode stay separate; the registry is never touched by a demonstration
def test_engine_modes_are_separate_and_registry_untouched(eng_ok, tmp_path):
    from test_services import register_fake_model
    p = eng_ok
    r = next(iter(_import(p).values()))
    pid, vid = r["product_id"], r["variant_id"]
    m = register_fake_model(p, tmp_path, ["PK_A"], "cand")
    reg_before = json.dumps(p.models.registry(), sort_keys=True)
    st_poc2 = p.inspection.task_status(pid, vid, {"engine": "poc2", "revision": r["revision"]})
    st_plat = p.inspection.task_status(pid, vid, {"engine": "platform", "model_id": m["id"], "revision": r["revision"]})
    assert st_poc2["model"]["id"].startswith("poc2-engine-") and st_poc2["model"]["md5"] == POC2_MD5["detector"]
    assert st_plat["model"]["id"] == m["id"] and st_plat["engine"] == "platform"
    assert st_poc2["demonstration"] and any("POC2" in x for x in st_poc2["demonstration_reasons"])
    assert st_plat["demonstration"] and any("CANDIDATE" in x for x in st_plat["demonstration_reasons"])
    assert any("not compatible" in b for b in st_plat["blockers"])        # the fake model cannot detect the recipe
    assert json.dumps(p.models.registry(), sort_keys=True) == reg_before
    assert p.models.get_model(m["id"])["status"] == "candidate"
    assert all(x["id"] != st_poc2["model"]["id"] for x in p.models.list_models())   # POC2 engine is not registered


def test_engines_api_lists_choices_with_compatibility(web):
    from vision_platform.engine import engine_status
    app, c, p = web
    if not engine_status(p.cfg)[0]:
        pytest.skip("POC2 engine unavailable")
    rep = j(post(c, "/api/engines/poc2/import-products", {"reason": "api test"}))["data"]
    r = rep[0]
    d = j(c.get(f"/api/inspection/engines?product_id={r['product_id']}&variant_id={r['variant_id']}"))["data"]
    poc2 = d["engines"][0]
    assert poc2["engine"] == "poc2" and poc2["available"] and poc2["compatible"] is True
    assert poc2["detector"]["md5"] == POC2_MD5["detector"] and d["active_revision"] is None
    assert [x["revision"] for x in d["revisions"]] == [r["revision"]]
    st = j(c.get(f"/api/inspection/task-status?product_id={r['product_id']}&variant_id={r['variant_id']}"
                 f"&engine=poc2&revision={r['revision']}"))["data"]
    assert st["engine"] == "poc2" and st["demonstration"] and st["image_ready"]
    assert post(c, "/api/engines/poc2/import-products", {}).status_code == 400                 # reason required


# 6. evidence: an identity-only (specialist) track never makes a packet present
def test_identity_only_track_is_uncertain_not_present():
    from types import SimpleNamespace
    from vision_platform.services.cycle_state import CycleState
    import packet_vision.products as products
    cls = products.CLASS_NAMES.index(products.CLASS_NAMES[2])               # a class name of the engine
    name = products.CLASS_NAMES[cls]
    st = CycleState({name: 1}, {}, 5, min_existence=0.4)
    o = SimpleNamespace(id=1, last_seen=1.0, status="LOCKED", last_cls=cls, last_conf=0.95, locked_cls=cls,
                        p2p3=[(1.0, name, 0.31, 0.97, name, 0.95)], leading=lambda: (cls, 1.0, 0.95))
    pipe = SimpleNamespace(cycle=SimpleNamespace(cycle_id=1), tracker=SimpleNamespace(objects={1: o}, dropped_ids=[],
                                                                                      covisible_frames=lambda a, b: 0))
    st.observe(pipe, 1.0)
    v = st.verdict(pipe, False)
    assert v["result"] != "PASS" and v["detected"] == {} and v["uncertain"] == {name: 1}
    o.p2p3 = [(2.0, name, 0.62, 0.97, name, 0.97)]                          # the detector itself is sure now
    o.last_seen = 2.0
    st.observe(pipe, 2.0)
    assert st.verdict(pipe, False)["result"] == "PASS"


# ==================================================================== real POC2 weights and data (slow)
@pytest.mark.slow
def test_poc2_engine_detections_identical_to_poc2_on_real_images(eng_ok):
    """POC2's own Detector + _apply_specialist run standalone vs the platform's POC2 engine on real product photos."""
    if not (ENGINE / "Packet _ Dataset").is_dir():
        pytest.skip("POC2 dataset not available (set POC2_DATA_ROOT)")
    import copy

    import cv2
    from packet_vision.config import load_config as pv
    from packet_vision.pipeline import InspectionPipeline
    from packet_vision.products import PRODUCTS
    from vision_platform import engines
    p = eng_ok
    rep = _import(p)
    det = engines.poc2_detector(p.cfg)
    assert det.info["md5"] == POC2_MD5["detector"]
    with engines.frozen_class_view(p.cfg):
        pipe = InspectionPipeline(pv(), detector=det)
    n_spec = 0
    for key in PRODUCTS:
        pipe.apply_configuration(product=key)
        r = rep[key]
        imgs = sorted((ENGINE / "Packet _ Dataset" / key.lower()).rglob("*.jpg"))[:3]
        assert imgs, key
        for f in imgs:
            img = cv2.imread(str(f))
            ref = det.detect(img)
            ref2 = copy.deepcopy(ref)
            pipe._apply_specialist(img, ref2)
            res = p.inspection.inspect_image(r["product_id"], r["variant_id"], img, f.name, record=False,
                                             sel={"engine": "poc2", "revision": r["revision"]})
            mine = [(d["engine_class"], round(d["conf"], 5)) for d in res["detections"]]
            assert [(d.name, round(d.conf, 5)) for d in ref2] == mine, (key, f.name)
            n_spec += res["specialist_applied"]
            assert res["engine"] == "poc2" and res["model_md5"] == POC2_MD5["detector"] and res["demonstration"]
            assert res["result"] in ("PASS", "FAIL", "UNCERTAIN")
    assert n_spec > 0                                                       # the specialist really ran


@pytest.mark.slow
def test_poc2_engine_cycle_identical_to_poc2_on_recorded_cycles(eng_ok):
    """POC2's documented regression cycles: the platform's POC2 engine gives POC2's own engine result."""
    import cv2
    from packet_vision.config import load_config as pv
    from packet_vision.pipeline import InspectionPipeline
    from vision_platform import engines
    from vision_platform.services.live_engine import run_video_cycle
    p = eng_ok
    rep = _import(p)
    cases = {"3.6kW": ("3.6kw/3.6kw_Videos/3.6kw_03.mp4", "PASS"),
             "5.4kW": ("5.4kw/5.4kw_Videos/5.4kw_test03.mp4", "FAIL")}               # POC2 LIVE_VALIDATION_REPORT
    info = engines.poc2_info(p.cfg)
    for key, (vid_rel, documented) in cases.items():
        path = ENGINE / "Packet _ Dataset" / vid_rel
        if not path.exists():
            pytest.skip(f"missing {path}")
        with engines.frozen_class_view(p.cfg):
            ref = InspectionPipeline(pv(), detector=engines.poc2_detector(p.cfg))
        ref.apply_configuration(product=key, auto_finish_s=0)
        cap = cv2.VideoCapture(str(path))
        fps, i = cap.get(cv2.CAP_PROP_FPS) or 30.0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % 3 == 0:
                ref.process(frame, i / fps)
            i += 1
        cap.release()
        poc2_state = ref.finish_inspection(t=i / fps)["state"]
        r = rep[key]
        st = p.inspection.task_status(r["product_id"], r["variant_id"], {"engine": "poc2", "revision": r["revision"]})
        cm = st["class_map"]
        res = run_video_cycle(p.cfg, st["model"], info["detector"]["path"], None, path,
                              {cm[c]: q for c, q in st["expected"].items()}, st["revision"]["rules"],
                              {cm[x["class_name"]]: x["slot"] for x in st["revision"]["packets"]},
                              info["specialist"]["path"], stride=3, aliases={},
                              placement={cm[c]: x for c, x in st["placement"].items()},
                              detector=engines.poc2_detector(p.cfg))
        assert res["engine_result"] == poc2_state == documented, (key, res["engine_result"], poc2_state)
        assert res["detector_mode"].startswith("POC2 detector - proven pipeline")
        # the platform verdict never PASSes what POC2 FAILs
        assert not (documented == "FAIL" and res["result"] == "PASS")


def test_frozen_class_view_nests_without_deadlock_and_restores(eng_ok):
    """Regression: the class-list view is taken around POC2's Detector construction and may nest (a POC2
    InspectionPipeline built inside the view loads the detector inside it again) - it must not deadlock, and the
    platform's appended classes must come back afterwards."""
    import threading
    from vision_platform import engines
    from vision_platform.pipeline_adapter import ensure_classes
    import packet_vision.products as products
    ensure_classes(eng_ok.cfg, ["PK_APPENDED_BY_PLATFORM"])
    before = list(products.CLASS_NAMES)
    seen = {}

    def run():
        with engines.frozen_class_view(eng_ok.cfg):
            with engines.frozen_class_view(eng_ok.cfg):
                seen["inner"] = list(products.CLASS_NAMES)
        seen["done"] = True
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(10)
    assert seen.get("done"), "frozen_class_view deadlocked when nested"
    assert seen["inner"] == before[:products.NUM_CLASSES]
    assert list(products.CLASS_NAMES) == before
