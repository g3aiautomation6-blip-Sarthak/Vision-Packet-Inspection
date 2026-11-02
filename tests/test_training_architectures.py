"""Choosing the detector architecture WHEN TRAINING: YOLOv8n (current, default), YOLO11n and YOLO11s.

The start weights picked under Training -> Model to train decide the network that is trained; the trained candidate
keeps it. Live inspection has no model choice: it runs the product's deployed model.

Real Ultralytics networks are built from the YAMLs bundled with Ultralytics (random weights, nothing is downloaded).

Run:  python -m pytest tests/test_training_architectures.py -q
"""
import pytest

from test_augment_train import _no_subprocess, data  # noqa: F401  (fixture)
from test_web_api import j, post, web  # noqa: F401  (fixture)
from vision_platform import architectures as A
from vision_platform.adapters.ultralytics_yolo import InferenceError, checkpoint_info

CLASSES = ["P1", "P2", "P3", "P4", "P5", "P6"]
COCO = [f"c{i}" for i in range(80)]


def _ckpt(path, yaml, names, strip=False):
    """A real Ultralytics detection checkpoint of `yaml` with these class names (no download)."""
    import torch
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel(yaml, nc=len(names), verbose=False)
    m.names = dict(enumerate(names))
    if strip:                                   # as written by older Ultralytics (every platform YOLOv8n): no name
        m.yaml.pop("yaml_file", None)
        m.yaml.pop("scale", None)
    torch.save({"model": m.half(), "ema": None, "train_args": {}, "date": "test"}, str(path))
    return path


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    """Start-weights files of each architecture (COCO-like, 80 classes) + six-class checkpoints, built once."""
    d = tmp_path_factory.mktemp("nets")
    return {"v8n": _ckpt(d / "yolov8n.pt", "yolov8n.yaml", COCO, strip=True),
            "y11n": _ckpt(d / "yolo11n.pt", "yolo11n.yaml", COCO),
            "y11s": _ckpt(d / "yolo11s.pt", "yolo11s.yaml", COCO),
            "y11s_noname": _ckpt(d / "y11s_noname.pt", "yolo11s.yaml", CLASSES, strip=True),
            "y11n_noname": _ckpt(d / "y11n_noname.pt", "yolo11n.yaml", CLASSES, strip=True)}


def _use(p, nets, **files):
    """Point the platform's start weights at the test files (default: all three architectures)."""
    files = {"yolov8n": nets["v8n"], "yolo11n": nets["y11n"], "yolo11s": nets["y11s"], **files}
    p.cfg["training"]["fallback_base_weights"] = str(files.pop("yolov8n"))
    p.cfg["training"]["start_weights"] = {k: str(v) for k, v in files.items()}


# ==================================================================== architecture of a checkpoint
def test_architecture_is_read_from_the_network_not_the_file_name(nets, tmp_path):
    assert checkpoint_info(nets["v8n"])["architecture"] == "yolov8n"              # no yaml_file: from structure
    assert checkpoint_info(nets["v8n"])["how"] == "structure"
    assert checkpoint_info(nets["y11s"])["architecture"] == "yolo11s"
    assert checkpoint_info(nets["y11n"])["architecture"] == "yolo11n"
    assert checkpoint_info(nets["y11s_noname"])["architecture"] == "yolo11s"      # structure tells s from n
    assert checkpoint_info(nets["y11n_noname"])["architecture"] == "yolo11n"
    disguised = tmp_path / "yolo11s.pt"                                         # a YOLOv8n file named like YOLO11s
    disguised.write_bytes(nets["v8n"].read_bytes())
    assert checkpoint_info(disguised)["architecture"] == "yolov8n"


def test_unusable_files_raise_a_plain_reason(tmp_path):
    with pytest.raises(InferenceError, match="not found"):
        checkpoint_info(tmp_path / "nope.pt")
    (tmp_path / "empty.pt").write_bytes(b"")
    with pytest.raises(InferenceError, match="empty"):
        checkpoint_info(tmp_path / "empty.pt")
    (tmp_path / "bad.pt").write_bytes(b"\x00garbage" * 50)
    with pytest.raises(InferenceError, match="corrupt or truncated"):
        checkpoint_info(tmp_path / "bad.pt")


def test_registry_refuses_a_checkpoint_of_another_architecture(platform, nets):
    from vision_platform.services.models import ModelError
    with pytest.raises(ModelError, match="not interchangeable"):
        platform.models.register(nets["y11n_noname"], "x", {"type": "imported"}, expected_architecture="yolo11s")
    m = platform.models.register(nets["y11s_noname"], "y", {"type": "imported"})
    assert m["architecture"] == "yolo11s"                                         # recorded on every registration


# ==================================================================== the choice is a training choice
def test_default_configuration_offers_three_start_weights_yolov8n_first(platform):
    t = platform.cfg["training"]
    assert t["fallback_base_weights"].endswith("yolov8n.pt")                      # the default is unchanged
    assert list(t["start_weights"]) == ["yolo11n", "yolo11s"]
    assert "detector_options" not in platform.cfg                                 # no live-inspection model choice


def test_start_weights_are_offered_by_architecture_default_first(platform, nets):
    p = platform
    _use(p, nets)
    sw = A.start_weights(p.cfg)
    assert [(x["architecture"], x["ok"]) for x in sw] == [("yolov8n", True), ("yolo11n", True), ("yolo11s", True)]
    assert sw[0]["label"].startswith("YOLOv8n — current model") and sw[1]["label"].startswith("YOLO11n — new option")
    bases = p.training.base_options("ultralytics_detect", classes=CLASSES)
    assert [s["architecture"] for _, s in bases] == ["yolov8n", "yolo11n", "yolo11s"]   # YOLOv8n stays the default
    assert all(s["type"] == "weights" for _, s in bases)
    assert p.training.unavailable_start_weights() == []


def test_missing_or_wrong_start_weights_are_shown_with_the_reason_never_offered(platform, nets, tmp_path,
                                                                                monkeypatch):
    p = platform
    import ultralytics.utils.downloads as dl                                    # a bare name must never download
    monkeypatch.setattr(dl, "attempt_download_asset", lambda *a, **k: pytest.fail("a download was attempted"))
    monkeypatch.setattr(dl, "safe_download", lambda *a, **k: pytest.fail("a download was attempted"))
    _use(p, nets, yolo11n=tmp_path / "absent.pt", yolo11s=nets["y11n"])        # missing + a YOLO11n file as YOLO11s
    offered = [s["architecture"] for _, s in p.training.base_options("ultralytics_detect", classes=CLASSES)]
    assert offered == ["yolov8n"]
    bad = {x["architecture"]: x["message"] for x in p.training.unavailable_start_weights()}
    assert "not found" in bad["yolo11n"] and "nothing is downloaded" in bad["yolo11n"]
    assert "is a YOLO11n network, not YOLO11s" in bad["yolo11s"]
    p.cfg["training"]["start_weights"] = {"yolo11q": "x.pt"}
    with pytest.raises(ValueError, match="not a supported detector architecture"):
        A.start_weights(p.cfg)


def test_the_architecture_is_derived_by_the_server_never_taken_from_the_request(platform, nets):
    p = platform
    _use(p, nets)
    assert p.training.base_architecture({"type": "weights", "path": str(nets["y11s"])}) == "yolo11s"
    assert p.training.base_architecture({"type": "weights", "path": str(nets["y11n"]),
                                         "architecture": "yolo11s"}) == "yolo11n"    # a claimed label is ignored
    assert p.training.base_architecture({"type": "weights", "path": __file__}) is None
    m = p.models.register(nets["y11s_noname"], "fine-tune me", {"type": "trained"})
    assert p.training.base_architecture({"type": "model", "model_id": m["id"]}) == "yolo11s"   # fine-tune keeps it


def test_preflight_names_the_trained_network_and_only_accepts_offered_weights(platform, nets):
    p = platform
    _use(p, nets)
    checks, path = p.training.preflight(1, {"type": "weights", "path": str(nets["y11n"])})
    c = {x["check"]: x for x in checks}
    assert c["start weights"]["ok"] and c["detector model"]["ok"] and "YOLO11n" in c["detector model"]["message"]
    checks, _ = p.training.preflight(1, {"type": "weights", "path": str(nets["y11s_noname"])})   # not offered
    assert not {x["check"]: x for x in checks}["start weights"]["ok"]


def test_augment_and_train_trains_the_chosen_network(data, nets, monkeypatch):  # noqa: F811
    p, pid, vid, cls = data
    _no_subprocess(monkeypatch, p)
    _use(p, nets)
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": str(nets["y11n"])}, {"epochs": 1})
    assert r["architecture"] == "yolo11n"
    r = p.augment_runs.run(r["id"])
    job = p.training.get_job(r["job_id"])
    assert job["architecture"] == "yolo11n" and job["base"]["path"] == str(nets["y11n"])      # the worker loads it
    assert r["stages"]["train"]["architecture"] == "yolo11n" and "YOLO11n" in job["name"]
    assert "YOLO11n training" in r["plan"]["reasons"][0] and r["plan"]["speed"]["architecture"] == "yolo11n"


def test_same_data_with_another_network_is_not_unchanged(platform):
    """'Same data and settings' must not reuse (or deploy) a YOLOv8n model when YOLO11 was chosen."""
    from vision_platform.services.augment import content_key
    v = {"classes": ["A"], "images": [{"sha1": "x", "split": "train"}]}
    s = {"target_variants": 0}
    k8 = content_key(v, s, {})
    assert content_key(v, s, {}, "yolov8n") == k8                                # existing runs keep their key
    assert len({k8, content_key(v, s, {}, "yolo11n"), content_key(v, s, {}, "yolo11s")}) == 3


def test_plan_estimates_another_network_from_the_yolov8n_speed_and_says_so(platform, monkeypatch):
    from vision_platform.services import training_plan as tplan
    p = platform
    monkeypatch.setattr(tplan, "hardware", lambda: {"logical_cores": 16, "physical_cores": 10, "ram_total_gb": 16.0,
                                                    "ram_available_gb": 8.0, "cuda": False, "torch": "2.x+cpu"})
    monkeypatch.setattr(tplan, "measured_speed",
                        lambda tr, reg, imgsz=640, last=6, architecture=None: [0.3] if architecture == "yolov8n" else [])
    v8 = tplan.plan(p.cfg, p.training, p.models, 300, 50, 0, budget_min=600)
    assert v8 == tplan.plan(p.cfg, p.training, p.models, 300, 50, 0, budget_min=600, architecture="yolov8n")
    assert not v8["speed"]["estimated_from_yolov8n"]
    s = tplan.plan(p.cfg, p.training, p.models, 300, 50, 0, budget_min=600, architecture="yolo11s")
    assert s["speed"]["estimated_from_yolov8n"] and "ESTIMATE" in s["reasons"][0]
    assert s["speed"]["s_per_image_epoch"] == pytest.approx(0.3 * 21.5 / 8.7, abs=1e-3)
    assert s["eta_min"][1] > v8["eta_min"][1]                                     # the larger network takes longer
    assert any("larger network" in x for x in s["reasons"])


# ==================================================================== web
def test_training_page_offers_the_models_and_live_inspection_has_no_choice(web, nets, tmp_path):  # noqa: F811
    app, c, p = web
    from test_product_deployment import _product
    pid, vid, classes = _product(p, "Kw", CLASSES)
    _use(p, nets, yolo11s=tmp_path / "absent.pt")
    st = j(c.get(f"/api/augment/{pid}/{vid}"))["data"]
    assert [b["spec"]["architecture"] for b in st["bases"]] == ["yolov8n", "yolo11n"]
    assert st["bases"][0]["label"].startswith("YOLOv8n")
    assert [u["architecture"] for u in st["unavailable_bases"]] == ["yolo11s"]
    pl = j(c.get(f"/api/augment/{pid}/{vid}/plan?architecture=yolo11n"))["data"]
    assert pl["speed"]["architecture"] == "yolo11n"
    assert c.get(f"/api/augment/{pid}/{vid}/plan?architecture=resnet50").status_code == 400
    assert c.get(f"/api/detector-options?product_id={pid}&variant_id={vid}").status_code == 404


# ==================================================================== memory: one model at a time in live sessions
def test_switching_live_model_releases_the_previous_one_before_loading(platform):
    """LiveHub: the closed session's model leaves the cache before the next session (another model) is built."""
    from vision_platform.web.live import LiveHub
    p = platform
    events = []

    class Sess:
        def __init__(self, mid):
            self.st = {"model": {"id": mid}}
            self.on_frame = self.on_source_end = None

        def close(self):
            events.append(("close", self.st["model"]["id"]))

    def open_live(pid, vid, sel):
        events.append(("open", sel["model_id"], sorted(p.model_cache.loaded_ids())))
        p.inspection.live = Sess(sel["model_id"])
        return p.inspection.live
    p.inspection.open_live = open_live
    p.model_cache._models.update({"m_v8": object(), "m_y11": object()})
    hub = LiveHub(p)
    hub.state = lambda: {}
    hub.open("x", "y", {"model_id": "m_v8"})
    hub.close()
    hub.open("x", "y", {"model_id": "m_y11"})
    assert events == [("open", "m_v8", ["m_v8", "m_y11"]), ("close", "m_v8"), ("open", "m_y11", ["m_y11"])]


# ==================================================================== comparison scoring
def test_comparison_scoring_counts_confusions_loose_parts_and_duplicates():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from compare_detectors import score
    box = lambda c, x: {"class_name": c, "x1": x, "y1": 0, "x2": x + 100, "y2": 100}
    pred = lambda c, x, w=100, conf=0.9: {"class_name": c, "conf": conf, "box": [x, 0, x + w, 100]}
    items = [("a", [box("P3", 0), box("P4", 200)]), ("b", [box("P3", 0)])]
    preds = {"a": [pred("P3", 0), pred("P3", 200), pred("P1", 220, 30)],   # P4 read as P3 + a loose part inside P4
             "b": [pred("P2", 0), pred("P5", 600)]}                        # P3 read as P2 + background box
    s = score(items, preds, ["P1", "P2", "P3", "P4", "P5"], 0.5, [("P4", "P3"), ("P3", "P2")])
    assert s["focus_confusions"]["P4->P3"]["count"] == 1 and s["focus_confusions"]["P3->P2"]["count"] == 1
    assert s["false_detection_kinds"] == {"inside_packet": 1, "background": 1}
    assert s["wrong_class"] == 2 and s["missed"] == 0
    assert s["duplicate_packets"] == 4 and s["images_exact_count"] == 0


def test_import_of_an_externally_trained_yolo11s_records_its_image_size_and_never_deploys(web, tmp_path):  # noqa: F811
    """Models -> Import (e.g. the Kaggle outputs.zip detector): a candidate with its architecture read from the network,
    the inference image size it was trained at (imgsz), EXPERIMENTAL from its package, nothing deployed - and the
    background task finishes (it used to fail cleaning up its upload outside the request context)."""
    import json
    import time
    from test_web_api import upload
    _, c, p = web
    w = _ckpt(tmp_path / "best.pt", "yolo11s.yaml", CLASSES)
    pkg = {"package_id": "pkg_test", "dataset_version": 3, "experimental": "same-session split"}
    uid, _ = upload(c, "model", [("best.pt", w.read_bytes()), ("platform_package.json", json.dumps(pkg).encode()),
                                 ("training_images.json", json.dumps(["a" * 40]).encode())])
    before = p.models.deployed() if hasattr(p.models, "deployed") else None
    r = post(c, "/api/models/import", {"upload_id": uid, "adapter": "ultralytics_detect", "imgsz": 1024, "name": "y11s"})
    tid = j(r)["data"]["id"]
    for _ in range(600):
        t = j(c.get(f"/api/tasks/{tid}"))["data"]
        if t["status"] != "running":
            break
        time.sleep(0.05)
    assert t["status"] == "done", t.get("error")
    m = p.models.get_model(t["result"]["id"])
    assert m["status"] == "candidate" and m["architecture"] == "yolo11s" and m["preprocessing"] == {"imgsz": 1024}
    assert m.get("experimental") and m["lineage"]["package_id"] == "pkg_test"
    assert not (p.ws.root / "tmp" / "uploads" / uid).exists()                  # staging folder removed
    if before is not None:
        assert p.models.deployed() == before
    uid2, _ = upload(c, "model", [("best.pt", w.read_bytes())])
    assert post(c, "/api/models/import", {"upload_id": uid2, "imgsz": 99}).status_code == 400   # out of range
