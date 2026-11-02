"""Classifier training settings + the classifier view of a product.

  * the "Input size" select really has options (it was rendered EMPTY -> imgsz 0 -> "'imgsz' must be between 64 and
    448"); the page validates its numbers and never sends an empty / invalid one;
  * the API rejects invalid settings with a message that names the setting (MobileNet input, not the YOLO size);
  * a registered classifier is listed with dataset version, class mapping, per-class validation metrics and whether its
    model file actually loads (a broken artifact is shown, never hidden).

Run:  python -m pytest tests/test_verification_training_ui.py -q
"""
import re
from pathlib import Path

from test_verification import BLUE, RED, kit, register_clf
from test_web_api import j, post, web  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "vision_platform/web/static/js/verification.js").read_text(encoding="utf-8")


def test_input_size_select_renders_real_options():
    m = re.search(r'<select id="vf-imgsz">\$\{(.*?)\}</select>', JS)
    assert m and m.group(1).startswith("raw("), "options inside html`` must be raw() - a plain string is escaped"
    assert "const IMGSZ = [160, 224, 288]" in JS
    body = JS[JS.index("async function trainDialog"):JS.index("async function calibrateDialog")]
    assert 'num("vf-imgsz", "Input size", 64, 448)' in body and "toastError(e); return;" in body
    assert "imgsz: +g(" not in body                                   # the old silent "+'' == 0" conversion


def test_api_rejects_invalid_settings_with_a_clear_message(web, tmp_path):
    app, c, p = web
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    ds = p.verification.build_crop_dataset(pid, vid, [A, B])
    for bad in (0, 32, 1000):
        r = post(c, "/api/verification/train-preflight", {"crop_dataset_id": ds["id"], "params": {"imgsz": bad}})
        msg = j(r)["error"]["message"]
        assert r.status_code == 400 and "Classifier input size" in msg and "not the YOLO image size" in msg, msg
    r = post(c, "/api/verification/train-preflight", {"crop_dataset_id": ds["id"], "params": {"imgsz": 224}})
    d = j(r)["data"]
    assert r.status_code == 200 and d["params"]["imgsz"] == 224                    # a valid choice is kept as is
    assert p.cfg["inference"]["imgsz"] == 640                                     # YOLO size untouched


def test_classifier_view_shows_mapping_dataset_metrics_and_loadability(web, tmp_path):
    app, c, p = web
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    good = register_clf(p, tmp_path, pid, vid, [A, B], [RED, BLUE])
    rec = p.specialists.get(good["id"])
    rec["origin"]["dataset_version"] = v["version"]
    rec["training_metrics"] = {"val": {"acc": 0.9, "bal_acc": 0.9, "per_class": {A: {"precision": 1.0, "recall": 0.8, "n": 5},
                                                                                 B: {"precision": 0.83, "recall": 1.0, "n": 5}},
                                       "confusion": [[4, 1], [0, 5]]}, "best_epoch": 3, "epochs_trained": 6}
    (p.specialists.dir / good["id"] / "spec.json").write_text(__import__("json").dumps(rec), encoding="utf-8")
    broken = register_clf(p, tmp_path, pid, vid, [A, B], [RED, (0, 255, 0)], tag="broken")
    p.specialists.weights_path(broken["id"]).write_bytes(b"not an onnx file")
    s = j(c.get(f"/api/verification/{pid}/{vid}"))["data"]
    by = {x["id"]: x for x in s["classifiers"]}
    g = by[good["id"]]
    assert g["loadable"] and g["dataset_version"] == v["version"] and [x["class_name"] for x in g["class_map"]] == [A, B]
    assert g["val"]["per_class"][A]["recall"] == 0.8 and g["val"]["confusion"] == [[4, 1], [0, 5]]
    assert not by[broken["id"]]["loadable"] and by[broken["id"]]["load_error"]
    assert "clfDetails(" in JS and "model file does not load" in JS and "Class mapping" in JS
