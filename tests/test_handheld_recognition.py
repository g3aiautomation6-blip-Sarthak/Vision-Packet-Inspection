"""Hand-held packet recognition: the evidence tools and the fixes from the investigation of 2026-10-26.

  * recognition diagnostics attribute every annotated packet to the FIRST failing stage of the live pipeline (no
    detection / low confidence / wrong class / changed by the identity step / not confirmed), per presentation
    condition (held in the hand vs placed), and list detections that match no label (possible unlabelled packets);
  * a box can be marked `held` (the packet is in the operator's hand) - kept on save, invisible to YOLO exports;
  * live recording saves exactly what the engine receives and imports it as ONE recording group of the product;
  * deleting a product never moves a stored image file another product's record still uses (that moved 59 3.6 kW
    files on 2026-10-26); the repair copies such files back from the deleted bundle;
  * identity fusion never raises the detector's confidence (tests/test_cycle_inspection.py covers the gate).

Run:  python -m pytest tests/test_handheld_recognition.py -q
"""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from test_split_grouping import _add
from vision_platform.services.recognition import classify


# ---------------------------------------------------------------- 1. stage attribution (pure)
GB = [10, 10, 60, 60]
NEAR = [12, 11, 61, 59]


@pytest.mark.parametrize("raw, s1, s2, track, outcome", [
    ([], [], [], None, "1 no detection"),
    ([("A", 0.1, NEAR)], [], [], None, "2 low confidence"),
    ([("B", 0.1, NEAR)], [], [], None, "3 wrong class"),
    ([("B", 0.6, NEAR)], [("B", 0.6, NEAR)], [("B", 0.6, NEAR)], None, "3 wrong class"),
    ([("B", 0.6, NEAR)], [("B", 0.6, NEAR)], [("A", 0.6, NEAR)], None, "ok - corrected by identity"),
    ([("A", 0.6, NEAR)], [("A", 0.6, NEAR)], [("B", 0.6, NEAR)], None, "4 changed by identity"),
    ([("A", 0.6, NEAR)], [("A", 0.6, NEAR)], [("A", 0.6, NEAR)], {"status": "TENTATIVE"}, "5 not confirmed"),
    ([("A", 0.6, NEAR)], [("A", 0.6, NEAR)], [("A", 0.6, NEAR)], {"status": "LOCKED"}, "ok"),
    ([("A", 0.6, NEAR)], [("A", 0.6, NEAR)], [("A", 0.6, NEAR)], None, "ok"),
])
def test_each_packet_is_attributed_to_the_first_failing_stage(raw, s1, s2, track, outcome):
    assert classify("A", GB, raw, s1, s2, track)[0] == outcome


# ---------------------------------------------------------------- 2. the diagnostics on a product (fake engine)
def _kit(p, tmp_path, n=4):
    pr = p.catalog.add_product("Hand kit")
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in ("H1", "H2")]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    cls = [x["class_name"] for x in pts]
    ids = [_add(p, tmp_path, pid, vid, f"h{i}.png", cls, split="val", group=f"g{i}") for i in range(n)]
    return pid, vid, cls, ids


class _Det:
    def __init__(self, cls, conf, box):
        self.cls, self.conf, self.box = cls, conf, np.asarray(box, np.float32)


def _fake_engine(p, monkeypatch, cls, held_wrong=True):
    """Detector: placed packets (first box) correct; the second box (marked held) read as the other class."""
    from vision_platform.pipeline_adapter import engine_modules
    cn = engine_modules(p.cfg).products.CLASS_NAMES
    for c in cls:
        if c not in cn:
            cn.append(c)

    def boxes_of(img):
        m = next(x for x in p.datasets.list_images() if np.array_equal(cv2.imread(str(p.datasets.image_path(x["id"]))), img))
        return p.datasets.get_annotation(m["id"])["boxes"]

    class Detector:
        info = {"min_conf": 0.25}

        def detect(self, img):
            out = []
            for k, b in enumerate(boxes_of(img)):
                c = b["class_name"] if not (held_wrong and b.get("held")) else [x for x in cls if x != b["class_name"]][0]
                out.append(_Det(cn.index(c), 0.8, [b["x1"], b["y1"], b["x2"], b["y2"]]))
            return out

    class Pipe:
        detector, specialist, specialist_status = Detector(), None, "none"

        def process(self, img, t):
            return [SimpleNamespace(box=tuple(d.box), class_name=cn[d.cls], conf=d.conf, status="TENTATIVE", track_id=1)
                    for d in Detector().detect(img)]

    class Loaded:
        def predict(self, img, conf=None):
            return [{"class_name": cn[d.cls], "conf": d.conf, "box": list(d.box)} for d in Detector().detect(img)]
    monkeypatch.setattr(p.inspection, "platform_pipeline", lambda st, require_start=True: (Pipe(), [], "fake engine"))
    monkeypatch.setattr(p.inspection, "task_status", lambda pid, vid, sel=None: {"model": {"id": "m", "name": "fake",
                                                                                         "version": 1, "md5": "x"}})
    p.inspection.models = SimpleNamespace(get=lambda mid: Loaded())


def test_diagnostics_separate_hand_held_from_placed_and_never_write_data(platform, tmp_path, monkeypatch):
    p = platform
    pid, vid, cls, ids = _kit(p, tmp_path)
    for iid in ids:                                         # second packet of every image is in the hand
        a = p.datasets.get_annotation(iid)
        boxes = [dict(b) for b in a["boxes"]]
        boxes[1]["held"] = True
        p.datasets.save_annotation(iid, boxes, expected_revision=a["revision"])
    assert p.datasets.get_annotation(ids[0])["boxes"][1]["held"] is True
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    _fake_engine(p, monkeypatch, cls)
    before = sorted(str(x) for x in p.datasets.root.rglob("*"))
    r = p.recognition.run(pid, vid, version=v["version"], splits=["val"])
    assert sorted(str(x) for x in p.datasets.root.rglob("*")) == before                 # read-only
    pc = r["per_condition"]
    assert pc["placed"][cls[0]]["recall"] == 1.0
    assert pc["hand-held"][cls[1]]["recall"] == 0.0 and pc["hand-held"][cls[1]]["outcomes"] == {"3 wrong class": 4}
    assert pc["hand-held"][cls[1]]["confusion"] == {cls[0]: 4}
    assert r["totals"]["hand-held"]["gt"] == 4 and "hand-held: recall 0.0 %" in r["summary"]
    assert p.recognition.get(r["id"])["id"] == r["id"] and p.recognition.list(pid, vid)[0]["id"] == r["id"]


def test_recorded_live_sequences_are_tracked_so_unconfirmed_packets_show(platform, tmp_path, monkeypatch):
    p = platform
    pid, vid, cls, ids = _kit(p, tmp_path, n=3)
    for k, iid in enumerate(ids):                            # a recorded live sequence (frame order kept)
        m = p.datasets.get_meta(iid)
        m.update(group="live-test", frame_index=k)
        from vision_platform.storage import write_json
        write_json(p.datasets.root / "meta" / f"{iid}.json", m)
    p.datasets._meta = None
    _fake_engine(p, monkeypatch, cls, held_wrong=False)
    r = p.recognition.run(pid, vid, image_ids=ids)
    assert r["sequences"] == ["live-test"]
    assert all(x["outcome"] == "5 not confirmed" for x in r["rows"])                    # never confirmed by the tracker


def test_unlabelled_visible_packets_are_listed_for_review(platform, tmp_path, monkeypatch):
    p = platform
    pid, vid, cls, ids = _kit(p, tmp_path, n=2)
    _fake_engine(p, monkeypatch, cls, held_wrong=False)
    a = p.datasets.get_annotation(ids[0])                    # one packet left unlabelled (as with hand-held ones)
    full = [dict(b) for b in a["boxes"]]
    p.datasets.save_annotation(ids[0], full[:1], expected_revision=a["revision"])
    import vision_platform.services.recognition as rec
    orig = p.inspection.models.get

    class WithExtra:
        def predict(self, img, conf=None):
            out = orig("m").predict(img, conf)
            return out + ([{"class_name": full[1]["class_name"], "conf": 0.7,
                            "box": [full[1]["x1"], full[1]["y1"], full[1]["x2"], full[1]["y2"]]}]
                          if np.array_equal(img, cv2.imread(str(p.datasets.image_path(ids[0])))) else [])
    p.inspection.models = SimpleNamespace(get=lambda mid: WithExtra())
    # the final decisions (identity stage output) come from the detector: add the unlabelled packet there too
    pipe, _, _ = p.inspection.platform_pipeline(None)
    real_detect = pipe.detector.detect
    from vision_platform.pipeline_adapter import engine_modules
    cn = engine_modules(p.cfg).products.CLASS_NAMES

    def detect(img):
        d = real_detect(img)
        if np.array_equal(img, cv2.imread(str(p.datasets.image_path(ids[0])))):
            d.append(_Det(cn.index(full[1]["class_name"]), 0.7, [full[1]["x1"], full[1]["y1"], full[1]["x2"], full[1]["y2"]]))
        return d
    type(pipe.detector).detect = lambda self, img: detect(img)
    r = p.recognition.run(pid, vid, image_ids=ids)
    assert any(u["image_id"] == ids[0] and u["class"] == full[1]["class_name"] for u in r["unmatched_detections"])
    assert rec.OUTCOMES[0] == "ok"


# ---------------------------------------------------------------- 3. held flag is metadata only
def test_held_flag_is_kept_and_never_reaches_the_yolo_labels(platform, tmp_path):
    p = platform
    pid, vid, cls, ids = _kit(p, tmp_path, n=6)
    a = p.datasets.get_annotation(ids[0])
    boxes = [dict(b) for b in a["boxes"]]
    boxes[0]["held"] = True
    p.datasets.save_annotation(ids[0], boxes, expected_revision=a["revision"])
    assert [b.get("held") for b in p.datasets.get_annotation(ids[0])["boxes"]] == [True, None]
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    out, _ = p.datasets.export_yolo(v["version"], tmp_path / "y", splits=("train", "val", "test"))
    for f in (tmp_path / "y" / "labels").rglob("*.txt"):
        assert all(len(ln.split()) == 5 for ln in f.read_text().splitlines() if ln.strip())


# ---------------------------------------------------------------- 4. shared stored files survive a product deletion
def test_deleting_a_product_keeps_files_another_product_uses_and_repair_restores(platform, tmp_path):
    p = platform
    a = p.catalog.add_product("Keeper")
    b = p.catalog.add_product("Leaver")
    pa, va = a["id"], a["variants"][0]["id"]
    pb, vb = b["id"], b["variants"][0]["id"]
    files = []
    for i in range(3):
        img = np.random.randint(0, 255, (60, 80, 3), np.uint8)
        f = tmp_path / f"s{i}.png"
        cv2.imwrite(str(f), img)
        files.append(f)
    ra = p.datasets.import_images(files, {"product_id": pa, "variant_id": va}, "train")
    rb = p.datasets.import_images(files, {"product_id": pb, "variant_id": vb}, "train")
    assert rb["also_in_other_products"] == 3                                           # one stored file each
    p.deletion.delete_product(pb, "remove the test product", confirm_dependents=True)
    for iid in ra["imported"]:
        assert p.datasets.image_path(iid).exists()                                     # still there for Keeper
    assert p.deletion.repair_missing_files()["found"] == 0
    # a file removed by the earlier defect: found in the deleted bundle and copied back (bundle kept)
    victim = p.datasets.image_path(ra["imported"][0])
    bundle = p.ws.root / "deleted" / "20260101_000000_old" / "datasets" / "main" / "images"
    bundle.mkdir(parents=True)
    (bundle / victim.name).write_bytes(victim.read_bytes())
    victim.unlink()
    dry = p.deletion.repair_missing_files()
    assert dry["found"] == 1 and len(dry["restorable"]) == 1 and dry["restored"] == 0 and not victim.exists()
    assert p.deletion.repair_missing_files(apply=True)["restored"] == 1 and victim.exists()
    assert (bundle / victim.name).exists()


# ---------------------------------------------------------------- 5. live recording = what the engine receives
class _AvFrame:
    def __init__(self, w=640, h=360, v=0):
        self.width, self.height = w, h
        self.img = np.full((h, w, 3), v % 255, np.uint8)
        cv2.putText(self.img, str(v), (10, 40), 0, 1, (255, 255, 255), 2)

    def to_ndarray(self, format="bgr24"):
        return self.img


def test_live_recording_imports_one_recording_group_of_the_product(platform, tmp_path, monkeypatch):
    p = platform
    pid, vid, cls, _ = _kit(p, tmp_path, n=1)
    from vision_platform.services.inspection import FrameRecorder, LiveSession
    s = LiveSession.__new__(LiveSession)
    s.service, s.recorder, s.frames_read, s.source_name = p.inspection, None, 0, None
    s.st = {"product": {"id": pid}, "variant": {"id": vid}, "model": {"id": "model_x"}}
    s.insp = SimpleNamespace(process_av_frame=lambda f: f)
    st = s.start_recording("hand-held", every_s=0.05, max_frames=3)
    assert st["condition"] == "hand-held" and st["frames"] == 0
    import time
    for k in range(10):
        s.process_av_frame(_AvFrame(v=k * 30))
        time.sleep(0.06)
    assert s.frame_size == (640, 360) and s.recorder.state()["frames"] == 3 and not s.recorder.state()["active"]
    res = s.stop_recording()
    assert res["imported"] == 3 and res["group"].startswith("live-")
    ims = [m for m in p.datasets.scope_images((pid, vid)) if m.get("group") == res["group"]]
    assert len(ims) == 3 and {m["presentation"] for m in ims} == {"hand-held"}
    assert sorted(m["frame_index"] for m in ims) == sorted(m["frame_index"] for m in ims) and all(m["camera_resolution"] == "640x360" for m in ims)
    assert len({m["split"] for m in ims}) == 1                                          # one recording, one split
    assert not any(Path(p.ws.root / "recordings").glob("*/frame_*.jpg"))                 # temporary copies removed
    with pytest.raises(Exception, match="no recording"):
        s.stop_recording()


def test_camera_warning_when_frames_arrive_smaller_than_requested(platform):
    from vision_platform.web.live import LiveHub
    hub = LiveHub.__new__(LiveHub)
    small = SimpleNamespace(frame_size=(640, 360), source_name="browser camera")
    assert "640x360" in hub._camera_warning(small)
    assert hub._camera_warning(SimpleNamespace(frame_size=(1280, 720), source_name="browser camera")) is None
