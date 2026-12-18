"""Station camera backends (vision_platform/camera.py): Windows DirectShow, Raspberry Pi camera module, USB on Linux.
The Linux / Pi cases are simulated here (no Pi needed); on the Pi itself:  python -m vision_platform.camera 0

Run:  python -m pytest tests/test_camera_backends.py -q
"""
import numpy as np
import pytest

from vision_platform import camera


@pytest.fixture(autouse=True)
def reset():
    camera.configure({})
    yield
    camera.configure({})


def linux(monkeypatch, csi=(0, None), usb=()):
    monkeypatch.setattr(camera, "IS_LINUX", True)
    monkeypatch.setattr(camera, "IS_WINDOWS", False)
    monkeypatch.setattr(camera, "csi_cameras", lambda: csi)
    monkeypatch.setattr(camera, "usb_cameras", lambda: list(usb))


def test_windows_keeps_directshow_and_the_browser_camera(monkeypatch):
    monkeypatch.setattr(camera, "IS_LINUX", False)
    monkeypatch.setattr(camera, "IS_WINDOWS", True)
    assert camera.resolve(0) == ("dshow", 0)
    assert camera.live_camera_source() == "browser"


def test_pi_camera_module_comes_first_then_usb(monkeypatch):
    linux(monkeypatch, csi=(1, "picamera2"), usb=["/dev/video8"])
    assert camera.resolve(0) == ("picamera2", 0)
    assert camera.resolve(1) == ("v4l2", "/dev/video8")
    assert camera.live_camera_source() == "station"


def test_without_picamera2_the_rpicam_program_is_used(monkeypatch):
    linux(monkeypatch, csi=(1, "rpicam"))
    assert camera.resolve(0) == ("rpicam", 0)


def test_usb_camera_found_by_driver_not_dev_video0(monkeypatch):
    """Pi 5: /dev/video0.. belong to the CSI receiver / ISP; the USB camera is wherever uvcvideo put it."""
    linux(monkeypatch, usb=["/dev/video36"])
    assert camera.resolve(0) == ("v4l2", "/dev/video36")


def test_configured_backend_and_source_win(monkeypatch):
    linux(monkeypatch, csi=(1, "picamera2"), usb=["/dev/video8"])
    camera.configure({"backend": "v4l2", "source": "browser"})
    assert camera.resolve(0) == ("v4l2", "/dev/video8")
    assert camera.live_camera_source() == "browser"
    camera.configure({"backend": "nonsense"})
    assert camera.SETTINGS["backend"] == "auto"


def test_rpicam_pipe_frames_become_bgr(monkeypatch):
    """rpicam-vid's raw YUV420 stream -> newest BGR frame (a fake rpicam-vid writes two grey frames)."""
    import sys
    w, h = 128, 96
    script = f"import sys; sys.stdout.buffer.write(bytes([128]) * {w * h * 3 // 2 * 2}); sys.stdout.flush()"
    real_popen = camera.subprocess.Popen
    monkeypatch.setattr(camera, "_rpicam_exe", lambda: "rpicam-vid")
    monkeypatch.setattr(camera.subprocess, "Popen", lambda cmd, **kw: real_popen([sys.executable, "-c", script], **kw))
    cap = camera.RpicamCapture(0, w, h)
    ok, img = cap.read()
    assert ok and img.shape == (h, w, 3) and abs(float(img.mean()) - 128) < 3
    cap.release()


def test_live_transport_uses_the_station_camera_on_linux(platform, monkeypatch):
    from vision_platform.web import create_app
    linux(monkeypatch, csi=(1, "picamera2"))
    c = create_app(platform, testing=True).test_client()
    t = c.get("/api/live/transport").get_json()["data"]
    assert t["camera_source"] == "station" and t["use"] == "local"


def test_open_camera_reports_backend_and_help(monkeypatch):
    from vision_platform.services import inspection as insp

    class Dead:
        def isOpened(self):  # noqa: N802
            return False

        def release(self):
            pass

    linux(monkeypatch, usb=[])
    monkeypatch.setattr(camera, "open_capture", lambda *a, **k: (Dead(), "v4l2 0"))
    with pytest.raises(insp.InspectionUnavailable) as e:
        insp._open_camera(0, 1280, 720)
    assert "v4l2" in str(e.value) and "video" in str(e.value)


def test_black_frames_are_refused_with_the_reason(monkeypatch):
    from vision_platform.services import inspection as insp

    class Black:
        def isOpened(self):  # noqa: N802
            return True

        def read(self):
            return True, np.zeros((72, 128, 3), np.uint8)

        def release(self):
            pass

    linux(monkeypatch, csi=(1, "picamera2"))
    monkeypatch.setattr(camera, "open_capture", lambda *a, **k: (Black(), "picamera2"))
    monkeypatch.setattr(insp.time, "sleep", lambda s: None)
    with pytest.raises(insp.InspectionUnavailable) as e:
        insp._open_camera(0, 1280, 720, attempts=1, settle_s=0.05)
    assert "black" in str(e.value) and "rpicam-hello" in str(e.value)
