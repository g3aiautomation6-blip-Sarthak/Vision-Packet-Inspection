"""Backend camera (local video mode): a camera another program still holds (a browser tab that just released it,
Teams, the Camera app) or with a closed shutter gives BLACK frames, slowly. 2026-11-18: the page showed a blank
picture at ~1 fps. It must be retried, then refused with the reason - never shown as a blank 'live' picture."""
import numpy as np
import pytest

from vision_platform.services import inspection as insp


class FakeCap:
    """Scripted camera: `plan` = list of opens, each a list of frame brightnesses it delivers."""
    opens = []

    def __init__(self, *a, **k):
        self.frames = list(FakeCap.plan.pop(0)) if FakeCap.plan else []
        FakeCap.opens.append(self)
        self.released = False

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def read(self):
        if not self.frames:
            return True, np.zeros((720, 1280, 3), np.uint8)
        v = self.frames.pop(0)
        return True, np.full((720, 1280, 3), v, np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def fake(monkeypatch):
    import cv2
    FakeCap.opens = []
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(insp.time, "sleep", lambda s: None)
    return FakeCap


def test_picture_after_dark_start_frames_is_accepted(fake):
    fake.plan = [[0, 0, 1, 90]]                       # exposure settling, then a real picture
    cap, name, frame, fps = insp.open_source(camera_index=0)
    assert frame.mean() == 90 and len(fake.opens) == 1


def test_camera_released_by_the_browser_late_is_retried(fake):
    fake.plan = [[], [0, 0, 120]]                     # first open: black only; second open: the camera is free
    cap, name, frame, fps = insp.open_source(camera_index=0)
    assert frame.mean() == 120 and len(fake.opens) == 2 and fake.opens[0].released


def test_only_black_frames_is_refused_with_the_reason(fake):
    fake.plan = [[], [], []]
    with pytest.raises(insp.InspectionUnavailable, match="black frames.*in use by another program"):
        insp.open_source(camera_index=0, )
    assert all(c.released for c in fake.opens)
