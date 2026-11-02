"""Candidate-test diagnostic frames (services/inspection.CandidateTrace): opt-in, saved next to the trace (test
output only), throttled and capped, every frame event linked to its image and cycle; the selection flag exists only
for candidate tests."""
import json
from types import SimpleNamespace

import numpy as np

from vision_platform.services.inspection import CANDIDATE_TEST, CandidateTrace, InspectionService

ST = {"product": {"id": "p"}, "variant": {"id": "v"}, "model": {"id": "m", "version": 18, "md5": "x"},
      "revision": {"revision": 1, "status": "active"}}


def _pipe():
    p = SimpleNamespace(cycle=SimpleNamespace(state="COLLECTING", cycle_id=7), last_frame_stats={"total_ms": 12})
    p.process = lambda frame, t: [SimpleNamespace(class_name="A", conf=0.9, status="LOCKED", track_id=1, spec=None,
                                                  box=(1, 2, 30, 40))]
    return p


def _run(tr, n):
    pipe = _pipe()
    tr.wrap(pipe)
    for k in range(n):
        pipe.process(np.full((72, 128, 3), k % 255, np.uint8), k)
    tr.close()
    return [json.loads(x) for x in tr.path.read_text(encoding="utf-8").splitlines()]


def test_frames_saved_only_when_asked_and_linked_to_events(tmp_path):
    tr = CandidateTrace(tmp_path / "a", ST, every_s=0, save_frames=True)
    tr.FRAME_EVERY_S, tr.MAX_SAVED_FRAMES = 0, 3
    ev = _run(tr, 5)
    frames = [e for e in ev if e["event"] == "frame"]
    saved = sorted(p.name for p in tr.frame_dir.iterdir())
    assert len(saved) == 3 and tr.frame_dir.parent == tr.path.parent             # capped, next to the trace
    assert [e["image"] for e in frames][:3] == saved and frames[3]["image"] is None
    assert all(e["cycle_id"] == 7 for e in frames)
    assert ev[0]["diagnostic_frames"] == str(tr.frame_dir) and ev[-1]["saved_frames"] == 3

    off = CandidateTrace(tmp_path / "b", ST, every_s=0)
    ev = _run(off, 3)
    assert off.frame_dir is None and all(e.get("image") is None for e in ev if e["event"] == "frame")
    assert not any(p.is_dir() for p in (tmp_path / "b").rglob("*_frames"))


def test_diagnostic_flag_only_for_candidate_tests():
    sel = InspectionService.selection({"engine": "platform", "model_id": "m", "source": CANDIDATE_TEST,
                                       "diagnostic_frames": True})
    assert sel["diagnostic_frames"] is True
    assert InspectionService.selection({"diagnostic_frames": True})["diagnostic_frames"] is False
