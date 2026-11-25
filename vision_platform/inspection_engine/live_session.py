"""LiveSessionV2: the inspection engine behind the platform's existing live plumbing (LiveHub, WebRTC transport,
camera / video sources, /api/live/* routes). Same public surface as services.inspection.LiveSession, so the camera,
transport and page code are reused unchanged; engine-specific state is under snapshot()["engine_v2"].

AI runs in ONE worker thread on the NEWEST frame only (the video never waits for inference); the model is loaded
once for the session.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque

import cv2

from .config import engine_config, prefix_of
from .detection import DetectionService, ModelLoader
from .engine import InspectionEngine

COLORS = {"IN_HAND": (0, 165, 255), "MOVING_TO_INVERTER": (0, 200, 255), "ABOVE_INVERTER": (255, 200, 0),
          "STABLE_ABOVE_INVERTER": (255, 120, 0), "TRANSFER_CONFIRMED": (0, 200, 0), "COUNTED": (0, 200, 0),
          "UNKNOWN": (0, 0, 255), "REJECTED": (128, 128, 128)}


def load_specialist(ecfg, workspace_root):
    """The variant's look-alike specialist (recognition.lookalike_classifier) -> (instance | None, mode, health).
    'authoritative' is refused for a checkpoint that did not meet its validation calibration (-> advisory)."""
    c = ecfg["recognition"]["lookalike_classifier"]
    mode = c.get("mode", "disabled")
    if mode == "disabled" or not c.get("checkpoint"):
        return None, "disabled", {"ready": False, "mode": "disabled", "reason": "not configured for this product"}
    from pathlib import Path
    from .specialist import LookalikeSpecialist, OnnxLookalikeSpecialist
    p = Path(c["checkpoint"])
    p = p if p.is_absolute() else Path(workspace_root) / p
    try:
        if p.is_dir():                     # Kaggle ONNX classifier folder (model.onnx + config.json)
            r = ecfg["recognition"]
            look = set(r.get("lookalike_classes") or [])
            if r.get("lookalike_other_class"):
                look.add(r["lookalike_other_class"])
            sp = OnnxLookalikeSpecialist(p, look, threads=c.get("threads", 2))
        else:
            sp = LookalikeSpecialist(p, device=c.get("device"), threads=c.get("threads", 2))
    except Exception as e:  # noqa: BLE001
        return None, "disabled", {"ready": False, "mode": mode, "error": f"specialist not loaded: {e!r}"[:300]}
    if mode == "authoritative" and not sp.calibrated:
        mode = "advisory"
    return sp, mode, {**sp.health, "mode": mode}


class LiveSessionV2:
    engine_name = "inspection_engine_v2"

    def __init__(self, service, st):
        self.service, self.st = service, st
        self.fingerprint = service.config_fingerprint(st)
        pid, vid = st["product"]["id"], st["variant"]["id"]
        self.ecfg = engine_config(service.cfg, variant=f"{pid}/{vid}")
        self.candidate = bool(st.get("candidate_test"))
        from . import profiles
        self.profile = None if self.candidate else profiles.active(
            service.cfg, service.ws.root, f"{pid}/{vid}", (st.get("model") or {}).get("id"))
        profiles.apply(self.ecfg, self.profile)
        spec, spec_mode, self.specialist_health = load_specialist(self.ecfg, service.ws.root)
        if self.profile:
            self.specialist_health = {**self.specialist_health, "profile": self.profile["id"],
                                      "profile_label": self.profile.get("label")}
        self.ecfg["recognition"]["lookalike_classifier"]["mode"] = spec_mode
        rules = st["revision"]["rules"]
        required = dict(st["expected"])
        self.loader = ModelLoader(service, st["model"])
        model = self.loader.load(list(required))
        d = self.ecfg["detection"]
        detector = DetectionService(model, d["min_conf"], d["nms_iou"], d["agnostic_nms"]) if model else None
        self.blockers = [] if model else [self.loader.health["error"]]
        self.engine = InspectionEngine(
            self.ecfg, pid, vid, {"revision": st["revision"].get("revision"), "required": required,
                                  "optional": rules.get("optional") or {},
                                  "fail_on_unexpected": rules.get("fail_on_unexpected", True),
                                  "min_confidence": rules.get("min_confidence")},
            service.ws.root / (self.ecfg["storage"]["dir"] + ("_candidate" if self.candidate else "")),
            detector=detector, classifier=spec,
            auto_complete_s=rules.get("auto_finish_s") or self.ecfg.get("auto_complete_s", 3.0))
        from . import cycle_time
        self.engine.cycle_time_s = 0.0 if self.candidate else cycle_time.get(service.ws.root, f"{pid}/{vid}")
        self.engine.trace = lambda: {"model": f"v{st['model'].get('version')}", "source": self.source_name}
        self.mode = f"inspection engine v2 + {st['model'].get('name')}"
        self.session_id = uuid.uuid4().hex[:10]
        self.on_frame = self.on_source_end = None
        self.source_name, self.last_error, self.frames_read, self.frame_size = None, None, 0, None
        self.recorder, self.review = None, None
        self._src_thread, self._stop = None, False
        self._slot, self._cv, self._worker_stop = None, threading.Condition(), False
        self._ai_n, self._ai_t0, self._last_ms = 0, time.monotonic(), None
        self._ai_times = deque(maxlen=60)
        self.overlay_min_conf = 0.40
        rc = self.ecfg.get("recording") or {}
        self.recorder_v2 = None
        if rc.get("enabled"):
            from .recording import CycleRecorder
            store = service.ws.root / (self.ecfg["storage"]["dir"] + ("_candidate" if self.candidate else ""))
            self.recorder_v2 = CycleRecorder(store / "recordings", rc.get("fps", 15), rc.get("keep_days", 7))
        self._worker = threading.Thread(target=self._work, daemon=True, name="engine-v2-ai")
        self._worker.start()

    # ---------------------------------------------------------------- AI worker (newest frame only)
    def submit(self, frame):
        with self._cv:
            self._slot = frame
            self._cv.notify()
        if self.recorder_v2 is not None:                  # raw frames of the running cycle (replay / training)
            c = self.engine.cycle
            self.recorder_v2.add(frame, c.state["cycle_id"] if self.engine.running and c.in_progress else None)

    def _work(self):
        while not self._worker_stop:
            with self._cv:
                while self._slot is None and not self._worker_stop:
                    self._cv.wait(timeout=0.5)
                frame, self._slot = self._slot, None
            if frame is None or self.engine.detector is None:
                continue
            try:
                t0 = time.perf_counter()
                self.engine.process_frame(frame, time.monotonic())
                self._last_ms = (time.perf_counter() - t0) * 1000
                self._ai_n += 1
                self._ai_times.append(time.monotonic())
            except Exception as e:  # noqa: BLE001 - one bad frame never stops the inspection
                self.last_error = f"engine: {e!r}"[:300]

    def annotate(self, frame):
        """Packet boxes with the identity the cycle currently holds; state and result are on the page, not in the video."""
        scale = frame.shape[1] / 1280
        thick = max(2, round(2 * scale))
        for tr in self.engine.tracking.active():
            x1, y1, x2, y2 = (int(v) for v in tr.box)
            st = tr.meta.get("transfer") or {}
            held = self.engine.transfer.registry.last.get(st.get("pid")) if st.get("pid") else None
            ident = (held or {}).get("identity") or (tr.meta.get("identity") or {}).get("confirmed")
            status = (held or {}).get("status")
            if not held and not ident and tr.history[-1][3] < self.overlay_min_conf:
                continue                                  # a faint candidate: tracked, not worth an operator's attention
            if status in ("duplicate", "unexpected") or self.engine.transfer.part_too_long(st.get("pid")):
                col = (40, 40, 220)
            elif status == "counted":
                col = (80, 190, 40)
            else:
                col = COLORS.get(st.get("state", ""), (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, thick)
            label = prefix_of(ident) if ident else f"{prefix_of(tr.history[-1][2])}?"
            font = 0.7 * scale
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
            top = max(th + base + 4, y1)
            cv2.rectangle(frame, (x1, top - th - base - 4), (x1 + tw + 8, top), col, -1)
            cv2.putText(frame, label, (x1 + 4, top - base - 2), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), thick)
        return frame

    def process_av_frame(self, frame, source_name="browser camera"):
        import av
        self.source_name = source_name
        self.frames_read += 1
        self._last_av = time.monotonic()
        img = frame.to_ndarray(format="bgr24")
        self.frame_size = (img.shape[1], img.shape[0])
        self.submit(img)
        out = av.VideoFrame.from_ndarray(self.annotate(img.copy()), format="bgr24")
        if frame.pts is not None:
            out.pts = frame.pts
        if frame.time_base is not None:
            out.time_base = frame.time_base
        return out

    # ---------------------------------------------------------------- backend camera / video source
    def start_source(self, camera_index=None, video_path=None):
        from ..services.inspection import open_source
        self.stop_source()
        cap, self.source_name, first, fps = open_source(camera_index, video_path)
        self._stop, self.last_error = False, None
        self._src_thread = threading.Thread(target=self._run, args=(cap, first, fps, bool(video_path)), daemon=True,
                                            name="engine-v2-source")
        self._src_thread.start()

    def _run(self, cap, first, fps, is_video):
        frame, i, t0, misses = first, 0, time.monotonic(), 0
        try:
            while not self._stop:
                if frame is None:
                    ok, frame = cap.read()
                    if not ok:
                        if is_video:
                            if self.on_source_end:
                                self.on_source_end(f"{self.source_name}: end of video")
                            break
                        misses += 1
                        if misses >= 30:
                            self.last_error = f"{self.source_name} disconnected (no frames)"
                            if self.on_source_end:
                                self.on_source_end(self.last_error)
                            break
                        time.sleep(0.03)
                        frame = None
                        continue
                misses = 0
                self.frames_read += 1
                self.frame_size = (frame.shape[1], frame.shape[0])
                self.submit(frame)
                if self.on_frame:
                    self.on_frame(self.annotate(frame.copy()))
                frame, i = None, i + 1
                if fps and fps > 1:
                    wait = t0 + i / fps - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            self.last_error = f"{self.source_name}: {e!r}"
            if self.on_source_end:
                self.on_source_end(self.last_error)
        finally:
            cap.release()

    def stop_source(self):
        self._stop = True
        if self._src_thread is not None:
            self._src_thread.join(timeout=3)
        self._src_thread = None

    @property
    def source_running(self):
        return self._src_thread is not None and self._src_thread.is_alive()

    # ---------------------------------------------------------------- controls (routes call these)
    @staticmethod
    def _refusable(fn, *a, **k):
        """Engine refusals (ValueError) -> InspectionUnavailable = HTTP 409 with the reason on every /api/live route."""
        from ..services.inspection import InspectionUnavailable
        try:
            return fn(*a, **k)
        except ValueError as e:
            raise InspectionUnavailable(str(e))

    def start_inspection(self):
        return self._refusable(self.engine.start)

    def finish(self):
        snap = self._refusable(self.engine.finish)
        c = snap["cycle"]                                 # the operator page reads result / reasons (verdict)
        return {**snap, "result": c["result"], "reasons": [c["reason"]] if c.get("reason") else [],
                "counts": c["counts"], "missing": c["missing"]}

    def next_cycle(self):
        return self._refusable(self.engine.next_cycle)

    def stop_inspection(self):
        return self._refusable(self.engine.stop)

    def confirm_box_cleared(self):
        return self._refusable(self.engine.confirm_box_cleared, view_available=self._view_available())

    def _view_available(self):
        """Frames are arriving: the backend source runs, or a browser camera delivered a frame in the last 2 s."""
        return self.source_running or (time.monotonic() - getattr(self, "_last_av", -1e9) < 2.0)

    def reset(self, user, reason):
        return self._refusable(self.engine.reset, user=user, reason=reason)

    def review_state(self):
        return None

    def apply_review(self, decisions):
        from ..services.inspection import InspectionUnavailable
        raise InspectionUnavailable("operator review is not available in inspection engine v2 (use the cycle history)")

    def stop_recording(self, keep=True):
        from ..services.inspection import InspectionUnavailable
        raise InspectionUnavailable("no recording is running")

    def start_recording(self, *a, **k):
        from ..services.inspection import InspectionUnavailable
        raise InspectionUnavailable("recording for datasets is available in the legacy engine only")

    # ---------------------------------------------------------------- state (LiveHub.state reads these keys)
    def snapshot(self):
        self.engine.check_time_limit()                    # also closes on time when no frames arrive
        e = self.engine.snapshot()
        now = time.monotonic()
        recent = [x for x in self._ai_times if now - x <= 3.0]     # what the AI does NOW, not since the session opened
        ai_fps = round((len(recent) - 1) / max(now - recent[0], 1e-6), 1) if len(recent) >= 2 else 0.0
        c = e["cycle"] or {}
        st_ = self.engine.cycle.state or {}
        if e["cycle"]:
            c["duration_s"] = st_.get("duration_s")
            c["elapsed_s"] = (round(now - st_["started_t"], 1) if c.get("status") == "CYCLE_IN_PROGRESS"
                              and not st_.get("recovered") else None)
        verdict = {"result": c.get("result"), "reasons": [c["reason"]] if c.get("reason") else [],
                   "counts": c.get("counts", {})} if c else None
        return {"cycle_id": c.get("cycle_id"), "state": c.get("result") or c.get("status"),
                "display_state": c.get("status"), "elapsed_s": None, "reasons": verdict["reasons"] if verdict else [],
                "armed": e["running"], "packets": None, "identity_corrections": None,
                "platform": verdict, "blockers": list(self.blockers), "detector_mode": self.mode,
                "last_error": self.last_error,
                "stats": {"ai_fps": ai_fps, "inference_ms": round(self._last_ms or 0, 1),
                          "frames_processed": self._ai_n, "frames_in": self.frames_read, "frame_size": self.frame_size},
                "tracking": None, "specialist": None, "candidate_test": None, "tracks": e["tracks"], "settings": None,
                "review": {"available": False}, "previous_cycle": None, "totals": None,
                "engine_v2": {**e, "model_health": self.loader.health, "specialist_health": self.specialist_health,
                              "candidate_test": self.candidate,
                              "recording": None if self.recorder_v2 is None else {
                                  "file": self.recorder_v2.current, "dropped": self.recorder_v2.dropped}}}

    def close(self):
        self.stop_source()
        if self.recorder_v2 is not None:
            self.recorder_v2.close()
        self._worker_stop = True
        with self._cv:
            self._cv.notify_all()
        if self.engine.cycle.in_progress:
            self.engine.stop()                    # checkpoint: the cycle is recovered when the session reopens
