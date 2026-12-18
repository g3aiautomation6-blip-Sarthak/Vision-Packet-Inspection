"""Live inspection + camera ownership for the web UI.

Video transport: WebRTC (web/rtc.py). The operator's camera is opened by the BROWSER (getUserMedia) and streamed to
the backend, which returns it annotated; a test video is read by the backend and its annotated frames are sent to the
browser. The legacy MJPEG stream (/api/live/stream) remains for technical use only. One camera owner at a time: the
live session (browser camera or backend camera) or a dataset capture - a second claimant gets a clear "camera in use"
error, so the same device is never opened by two competing readers.
"""
import threading
import time

import cv2


class CameraBusy(RuntimeError):
    pass


class LiveHub:
    def __init__(self, platform):
        self.p = platform
        self._lock = threading.Lock()
        self.camera_owner = None                  # None | "live" | "capture"
        self._jpeg, self._seq, self._last_enc = None, 0, 0.0
        self._jpeg_seq = -1
        self.events = []                          # source end / disconnect messages for the page
        self.source = None
        self._frame = None                        # newest annotated backend frame (BGR, <= 1280 px wide)
        self._mjpeg_clients = 0
        self._closed_model_id = None              # model of the last closed session (released when another opens)
        from .rtc import RtcHub
        self.rtc = RtcHub(self)

    # ================================================================ browser camera without WebRTC (local mode)
    def browser_camera_start(self):
        """The BROWSER keeps the camera (company endpoint protection - Kaspersky webcam control - gives an untrusted
        python.exe only black frames) and posts its frames over HTTP on 127.0.0.1: no network, no WebRTC needed."""
        if self.session is None:
            raise RuntimeError("open the live engine first")
        self.rtc.close("browser camera over local HTTP")
        self.session.stop_source()
        self.claim("live")
        self.source = "browser camera (local)"
        return self.state()

    def browser_frame(self, data):
        """One JPEG from the browser camera -> the same engine call as a WebRTC frame -> annotated for the MJPEG view."""
        import av
        import numpy as np
        live = self.session
        if live is None:
            raise RuntimeError("no live session")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("not a JPEG camera frame")
        out = live.process_av_frame(av.VideoFrame.from_ndarray(img, format="bgr24"), source_name="browser camera")
        self._on_frame(out.to_ndarray(format="bgr24") if hasattr(out, "to_ndarray") else img)

    def transport(self):
        """How the page carries the live video: WebRTC, or local mode (backend camera + MJPEG on 127.0.0.1)."""
        from .rtc import network_status
        mode = str((self.p.cfg.get("live") or {}).get("transport", "auto")).lower()
        mode = mode if mode in ("auto", "webrtc", "local") else "auto"
        net = network_status()
        from .. import camera
        camera_source = camera.live_camera_source()      # station: this backend opens the camera (Raspberry Pi)
        use = ("local" if mode == "local" or (mode == "auto" and (not net["possible"] or camera_source == "station"))
               else "webrtc")
        return {"configured": mode, "use": use, "webrtc": net,
                "camera_index": int((self.p.cfg.get("camera") or {}).get("default_index", 0)),
                "camera_source": camera_source}

    # ================================================================ camera ownership
    def claim(self, who):
        with self._lock:
            if self.camera_owner not in (None, who):
                raise CameraBusy(f"the camera is in use by {self.camera_owner} - stop it first")
            self.camera_owner = who

    def release(self, who):
        with self._lock:
            if self.camera_owner == who:
                self.camera_owner = None

    # ================================================================ session
    @property
    def session(self):
        return self.p.inspection.live

    def open(self, pid, vid, sel=None):
        # switching detectors: the previous session's model leaves memory BEFORE the next one is loaded
        new = (sel or {}).get("model_id")
        if self._closed_model_id and self._closed_model_id != new:
            self.p.model_cache.release(self._closed_model_id)
        self._closed_model_id = None
        live = self.p.inspection.open_live(pid, vid, sel)
        live.on_frame = self._on_frame
        live.on_source_end = self._on_end
        self._jpeg, self._frame, self.events, self.source = None, None, [], None
        return self.state()

    def _on_frame(self, frame):
        now = time.monotonic()
        if now - self._last_enc < 1 / 25:                # the page needs <= 25 fps; the AI is unaffected
            return
        self._last_enc = now
        h, w = frame.shape[:2]
        if w > 1280:
            frame = cv2.resize(frame, (1280, int(h * 1280 / w)), interpolation=cv2.INTER_AREA)
        self._frame, self._seq = frame, self._seq + 1
        if self._mjpeg_clients:                          # JPEG only while a legacy MJPEG viewer is connected
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self._jpeg, self._jpeg_seq = buf.tobytes(), self._seq

    def latest_frame(self):
        return self._seq, self._frame

    def _on_end(self, msg):
        self.events.append({"at": time.time(), "message": msg})
        self.release("live")

    def start_source(self, camera_index=None, video_path=None, label=None):
        live = self.session
        if live is None:
            raise RuntimeError("open the live engine first")
        if video_path is None:
            self.claim("live")
        try:
            live.start_source(camera_index=camera_index, video_path=video_path)
        except Exception:
            if video_path is None:
                self.release("live")
            raise
        if video_path is not None:
            self.release("live")
        self.source = label or live.source_name
        return self.state()

    def stop_source(self):
        if self.session:
            self.session.stop_source()
        self.release("live")
        return self.state()

    def close(self):
        self.rtc.close("inspection session closed")
        if self.session is not None:
            self._closed_model_id = (self.session.st.get("model") or {}).get("id")
        self.p.inspection.close_live()
        self.release("live")
        self._jpeg, self._frame, self.source = None, None, None

    def state(self):
        live = self.session
        if live is None:
            return {"open": False, "camera_owner": self.camera_owner, "rtc": self.rtc.state()}
        s = live.snapshot()
        st = live.st
        return {"open": True, "camera_owner": self.camera_owner, "source": self.source,
                "source_running": live.source_running, "frames_read": live.frames_read, "frame_seq": self._seq,
                "product": st["product"], "variant": st["variant"], "revision": st["revision"]["revision"],
                "model": {"id": st["model"]["id"], "name": st["model"]["name"], "version": st["model"]["version"],
                          "md5": st["model"].get("md5"), "status": st["model"].get("status")},
                "engine": st.get("engine", "platform"), "demonstration": bool(st.get("demonstration")),
                "demonstration_reasons": st.get("demonstration_reasons", []),
                "revision_status": st["revision"].get("status"),
                "specialist": (st.get("specialist") or {}).get("name"), "expected": st["expected"],
                "slots": {x["class_name"]: x["slot"] for x in st["revision"]["packets"]},
                "cycle": {k: s.get(k) for k in ("cycle_id", "state", "display_state", "elapsed_s", "reasons",
                                                 "armed", "packets", "identity_corrections")},
                "verdict": s["platform"], "blockers": s["blockers"], "detector_mode": s["detector_mode"],
                "last_error": s["last_error"], "stats": s["stats"], "tracking": s["tracking"],
                "specialist_status": s["specialist"], "events": self.events[-5:], "rtc": self.rtc.state(),
                "config_source": (st.get("selection") or {}).get("source"),
                "candidate_test": s.get("candidate_test"), "verification": (st.get("verification") or {}).get("mode"),
                "resource_warning": self._resource_warning(s), "config_changed": self._config_changed(live),
                "tracks": s.get("tracks"), "settings": s.get("settings"), "review": s.get("review"),
                "frame_size": getattr(live, "frame_size", None), "camera_warning": self._camera_warning(live),
                "recording": live.recorder.state() if getattr(live, "recorder", None) else None,
                "previous_cycle": s.get("previous_cycle"), "totals": s.get("totals"),
                "inspection_engine": getattr(live, "engine_name", "legacy"), "engine_v2": s.get("engine_v2")}

    def _camera_warning(self, live):
        """The picture the model actually receives is smaller than the camera was asked for (WebRTC lowered it under
        load / low bandwidth): small or moving packets - e.g. held in a hand - are then harder to recognise."""
        w, h = getattr(live, "frame_size", None) or (0, 0)
        if w and w < 1280 and live.source_name == "browser camera":
            return (f"The camera picture arrives at {w}x{h} (requested 1280x720): recognition of small or moving "
                    "packets is degraded - close other programs or stop training, and keep the browser tab in front.")
        return None

    def _resource_warning(self, s):
        """Operator-readable warning when the AI cannot keep up (frames dropped -> packets may be missed)."""
        fps = (s.get("stats") or {}).get("ai_fps")
        lo = float((self.p.cfg.get("benchmark") or {}).get("min_live_ai_fps", 5))
        if fps is not None and 0 < fps < lo and (s.get("stats") or {}).get("frames_processed", 0) > 10:
            return (f"The computer is too busy: the AI analyses {fps:.1f} frames/s (minimum {lo:g}). Packets may be "
                    "missed - close other programs or stop training, then repeat the inspection.")
        return None

    def _config_changed(self, live):
        """True when the product's inspection configuration changed since this session was loaded (checked every
        5 s): the running cycle keeps the configuration it started with - two recipe versions are never mixed."""
        import time as _t
        now = _t.monotonic()
        if now - getattr(self, "_cfg_checked", 0) < 5:
            return getattr(self, "_cfg_changed", False)
        self._cfg_checked = now
        try:
            st = live.st
            cur = self.p.inspection.task_status(st["product"]["id"], st["variant"]["id"], st.get("selection"))
            self._cfg_changed = getattr(live, "fingerprint", None) != self.p.inspection.config_fingerprint(cur)
        except Exception:
            self._cfg_changed = False
        return self._cfg_changed

    def stream(self):
        """MJPEG generator: yields each new annotated frame; ends when the session closes."""
        last = -1
        idle = 0
        with self._lock:
            self._mjpeg_clients += 1
        try:
            while self.session is not None:
                seq, frame = self._seq, self._frame
                if seq != last and frame is not None:
                    jpg = self._jpeg if self._jpeg_seq == seq else None
                    if jpg is None:                       # encoded before this viewer connected / skipped: encode now
                        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if not ok:
                            time.sleep(0.02)
                            continue
                        jpg = buf.tobytes()
                    last, idle = seq, 0
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + \
                        b"\r\n\r\n" + jpg + b"\r\n"
                else:
                    idle += 1
                    if idle > 50 * 600:                   # 10 minutes without a frame: let the client reconnect
                        return
                    time.sleep(0.02)
        finally:                                          # also when the page drops the picture (GeneratorExit)
            with self._lock:
                self._mjpeg_clients -= 1

    # ================================================================ capture for datasets
    def grab_frames(self, index, n=1, interval_s=0.5):
        from ..services.inspection import open_source
        self.claim("capture")
        try:
            cap, name, first, _ = open_source(camera_index=index)
            frames = [first]
            try:
                while len(frames) < n:
                    time.sleep(interval_s)
                    ok, f = cap.read()
                    if ok:
                        frames.append(f)
            finally:
                cap.release()
            return frames
        finally:
            self.release("capture")
