"""Live inference core shared by the UIs.

Camera path (WebRTC frame callback)  -> process_av_frame(frame): publishes the newest frame to the AI worker and
                                        returns the SAME full-resolution frame with the most recent AI result drawn
                                        on it. It never waits for the AI.
AI worker thread                     -> always takes the NEWEST frame (older unprocessed frames are dropped, never
                                        queued) and runs the full pipeline on a copy.
Watchdog thread                      -> fires the auto-finish of the current cycle on time even when no camera frame
                                        arrives (it checks the cycle id, so it can never finish a newer cycle).
FPS values are measured, never assumed.
"""
import threading
import time
from collections import deque

from .inspection_log import InspectionLog
from .pipeline import InspectionPipeline, draw_overlay


class RateMeter:
    def __init__(self, window_s=2.0):
        self.t = deque()
        self.window = window_s

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        self.t.append(now)
        while self.t and now - self.t[0] > self.window:
            self.t.popleft()

    def rate(self):
        now = time.monotonic()
        while self.t and now - self.t[0] > self.window:
            self.t.popleft()
        if len(self.t) < 2:
            return 0.0
        return (len(self.t) - 1) / max(1e-6, self.t[-1] - self.t[0])


class LiveInspector:
    def __init__(self, pipeline: InspectionPipeline, watchdog_period_s=0.2):
        self.pipe = pipeline
        self._slot = None                  # (seq, frame, t_capture)
        self._seq = 0
        self._cv = threading.Condition()
        self._views = []
        self._stop = False
        self.camera_fps = RateMeter()
        self.ai_fps = RateMeter()
        self.frames_in = 0
        self.frames_processed = 0
        self.last_latency_ms = 0.0         # capture -> result available
        self.last_inference_ms = 0.0
        self.frame_size = None
        self.watchdog_period_s = watchdog_period_s
        self._thread = threading.Thread(target=self._worker, name="ai-worker", daemon=True)
        self._thread.start()
        self._wd = threading.Thread(target=self._watchdog, name="auto-finish", daemon=True)
        self._wd.start()

    # ---------------------------------------------------------------- camera side (must stay fast)
    def submit(self, frame_bgr):
        now = time.monotonic()
        with self._cv:
            self._seq += 1
            self._slot = (self._seq, frame_bgr, now)
            self.frames_in += 1
            self.frame_size = (frame_bgr.shape[1], frame_bgr.shape[0])
            self._cv.notify()
        self.camera_fps.tick(now)

    def annotate(self, frame_bgr):
        # the pipeline decides what the views are: tracked ANALYZING / CONFIRMED packets while a cycle collects,
        # RAW detections otherwise (before START INSPECTION and while a result is shown)
        return draw_overlay(frame_bgr, list(self._views))

    def process_av_frame(self, frame):
        """The WebRTC video callback: av.VideoFrame in -> annotated av.VideoFrame out (same size)."""
        import av
        img = frame.to_ndarray(format="bgr24")
        self.submit(img)                              # the AI worker copies it; this returns at once
        out = av.VideoFrame.from_ndarray(self.annotate(img.copy()), format="bgr24")
        if frame.pts is not None:                     # keep the stream timing when the source provides it
            out.pts = frame.pts
        if frame.time_base is not None:
            out.time_base = frame.time_base
        return out

    # ---------------------------------------------------------------- AI side
    def _worker(self):
        last = 0
        while not self._stop:
            with self._cv:
                while not self._stop and (self._slot is None or self._slot[0] == last):
                    self._cv.wait(timeout=0.5)
                if self._stop:
                    return
                seq, frame, t_cap = self._slot
            last = seq
            try:
                views = self.pipe.process(frame.copy(), time.monotonic())
            except Exception as e:           # keep the camera alive even if one frame fails
                print("AI worker error:", repr(e))
                continue
            self._views = views
            self.frames_processed += 1
            self.ai_fps.tick()
            self.last_inference_ms = self.pipe.last_frame_stats.get("total_ms", 0.0)
            self.last_latency_ms = (time.monotonic() - t_cap) * 1000

    def _watchdog(self):
        while not self._stop:
            cid = self.pipe.cycle.cycle_id
            self.pipe.check_auto_finish(time.monotonic(), expected_cycle_id=cid)
            time.sleep(self.watchdog_period_s)

    def stats(self):
        return {"camera_fps": round(self.camera_fps.rate(), 1), "ai_fps": round(self.ai_fps.rate(), 1),
                "inference_ms": round(self.last_inference_ms, 1), "end_to_end_ms": round(self.last_latency_ms, 1),
                "frames_in": self.frames_in, "frames_processed": self.frames_processed,
                "frame_size": self.frame_size, "raw_detections": self.pipe.last_frame_stats.get("detections", 0)}

    def stop(self):
        self._stop = True
        with self._cv:
            self._cv.notify_all()


class VideoFilePlayer:
    """Test-video source for the Flask UI: decodes a file on its own thread at the file's native frame rate (never
    slow motion) and feeds the SAME live core as the camera (submit = newest frame only; the AI drops frames it
    cannot keep up with). The newest annotated frame is kept as JPEG for the MJPEG stream."""

    def __init__(self, inspector, path, jpeg_quality=80):
        import cv2
        self.insp, self.path = inspector, str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise ValueError(f"cannot open video {self.path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 30.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frame_idx, self.done, self._stop = 0, False, False
        self.jpeg, self.jpeg_seq = None, 0
        self._q = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
        self._thread = threading.Thread(target=self._run, name="video-file", daemon=True)
        self._thread.start()

    def _run(self):
        import cv2
        t0 = time.monotonic()
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok:
                break
            self.frame_idx += 1
            self.insp.submit(frame)                      # the AI worker copies it later - never draw on `frame`
            ok, buf = cv2.imencode(".jpg", self.insp.annotate(frame.copy()), self._q)
            if ok:
                self.jpeg, self.jpeg_seq = buf.tobytes(), self.jpeg_seq + 1
            wait = t0 + self.frame_idx / self.fps - time.monotonic()
            if wait > 0:
                time.sleep(wait)                         # real-time pace
        self.cap.release()
        self.done = True

    def stop(self):
        self._stop = True
        self._thread.join(timeout=2)

    def state(self):
        return {"path": self.path, "name": self.path.replace("\\", "/").split("/")[-1], "fps": round(self.fps, 1),
                "frame": self.frame_idx, "frames": self.n_frames, "done": self.done}


class IdentityDebugLog:
    """Optional identity debug log (config debug.identity_log): logs/<date>/identity_debug.jsonl, one JSON line per
    track event (TRACK_NEW, LOCK, IDENTITY_CORRECTION) and one TRACK_SUMMARY per track at FINISH."""

    def __init__(self, root):
        import json
        from datetime import datetime
        from pathlib import Path
        self._json, self._dt, self.root = json, datetime, Path(root)
        self._lock = threading.Lock()

    def __call__(self, record):
        path = self.root / self._dt.now().strftime("%Y-%m-%d") / "identity_debug.jsonl"
        line = self._json.dumps({"wall": self._dt.now().isoformat(timespec="milliseconds"), **record}) + "\n"
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)


class LiveIdentityLog:
    """debug.live_identity: logs/<date>/live_identity.log (+ console). Lines come from InspectionPipeline._live_identity."""

    def __init__(self, root, echo=True):
        import queue
        from datetime import datetime
        from pathlib import Path
        self._dt, self.root, self.echo = datetime, Path(root), echo
        self._q = queue.SimpleQueue()          # the AI worker only enqueues: file / console I/O can never block it
        threading.Thread(target=self._writer, name="live-identity-log", daemon=True).start()

    def __call__(self, line):
        self._q.put((self._dt.now(), line))

    def _writer(self):
        while True:
            now, line = self._q.get()
            try:
                path = self.root / now.strftime("%Y-%m-%d") / "live_identity.log"
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(f"{now.strftime('%H:%M:%S.%f')[:-3]} {line}\n")
                if self.echo:
                    print("[live-identity]", line, flush=True)
            except Exception as e:
                print("live identity log error:", repr(e))

    def flush(self, timeout=2.0):
        end = time.monotonic() + timeout
        while not self._q.empty() and time.monotonic() < end:
            time.sleep(0.01)
        time.sleep(0.05)


def build_station(cfg=None, log_root=None, detector=None, station="ST", require_start=None, quiet=False):
    """Pipeline + persistent CSV log + live core. Cycle numbering continues from today's log file.
    station: "ST" (Streamlit) or "FL" (Flask) - both UIs share one CSV per day with distinct cycle IDs.
    require_start: START INSPECTION gate (default: station.require_start from the config)."""
    from .config import load_config
    cfg = cfg or load_config()
    if require_start is None:
        require_start = bool(getattr(getattr(cfg, "station", None), "require_start", True))
    log = InspectionLog(log_root, station=station)
    pipe = InspectionPipeline(cfg, detector=detector, first_cycle_number=log.next_cycle_number(),
                              require_start=require_start)
    pipe.result_listeners.append(log.append)
    if getattr(getattr(cfg, "debug", None), "identity_log", False):
        pipe.debug_sink = IdentityDebugLog(log.root)
    if getattr(getattr(cfg, "debug", None), "live_identity", False):
        pipe.live_debug = LiveIdentityLog(log.root, echo=not quiet)
    if getattr(getattr(cfg, "station", None), "track_log", False):
        pipe.result_listeners.append(log.append_tracks)
    insp = LiveInspector(pipe)
    insp.log = log
    if not quiet and hasattr(pipe.detector, "banner"):
        print("=" * 72 + f"\nPacket inspection station {station} - startup model check PASSED\n" + pipe.detector.banner()
              + f"\nProduct    : {pipe.product}   START INSPECTION required: {require_start}   "
              f"auto-finish: {pipe.auto_finish_s or 'off'} s\nP2/P3 spec : {pipe.specialist_status}\n"
              f"Tracking   : {pipe.tracking_backend} ({getattr(pipe.tracker, 'impl', 'built-in motion-compensated IoU tracker')})\n"
              f"Log        : {log.path_for(log.today())}\n" + "=" * 72,
              flush=True)
    return insp
