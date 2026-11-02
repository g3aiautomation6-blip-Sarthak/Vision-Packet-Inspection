"""CycleRecorder: the raw live frames of every cycle -> <store>/recordings/<YYYY-MM-DD>/<cycle_id>.mp4 (+ .json).

Purpose: a live cycle can be replayed offline exactly like a test video (tools/replay_engine_v2.py --realtime) to
diagnose a wrong result, and real camera frames become training data. Written by its own thread at a FIXED frame rate
(frames repeated / skipped against the wall clock, so replay timing equals live timing); a full queue drops frames -
recording never slows the inspection. Old days are deleted after `keep_days`.
"""
from __future__ import annotations

import json
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2


class CycleRecorder:
    def __init__(self, root, fps=15, keep_days=7, max_side=1280):
        self.root, self.fps, self.keep_days, self.max_side = Path(root), float(fps), int(keep_days), int(max_side)
        self.q = queue.Queue(maxsize=60)
        self.cycle_id, self.dropped = None, 0
        self._writer, self._path, self._t0, self._written, self._meta = None, None, None, 0, {}
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="engine-v2-recorder")
        self._thread.start()
        self._prune()

    def _prune(self):
        cutoff = time.strftime("%Y-%m-%d", time.localtime(time.time() - self.keep_days * 86400))
        for d in self.root.glob("????-??-??"):
            if d.name < cutoff:
                shutil.rmtree(d, ignore_errors=True)

    # ---------------------------------------------------------------- producer side (AI / source threads)
    def add(self, frame, cycle_id, t=None):
        """frame of the running cycle (cycle_id None = no cycle in progress -> the open file is closed)."""
        try:
            self.q.put_nowait((frame, cycle_id, time.monotonic() if t is None else t))
        except queue.Full:
            self.dropped += 1

    def close(self):
        self._stop = True
        self.q.put(None)
        self._thread.join(timeout=5)

    @property
    def current(self):
        return str(self._path) if self._path else None

    # ---------------------------------------------------------------- writer thread
    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            frame, cid, t = item
            try:
                if cid != self.cycle_id:
                    self._finish()
                    if cid is not None:
                        self._open(cid, frame, t)
                if self._writer is None:
                    continue
                img = self._fit(frame)
                due = int((t - self._t0) * self.fps) + 1 - self._written      # frames owed to the wall clock
                for _ in range(max(0, min(due, int(self.fps)))):
                    self._writer.write(img)
                    self._written += 1
            except Exception:  # noqa: BLE001 - a recording problem never affects the inspection
                self._finish()
        self._finish()

    def _fit(self, frame):
        h, w = frame.shape[:2]
        k = self.max_side / max(h, w)
        return frame if k >= 1 else cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)

    def _open(self, cid, frame, t):
        img = self._fit(frame)
        day = self.root / time.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        self._path = day / f"{cid}.mp4"
        self._writer = cv2.VideoWriter(str(self._path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                       (img.shape[1], img.shape[0]))
        self.cycle_id, self._t0, self._written = cid, t, 0
        self._meta = {"cycle_id": cid, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "fps": self.fps,
                      "size": [img.shape[1], img.shape[0]], "source_size": [frame.shape[1], frame.shape[0]]}

    def _finish(self):
        if self._writer is not None:
            self._writer.release()
            self._meta.update(frames=self._written, seconds=round(self._written / self.fps, 1), dropped=self.dropped)
            self._path.with_suffix(".json").write_text(json.dumps(self._meta, indent=1), encoding="utf-8")
        self._writer, self._path, self.cycle_id = None, None, None
