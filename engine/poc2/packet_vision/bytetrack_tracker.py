"""ByteTrack association backend (Ultralytics BYTETracker) for the inspection engine.

    YOLO detections (+ P2/P3 specialist identity) -> ultralytics.trackers.byte_tracker.BYTETracker -> track IDs
    -> PhysicalObject per ByteTrack track ID -> the SAME identity logic as the built-in tracker (fast lock, P6,
       temporal confirmation, identity correction, co-visibility duplicates) -> cycle engine.

* The track ID is ByteTrack's own track_id, used unchanged as PhysicalObject.id (so the UI, the logs and the debug
  output show real ByteTrack IDs). ByteTrack matches by motion (Kalman) + IoU, not by class: a class change P2 <-> P3
  never creates a new track.
* ByteTrack's matching score is YOLO's own detection confidence (det_conf); the class evidence given to the identity
  logic is the (specialist-fused) class/conf of the detection.
* ByteTrack only OUTPUTS a new track from its 2nd matched frame (is_activated), but it assigns the real track ID at
  once. To keep P6's one-frame confirmation and the fast lock unchanged, every ByteTrack track updated in the current
  frame is used, including those tentative ones; ByteTrack itself removes them if they are not matched again.
* No silent fallback: if Ultralytics' ByteTrack cannot be imported the constructor raises; a failure inside
  update() propagates to the pipeline, which reports it.
"""
import time
from types import SimpleNamespace

import numpy as np

from .objects import ObjectTracker, PhysicalObject, iou


class _Dets:
    """Minimal Ultralytics Results-like view of our detections (conf, cls, xywh, boolean indexing, len)."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).reshape(-1)
        self.cls = np.asarray(cls, np.float32).reshape(-1)

    @property
    def xywh(self):
        x = self.xyxy
        return np.stack([(x[:, 0] + x[:, 2]) / 2, (x[:, 1] + x[:, 3]) / 2, x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]], 1) \
            if len(x) else np.zeros((0, 4), np.float32)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        return _Dets(self.xyxy[m], self.conf[m], self.cls[m])


class ByteTrackTracker(ObjectTracker):
    backend = "bytetrack"

    def __init__(self, assoc_cfg, confirm_cfg, dup_cfg, correction_cfg=None, valid_classes=None, p6_cfg=None, bt_cfg=None):
        super().__init__(assoc_cfg, confirm_cfg, dup_cfg, correction_cfg, valid_classes, p6_cfg)
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
            import ultralytics
        except Exception as e:                                   # no silent fallback to the built-in tracker
            raise RuntimeError(f"BYTETRACK NOT AVAILABLE - cannot import ultralytics.trackers.byte_tracker ({e!r})") from e
        b = bt_cfg or SimpleNamespace()
        self.bt_args = SimpleNamespace(tracker_type="bytetrack",
                                       track_high_thresh=float(getattr(b, "track_high_thresh", 0.25)),
                                       track_low_thresh=float(getattr(b, "track_low_thresh", 0.1)),
                                       new_track_thresh=float(getattr(b, "new_track_thresh", 0.25)),
                                       track_buffer=int(getattr(b, "track_buffer", 30)),
                                       match_thresh=float(getattr(b, "match_thresh", 0.8)),
                                       fuse_score=bool(getattr(b, "fuse_score", True)))
        self.bt = BYTETracker(self.bt_args)
        self.impl = f"ultralytics {ultralytics.__version__} {BYTETracker.__module__}.{BYTETracker.__name__}"
        self.last_bt_ms = 0.0
        self.last_bt_ids = []                                    # (track_id, det index, activated) of the last frame
        self.dropped_ids = []                                    # ghost objects removed in the last update (see below)

    def _associate(self, detections, motion, t):
        self.assoc_stats["bytetrack_frames"] += 1
        for o in self.objects.values():
            o.visible = False
        res = _Dets([d.box for d in detections], [d.det_conf if d.det_cls >= 0 else d.conf for d in detections],
                    [d.cls for d in detections])
        t0 = time.perf_counter()
        self.bt.update(res, None)
        self.last_bt_ms = (time.perf_counter() - t0) * 1000
        pairs, used, self.last_bt_ids = [], set(), []
        for s in self.bt.tracked_stracks:
            if s.frame_id != self.bt.frame_id or s.idx is None:
                continue                                         # not matched in this frame
            di = int(s.idx)
            if di in used or di >= len(detections):
                continue
            used.add(di)
            d = detections[di]
            tid = int(s.track_id)
            self.last_bt_ids.append((tid, di, bool(s.is_activated)))
            o = self.objects.get(tid)
            if o is None:
                o = PhysicalObject(tid, d.box.copy(), t, t)
                o._weight = self.weight
                self.objects[tid] = o
                self.new_events.append(o)
                o.last_match, o.last_iou = "new", None
                self.assoc_stats["new_objects"] += 1
            else:
                o.last_iou = iou(o.box, d.box)
                o.last_match = "match" if t - o.last_seen <= self.a.lost_after_s else "reacquire"
                self.assoc_stats["reacquired" if o.last_match == "reacquire" else "matched_bytetrack"] += 1
            o.visible, o.pos_uncertain = True, False
            pairs.append((o, d))
        self.assoc_stats["detections_without_track"] += len(detections) - len(used)
        self._drop_ghosts()
        return pairs

    def _drop_ghosts(self):
        """ByteTrack discards a never-confirmed track that was matched only once (e.g. a re-appearing packet whose
        Kalman prediction had drifted gets a 1-frame tentative id, then its old id is re-found). If such a 1-frame
        object's class is also held by another track, it is that ByteTrack artefact, not a packet: drop it too.
        A 1-frame object that holds a class alone (P6 confirmed from one frame) is kept."""
        alive = {int(s.track_id) for s in self.bt.tracked_stracks} | {int(s.track_id) for s in self.bt.lost_stracks}
        self.dropped_ids = []
        for oid, o in list(self.objects.items()):
            if oid in alive or o.n_obs_total > 1 or o.locked_cls is None:
                continue
            if any(x is not o and x.locked_cls == o.locked_cls for x in self.objects.values()):
                del self.objects[oid]
                self.dropped_ids.append(oid)
                self.assoc_stats["bytetrack_ghosts_dropped"] += 1
