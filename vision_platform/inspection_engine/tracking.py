"""TrackingService: short-term association of detections across frames (greedy IoU, centre-distance fallback).

Tracks are class-agnostic (a class flip between frames stays one track) and survive `occlusion_s` seconds without a
detection (hand / next packet covering it). A track id is NOT a physical packet identity: a packet that comes back
after a long occlusion gets a new track; TransferEventProcessor decides whether it is the same physical packet.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def diag(b):
    return float(((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** 0.5)


@dataclass
class Track:
    track_id: int
    history: list = field(default_factory=list)       # [(t, box, class_name, conf)]
    last_seen: float = 0.0
    lost: bool = False
    meta: dict = field(default_factory=dict)          # per-track state owned by the downstream services

    @property
    def box(self):
        return self.history[-1][1]

    @property
    def first_seen(self):
        return self.history[0][0]


class TrackingService:
    def __init__(self, cfg, compatible=None):
        t = cfg["tracking"]
        self.compatible = compatible or (lambda track, det: True)   # e.g. a confirmed P1 track never takes a P4 box
        self.match_iou, self.max_dist, self.occlusion_s = t["match_iou"], t["max_center_dist_frac"], t["occlusion_s"]
        self.tracks, self._next = {}, 1

    def reset(self):
        self.tracks = {}

    def active(self):
        return [tr for tr in self.tracks.values() if not tr.lost]

    def update(self, dets, t):
        """-> (matched [(track, det)], created [track], lost [track]) for this frame."""
        open_tr = self.active()
        cand = []
        for ti, tr in enumerate(open_tr):
            recent = t - tr.last_seen <= 0.3              # a track unseen for a while re-matches by overlap only
            for di, d in enumerate(dets):
                if not self.compatible(tr, d):
                    continue
                o = iou(tr.box, d.box)
                if o >= self.match_iou:
                    cand.append((1.0 + o, ti, di))
                elif recent:
                    (cx, cy), (dx, dy) = center(tr.box), d.center
                    dist = ((cx - dx) ** 2 + (cy - dy) ** 2) ** 0.5
                    ref = max(diag(tr.box), d.diag, 1.0)
                    if dist <= self.max_dist * ref:
                        cand.append((1.0 - dist / ref, ti, di))
        cand.sort(reverse=True)
        used_t, used_d, matched, created = set(), set(), [], []
        for _, ti, di in cand:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr, d = open_tr[ti], dets[di]
            tr.history.append((t, tuple(d.box), d.class_name, d.conf))
            tr.last_seen = t
            matched.append((tr, d))
        for di, d in enumerate(dets):
            if di not in used_d:
                tr = Track(self._next, [(t, tuple(d.box), d.class_name, d.conf)], last_seen=t)
                self._next += 1
                self.tracks[tr.track_id] = tr
                created.append(tr)
                matched.append((tr, d))
        lost = []
        for tr in open_tr:
            if tr.track_id not in {m[0].track_id for m in matched} and t - tr.last_seen > self.occlusion_s:
                tr.lost = True
                lost.append(tr)
        for tr in [x for x in self.tracks.values() if x.lost and t - x.last_seen > 60]:
            del self.tracks[tr.track_id]                 # keep memory bounded
        return matched, created, lost

    def lose_all(self):
        out = self.active()
        for tr in out:
            tr.lost = True
        return out
