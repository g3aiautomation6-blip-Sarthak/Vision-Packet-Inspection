"""PhysicalRegistry: one entry per PHYSICAL packet of a cycle - counts belong to packets, not to detector labels.

A packet lying still is identified by its spot (box overlap, continuity and crop appearance), so a detector label that
flips between classes never creates another packet. Evidence (detector / classifier votes) accumulates per entry and
the identities are allocated together, against the recipe:

  * every entry gets the identity that maximises the total evidence with each required class used at most its quantity
    (a packet read P1 / P2 / P3 becomes P3 when P1 and P2 are held by packets with stronger evidence);
  * an entry may only take an identity it has real evidence for (`alt_min_share`, `alt_min_votes`), so two packets that
    both read P1 and nothing else remain a duplicate;
  * a surplus entry is reported as duplicate / unexpected only once settled (`settle_s`, or out of view) - before
    that it is pending;
  * an entry whose evidence is split (below `identity.min_share`) while another identity it has evidence for is still
    free stays UNCERTAIN: it is not counted until the other packet settles the question by elimination.

In seen mode (`placement.mode: seen`) packets move while they count, so a packet back in view is the same packet unless
both were seen together; of a class with quantity > 1 the next one may also follow a long absence (`reassociate_s`).

An allocation can change while the cycle runs (auto-correction); the cycle's counts follow it.
"""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .tracking import center, diag, iou

COUNTED, DUPLICATE, UNEXPECTED, PENDING, UNCERTAIN = "counted", "duplicate", "unexpected", "pending", "uncertain"


def signature(crop):
    """Small normalised grey patch of a crop: compares 'the same packet still lying here' after a gap."""
    if crop is None or crop.size == 0:
        return None
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def similarity(a, b):
    return float((a * b).mean())


class Entry:
    def __init__(self, pid, box, t, track_id=None, sig=None, inferred=None):
        self.pid, self.box, self.first_t, self.last_seen = pid, box, t, t
        self.tracks = [track_id] if track_id is not None else []
        self.sig, self.inferred = sig, inferred
        self.votes, self.weight = Counter(), Counter()
        self.sizes, self.size_t = [], None                   # length measurements while lying still (size_check.py)
        self.seen_now = True

    def add(self, identity, conf, weight=1.0):
        self.votes[identity] += 1
        self.weight[identity] += conf * weight

    @property
    def total(self):
        return sum(self.votes.values())

    def share(self, identity):
        w = sum(self.weight.values())
        return self.weight[identity] / w if w else 0.0

    @property
    def primary(self):
        return self.weight.most_common(1)[0][0] if self.weight else None

    def evidence(self):
        return {"votes": dict(self.votes), "shares": {c: round(self.share(c), 3) for c in self.votes}}


class PhysicalRegistry:
    def __init__(self, cfg, required):
        p = cfg["placement"]
        self.required = dict(required)
        self.min_votes, self.min_share = cfg["identity"]["min_votes"], cfg["identity"]["min_share"]
        self.seen = p.get("mode") == "seen"
        self.spot_iou = p.get("spot_iou", 0.4)
        self.continuous_s = p.get("spot_continuous_s", 0.7)   # gap up to this long: the packet simply stayed
        self.gap_s = p.get("spot_gap_s", 2.0)                 # no crop to compare: same packet up to this gap
        self.same_min = p.get("spot_same_similarity", 0.6)    # crop similarity after a gap (hand passing over it)
        self.reassoc_s, self.reassoc_d = p["reassociate_s"], p["reassociate_dist_frac"]
        self.settle_s = p.get("settle_s", 3.0)                # a surplus packet is judged after this long in place
        self.seed_votes = 12
        self.alt_min_share = p.get("alt_min_share", 0.15)
        self.alt_min_votes = p.get("alt_min_votes", 3)
        self.entries, self._pid, self.last = [], 0, {}

    def reset(self):
        self.entries, self._pid, self.last = [], 0, {}

    def get(self, pid):
        return next((e for e in self.entries if e.pid == pid), None)

    def begin_frame(self):
        for e in self.entries:
            e.seen_now = False

    # ---------------------------------------------------------------- which packet is this box?
    def find_spot(self, box, t, sig_fn=None):
        best, best_iou = None, self.spot_iou
        for e in self.entries:
            if e.box is None:
                continue
            ov = iou(e.box, box)
            if ov < best_iou:
                continue
            gap = t - e.last_seen
            if gap > self.continuous_s:
                sig = sig_fn() if sig_fn is not None else None
                same = similarity(e.sig, sig) >= self.same_min if e.sig is not None and sig is not None else gap <= self.gap_s
                if not same:
                    continue
            best, best_iou = e, ov
        return best

    def recent_same(self, identity, box, t):
        """A counted packet out of view with this identity near here: it was moved, not a second packet."""
        for e in self.entries:
            if e.seen_now or e.primary != identity:
                continue
            if self.seen:
                known = sum(x.primary == identity for x in self.entries)
                if known >= self.required.get(identity, 1) or t - e.last_seen <= self.reassoc_s:
                    return e
                continue
            if e.box is None:
                continue
            d = ((center(e.box)[0] - center(box)[0]) ** 2 + (center(e.box)[1] - center(box)[1]) ** 2) ** 0.5
            if iou(e.box, box) >= 0.3 or (t - e.last_seen <= self.reassoc_s and d <= self.reassoc_d * max(diag(e.box), 1.0)):
                return e
        return None

    def create(self, box, t, track_id=None, sig=None, inferred=None):
        self._pid += 1
        e = Entry(self._pid, box, t, track_id, sig, inferred)
        self.entries.append(e)
        return e

    def seed(self, identity):
        """A packet counted before a restart: no position known, keeps its identity."""
        e = self.create(None, 0.0)
        for _ in range(self.seed_votes):
            e.add(identity, 1.0)
        e.seen_now = False
        return e

    def touch(self, e, box, t, track_id=None, sig_fn=None):
        moved = e.box is None or iou(e.box, box) < 0.8
        e.box, e.last_seen, e.seen_now = box, t, True
        if track_id is not None and track_id not in e.tracks:
            e.tracks.append(track_id)
        if (e.sig is None or moved) and sig_fn is not None:
            e.sig = sig_fn()

    # ---------------------------------------------------------------- recipe-constrained allocation
    def _allowed(self, e, c):
        return c == e.primary or (e.votes[c] >= self.alt_min_votes and e.share(c) >= self.alt_min_share)

    def allocate(self, t=None):
        """-> {pid: {"identity", "status", "corrected_from"}} for every entry with enough evidence."""
        from scipy.optimize import linear_sum_assignment
        active = [e for e in self.entries if e.total >= self.min_votes or e.inferred]
        slots = [c for c, q in self.required.items() for _ in range(q)]
        assigned = {}
        if active and slots:
            score = np.zeros((len(active), len(slots)))
            for i, e in enumerate(active):
                for j, c in enumerate(slots):
                    if self._allowed(e, c):
                        # any allowed identity beats no identity; on a tie the packet with more evidence keeps it
                        score[i, j] = 1.0 + e.share(c) + 1e-3 * min(e.votes[c], 100)
            for i, j in zip(*linear_sum_assignment(-score)):
                if score[i, j] > 0:
                    assigned[active[i].pid] = slots[j]
        used = {}
        for c in assigned.values():
            used[c] = used.get(c, 0) + 1
        out = {}
        for e in active:
            settled = e.inferred or t is None or t - e.first_t >= self.settle_s or t - e.last_seen > 1.0
            if e.pid in assigned:
                c = assigned[e.pid]
                free_alt = [x for x in e.votes if x != c and self._allowed(e, x)
                            and used.get(x, 0) < self.required.get(x, 1)]  # not required: nothing can eliminate it
                status = UNCERTAIN if free_alt and e.share(c) < self.min_share else COUNTED
                out[e.pid] = {"identity": c, "status": status, "corrected_from": e.primary if c != e.primary else None}
            elif not settled:
                out[e.pid] = {"identity": e.primary, "status": PENDING, "corrected_from": None}
            else:
                out[e.pid] = {"identity": e.primary, "corrected_from": None,
                              "status": DUPLICATE if e.primary in self.required else UNEXPECTED}
        return out

    def has_pending(self, alloc):
        return any(a["status"] in (PENDING, UNCERTAIN) for a in alloc.values())
