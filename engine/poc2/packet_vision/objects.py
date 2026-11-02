"""Physical-object association (camera-motion compensated) and production-speed packet-identity logic.

Identity rules (enforced here):
  * A physical object is a PhysicalObject (its `id` is the track id). Its class comes only from visual evidence
    (detector class + confidence over time). Order, position and internal id are never used as identity.
  * Association uses motion-compensated IoU (TRACK_IOU_THRESHOLD = association.track_iou_threshold), centre distance,
    box-size consistency and (softly) class agreement, so class noise cannot split one object into two and camera
    pans cannot turn one object into a new one. IoU is one of several continuity cues, never the only one.
  * Track states:  TENTATIVE -> PROVISIONAL -> CONFIRMED (LOCKED)    and    PROVISIONAL/CONFIRMED -> IDENTITY_CORRECTION
      - P6 (p6.classes): one detection >= p6.lock_confidence confirms the track at once (CONFIRMED, no waiting).
      - FAST LOCK: a detection of a class of the selected product with conf >= confirmation.fast_lock_confidence
        makes the track PROVISIONAL immediately; it counts for the live cycle and for FINISH, but stays correctable.
      - CONFIRMED: a PROVISIONAL track is promoted (and a TENTATIVE low-confidence track locks directly) when the
        temporal rule holds: >= min_frames observations over >= min_span_s, the confidence-weighted vote leader
        unchanged for identity_confirm_frames observations, >= identity_confirm_frames observations >= lock_conf and
        >= min_share of the vote. Vote weight = conf**vote_power (x off_product_weight for classes outside the product).
  * IDENTITY_CORRECTION (fast, per track, never a global class mapping): evaluated on every observation of a locked
    track, using only CONTINUOUS evidence of that same physical track (matched by association, gap <= max_gap_s,
    and IoU(previous box, box) >= track_iou_threshold or centre move <= correction.max_center_dist; any break clears
    the evidence). The locked class is replaced by class c when ALL hold:
        confidence : >= correction_min_strong_frames of the last correction_recent_frames observations are c with
                     conf >= correction_min_confidence, and c has >= correction_lead_ratio of their weighted vote
        temporal   : the newest observation is c, and over the last correction_history_frames continuous observations
                     c has more weighted votes than the locked class (hysteresis: no flip-flop on 50/50 noise)
        product    : a class of the selected product is never corrected to a class outside it
    e.g. P3 .82  P2 .84  P2 .91 -> P3 -> P2;   P3 .82  P2 .52  P3 .79 -> stays P3.
  * Internal ids are bookkeeping. A new id never means "new packet" or "duplicate": a duplicate needs two separate
    locked objects of one class seen at the same time, clearly apart (see Cycle.refresh_duplicates).
"""
from collections import deque, Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .motion import warp_box
from .paths import CLASS_NAMES

TENTATIVE, PROVISIONAL, LOCKED = "TENTATIVE", "PROVISIONAL", "LOCKED"     # LOCKED = CONFIRMED
VERIFYING = TENTATIVE                        # older name of the tentative state


def iou(a, b):
    """Intersection over union of two xyxy boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def ioa(a, b):
    """Fraction of box a inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def center_dist_norm(a, b):
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2); cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    size = max(a[2] - a[0], a[3] - a[1], 1.0)
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]) / size)


def class_votes(obs, weight):
    """Transparent confidence-weighted vote: {class id: sum(weight(cls, conf))}."""
    w = Counter()
    for _, c, p in obs:
        w[c] += weight(c, p)
    return w


@dataclass
class PhysicalObject:
    id: int                                          # track id
    box: np.ndarray
    first_seen: float
    last_seen: float
    obs: deque = field(default_factory=deque)       # (t, cls, conf) - identity evidence (voting window)
    recent: deque = field(default_factory=deque)    # (t, cls, conf) - CONTINUOUS evidence of this track (correction)
    cand_hist: deque = field(default_factory=deque)  # vote leader after each observation (stability)
    boxes: deque = field(default_factory=lambda: deque(maxlen=10))   # bbox history
    p2p3: deque = field(default_factory=lambda: deque(maxlen=30))    # P2/P3 specialist evidence (t, yolo, spec, fused)
    n_obs_total: int = 0
    locked_cls: Optional[int] = None
    locked_conf: float = 0.0
    locked_at: Optional[float] = None               # time of the current identity (lock / correction)
    confirmed_at: Optional[float] = None            # None while PROVISIONAL
    first_strong_t: Optional[float] = None          # first observation >= fast_lock_confidence (timing)
    provisional_at: Optional[float] = None          # first time the track became usable (timing)
    conflicts: int = 0
    corrections: list = field(default_factory=list)   # [{"t", "from", "to"}]
    visible: bool = True
    pos_uncertain: bool = False
    last_cls: int = -1
    last_conf: float = 0.0
    last_iou: Optional[float] = None                # IoU(previous box carried into this frame, current box)
    last_match: str = "new"                         # new | match | reacquire
    last_continuous: bool = True                    # last observation continued this track's motion
    _weight: object = None                          # vote weight function (set by the tracker)

    @property
    def status(self):
        if self.locked_cls is None:
            return TENTATIVE
        return PROVISIONAL if self.confirmed_at is None else LOCKED

    def votes(self, obs=None):
        return class_votes(self.obs if obs is None else obs, self._weight or (lambda c, p: p))

    def leading(self, obs=None):
        """(class, weighted vote share, mean conf of that class) over the given evidence window."""
        obs = self.obs if obs is None else obs
        if not obs:
            return -1, 0.0, 0.0
        w = self.votes(obs)
        c, wc = max(w.items(), key=lambda kv: (kv[1], -kv[0]))
        confs = [p for _, cc, p in obs if cc == c]
        return c, wc / max(1e-9, sum(w.values())), float(np.mean(confs))

    def display(self):
        if self.locked_cls is not None:
            return CLASS_NAMES[self.locked_cls], self.locked_conf, self.status
        c, _, m = self.leading()
        return (CLASS_NAMES[c] if c >= 0 else "?"), m, TENTATIVE

    def record(self):
        """Debug record of this physical track (identity debug log)."""
        ev = {}
        for _, c, p in self.obs:
            ev.setdefault(CLASS_NAMES[c], []).append(p)
        cand = self.leading()[0]
        return {
            "track_id": self.id, "state": self.status,
            "candidate_class": CLASS_NAMES[cand] if cand >= 0 else None,
            "locked_class": CLASS_NAMES[self.locked_cls] if self.locked_cls is not None else None,
            "class_votes": {CLASS_NAMES[c]: round(v, 3) for c, v in self.votes().most_common()},
            "recent_votes": {CLASS_NAMES[c]: round(v, 3) for c, v in self.votes(self.recent).most_common()},
            "confidence_evidence": {k: {"n": len(v), "mean": round(float(np.mean(v)), 3), "max": round(max(v), 3)}
                                    for k, v in ev.items()},
            "last_iou": None if self.last_iou is None else round(self.last_iou, 3), "last_match": self.last_match,
            "continuous": self.last_continuous,
            "first_seen_to_provisional_s": None if self.provisional_at is None else round(self.provisional_at - self.first_seen, 3),
            "first_seen_to_confirmed_s": None if self.confirmed_at is None else round(self.confirmed_at - self.first_seen, 3),
            "frames_seen": self.n_obs_total, "first_seen": round(self.first_seen, 3), "last_seen": round(self.last_seen, 3),
            "bbox": [round(float(v), 1) for v in self.box],
            "identity_corrections": [{"t": round(c["t"], 3), "from": CLASS_NAMES[c["from"]], "to": CLASS_NAMES[c["to"]]}
                                     for c in self.corrections],
            "conflicts": self.conflicts,
            "p2p3_evidence": [{"t": round(t, 3), "yolo": y, "yolo_conf": round(yc, 3), "spec_p3": round(p3, 3),
                               "fused": f, "fused_conf": round(fc, 3)} for t, y, yc, p3, f, fc in list(self.p2p3)[-10:]],
        }


class ObjectTracker:
    def __init__(self, assoc_cfg, confirm_cfg, dup_cfg, correction_cfg=None, valid_classes=None, p6_cfg=None):
        self.a, self.c, self.d = assoc_cfg, confirm_cfg, dup_cfg
        self.k = correction_cfg
        self.p6 = {CLASS_NAMES.index(c) for c in getattr(p6_cfg, "classes", [])} if p6_cfg else set()
        self.p6_conf = getattr(p6_cfg, "lock_confidence", 1.01) if p6_cfg else 1.01
        self.p6_correctable = bool(getattr(p6_cfg, "correctable", True)) if p6_cfg else True
        self.objects = {}                 # id -> PhysicalObject
        self._next_id = 1
        self.covisible = Counter()        # (id_a, id_b) with a<b -> frames seen together, clearly separated
        self.lock_events = []             # PhysicalObjects that locked (PROVISIONAL or CONFIRMED) in the last update()
        self.promote_events = []          # PROVISIONAL -> CONFIRMED during the last update()
        self.correction_events = []       # (PhysicalObject, old cls, new cls) during the last update()
        self.new_events = []              # PhysicalObjects created during the last update()
        self.valid = None                 # class ids of the selected product (None: no product constraint)
        self.set_valid_classes(valid_classes)
        # P2/P3 with the specialist active: CONFIRMED needs a clearer majority (50/50 evidence stays PROVISIONAL)
        self.p2p3_ids = {CLASS_NAMES.index(c) for c in ("P2_36_54KW", "P2_10KW", "P3_36_54KW", "P3_10KW")}
        self.p2p3_min_share = None
        # instrumentation only (proves association runs in production; never used for decisions)
        self.assoc_stats = Counter()

    # ------------------------------------------------------------------ evidence weighting
    def set_valid_classes(self, class_names):
        """Product constraint: classes outside the selected product still vote, but with off_product_weight."""
        self.valid = None if not class_names else {CLASS_NAMES.index(c) for c in class_names}

    def weight(self, cls, conf):
        w = float(conf) ** getattr(self.c, "vote_power", 1.0)
        if self.valid is not None and cls not in self.valid:
            w *= getattr(self.c, "off_product_weight", 1.0)
        return w

    def votes_of(self, obs):
        return class_votes(obs, self.weight)

    # ------------------------------------------------------------------ association
    def update(self, detections, motion, t, frame_shape):
        self.lock_events, self.promote_events, self.correction_events, self.new_events = [], [], [], []
        self.assoc_stats["updates"] += 1
        self.assoc_stats["detections"] += len(detections)
        pairs = self._associate(detections, motion, t)
        return self._after_association(pairs, t)

    def _associate(self, detections, motion, t):
        """Steps 1-3: which detection belongs to which physical object (built-in motion-compensated tracker).
        Returns [(PhysicalObject, Detection)]; sets visible / last_match / last_iou. Overridden by ByteTrackTracker."""
        self.assoc_stats["motion_compensated_frames" if motion.valid else "motion_invalid_frames"] += 1
        # 1. carry every known object into the current frame's coordinates
        for o in self.objects.values():
            if motion.valid:
                o.box = warp_box(motion.M, o.box)
            elif not o.visible:
                o.pos_uncertain = True
            o.visible = False

        active = [o for o in self.objects.values() if t - o.last_seen <= self.a.lost_after_s and not o.pos_uncertain]
        lost = [o for o in self.objects.values() if t - o.last_seen > self.a.lost_after_s and not o.pos_uncertain]

        # 2. greedy one-to-one matching, active objects first
        matched_det, pairs = set(), []
        for pool, dist_gate, reacquire in ((active, self.a.max_center_dist, False), (lost, self.a.reacquire_max_center_dist, True)):
            cand = []
            for o in pool:
                if o.visible:
                    continue
                lead = o.locked_cls if o.locked_cls is not None else o.leading()[0]
                for di, d in enumerate(detections):
                    if di in matched_det:
                        continue
                    if not self._size_compatible(o.box, d.box):
                        continue
                    # a LOST object is only re-acquired by visually consistent evidence; a different-class
                    # detection near a lost locked packet is a different packet, not the old one
                    if reacquire and o.locked_cls is not None and d.cls != o.locked_cls:
                        continue
                    ov = iou(o.box, d.box)
                    cd = center_dist_norm(o.box, d.box)
                    if ov < self.a.track_iou_threshold and cd > dist_gate:
                        continue
                    # a locked track accepts a DIFFERENT class only under strict physical continuity: a neighbouring
                    # packet of another class must never take over (and then "correct") a packet missed for a frame
                    if (o.locked_cls is not None and d.cls != o.locked_cls and ov < self.a.track_iou_threshold
                            and cd > (self.k.max_center_dist if self.k else self.a.max_center_dist)):
                        continue
                    score = ov + 0.5 * max(0.0, 1 - cd / dist_gate)
                    if lead >= 0 and d.cls != lead:
                        score -= self.a.class_mismatch_penalty
                    cand.append((score, o.id, di, ov))
            for score, oid, di, ov in sorted(cand, reverse=True):
                o = self.objects[oid]
                if o.visible or di in matched_det:
                    continue
                matched_det.add(di); pairs.append((o, detections[di]))
                o.visible = True
                o.last_iou, o.last_match = ov, ("reacquire" if reacquire else "match")
                self.assoc_stats["reacquired" if reacquire else "matched_iou_spatial"] += 1

        # 3. unmatched detections: absorb duplicate boxes on an already-matched object, else start a new object
        matched_boxes = [d.box for _, d in pairs]
        for di, d in enumerate(detections):
            if di in matched_det:
                continue
            if any(ioa(d.box, mb) >= self.a.absorb_ioa or ioa(mb, d.box) >= self.a.absorb_ioa for mb in matched_boxes):
                self.assoc_stats["absorbed_duplicate_boxes"] += 1
                continue
            o = PhysicalObject(self._next_id, d.box.copy(), t, t)
            o._weight = self.weight
            self._next_id += 1
            self.assoc_stats["new_objects"] += 1
            self.objects[o.id] = o
            self.new_events.append(o)
            pairs.append((o, d)); matched_boxes.append(d.box)
        return pairs

    def _after_association(self, pairs, t):
        """Steps 4-6, shared by every association backend: identity evidence, co-visibility, forgetting."""
        # 4. evidence -> fast lock / confirmation / identity correction
        k = self.k
        for o, d in pairs:
            gap = t - o.last_seen
            if o.n_obs_total == 0:
                cont = True                                    # first observation of a new track
            else:                                              # same physical packet, moving continuously?
                cont = (o.last_match == "match" and gap <= (k.max_gap_s if k else self.a.lost_after_s)
                        and (iou(o.box, d.box) >= self.a.track_iou_threshold
                             or center_dist_norm(o.box, d.box) <= (k.max_center_dist if k else self.a.max_center_dist)))
            o.last_continuous = cont
            o.box = d.box.copy(); o.boxes.append(o.box); o.last_seen = t; o.visible = True; o.pos_uncertain = False
            o.last_cls, o.last_conf = d.cls, d.conf
            self._observe(o, d, t, cont)

        # 5. co-visibility between clearly separated objects (physical evidence for duplicates)
        vis = [o for o in self.objects.values() if o.visible]
        for i in range(len(vis)):
            for j in range(i + 1, len(vis)):
                a, b = vis[i], vis[j]
                sep = min(center_dist_norm(a.box, b.box), center_dist_norm(b.box, a.box))
                if iou(a.box, b.box) <= self.d.max_iou and sep >= self.d.min_center_sep:
                    self.covisible[(min(a.id, b.id), max(a.id, b.id))] += 1

        # 6. forget unconfirmed objects that disappeared (locked objects stay for the whole cycle)
        for oid in [oid for oid, o in self.objects.items()
                    if o.locked_cls is None and t - o.last_seen > self.a.forget_unconfirmed_s]:
            del self.objects[oid]
        return pairs

    def _size_compatible(self, a, b):
        aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1])); ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return max(aa, ab) / min(aa, ab) <= self.a.max_area_ratio

    # ------------------------------------------------------------------ identity
    @staticmethod
    def _push(q, item, maxlen):
        q.append(item)
        while len(q) > maxlen:
            q.popleft()

    def _stable_candidate(self, o):
        """Temporal confirmation rule (see module doc). Returns the class that satisfies it, or None."""
        n_stable = self.c.identity_confirm_frames
        if len(o.obs) < self.c.min_frames or o.obs[-1][0] - o.obs[0][0] < self.c.min_span_s:
            return None
        cls, share, _ = o.leading()
        strong = [p for _, c, p in o.obs if c == cls and p >= self.c.lock_conf]
        stable = len(o.cand_hist) >= n_stable and all(c == cls for c in o.cand_hist)
        need = self.c.min_share
        if self.p2p3_min_share and cls in self.p2p3_ids:
            need = max(need, self.p2p3_min_share)
        return cls if stable and share >= need and len(strong) >= n_stable else None

    def _lock(self, o, cls, conf, t, confirmed):
        o.locked_cls, o.locked_conf, o.locked_at = cls, float(conf), t
        o.provisional_at = t
        if confirmed:
            o.confirmed_at = t
        self.lock_events.append(o)

    def _observe(self, o, d, t, continuous):
        o.n_obs_total += 1
        sp = getattr(d, "spec", None)
        if sp:                                                 # evidence record only; d.cls/d.conf already fused
            o.p2p3.append((t, sp["yolo_class"], sp["yolo_conf"], sp["p3"], CLASS_NAMES[d.cls], d.conf))
        c = self.c
        self._push(o.obs, (t, d.cls, d.conf), c.window)
        self._push(o.cand_hist, o.leading()[0], c.identity_confirm_frames)
        if not continuous:
            o.recent.clear()                                   # correction evidence must be one continuous motion
        self._push(o.recent, (t, d.cls, d.conf), self.k.correction_history_frames if self.k else 6)
        fast = getattr(c, "fast_lock_confidence", 1.01)
        if o.first_strong_t is None and d.conf >= fast:
            o.first_strong_t = t

        if o.locked_cls is None:
            # P6: one high-confidence detection confirms immediately (it disappears into the inverter)
            if d.cls in self.p6 and d.conf >= self.p6_conf:
                self._lock(o, d.cls, d.conf, t, confirmed=True)
                return
            # FAST LOCK: a high-confidence detection of a product packet is usable at once (PROVISIONAL)
            if d.conf >= fast and (self.valid is None or d.cls in self.valid):
                n_fast = sum(1 for _, cc, p in o.recent if cc == d.cls and p >= fast)
                if n_fast >= getattr(c, "fast_lock_min_frames", 1):
                    self._lock(o, d.cls, d.conf, t, confirmed=False)
                    return
            # low / medium confidence (or a class outside the product): temporal confirmation only
            cls = self._stable_candidate(o)
            if cls is not None:
                strong = [p for _, cc, p in o.obs if cc == cls and p >= c.lock_conf]
                self._lock(o, cls, np.mean(strong), t, confirmed=True)
            return

        if d.cls != o.locked_cls and d.conf >= c.lock_conf:
            o.conflicts += 1
        new = self._correction_candidate(o)
        if new is not None:
            old = o.locked_cls
            strong = [p for _, cc, p in o.recent if cc == new and p >= self.k.correction_min_confidence]
            o.locked_cls, o.locked_conf, o.locked_at = new, float(np.mean(strong)), t
            o.confirmed_at = t                                 # corrected identity is backed by strong evidence
            o.corrections.append({"t": t, "from": old, "to": new})
            o.conflicts = 0
            self.correction_events.append((o, old, new))
            return
        if o.confirmed_at is None and self._stable_candidate(o) == o.locked_cls:
            o.confirmed_at = t                                 # PROVISIONAL -> CONFIRMED
            self.promote_events.append(o)

    def _correction_candidate(self, o):
        """Fast identity correction of a locked track (see module doc). Returns the new class or None."""
        k = self.k
        if k is None or not k.enabled or not o.recent:
            return None
        if o.locked_cls in self.p6 and not self.p6_correctable:
            return None
        new = o.recent[-1][1]                                  # temporal: the newest evidence must be the new class
        if new == o.locked_cls:
            return None
        if self.valid is not None and o.locked_cls in self.valid and new not in self.valid:
            return None                                        # product rule: never correct to an impossible class
        rec = list(o.recent)[-k.correction_recent_frames:]
        strong = [p for _, cc, p in rec if cc == new and p >= k.correction_min_confidence]
        if len(strong) < k.correction_min_strong_frames:
            return None
        w = self.votes_of(rec)
        if w[new] < k.correction_lead_ratio * sum(w.values()):
            return None
        wh = self.votes_of(o.recent)                           # hysteresis over the continuous history
        if wh[new] <= wh[o.locked_cls]:
            return None
        return new

    def covisible_frames(self, id_a, id_b):
        return self.covisible[(min(id_a, id_b), max(id_a, id_b))]
