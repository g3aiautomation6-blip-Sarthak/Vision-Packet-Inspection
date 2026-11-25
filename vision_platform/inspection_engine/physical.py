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

Multi-piece packets (`recognition.multi_piece_classes`): the contents of such a packet may lie in the box as one, two,
three or more separate pieces / bags, each read as that class. The allocation above runs unchanged (one slot per
quantity, so look-alike elimination still works); afterwards every further entry whose own evidence is that class
becomes a PIECE of the counted packet, never a duplicate - but only when (a) it has no vote for a required packet that
is still missing and (b) the look-alike classifier confirms it is not a look-alike (`specialist_guard`: at least
`min_calls` answers, `other_share` of them OTHER, at most `piece_max_lookalike_share` P2 / P3). Otherwise it stays
pending / duplicate exactly as without this setting: a P2 the detector reads as P1 can never be hidden inside P1.

Low-confidence pieces: a bag with only SOME pieces of P1 often stays below the vote confidence, so its identity is
never confirmed (it used to end as "unresolved" - 2026-11-18: 6 of 27 FAILs). transfer.py registers such a still box as
a piece CANDIDATE (`piece_class`) when the detector's own label on it is mostly the multi-piece class and the classifier
confirms it is not a look-alike. A candidate never takes a slot: it is a PIECE once that class is counted by another
packet, else PENDING - so a missing P1 still fails.

Classifier veto: a packet the classifier calls "not a look-alike" in `other_share` of at least `min_calls` answers is
never counted as a look-alike class (P2 / P3), whatever the detector says - it is UNCERTAIN (unresolved, cannot PASS).

An allocation can change while the cycle runs (auto-correction); the cycle's counts follow it.
"""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .tracking import center, diag, iou

COUNTED, DUPLICATE, UNEXPECTED, PENDING, UNCERTAIN = "counted", "duplicate", "unexpected", "pending", "uncertain"
PIECE = "piece"                                          # part of a multi-piece packet that is already counted
MOVED = "moved"                                          # left its spot; the same packet is counted where it lies now


def signature(crop):
    """Small normalised grey patch of a crop: compares 'the same packet still lying here' after a gap."""
    if crop is None or crop.size == 0:
        return None
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def _area(b):
    return max((b[2] - b[0]) * (b[3] - b[1]), 0.0)


def inside(a, b):
    """Share of box a that lies inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return ix * iy / area


def similarity(a, b):
    return float((a * b).mean())


class Entry:
    def __init__(self, pid, box, t, track_id=None, sig=None, inferred=None):
        self.pid, self.box, self.first_t, self.last_seen = pid, box, t, t
        self.tracks = [track_id] if track_id is not None else []
        self.sig, self.inferred = sig, inferred
        self.votes, self.weight = Counter(), Counter()
        self.spec = Counter()                                # look-alike classifier answers on this packet (status)
        self.piece_class = None                              # a low-confidence extra piece of this multi-piece class
        self.sizes, self.size_t = [], None                   # length measurements while lying still (size_check.py)
        self.seen_now = True
        self.vacant_since = None                             # its spot looks empty since (no box, crop changed)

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

    def add_specialist(self, result):
        if result and result.get("status") and result["status"] != "ABSTAIN":
            self.spec[result.get("identity") or result["status"]] += 1

    def evidence(self):
        out = {"votes": dict(self.votes), "shares": {c: round(self.share(c), 3) for c in self.votes}}
        if self.spec:
            out["specialist"] = dict(self.spec)
        return out


class PhysicalRegistry:
    def __init__(self, cfg, required):
        p = cfg["placement"]
        self.required = dict(required)
        r = cfg.get("recognition") or {}
        self.multi_piece = set(r.get("multi_piece_classes") or ())
        self.lookalike = set(r.get("lookalike_classes") or ())
        self.other_class = r.get("lookalike_other_class")    # what a firmly "not a look-alike" look-alike box is
        # the look-alike classifier is the second opinion: only with it running are pieces joined / P2-P3 vetoed
        self.has_spec = bool(self.lookalike) and (r.get("lookalike_classifier") or {}).get("mode", "disabled") != "disabled"
        g = r.get("specialist_guard") or {}
        self.guard_min_calls = g.get("min_calls", 5)          # classifier answers needed before it may veto / confirm
        self.guard_other_share = g.get("other_share", 0.6)    # "not a look-alike" in at least this share of answers
        self.piece_max_lookalike = g.get("piece_max_lookalike_share", 0.05)
        self.min_votes, self.min_share = cfg["identity"]["min_votes"], cfg["identity"]["min_share"]
        self.seen = p.get("mode") == "seen"
        self.spot_iou = p.get("spot_iou", 0.4)
        self.continuous_s = p.get("spot_continuous_s", 0.7)   # gap up to this long: the packet simply stayed
        self.gap_s = p.get("spot_gap_s", 2.0)                 # no crop to compare: same packet up to this gap
        self.same_min = p.get("spot_same_similarity", 0.6)    # crop similarity after a gap (hand passing over it)
        self.reassoc_s, self.reassoc_d = p["reassociate_s"], p["reassociate_dist_frac"]
        self.settle_s = p.get("settle_s", 3.0)                # a surplus packet is judged after this long in place
        self.seed_votes = 12
        # a packet whose spot is visibly EMPTY this long (no box over it, the crop no longer looks like it) was moved;
        # when another packet with its identity lies in the box, it is not a duplicate (2026-11-21 b70ebd53: a P2 bag
        # put down on the blue card was read P1 there, then moved to its place and read P2 -> false "duplicate P1")
        self.vacate_s = p.get("spot_vacated_s", 2.0)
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

    @staticmethod
    def far_apart(a, b):
        """Two boxes that cannot be one packet: no overlap and centres more than half a box diagonal apart. Used for
        boxes LYING STILL in the same frame (transfer.py): one packet never lies in two places at once - 2026-11-19
        (21a75c7a) a P3 bag placed next to a covered P2 bag was merged into it. Not for carried packets (a box in the
        hand can jump between frames: 3b0f8ab4)."""
        if iou(a, b) >= 0.1:
            return False
        d = ((center(a)[0] - center(b)[0]) ** 2 + (center(a)[1] - center(b)[1]) ** 2) ** 0.5
        return d > 0.5 * max(diag(a), diag(b), 1.0)

    # ---------------------------------------------------------------- which packet is this box?
    def find_spot(self, box, t, sig_fn=None):
        best, best_iou = None, self.spot_iou
        for e in self.entries:
            if e.box is None:
                continue
            ov = iou(e.box, box)
            if ov < best_iou and inside(box, e.box) >= 0.7:
                ov = best_iou + 1e-6 * inside(box, e.box)  # a box inside this packet's box: a piece of that bag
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
        if e.box is not None and inside(box, e.box) >= 0.7 and _area(box) < 0.7 * _area(e.box):
            box, moved = e.box, False                     # a piece inside the bag: the bag keeps its own outline
        e.box, e.last_seen, e.seen_now = box, t, True
        if track_id is not None and track_id not in e.tracks:
            e.tracks.append(track_id)
        if (e.sig is None or moved) and sig_fn is not None:
            e.sig = sig_fn()

    def update_vacancy(self, boxes, t, crop_for=None):
        """Once per frame, after the detections: is the spot of a packet that was not seen now visibly empty?"""
        for e in self.entries:
            if e.seen_now or e.box is None or e.inferred:
                e.vacant_since = None
                continue
            if any(iou(e.box, b) >= 0.2 or inside(b, e.box) >= 0.5 or inside(e.box, b) >= 0.5 for b in boxes):
                e.vacant_since = None                     # something lies over it (another packet): covered
                continue
            if e.sig is None or crop_for is None:
                continue                                  # cannot see: unknown, never "moved"
            sig = signature(crop_for(e.box))
            if sig is not None and similarity(e.sig, sig) >= self.same_min:
                e.vacant_since = None                     # still looks like the packet: there, just not detected
            elif e.vacant_since is None:
                e.vacant_since = t

    def gone(self, e, t):
        return t is not None and e.vacant_since is not None and t - e.vacant_since >= self.vacate_s

    # ---------------------------------------------------------------- recipe-constrained allocation
    def _spec_counts(self, e):
        """-> (answers, "not a look-alike" answers, look-alike answers). A classifier that knows P1 answers P1: that is
        "not a look-alike" too (UNKNOWN = unsure, counted in neither)."""
        n = sum(e.spec.values())
        look = sum(v for k, v in e.spec.items() if k in self.lookalike)
        other = sum(v for k, v in e.spec.items() if k not in self.lookalike and k not in ("UNKNOWN", "ABSTAIN"))
        return n, other, look

    def not_lookalike(self, e):
        """The classifier says, again and again, that this packet is NOT one of the look-alikes (P2 / P3)."""
        n, other, _ = self._spec_counts(e)
        return self.has_spec and n >= self.guard_min_calls and other / n >= self.guard_other_share

    def _piece_confirmed(self, e):
        """A further multi-piece bag joins only when the classifier confirms it is not a look-alike: a P2 the detector
        reads as P1 must never disappear inside P1."""
        if not self.has_spec:
            return True
        n, other, look = self._spec_counts(e)
        return n >= self.guard_min_calls and other / n >= self.guard_other_share and look / n <= self.piece_max_lookalike

    def _allowed(self, e, c):
        if c in self.lookalike and self.not_lookalike(e):
            return False                                  # veto: never counted as P2 / P3 against the classifier
        return c == e.primary or (e.votes[c] >= self.alt_min_votes and e.share(c) >= self.alt_min_share)

    def allocate(self, t=None):
        """-> {pid: {"identity", "status", "corrected_from"}} for every entry with enough evidence."""
        from scipy.optimize import linear_sum_assignment
        candidates = [e for e in self.entries if e.piece_class]
        active = [e for e in self.entries if (e.total >= self.min_votes or e.inferred) and not e.piece_class]
        present = {e.primary for e in active if not self.gone(e, t)}
        moved = [e for e in active if self.gone(e, t) and e.primary in present]
        active = [e for e in active if e not in moved]
        slots = [c for c, q in self.required.items() for _ in range(q)]
        assigned = {}
        if active and slots:
            score = np.zeros((len(active), len(slots)))
            for i, e in enumerate(active):
                for j, c in enumerate(slots):
                    if self._allowed(e, c):
                        # any allowed identity beats no identity; on a tie the packet with more evidence keeps it
                        score[i, j] = 1.0 + e.share(c) + 1e-3 * min(e.votes[c], 100)
                        prev = self.last.get(e.pid) or {}
                        if c in self.multi_piece and prev.get("status") == COUNTED and prev.get("identity") == c:
                            score[i, j] += 0.05      # the piece holding the count keeps it (no flip between bags)
            for i, j in zip(*linear_sum_assignment(-score)):
                if score[i, j] > 0:
                    assigned[active[i].pid] = slots[j]
        used = {}
        for c in assigned.values():
            used[c] = used.get(c, 0) + 1
        holder = {}                                      # multi-piece class -> the entry that holds its count
        for pid, c in assigned.items():
            if c in self.multi_piece:
                holder.setdefault(c, pid)
        out = {e.pid: {"identity": e.primary, "status": MOVED, "corrected_from": None,
                       "reason": "spot empty: the packet was moved; it is counted where it lies now"} for e in moved}
        for e in active:
            settled = e.inferred or t is None or t - e.first_t >= self.settle_s or t - e.last_seen > 1.0
            missing_alt = [x for x in e.votes if x != e.primary and x in self.required
                           and used.get(x, 0) < self.required[x]]
            if e.pid not in assigned and e.primary in holder and not missing_alt and self._piece_confirmed(e):
                # one more piece / bag of a multi-piece packet that is already counted: joins it immediately
                out[e.pid] = {"identity": e.primary, "status": PIECE, "piece_of": holder[e.primary],
                              "corrected_from": None}
            elif e.pid in assigned:
                c = assigned[e.pid]
                free_alt = [x for x in e.votes if x != c and self._allowed(e, x)
                            and used.get(x, 0) < self.required.get(x, 1)]  # not required: nothing can eliminate it
                status = UNCERTAIN if free_alt and e.share(c) < self.min_share else COUNTED
                out[e.pid] = {"identity": c, "status": status, "corrected_from": e.primary if c != e.primary else None}
            elif e.primary in self.lookalike and self.not_lookalike(e):
                # read as P2 / P3 by the detector, "not P2 / P3" by the classifier. With evidence for a multi-piece
                # class that another packet already holds (and for nothing still missing): one more piece of it.
                pc = next((c for c in sorted(self.multi_piece)    # real evidence, not one stray vote from the hand
                           if c in holder and e.votes.get(c, 0) >= self.alt_min_votes), None)
                other_missing = [x for x in e.votes if x not in self.lookalike and x != pc and x in self.required
                                 and used.get(x, 0) < self.required[x]]
                if pc and not other_missing and self._piece_confirmed(e):
                    out[e.pid] = {"identity": pc, "status": PIECE, "piece_of": holder[pc], "corrected_from": e.primary}
                    continue
                # otherwise unresolved: the cycle cannot pass
                out[e.pid] = {"identity": e.primary, "status": UNCERTAIN, "corrected_from": None, "vetoed": True,
                              "reason": "classifier: not a look-alike packet ({} of {} answers)".format(
                                  e.spec.get("OTHER_UNKNOWN", 0), sum(e.spec.values()))}
            elif not settled:
                out[e.pid] = {"identity": e.primary, "status": PENDING, "corrected_from": None}
            else:
                out[e.pid] = {"identity": e.primary, "corrected_from": None,
                              "status": DUPLICATE if e.primary in self.required else UNEXPECTED}
        # `lookalike_other_class` (3.6 kW: P1): a box the detector reads as a look-alike (P2 / P3) but the classifier
        # FIRMLY calls "not a look-alike" (_strong_piece: >= 10 answers, >= 80 % OTHER, not one P2 / P3 answer), with
        # no evidence for any other packet, is that packet (2026-11-19: v019 reads 30 of 62 new P1 photos as P2 / P3,
        # the classifier calls all 62 "not P2 / P3"). It counts it when it is still missing, else joins it as a piece.
        oc = self.other_class
        if oc and oc in self.required:
            firm = [e for e in active if out.get(e.pid, {}).get("vetoed") and self._strong_piece(e)
                    and set(e.votes) <= self.lookalike | {oc}]
            if firm and oc not in holder and used.get(oc, 0) < self.required[oc]:
                best = max(firm, key=lambda e: (sum(e.spec.values()), -e.first_t))
                holder[oc] = best.pid
                used[oc] = used.get(oc, 0) + 1
                out[best.pid] = {"identity": oc, "status": COUNTED, "corrected_from": best.primary,
                                 "reason": "read as a look-alike, firmly not one by the classifier"}
            for e in firm:
                if oc in holder and e.pid != holder[oc]:
                    out[e.pid] = ({"identity": oc, "status": PIECE, "piece_of": holder[oc], "corrected_from": e.primary}
                                  if oc in self.multi_piece else    # one packet = one bag: a 2nd bag is a duplicate
                                  {"identity": oc, "status": DUPLICATE, "corrected_from": e.primary})
        # low-confidence pieces: join the counted packet. When EVERY bag of it is faint (none confirmed), the strongest
        # one counts it - only with strong classifier confirmation (>= 2 x min_calls answers, >= 80 % "not a look-alike")
        for c in sorted({e.piece_class for e in candidates}):
            if c in holder or used.get(c, 0) >= self.required.get(c, 0):
                continue
            strong = [e for e in candidates if e.piece_class == c and self._strong_piece(e)]
            if strong:
                best = max(strong, key=lambda e: (sum(e.spec.values()), e.first_t * -1))
                holder[c] = best.pid
                used[c] = used.get(c, 0) + 1
                out[best.pid] = {"identity": c, "status": COUNTED, "corrected_from": None,
                                 "reason": "all bags of this packet faint: counted on classifier confirmation"}
        for e in candidates:
            if e.pid in out:
                continue
            c = e.piece_class
            if c not in holder:
                out[e.pid] = {"identity": c, "status": PENDING, "corrected_from": None}
            elif c in self.multi_piece:
                out[e.pid] = {"identity": c, "status": PIECE, "piece_of": holder[c], "corrected_from": None}
            elif self._strong_piece(e):                   # a separate, clearly identified 2nd bag of a one-bag packet
                out[e.pid] = {"identity": c, "status": DUPLICATE, "corrected_from": None}
            else:
                out[e.pid] = {"identity": c, "status": UNCERTAIN, "corrected_from": None,
                              "reason": "faint second box of an already counted packet"}
        return out

    def _strong_piece(self, e):
        n, other, look = self._spec_counts(e)
        return n >= 2 * self.guard_min_calls and other / n >= 0.8 and look == 0

    def has_pending(self, alloc):
        return any(a["status"] in (PENDING, UNCERTAIN) for a in alloc.values())
