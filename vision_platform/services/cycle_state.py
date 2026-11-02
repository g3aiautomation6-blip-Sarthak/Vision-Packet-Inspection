"""Inspection CYCLE state - generic, configuration-driven (no product-specific branches).

A packet's PLACEMENT rule (catalog.placement_rules: recipe override > packet type > "visible"):
  visible                 the packet stays in view until the next cycle: counted once its track is locked (POC2 fast
                          lock / temporal confirmation) and kept for the cycle even if it is briefly occluded
  hidden_after_placement  the packet is placed inside the product and then leaves the view: counted once its
                          placement is CONFIRMED by configured evidence (>= min_frames observations of the class with
                          detector confidence >= min_conf), then kept for the whole cycle after it disappears

Counting (live): per class the largest set of placed tracks that were pairwise seen together, clearly separated
(the engine's duplicate evidence) - one packet re-acquired as a new track after an occlusion is counted ONCE; two
packets seen at the same time are two. A cycle's state is keyed by the engine's cycle id: a new cycle (NEXT CYCLE /
START, or configured auto-next) starts from nothing, so no count is carried across cycles.

Never a silent PASS: a hidden-after-placement packet that was seen but whose placement was not confirmed (or, in a
single still image, that cannot be seen because it is already hidden) is UNVERIFIABLE -> the verdict is UNCERTAIN
unless something else already FAILs it.

Packet-level verification (live):
  * every detection of the cycle is logged: time, track, class, confidence, box and - with an identity verifier - its
    outcome (VERIFIED / CORRECTED / KEPT / UNCERTAIN / REJECTED, services/verification.py);
  * identity gating: when the verifier judged a track, it is placed only once at least one of its detections was
    verified (VERIFIED / CORRECTED / KEPT) and verified detections outnumber rejected ones. A track the verifier only
    called UNCERTAIN / REJECTED is never counted as a packet: it keeps its class short as UNCERTAIN, or - rejected
    under reject_policy "suppress" - is excluded as background (still logged);
  * per expected packet: NOT_SEEN | CANDIDATE | VERIFIED | UNCERTAIN | DUPLICATE | MISSING (MISSING only once the
    cycle is finished; before that a packet not seen yet is NOT_SEEN), with confidence, tracks and the reason;
  * PASS needs EVERY required packet VERIFIED individually - a total count is never enough.
Limitation: "placed" is inferred from confident, repeated identification of one physical track (hidden packets:
>= min_frames at >= min_conf); the engine does not observe the packet entering the box, so a packet shown and taken
away again is counted like a placed one. A configured placement zone (the box region) is the proposed extension.
"""
from .rules import PASS, UNCERTAIN, evaluate_counts

HIDDEN, VISIBLE = "hidden_after_placement", "visible"
VERIFIED_OUTCOMES = ("VERIFIED", "CORRECTED", "KEPT")
NOT_SEEN, CANDIDATE, VERIFIED, MISSING, DUPLICATE = "NOT_SEEN", "CANDIDATE", "VERIFIED", "MISSING", "DUPLICATE"
MAX_DETECTION_LOG = 5000                                  # per cycle; beyond it only a counter (memory bound)
# recipe rules["cycle"] (catalog.validate_cycle_rules): box region, empty-box confirmation, timeout, identity evidence
# workflow (recipe rules["cycle"]["workflow"]):
#   standard           packets stay visible after placement (or are confirmed hidden per placement rule) - the
#                      existing behaviour, unchanged
#   hand_presentation  every packet is shown in the operator's hand, identified, then put into the product and leaves
#                      the view: a packet counts once, when its CONFIRMED track disappears (PLACED_AND_HIDDEN), see
#                      CycleState._hand_* (hide_after_s, continuation_s, max_presentation_s)
WORKFLOWS = ("standard", "hand_presentation")
CYCLE_DEFAULTS = {"box_zone": None, "empty_frames": 5, "timeout_s": 0, "min_votes": 3, "ambiguous_share": 0.3,
                  "evidence_window": 15, "workflow": "standard", "hide_after_s": 1.0, "continuation_s": 3.0,
                  "max_presentation_s": 20.0}
# presentation states of one track (hand_presentation workflow)
PRESENTED, ID_CANDIDATE, ID_CONFIRMED = "PRESENTED", "IDENTITY_CANDIDATE", "IDENTITY_CONFIRMED"
PLACING, PLACED_HIDDEN, P_UNCERTAIN, MERGED = ("PLACEMENT_IN_PROGRESS", "PLACED_AND_HIDDEN", "UNCERTAIN",
                                               "MERGED")
VOTE_MIN_CONF = 0.25                                      # a frame's class counts as identity evidence above this


def identity_decision(r, cyc, placement=None):
    """Is the identity of ONE physical track ambiguous? Its RECENT per-frame classes (the last evidence_window
    observations above VOTE_MIN_CONF): when a second identity holds >= ambiguous_share of them with >= min_votes,
    the identity is not decided - never guessed (NG / needs review). Corrections are the engine's own temporal
    identity correction (strong, continuous evidence), not decided here. A confirmed hidden-after-placement track
    keeps its identity (what is seen later at that place is another matter, handled by the split logic)."""
    recent = r.get("recent") or []
    if len(recent) < int(cyc["min_votes"]) or (r["placed"] and _hidden(placement, r["cls"])):
        return False
    votes = {}
    for c in recent:
        votes[c] = votes.get(c, 0) + 1
    ranked = sorted(votes.values(), reverse=True)
    second = ranked[1] if len(ranked) > 1 else 0
    return second >= int(cyc["min_votes"]) and second / len(recent) >= float(cyc["ambiguous_share"])


def _eff(r):
    return r.get("cls_eff") or r["cls"]          # cls_eff: a person's review decision; else the engine's identity


def _counted(r):
    """A placement that counts: confirmed, identity not ambiguous, not already in the box before it was confirmed
    empty, and (with a box region) last seen inside the box region."""
    return bool(r["placed"] and _eff(r) is not None and not r.get("ambiguous") and not r.get("preexisting")
                and r.get("last_in_zone") is not False)


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def identity_gate(r):
    """(ok, blocked outcome | None) of a track from the verifier's outcomes on its detections. No verifier outcome
    (detector only / class not routed) -> ok, as before."""
    ids = r.get("identity") or {}
    if not sum(ids.values()):
        return True, None
    ok = sum(ids.get(k, 0) for k in VERIFIED_OUTCOMES)
    rej = ids.get("REJECTED", 0)
    if ok >= 1 and ok > rej:
        return True, None
    return False, "REJECTED" if rej > ok and rej >= ids.get("UNCERTAIN", 0) else "UNCERTAIN"


def _hidden(placement, c):
    r = (placement or {}).get(c)
    return r if r and r.get("mode") == HIDDEN else None


# ==================================================================== still images (image mode, evaluation)
def image_counts(detections, expected, min_conf, placement=None, margin=0.0):
    """Counts of one still image -> (counts, uncertain, unverifiable).
    Existence = each detection's "conf" (the detector's confidence, see pipeline_adapter). A hidden-after-placement
    class needs its placement confidence to count; below it, it is uncertain; a hidden class that is not seen strongly
    enough cannot be verified from a single image (it may already be inside the product)."""
    counts, unc = {}, {}
    lo = max(0.0, float(min_conf) - float(margin))
    for d in detections:
        c, p = d["class_name"], float(d.get("existence_conf", d["conf"]))
        h = _hidden(placement, c)
        need = max(float(min_conf), h["min_conf"]) if h else float(min_conf)
        if p >= need:
            counts[c] = counts.get(c, 0) + 1
        elif p >= lo:                                     # seen, not confident enough to count
            unc[c] = unc.get(c, 0) + 1
    unverifiable = {c: q - counts.get(c, 0) for c, q in expected.items()
                    if _hidden(placement, c) and counts.get(c, 0) < q}
    return counts, unc, unverifiable


def image_verdict(expected, detections, rules, placement=None, margin=0.0, labels=None, blockers=None):
    counts, unc, unver = image_counts(detections, expected, rules["min_confidence"], placement, margin)
    # identity verification could not establish the class of a counted detection (services/verification.py):
    # counted under the detector's class as before, but unresolved -> never a silent PASS
    for d in detections:
        if d.get("identity_uncertain") and float(d.get("existence_conf", d["conf"])) >= float(rules["min_confidence"]):
            unc[d["class_name"]] = unc.get(d["class_name"], 0) + 1
    v = evaluate_counts(expected, counts, rules["fail_on_unexpected"], labels, unc, blockers, unverifiable=unver,
                        optional=rules.get("optional"))
    v["counts"] = counts
    return v


# ==================================================================== live engine (tracks over time)
class CycleState:
    """Placements of the current engine cycle, fed after every processed frame (observe)."""

    def __init__(self, expected, placement, min_covisible, min_existence=0.0, reacquire_gap_s=1.0, cycle_rules=None):
        self.expected, self.placement = dict(expected), dict(placement or {})
        self.min_cov = int(min_covisible)
        self.min_existence = float(min_existence or 0)
        self.reacquire_gap_s = float(reacquire_gap_s)     # the engine's association.lost_after_s
        self.cyc = {**CYCLE_DEFAULTS, **(cycle_rules or {})}
        self.frame_size = None                            # (width, height) of the frames (set by the engine wrapper)
        self.cycle_id = None
        self.tracks = {}
        self.splits = {}                                  # split record id -> (track id, co-visibility at the split)
        self.resets = []
        self.detections, self.detections_dropped = [], 0  # per-detection log of the current cycle
        self.reject_policy = None                        # set by an identity verifier's engine hook
        self.hand = self.cyc.get("workflow") == "hand_presentation"
        self.last_obs_t = None
        self._reset_box(None)

    def _reset_box(self, t):
        self.started_t = t
        self.ready = self.cyc.get("box_zone") is None     # no box region configured: nothing to confirm
        self.ready_at = t if self.ready else None
        self.clear_run = 0
        self.timed_out = False

    def _reset(self, cycle_id, t):
        if self.cycle_id is not None:
            self.resets.append({"from": self.cycle_id, "to": cycle_id, "t": t})
        self.cycle_id, self.tracks, self.splits = cycle_id, {}, {}
        self.detections, self.detections_dropped = [], 0
        self._reset_box(t)

    def in_zone(self, box):
        """Centre of the box inside the configured box region (None when no region / frame size is configured)."""
        z = self.cyc.get("box_zone")
        if z is None or box is None or not self.frame_size:
            return None
        w, h = self.frame_size
        cx, cy = (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h
        return z[0] <= cx <= z[2] and z[1] <= cy <= z[3]

    def flags(self):
        return {"zone": self.cyc.get("box_zone") is not None, "ready": self.ready, "ready_at": self.ready_at,
                "timed_out": self.timed_out, "timeout_s": self.cyc.get("timeout_s"), "started_t": self.started_t,
                **({"workflow": "hand_presentation"} if self.hand else {})}

    def _log(self, rec):
        if len(self.detections) < MAX_DETECTION_LOG:
            self.detections.append(rec)
        else:
            self.detections_dropped += 1

    # One ByteTrack track can carry two physical packets: a hidden-after-placement packet leaves the view, its lost
    # track is kept (track_buffer counts AI frames - several seconds at a slow AI rate) and is RE-ACQUIRED by the next
    # packet placed at that place. The hidden placement is then split off into its own record (it stays counted) and
    # the track's new identity becomes a new record that must meet the normal confirmation rules. A packet that stays
    # in view keeps its identity (a brief misidentification while visible never creates a second packet).
    def _split(self, r, o, covisible):
        sid = -(len(self.splits) + 1)
        frozen = {**r, "id": sid, "split_from": o.id, "frozen": True, "last_t": r.get("left_at", r["last_t"]),
                  "box": [round(float(v), 1) for v in (r.get("last_box") or o.box)], "conf": r.get("conf")}
        snap = {j: int(covisible(o.id, j)) for j in self.tracks if j >= 0 and j != o.id}
        self.splits[sid] = (o.id, snap)
        self.tracks[sid] = frozen
        r.update({"cls": None, "candidate": None, "status": None, "first_t": r["reacquired_at"], "strong": {},
                  "placed": False, "placed_at": None, "observations": 0, "existence_max": 0.0,
                  "identity_fused": False, "reacquired_at": None, "continues_after": sid, "recent": [],
                  "votes": {}})
        return sid

    def covisible(self, fn):
        """Co-visibility respecting split records: a split hidden placement keeps the frames counted up to the split;
        the track's later identity counts only the frames after it."""
        before = {}
        for sid, (tid, snap) in self.splits.items():
            for j, n in snap.items():
                before.setdefault(tid, {})[j] = before.get(tid, {}).get(j, 0) + n

        def cov(a, b):
            if a in self.splits or b in self.splits:
                s, other = (a, b) if a in self.splits else (b, a)
                if other in self.splits:
                    return 0                                       # two split records: never pairable
                return self.splits[s][1].get(other, 0)
            n = int(fn(a, b))
            return max(0, n - before.get(a, {}).get(b, 0) - before.get(b, {}).get(a, 0))
        return cov

    def observe(self, pipe, t):
        from packet_vision.products import CLASS_NAMES
        if pipe.cycle.cycle_id != self.cycle_id:
            self._reset(pipe.cycle.cycle_id, t)
        trk = pipe.tracker
        # identity outcomes of THIS frame's detections (written by the verifier's engine hook): matched to tracks by box
        vrows = [x for x in (getattr(pipe, "platform_frame_verification", None) or []) if x.get("t") == t]
        used = set()
        occupied = False                                  # a visible packet inside the box region in this frame
        for oid in getattr(trk, "dropped_ids", ()) if not self.hand else ():   # engine artefacts (1-frame ghost
            r = self.tracks.get(oid)                          # tracks); hand_presentation: kept - noise by evidence
            if r is not None and not (r["placed"] and _hidden(self.placement, r["cls"])):
                self.tracks.pop(oid, None)
        seen_now = set()
        self.last_obs_t = t
        visible_now = {o.id for o in trk.objects.values() if o.last_seen == t}
        for o in list(trk.objects.values()):
            if o.last_seen != t:                                  # not observed in this frame
                continue
            seen_now.add(o.id)
            new_track = o.id not in self.tracks
            r = self.tracks.setdefault(o.id, {"id": o.id, "cls": None, "candidate": None, "status": None,
                                              "first_t": t, "last_t": t, "strong": {}, "placed": False,
                                              "placed_at": None, "observations": 0, "existence_max": 0.0,
                                              "identity_fused": False, "reacquired_at": None})
            if self.hand:
                self._hand_reappearance(r, o, t, new_track, trk, visible_now)
            if r["observations"] and (t - r["last_t"] > self.reacquire_gap_s or
                                      not getattr(o, "last_continuous", True)):
                r["reacquired_at"], r["left_at"] = t, r["last_t"]   # the track left the view and was re-acquired
            ev = o.p2p3[-1] if getattr(o, "p2p3", None) else None
            if ev is not None and ev[0] == t:                     # specialist ran this frame: detector conf = ev[2]
                r["existence_max"] = max(r["existence_max"], float(ev[2]))
                r["identity_fused"] = True
            else:
                r["existence_max"] = max(r["existence_max"], float(o.last_conf or 0))
            r["last_t"], r["status"] = t, o.status
            r["observations"] += 1
            obs = CLASS_NAMES[o.last_cls] if o.last_cls is not None and o.last_cls >= 0 else None
            if obs is not None and float(o.last_conf or 0) >= VOTE_MIN_CONF:   # identity evidence of this frame
                r.setdefault("votes", {})[obs] = r.setdefault("votes", {}).get(obs, 0) + 1
                r["recent"] = (r.get("recent") or [])[-(int(self.cyc["evidence_window"]) - 1):] + [obs]
            if obs is not None:
                h = _hidden(self.placement, obs)
                if o.last_conf >= (h["min_conf"] if h else 0.0):
                    r["strong"][obs] = r["strong"].get(obs, 0) + 1
            lead = o.leading()[0]
            r["candidate"] = CLASS_NAMES[lead] if lead is not None and lead >= 0 else None
            box = getattr(o, "box", None)
            box = [round(float(v), 1) for v in box] if box is not None else None
            seen_box = box                                # this frame's box as a plain list (box is reused below)
            if box is not None:                           # how far the track moved, in box sides (diagnostic only)
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                side = max(box[2] - box[0], box[3] - box[1], 1.0)
                lo, hi = r.get("c_min") or [cx, cy], r.get("c_max") or [cx, cy]
                r["c_min"], r["c_max"] = [min(lo[0], cx), min(lo[1], cy)], [max(hi[0], cx), max(hi[1], cy)]
                r["side_sum"], r["side_n"] = r.get("side_sum", 0.0) + side, r.get("side_n", 0) + 1
                r["motion"] = round(max(r["c_max"][0] - r["c_min"][0], r["c_max"][1] - r["c_min"][1]) /
                                    (r["side_sum"] / r["side_n"]), 3)
            iz = self.in_zone(box)
            if iz is not None:
                r["last_in_zone"] = iz                    # where the packet was last seen: inside the box region?
                if iz and not self.ready:
                    r["preexisting"] = True               # in the box before the box was confirmed empty
                occupied = occupied or iz
            ver = None
            if vrows and box is not None:
                best = max(((_box_iou(box, x["box"]), k) for k, x in enumerate(vrows) if k not in used), default=(0, None))
                if best[1] is not None and best[0] >= 0.3:
                    used.add(best[1])
                    ver = vrows[best[1]]
                    r.setdefault("identity", {})
                    r["identity"][ver["verification"]] = r["identity"].get(ver["verification"], 0) + 1
            self._log({"t": round(float(t), 3), "track": o.id, "class": obs, "conf": round(float(o.last_conf or 0), 4),
                       "box": box, "verification": ver and ver["verification"],
                       "reason": ver and ver.get("reason"), "shape": ver and (ver.get("shape") or {}).get("outcome")})
            if o.locked_cls is not None:
                new = CLASS_NAMES[o.locked_cls]
                if r["placed"] and new != r["cls"] and _hidden(self.placement, r["cls"]):
                    if r.get("reacquired_at") is not None and r["reacquired_at"] > (r["placed_at"] or 0):
                        self._split(r, o, trk.covisible_frames)   # another packet now continues this track
                        r["cls"], r["status"] = new, o.status
                    # else: still the same packet in view - a confirmed hidden placement keeps its identity
                else:
                    if new != r["cls"]:
                        r["placed"] = False                       # identity corrected while visible: re-evaluate
                    r["cls"] = new
            if r["cls"] is not None and o.locked_cls is not None and CLASS_NAMES[o.locked_cls] == r["cls"]:
                r["conf"] = float(getattr(o, "locked_conf", 0) or 0)
                box = getattr(o, "box", None)
                r["last_box"] = [float(v) for v in box] if box is not None else r.get("last_box")
            r["ambiguous"] = identity_decision(r, self.cyc, self.placement)
            c = r["cls"]
            ok, blocked = identity_gate(r)
            r["identity_blocked"] = blocked
            r["suppressed"] = blocked == "REJECTED" and self.reject_policy == "suppress"
            if c is not None and not r["placed"]:
                h = _hidden(self.placement, c)
                exists = not r["identity_fused"] or r["existence_max"] >= self.min_existence
                confirmed = ok and exists and (h is None or r["strong"].get(c, 0) >= h["min_frames"])
                if self.hand:                             # identity confirmed while presented: placement = leaving
                    r["confirmed"] = bool(confirmed and not r["ambiguous"])
                    if r["confirmed"]:
                        r["confirmed_at"] = r.get("confirmed_at") or t
                        r["placed_conf"] = round(float(r.get("conf") or o.last_conf or 0), 4)
                elif confirmed:
                    r["placed"], r["placed_at"] = True, t
                    r["placed_conf"] = round(float(r.get("conf") or o.last_conf or 0), 4)
            if self.hand:
                r["pstate"] = (P_UNCERTAIN if r.get("ambiguous") or r.get("identity_blocked") else
                               ID_CONFIRMED if r.get("confirmed") else
                               ID_CANDIDATE if (r["cls"] or r["candidate"]) else PRESENTED)
                r.setdefault("path", []).append([round(float(t), 3)] + (seen_box or [None] * 4))
                r["path"] = r["path"][-8:]                # last positions: where the packet went (exit direction)
        if self.hand:
            self._hand_disappearances(t, seen_now)
        for k, x in enumerate(vrows):                    # judged but never tracked (e.g. suppressed): still logged
            if k not in used:
                self._log({"t": round(float(t), 3), "track": None, "class": x.get("class"), "conf": x.get("conf"),
                           "box": x["box"], "verification": x["verification"], "reason": x.get("reason")})
        if not self.ready:                                # empty box: N stable frames without a visible packet in it
            self.clear_run = 0 if occupied else self.clear_run + 1
            if self.clear_run >= int(self.cyc["empty_frames"]):
                self.ready, self.ready_at = True, t

    # ---------------------------------------------------------------- hand_presentation workflow
    @staticmethod
    def _last_pos(r):
        """Where the track was last seen (its path is updated at the end of each observation)."""
        p = (r.get("path") or [[None] * 5])[-1][1:]
        return None if None in p else p

    @staticmethod
    def _near(a, b):
        """Same place in the image: overlapping boxes, or centres within one box side."""
        if not a or not b or None in a or None in b:
            return False
        if _box_iou(a, b) >= 0.1:
            return True
        side = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1.0)
        return abs((a[0] + a[2]) - (b[0] + b[2])) / 2 <= side and abs((a[1] + a[3]) - (b[1] + b[3])) / 2 <= side

    # A PRESENTATION = one physical packet shown in the hand. It may span several tracks (the tracker loses the packet
    # behind the hand and gives it a new id, or briefly makes a 1-frame track): every track belongs to one presentation
    # group (r["pres"] = the group's root record). Evidence is never moved between records - decisions are taken per
    # group: confirmed if any member was confirmed, placed when ALL members are gone, counted once (on the root).
    def _members(self, root):
        return [x for x in self.tracks.values() if x.get("pres") == root["id"] and not x.get("frozen")]

    def _group(self, root):
        ms = self._members(root) or [root]
        last = max(ms, key=lambda x: x["last_t"])
        conf = [x for x in ms if x.get("confirmed")]
        cls = None
        if conf:
            votes = {}
            for x in conf:
                votes[x["cls"]] = votes.get(x["cls"], 0) + max(1, sum((x.get("strong") or {}).values()))
            cls = max(votes, key=votes.get)
        return {"members": ms, "first_t": min(x["first_t"] for x in ms), "last_t": last["last_t"],
                "pos": self._last_pos(last), "confirmed": bool(conf), "cls": cls,
                "observations": sum(x["observations"] for x in ms),
                "existence": max(x.get("existence_max", 0.0) for x in ms),
                "candidate": cls or root["cls"] or root["candidate"] or last["cls"] or last["candidate"]}

    def _hand_reappearance(self, r, o, t, new_track, trk, visible_now):
        """A track seen in this frame. A track of a PLACED presentation seen again at the same place: it was only
        occluded (hand, arm) - the placement is withdrawn. Seen again elsewhere: another packet continues the tracker id
        - the placement stays, the track starts a new presentation. A NEW track where a recent presentation vanished
        (within continuation_s, same place; a placed one only with the same identity): the same packet, one
        presentation - never two packets."""
        from packet_vision.products import CLASS_NAMES
        box = [float(v) for v in getattr(o, "box", ())] or None
        obs = CLASS_NAMES[o.last_cls] if o.last_cls is not None and o.last_cls >= 0 else None
        if not new_track:
            root = self.tracks.get(r.get("pres", r["id"]))
            if root is not None and root["placed"]:
                # occluded only if it reappears at the same place AS THE SAME PACKET; the next packet is often shown at
                # the same spot and the tracker may keep the id
                if self._near(self._group(root)["pos"], box) and obs == _eff(root):
                    root.update(placed=False, placed_at=None, pstate=ID_CONFIRMED,
                                occlusions=root.get("occlusions", 0) + 1)
                    for x in self._members(root):
                        x["merged_into"] = None
                elif r is root:
                    r["reacquired_at"] = t
                    sid = self._split(r, o, trk.covisible_frames)
                    self.tracks[sid]["pres"] = sid
                    for x in self._members(r):
                        if x is not r:
                            x["pres"] = sid
                    r.update(confirmed=False, confirmed_at=None, pstate=PRESENTED, path=[], pres=r["id"])
                else:
                    r.update(pres=r["id"], merged_into=None, confirmed=False, confirmed_at=None, pstate=PRESENTED)
            return
        r["pres"] = r["id"]
        gap = float(self.cyc["continuation_s"])
        best = None
        for g in [x for x in self.tracks.values() if x.get("pres") == x["id"] and x is not r and not x.get("frozen")]:
            info = self._group(g)
            if any(m["id"] in visible_now for m in info["members"]) or not 0 < t - info["last_t"] <= gap:
                continue
            if not self._near(info["pos"], box) or (g["placed"] and _eff(g) != obs):
                continue
            if best is None or info["last_t"] > best[1]["last_t"]:
                best = (g, info)
        if best is not None:
            g = best[0]
            r["pres"], r["continues"] = g["id"], g["id"]
            if g["placed"]:
                g.update(placed=False, placed_at=None, pstate=ID_CONFIRMED)
            for x in self._members(g):
                x["merged_into"] = None

    def _hand_disappearances(self, t, seen_now):
        """Per presentation group not seen in this frame. CONFIRMED and gone for hide_after_s -> PLACED_AND_HIDDEN
        (counted once, identity kept) - unless it lasted longer than max_presentation_s (not a hand presentation: e.g.
        a fixed object of the scene the detector takes for a packet; never counted, reported). UNCONFIRMED and gone,
        with enough evidence to be a real object -> placed before identity confirmation: the cycle cannot PASS; a brief,
        weak detection that vanished is noise."""
        hide, longest = float(self.cyc["hide_after_s"]), float(self.cyc["max_presentation_s"])
        for g in [x for x in self.tracks.values() if x.get("pres") == x["id"] and not x.get("frozen")]:
            info = self._group(g)
            g["cls_group"] = info["cls"] or info["candidate"]           # the presentation's identity (for reports)
            if g["placed"] or any(m["id"] in seen_now for m in info["members"]):
                continue
            gap = t - info["last_t"]
            if info["confirmed"]:
                if gap < hide:
                    g["pstate"] = PLACING
                elif info["last_t"] - info["first_t"] > longest:
                    g.update(pstate=P_UNCERTAIN, too_long=True, cls=info["cls"])
                else:
                    g.update(placed=True, placed_at=info["last_t"], pstate=PLACED_HIDDEN, too_long=False,
                             cls=info["cls"], ambiguous=False, identity_blocked=None, unconfirmed_placement=False)
                    for m in info["members"]:
                        if m is not g:
                            m.update(merged_into=g["id"], pstate=MERGED)
            elif gap >= hide and not g.get("unconfirmed_placement") and not g.get("noise") and not g.get("too_long"):
                c = info["candidate"]
                h = _hidden(self.placement, c) if c else None
                if info["last_t"] - info["first_t"] > longest:     # visible far longer than a presentation: not one
                    g.update(pstate=P_UNCERTAIN, too_long=True, candidate=c)
                elif info["observations"] >= int(self.cyc["min_votes"]) and \
                        info["existence"] >= (h["min_conf"] if h else VOTE_MIN_CONF):
                    g.update(pstate=P_UNCERTAIN, unconfirmed_placement=True, candidate=c)
                else:
                    for m in info["members"]:
                        m["noise"] = True

    def counts(self, covisible):
        return _counts(self.tracks, self.covisible(covisible), self.min_cov, hand=self.hand)

    def verdict(self, pipe, fail_on_unexpected, labels=None, blockers=None, optional=None, final=False):
        v = cycle_verdict(self.tracks, self.covisible(pipe.tracker.covisible_frames), self.expected, self.placement,
                          self.min_cov, self.min_existence, fail_on_unexpected, labels, blockers, optional, final=final,
                          flags=self.flags())
        v["cycle_id"] = self.cycle_id
        v["detection_log"] = {"logged": len(self.detections), "dropped": self.detections_dropped}
        return v

    def freeze(self, covisible):
        """The cycle's evidence, frozen (plain data): placed / candidate tracks and every pair's co-visibility -
        what a review of the finished cycle works on (nothing of it leaks into the next cycle)."""
        import copy
        ids = sorted(self.tracks)
        cov = self.covisible(covisible)
        pairs = {f"{a}-{b}": int(cov(a, b)) for i, a in enumerate(ids) for b in ids[i + 1:]}
        return {"cycle_id": self.cycle_id, "tracks": copy.deepcopy(self.tracks), "covisible": pairs,
                "expected": dict(self.expected), "placement": dict(self.placement), "min_cov": self.min_cov,
                "min_existence": self.min_existence, "detections": list(self.detections), "flags": self.flags(),
                "detections_dropped": self.detections_dropped}


def frozen_covisible(frozen):
    pairs = frozen["covisible"]
    return lambda a, b: pairs.get(f"{min(a, b)}-{max(a, b)}", 0)


def _counts(tracks, covisible, min_cov, hand=False):
    """Per class count of counted placements. standard: the largest set pairwise seen together (one packet re-acquired
    as a new track counts once). hand_presentation: every PLACED_AND_HIDDEN presentation is one physical packet put
    into the product (re-acquisitions and tracker id changes were already merged into one presentation)."""
    from .live_engine import max_covisible_set
    by = {}
    for r in tracks.values():
        if _counted(r) and not r.get("merged_into"):
            by.setdefault(_eff(r), []).append(r["id"])
    if hand:
        return {c: len(ids) for c, ids in by.items()}
    return {c: max_covisible_set(ids, covisible, min_cov) for c, ids in by.items()}


def _short(c, labels):
    """Operator code of a class for reason codes (MISSING_P3): its recipe slot label, else the class name."""
    return str((labels or {}).get(c) or c).replace(" ", "_")


def cycle_verdict(tracks, covisible, expected, placement, min_cov, min_existence, fail_on_unexpected, labels=None,
                  blockers=None, optional=None, final=False, flags=None):
    """PASS / FAIL / UNCERTAIN of a cycle from its tracks (live engine and review use this one function).
    Per class: the largest set of COUNTED placements pairwise seen together (one packet re-acquired as a new track
    counts once). A seen but unplaced / ambiguous track of a class that is short makes the cycle UNCERTAIN, never PASS.
    final: the cycle is finished - a required packet never confirmed is then MISSING (before: NOT_SEEN).
    flags (CycleState.flags): box region configured / confirmed empty, timed out -> NG reasons BOX_NOT_CLEARED,
    TIMEOUT. result_code: OK only for PASS; everything else NG (UNCERTAIN = NG, needs review)."""
    flags = flags or {}
    hand = flags.get("workflow") == "hand_presentation"
    counts = {c: n for c, n in _counts(tracks, covisible, min_cov, hand=hand).items() if n > 0}
    unc, unver, ambiguous, not_in_box = {}, {}, {}, {}
    unconfirmed, too_long = {}, {}                            # hand_presentation: placement evidence never accepted
    for r in tracks.values():
        if r.get("rejected") or r.get("suppressed") or r.get("merged_into") or \
                (hand and (r.get("noise") or r.get("pres", r["id"]) != r["id"])):    # hand: one record per presentation
            continue
        if hand and not r["placed"] and (r.get("unconfirmed_placement") or r.get("too_long")):
            c = r.get("cls_group") or r["cls"] or r["candidate"] or "UNKNOWN"
            if r.get("unconfirmed_placement"):        # put into the product before its identity was confirmed
                unconfirmed[c] = unconfirmed.get(c, 0) + 1
            else:                                     # visible far longer than a presentation: never counted
                too_long[c] = too_long.get(c, 0) + 1
            if c in expected and (r.get("unconfirmed_placement") or counts.get(c, 0) < expected[c]):
                unc[c] = unc.get(c, 0) + 1
            continue
        if r["placed"]:
            c = _eff(r)
            if r.get("ambiguous") and c in expected and counts.get(c, 0) < expected[c]:
                ambiguous[c] = ambiguous.get(c, 0) + 1            # identity split between classes: never guessed
                unc[c] = unc.get(c, 0) + 1
            elif r.get("last_in_zone") is False and not r.get("preexisting"):
                not_in_box[c] = not_in_box.get(c, 0) + 1          # confirmed, but last seen outside the box region
            continue
        c = (r.get("cls_group") or r["cls"] or r["candidate"]) if hand else (r["cls"] or r["candidate"])
        if c not in expected or counts.get(c, 0) >= expected[c]:
            continue
        if r.get("review"):                                       # left unresolved by the operator
            unc[c] = unc.get(c, 0) + 1
        elif r.get("identity_blocked"):                           # the verifier never confirmed its identity
            unc[c] = unc.get(c, 0) + 1
        elif r["identity_fused"] and r["existence_max"] < min_existence:
            unc[c] = unc.get(c, 0) + 1                            # identity only: the detector never was sure
        elif _hidden(placement, c):
            unver[c] = expected[c] - counts.get(c, 0)             # seen, placement not confirmed
        elif r["status"] == "TENTATIVE" and r["observations"] >= 2:
            unc[c] = unc.get(c, 0) + 1
    v = evaluate_counts(expected, counts, fail_on_unexpected, labels, unc, blockers, unverifiable=unver,
                        optional=optional)
    # per expected packet: the state the operator panel shows, from these same records (one source of truth)
    opt = set(optional or {})
    states = {}
    for c, q in expected.items():
        mine = [r for r in tracks.values() if not r.get("rejected") and not r.get("merged_into")
                and not (hand and (r.get("noise") or r.get("pres", r["id"]) != r["id"]))
                and ((_eff(r) or r.get("cls_group") or r["candidate"]) if hand else (_eff(r) or r["candidate"])) == c]
        placed = [r for r in mine if _counted(r)]
        seen = [r for r in mine if not _counted(r) and not r.get("suppressed")]
        n = counts.get(c, 0)
        idn = {}
        for r in mine:
            for k, x in (r.get("identity") or {}).items():
                idn[k] = idn.get(k, 0) + x
        conf = max([float(r.get("placed_conf") or r.get("conf") or 0) for r in placed] or
                   [float(r.get("existence_max") or 0) for r in seen] or [0.0])
        if n > q:
            st, why = DUPLICATE, f"{n} separate packets confirmed (seen together), {q} required"
        elif n >= q and q > 0:
            st, why = VERIFIED, ("placement confirmed" + (
                f" - identity verified ({sum(idn.get(k, 0) for k in VERIFIED_OUTCOMES)} verified detection(s))"
                if idn else " (detector only)"))
        elif c in ambiguous:
            vs = [r.get("votes") for r in mine if r.get("ambiguous")]
            st, why = UNCERTAIN, f"identity ambiguous - per-frame evidence split {vs[0] if vs else ''}: not guessed"
        elif c in v["uncertain"] or c in v["unverifiable"]:
            blk = [r.get("identity_blocked") for r in seen if r.get("identity_blocked")]
            st = UNCERTAIN
            why = (f"identity not verified ({', '.join(sorted(set(blk)))} by the identity verifier: "
                   f"{idn.get('UNCERTAIN', 0)} uncertain, {idn.get('REJECTED', 0)} rejected detection(s))" if blk else
                   "seen, placement not confirmed (hidden after placement)" if c in v["unverifiable"] else
                   "seen, never confirmed (tentative track)")
        elif c in not_in_box and final:
            st, why = MISSING, "confirmed, but last seen OUTSIDE the box region - not placed in the box"
        elif seen:
            st, why = CANDIDATE, (f"seen in {sum(r['observations'] for r in seen)} frame(s), not confirmed yet" +
                                  (" (last seen outside the box region)" if c in not_in_box else ""))
        elif final and c in v["missing"]:
            st, why = MISSING, ("never seen" if not mine else "never confirmed")
        else:
            st, why = NOT_SEEN, ("optional - not seen" if c in opt else "not seen yet")
        states[c] = {"count": n, "required": q, "seen_unconfirmed": len(seen),
                     "state": "DUPLICATE" if n > q else "OK" if n >= q else
                              "UNCERTAIN" if c in v["uncertain"] or c in v["unverifiable"] else
                              "CONFIRMING" if seen else "WAITING",
                     "status": st, "reason": why, "confidence": round(conf, 4), "optional": c in opt,
                     "tracks": [r["id"] for r in placed], "placed_at": [r["placed_at"] for r in placed],
                     "identity": idn}
    # cycle conditions: the box was confirmed empty before counting; the cycle completed in time
    not_cleared = bool(flags.get("zone") and not flags.get("ready"))
    if not_cleared:
        v["reasons"].append("BOX NOT CLEARED: the box region never showed no packet for the required stable frames")
        v["result"] = UNCERTAIN if v["result"] == PASS else v["result"]
    if flags.get("timed_out"):
        v["reasons"].append(f"TIMEOUT: the cycle was not finished within {flags.get('timeout_s')} s")
        v["result"] = UNCERTAIN if v["result"] == PASS else v["result"]
    if unconfirmed:                                           # hand_presentation: an object went into the product
        v["reasons"].append("UNCONFIRMED PLACEMENT: " + ", ".join(f"{c} x{n}" for c, n in unconfirmed.items()) +
                            " disappeared before its identity was confirmed")
        v["result"] = UNCERTAIN if v["result"] == PASS else v["result"]
    if too_long:
        v["reasons"].append("NOT A PRESENTATION: " + ", ".join(f"{c} x{n}" for c, n in too_long.items()) +
                            " visible longer than a hand presentation - never counted")
    # packet-level guard: a PASS needs EVERY required packet individually VERIFIED (never a total count)
    if v["result"] == PASS:
        short = [c for c, x in states.items() if not x["optional"] and x["status"] != VERIFIED]
        if short:
            v["result"] = UNCERTAIN
            v["reasons"].append("NOT INDIVIDUALLY VERIFIED: " + ", ".join(short))
    codes = ([f"MISSING_{_short(c, labels)}" for c in v["missing"]] +
             [f"DUPLICATE_{_short(c, labels)}" for c in v["duplicates"]] +
             [f"AMBIGUOUS_{_short(c, labels)}" for c in ambiguous] +
             [f"UNVERIFIED_{_short(c, labels)}" for c in v["uncertain"] if c not in ambiguous] +
             [f"NOT_PLACED_{_short(c, labels)}" for c in v["unverifiable"]] +
             (["UNKNOWN_PACKET"] if v["unexpected"] else []) +
             (["BOX_NOT_CLEARED"] if not_cleared else []) +
             (["TIMEOUT"] if flags.get("timed_out") else []) + (["BLOCKED"] if v["blocked"] else []) +
             [f"UNCONFIRMED_PLACEMENT_{_short(c, labels)}" for c in unconfirmed] +
             [f"NOT_A_PRESENTATION_{_short(c, labels)}" for c in too_long])
    if v["result"] != PASS and not codes:
        codes = ["NEEDS_REVIEW"]
    v["result_code"] = "OK" if v["result"] == PASS else "NG"
    v["reason_codes"] = codes
    v["cycle_flags"] = dict(flags)
    lat = [r["placed_at"] - r["first_t"] for r in tracks.values() if _counted(r) and r["placed_at"] is not None]
    v["confirmation_latency_s"] = {"n": len(lat), "max": round(max(lat), 3) if lat else None,
                                   "mean": round(sum(lat) / len(lat), 3) if lat else None}
    pc = [float(r.get("placed_conf") or 0) for r in tracks.values() if _counted(r)]
    v["confidence_summary"] = {"min": round(min(pc), 4) if pc else None,
                               "mean": round(sum(pc) / len(pc), 4) if pc else None}
    v["packet_states"] = states
    v["placements"] = [{"track": r["id"], "class": _eff(r) or r["candidate"], "placed": r["placed"],
                        "counted": _counted(r), "placed_at": r["placed_at"],
                        "hidden_rule": bool(_hidden(placement, r["cls"])),
                        "observations": r["observations"], "last_seen": r["last_t"],
                        "conf": r.get("placed_conf") or r.get("conf"), "box": r.get("last_box"),
                        "identity": r.get("identity") or {}, "identity_blocked": r.get("identity_blocked"),
                        "votes": r.get("votes") or {}, "ambiguous": bool(r.get("ambiguous")),
                        "preexisting": bool(r.get("preexisting")),
                        "last_in_box_region": r.get("last_in_zone"), "suppressed": bool(r.get("suppressed")),
                        "motion": r.get("motion"),
                        **({"presentation_state": r.get("pstate"), "first_seen": r["first_t"],
                            "confirmed_at": r.get("confirmed_at"), "merged_into": r.get("merged_into"),
                            "continues": r.get("continues"), "occlusions": r.get("occlusions", 0),
                            "unconfirmed_placement": bool(r.get("unconfirmed_placement")),
                            "too_long": bool(r.get("too_long")),
                            "exit_path": [p for p in (r.get("path") or [])[-3:]]} if hand else {})}
                       for r in sorted(tracks.values(), key=lambda x: x["first_t"]) if not r.get("rejected")]
    return v


REVIEW_ACTIONS = ("confirm", "correct", "reject", "review")


def reviewed_verdict(frozen, decisions, allowed_classes, fail_on_unexpected, labels=None, blockers=None, optional=None):
    """The OPERATOR's result of a frozen cycle: the same counting as the live engine after applying the decisions
    {track id: {"action": confirm | correct | reject | review, "class": ...}}.
      confirm  the track is accepted with its class (a hidden packet: the operator confirms its placement)
      correct  the track is accepted with another class of THIS product (allowed_classes)
      reject   a false detection - excluded
      review   left unresolved - never counted; a short class with it stays UNCERTAIN
    Tracks without a decision keep the engine's evidence, so no decision at all = the engine's verdict."""
    import copy
    tracks = copy.deepcopy(frozen["tracks"])
    allowed = set(allowed_classes)
    for tid, d in (decisions or {}).items():
        r = tracks.get(int(tid)) if str(tid).lstrip("-").isdigit() else None
        if r is None:
            raise ValueError(f"track {tid} is not part of this cycle")
        act = (d or {}).get("action")
        if act not in REVIEW_ACTIONS:
            raise ValueError(f"unknown review action {act!r} (one of {', '.join(REVIEW_ACTIONS)})")
        if act == "reject":
            r["rejected"], r["placed"] = True, False
        elif act == "review":
            r["review"], r["placed"] = True, False
        else:
            cls = d.get("class") if act == "correct" else (r["cls"] or r["candidate"])
            if cls not in allowed:
                raise ValueError(f"{cls!r} is not a packet class of this product")
            r["cls"], r["placed"] = cls, True                       # a person's decision overrides the evidence
            r.update(cls_eff=cls, ambiguous=False, preexisting=False, last_in_zone=None)
    v = cycle_verdict(tracks, frozen_covisible(frozen), frozen["expected"], frozen["placement"], frozen["min_cov"],
                      frozen["min_existence"], fail_on_unexpected, labels, blockers, optional, final=True,
                      flags=frozen.get("flags"))
    v["cycle_id"] = frozen["cycle_id"]
    return v
