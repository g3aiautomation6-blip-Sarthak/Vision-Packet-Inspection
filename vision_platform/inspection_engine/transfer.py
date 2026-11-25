"""TransferEventProcessor: per-track placement state machine -> ONE transfer event per physical packet.

    DETECTED -> TRACKED -> IN_HAND / MOVING_TO_INVERTER -> ABOVE_INVERTER -> STABLE_ABOVE_INVERTER
             -> (identity confirmed) -> TRANSFER_CONFIRMED -> COUNTED (by the cycle)
    side exits: UNKNOWN (placed but identity unresolved), REJECTED (left the view without placement evidence)

* "Stable" = the box stayed within `jitter_margin` x the MEASURED detector jitter (centre shift / diagonal, relative
  area change) for `stable_s` seconds - not a fixed guess; the region (if configured) is context only.
* Seeing a packet in the hand is never a transfer; a packet that leaves the view while moving is REJECTED (reported,
  not counted); a stable packet whose identity never resolves is UNKNOWN (unresolved -> the cycle cannot PASS).
* Seen mode (`placement.mode: seen`): a packet counts as soon as its identity has the votes, wherever it is and whether
  it moves or not; nothing has to be still, so nothing can be "placed but unresolved" just for leaving the view.
* Hidden placement (optional, `placement.infer_hidden_placement`): a packet whose identity was CONFIRMED and that
  disappears INSIDE the view (not at the frame edge), was not just relabelled (another track on its spot within
  `relabel_window_s` of its last sighting) and is not seen again for `hidden_confirm_s` was put into a slot
  / under foam -> transfer event flagged `inferred` (classes without in-hand identity can never be inferred).
* Counts belong to physical packets (physical.py): a box on a registered spot adds evidence to that packet whatever
  its label, identities are allocated against the recipe and may be corrected until the cycle closes. A packet that is
  covered and re-appears near its place with the same identity is the same packet; two separate packets of one
  identity, both settled, with no evidence for another required packet, are a duplicate.
"""
from __future__ import annotations

from . import contracts as C
from .size_check import calibrated_frame, measure_long_side
from .physical import COUNTED, DUPLICATE, PIECE, UNCERTAIN, UNEXPECTED, PhysicalRegistry, signature
from .physical import inside as box_inside
from .tracking import center, diag, iou


class TransferEventProcessor:
    def __init__(self, cfg, identity, router, required=None):
        p = cfg["placement"]
        self.region = p["region"]
        self.seen = p.get("mode") == "seen"
        self.stable_s = p["stable_s"]
        jm = p["measured_jitter"]
        self.max_shift = p["stable_shift_frac"] if p["stable_shift_frac"] is not None else p["jitter_margin"] * jm["shift_frac_p95"]
        self.max_size = p["stable_size_frac"] if p["stable_size_frac"] is not None else p["jitter_margin"] * jm["size_frac_p95"]
        self.unresolved_s, self.reassoc_s, self.reassoc_d = p["unresolved_after_s"], p["reassociate_s"], p["reassociate_dist_frac"]
        self.infer_hidden = bool(p.get("infer_hidden_placement", False))
        self.hidden_s, self.edge_frac = p.get("hidden_confirm_s", 2.0), p.get("edge_margin_frac", 0.04)
        self.relabel_s = p.get("relabel_window_s", 0.5)    # another label on the spot this soon = same object
        self.pending_hidden = []           # [(track, identity, lost_t)] waiting for hidden_confirm_s
        self._pending_resolved = []
        self._uncertain, self._announced, self._reported_track = set(), {}, {}
        self.identity, self.router = identity, router
        self.registry = PhysicalRegistry(cfg, required or {})
        self.min_votes = cfg["identity"]["min_votes"]
        self.size_checks = cfg.get("size_checks") or {}
        self.part_lengths = {}             # this frame's length of parts recognised by colour and shape
        # a still box is a possible packet only with this confidence for this many frames: faint boxes are noise
        self.unknown_min_conf, self.unknown_min_frames = p.get("unknown_min_conf", 0.0), p.get("unknown_min_frames", 1)

    def reset(self):
        self.registry.reset()
        self.pending_hidden, self._pending_resolved, self._uncertain, self._announced = [], [], set(), {}
        self._reported_track = {}

    def _near_edge(self, box, frame_wh):
        w, h = frame_wh
        m = self.edge_frac
        return box[0] <= m * w or box[1] <= m * h or box[2] >= (1 - m) * w or box[3] >= (1 - m) * h

    # ---------------------------------------------------------------- geometry
    def in_region(self, box, frame_wh):
        if not self.region:
            return True
        w, h = frame_wh
        cx, cy = center(box)
        x1, y1, x2, y2 = self.region
        return x1 * w <= cx <= x2 * w and y1 * h <= cy <= y2 * h

    def stable(self, track, t):
        """Still for stable_s (a part with a size check: its own still_s): every box of that time within the jitter
        bounds of the newest one."""
        hist = track.history
        stable_s = self.size_checks.get(hist[-1][2], {}).get("still_s", self.stable_s)
        if t - hist[0][0] < stable_s:
            return False
        ref = hist[-1][1]
        d, ra = max(diag(ref), 1.0), max((ref[2] - ref[0]) * (ref[3] - ref[1]), 1.0)
        rc = center(ref)
        window = [h for h in hist if t - h[0] <= stable_s]
        if len(window) < 2 or window[-1][0] - window[0][0] < 0.5 * stable_s:
            return False                                   # too few observations to call it still
        for _, b, _, _ in window:
            c = center(b)
            if ((c[0] - rc[0]) ** 2 + (c[1] - rc[1]) ** 2) ** 0.5 > self.max_shift * d:
                return False
            if abs((b[2] - b[0]) * (b[3] - b[1]) - ra) > self.max_size * ra:
                return False
        return True

    # ---------------------------------------------------------------- per frame
    def on_frame(self, matched, created, lost, t, frame_wh, crop_for=None):
        """-> list of (event_type, data). crop_for(box) -> BGR crop."""
        out = []
        reg = self.registry
        reg.begin_frame()
        placed_now = {}                                    # pid -> box where it LIES STILL in this frame
        for tr in created:
            tr.meta["transfer"] = {"state": C.DETECTED, "region_since": None, "transferred": False, "unknown": False,
                                   "pid": None}
            out.append(("packet.detected", {"track_id": tr.track_id, "class_name": tr.history[0][2],
                                            "conf": round(tr.history[0][3], 3)}))
        if self.seen:                                      # known before any new track asks "is that packet out of view?"
            for tr, _ in matched:
                e = reg.get(tr.meta["transfer"]["pid"])
                if e is not None:
                    e.seen_now = True
        still = []
        for tr, ident, lt in self.pending_hidden:          # hidden-placement candidates
            if any(d.class_name == ident and d.conf >= self.router.min_conf for _, d in matched):
                tr.meta["transfer"]["state"] = C.REJECTED      # the packet is visible again: not hidden in the box
                out.append(("packet.rejected", {"track_id": tr.track_id, "candidate": ident,
                                                "reason": "lost, then seen again - not a hidden placement"}))
            elif t - lt >= self.hidden_s:
                st = tr.meta["transfer"]
                st["state"], st["transferred"] = C.TRANSFER_CONFIRMED, True
                self._register(tr, t, inferred="hidden placement: identity confirmed, disappeared inside the box area")
            else:
                still.append((tr, ident, lt))
        self.pending_hidden = still
        for tr, det in matched:
            st = tr.meta["transfer"]
            if det.class_name in self.part_lengths:        # the frames that show the part still also give its length
                st.setdefault("lengths", []).append((t, self.part_lengths[det.class_name]))
                del st["lengths"][:-60]
            inside = self.in_region(tr.box, frame_wh)
            placed = inside and self.stable(tr, t)
            counts_here = placed or (self.seen and inside)
            sig_fn = (lambda b=det.box: signature(crop_for(b))) if crop_for else None
            spot = reg.find_spot(det.box, t, sig_fn) if inside else None
            covered = [e for e in reg.entries if e.box is not None and e.total > 0 and box_inside(e.box, det.box) >= 0.6]
            if len(covered) >= 2:
                # one box around TWO OR MORE registered packets (YOLO boxed the P1 and P2 bags lying side by side as
                # one 'P1' - 2026-11-19 f063a253): evidence for none of them - no vote, no link, no outline change
                continue
            prev = st["state"]
            if not inside:
                st["state"], st["region_since"] = C.IN_HAND, None
            elif placed or spot is not None:
                st["state"] = C.STABLE_ABOVE_INVERTER
            else:
                st["region_since"] = st["region_since"] or t
                st["state"] = C.MOVING_TO_INVERTER if prev in (C.IN_HAND, C.MOVING_TO_INVERTER) else C.ABOVE_INVERTER
            if len(tr.history) >= 2 and st["state"] == C.DETECTED:
                st["state"] = C.TRACKED
            # a box on a registered spot is that packet lying there, whichever track or label it comes with
            on_place = counts_here or spot is not None
            vote = self.router.vote(det, on_place, t, (lambda b=det.box: crop_for(b)) if crop_for else None)
            self.identity.add_vote(tr, vote)
            status, ident = self.identity.state(tr)
            if status == "CONFIRMED" and not st.get("identity_emitted"):
                st["identity_emitted"] = True
                out.append(("packet.identity_confirmed", {"track_id": tr.track_id, "identity": ident,
                                                          "context": vote["context"]}))
            linked = reg.get(st["pid"]) if st.get("pid") else None
            if spot is None and linked is not None and counts_here:
                spot = linked                              # the same track settled elsewhere: the packet was moved
            if (spot is not None and placed and spot.pid in placed_now and spot.primary in reg.lookalike
                    and det.class_name in reg.lookalike and reg.far_apart(placed_now[spot.pid], det.box)):
                # only between look-alike connector bags (P2 / P3 - 21a75c7a); never for other packets lying close
                # together (406769c0: a P1 bag next to the P4 bag)
                # that packet is visible somewhere else in this very frame: this box is ANOTHER packet
                if st.get("pid") == spot.pid:
                    st["pid"], st["transferred"] = None, False
                    # its earlier votes belong to THAT packet (a track that jumped from one bag to another,
                    # 3b0f8ab4): this box starts from fresh evidence of its own
                    ev = self.identity.evidence(tr)
                    ev["votes"], ev["confirmed"] = [], None
                    st.pop("identity_emitted", None)
                spot, linked = None, None
            if spot is not None:
                self._link(tr, spot, det, vote, t, sig_fn, out)
                if placed:
                    placed_now.setdefault(spot.pid, det.box)
                if placed:
                    self._measure(spot, det, t, frame_wh, crop_for)
            elif linked is not None:
                linked.last_seen, linked.seen_now = t, True  # carried again: same packet, no evidence while moving
            elif counts_here:
                votes = [v for v in self.identity.evidence(tr)["votes"] if v["accepted"] and v["identity"]]
                if len(votes) >= self.min_votes:
                    self._register(tr, t, sig_fn=sig_fn)
                    if placed and st.get("pid"):
                        placed_now.setdefault(st["pid"], det.box)
                elif not st["unknown"]:
                    st.setdefault("stable_since", t)
                    if t - st["stable_since"] >= self.unresolved_s and self._may_be_packet(tr):
                        pc = self._piece_candidate(tr)
                        if pc:
                            self._register_piece(tr, t, pc, sig_fn)
                            continue
                        st["unknown"], st["state"] = True, C.UNKNOWN
                        out.append(("packet.unknown", {"track_id": tr.track_id, "candidate": ident,
                                                       "reason": f"stable above the inverter, identity {status}",
                                                       "identity": self.identity.summary(tr)}))
            else:
                st.pop("stable_since", None)
        for tr in lost:
            st = tr.meta.get("transfer") or {}
            if st.get("transferred") or st.get("unknown"):
                continue                                  # counted / already reported unresolved
            if st.get("state") == C.STABLE_ABOVE_INVERTER and self._may_be_packet(tr):
                pc = self._piece_candidate(tr)
                if pc:
                    self._register_piece(tr, t, pc)
                    continue
                st["unknown"], st["state"] = True, C.UNKNOWN
                out.append(("packet.unknown", {"track_id": tr.track_id, "candidate": self.identity.state(tr)[1],
                                               "reason": "placed, then hidden before its identity was confirmed",
                                               "identity": self.identity.summary(tr)}))
            elif (self.infer_hidden and self.identity.state(tr)[0] == "CONFIRMED" and self.in_region(tr.box, frame_wh)
                  and not self._near_edge(tr.box, frame_wh) and not self._relabelled(tr, matched)):
                st["state"] = C.ABOVE_INVERTER
                self.pending_hidden.append((tr, self.identity.state(tr)[1], t))
            else:
                st["state"] = C.REJECTED
                out.append(("packet.rejected", {"track_id": tr.track_id, "last_state": st.get("state"),
                                                "candidate": self.identity.state(tr)[1],
                                                "reason": "left the view without placement confirmation"}))
        reg.update_vacancy([d.box for _, d in matched], t, crop_for)
        self._publish(t, out)
        return out

    def _measure(self, e, det, t, frame_wh, crop_for):
        """Physical length of a still packet whose class has a size check (every analysed frame)."""
        if crop_for is None or e.primary not in self.size_checks or not calibrated_frame(frame_wh, self.size_checks[e.primary]):
            return
        check = self.size_checks[e.primary]
        if check.get("detect_by_color"):                   # only from a frame with the part alone and clearly visible
            if e.primary in self.part_lengths:
                e.sizes.append(self.part_lengths[e.primary])
                del e.sizes[:-120]
            return
        x1, y1, x2, y2 = det.box                           # margin: a tight box must not cut the part's ends off
        mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
        box = (max(0, x1 - mx), max(0, y1 - my), min(frame_wh[0], x2 + mx), min(frame_wh[1], y2 + my))
        px = measure_long_side(crop_for(box), self.size_checks[e.primary]["color_hsv"])
        if px is not None:
            e.sizes.append(px / frame_wh[1])

    def size_pending(self, t):
        """A part with a size check still in view but not measured yet: its verdict is not known, wait for it."""
        from .size_check import MIN_MEASUREMENTS
        return any(a["identity"] in self.size_checks and len(self.registry.get(pid).sizes) < MIN_MEASUREMENTS
                   and t - self.registry.get(pid).last_seen <= 1.0 for pid, a in self.registry.last.items())

    def part_too_long(self, pid):
        """This packet already measures above its limit (colours its box red on the video)."""
        from .size_check import verdict
        e = self.registry.get(pid) if pid else None
        check = self.size_checks.get(e.primary) if e else None
        return bool(check and verdict(e.sizes, check)["ok"] is False)

    def size_results(self):
        """{class: verdict} of the packets counted with a size check."""
        from .size_check import verdict
        return {a["identity"]: verdict(self.registry.get(pid).sizes, self.size_checks[a["identity"]])
                for pid, a in self.registry.last.items()
                if a["status"] == COUNTED and a["identity"] in self.size_checks}

    def _piece_candidate(self, tr):
        """A still box whose identity never got enough confident votes: one more low-confidence piece / bag of a
        multi-piece packet? Only when (1) the detector's own label on it is mostly that class (any confidence it
        reports), (2) the look-alike classifier confirms it is NOT a look-alike, (3) it has no accepted vote for a
        required packet that is still missing. -> class or None. Never without the classifier (no second opinion)."""
        from collections import Counter
        reg = self.registry
        if not (reg.multi_piece or reg.other_class) or not reg.has_spec:
            return None
        labels = Counter(h[2] for h in tr.history)
        total = sum(labels.values())
        if total < reg.guard_min_calls:
            return None
        c, n = labels.most_common(1)[0]
        probe = type("Probe", (), {})()                   # the classifier's answers on this track, judged like an entry
        probe.spec = Counter()
        for v in self.identity.evidence(tr)["votes"]:
            s = v.get("specialist")
            if s and s.get("status") and s["status"] != "ABSTAIN":
                probe.spec[s.get("identity") or s["status"]] += 1
        ignore = set()
        if (c in reg.multi_piece or c == reg.other_class) and n / total >= reg.guard_other_share:
            if not reg._piece_confirmed(probe):
                return None
        elif (reg.other_class and sum(labels[x] for x in reg.lookalike) / total >= reg.guard_other_share
              and reg._strong_piece(probe)):
            # read as P2 / P3, FIRMLY "not a look-alike" by the classifier: the configured other class (P1)
            c, ignore = reg.other_class, reg.lookalike
        else:
            return None
        counted = Counter(a["identity"] for a in reg.last.values() if a["status"] == COUNTED)
        for v in self.identity.evidence(tr)["votes"]:
            x = v.get("identity")
            if (v["accepted"] and x and x != c and x not in ignore and x in reg.required
                    and counted[x] < reg.required[x]):
                return None                               # it may be that missing packet: stays unresolved
        return c

    def _register_piece(self, tr, t, c, sig_fn=None):
        """A piece candidate becomes a registry entry that can only JOIN a counted packet (physical.py)."""
        st = tr.meta["transfer"]
        e = self.registry.create(tr.box, t, tr.track_id, sig_fn() if sig_fn else None)
        e.piece_class = c
        for v in self.identity.evidence(tr)["votes"]:
            if v["accepted"] and v["identity"]:
                e.add(v["identity"], v["conf"])
            e.add_specialist(v.get("specialist"))
        st["pid"], st["transferred"], st["state"] = e.pid, True, C.TRANSFER_CONFIRMED
        st.pop("stable_since", None)

    def _may_be_packet(self, tr):
        return sum(h[3] >= self.unknown_min_conf for h in tr.history) >= self.unknown_min_frames

    def _link(self, tr, e, det, vote, t, sig_fn, out):
        st = tr.meta["transfer"]
        self.registry.touch(e, det.box, t, tr.track_id, sig_fn)
        e.add_specialist(vote.get("specialist"))
        if vote["accepted"] and vote["identity"]:
            e.add(vote["identity"], det.conf)
        st["pid"], st["transferred"] = e.pid, True
        st.pop("stable_since", None)
        if st["unknown"]:
            st["unknown"] = False
            out.append(("packet.unknown_resolved", {"track_id": tr.track_id, "identity": e.primary}))

    def _register(self, tr, t, sig_fn=None, inferred=None):
        """First count of a track: joins a packet it is the continuation of, else a new physical packet. Its earlier
        votes (including those from the hand) are evidence at half weight."""
        st = tr.meta["transfer"]
        votes = [v for v in self.identity.evidence(tr)["votes"] if v["accepted"] and v["identity"]]
        top = max(set(v["identity"] for v in votes), key=lambda c: sum(v["identity"] == c for v in votes)) if votes else None
        e = self.registry.recent_same(top, tr.box, t) if top else None
        if e is None:
            e = self.registry.create(tr.box, t, tr.track_id, sig_fn() if sig_fn else None, inferred)
        else:
            self.registry.touch(e, tr.box, t, tr.track_id, sig_fn)
        for v in votes:
            e.add(v["identity"], v["conf"], 1.0 if v["context"] == "above_inverter" else 0.5)
        for v in self.identity.evidence(tr)["votes"]:      # the classifier's answers on this track so far
            e.add_specialist(v.get("specialist"))
        check = self.size_checks.get(e.primary)
        if check:                                          # counted and judged at the same moment
            still_s = check.get("still_s", self.stable_s)
            e.sizes.extend(x for lt, x in st.get("lengths", []) if t - lt <= still_s)
        st["pid"], st["transferred"], st["state"] = e.pid, True, C.TRANSFER_CONFIRMED
        st.pop("stable_since", None)
        if st["unknown"]:
            st["unknown"] = False
            self._pending_resolved.append({"track_id": tr.track_id, "identity": top})

    def _publish(self, t, out):
        """Allocation -> events for what changed, plus the allocation itself for the cycle (only when it changed)."""
        reg = self.registry
        for r in self._pending_resolved:
            out.append(("packet.unknown_resolved", r))
        self._pending_resolved = []
        alloc = reg.allocate(t)
        for pid, a in alloc.items():                       # split evidence that does not resolve: reported once
            e = reg.get(pid)
            if a["status"] == UNCERTAIN and t - e.first_t >= self.unresolved_s and pid not in self._uncertain:
                self._uncertain.add(pid)
                self._reported_track[pid] = e.tracks[-1] if e.tracks else None
                out.append(("packet.unknown", {"track_id": e.tracks[-1] if e.tracks else None, "candidate": a["identity"],
                                               "physical_id": pid,
                                               "reason": a.get("reason") or "evidence split between required packets",
                                               "identity": e.evidence()}))
            elif a["status"] != UNCERTAIN and pid in self._uncertain:
                self._uncertain.discard(pid)
                # seen mode: the packet may have a newer track by now, the report goes by the one it was raised under
                track = self._reported_track.pop(pid, None) if self.seen else (e.tracks[-1] if e.tracks else None)
                out.append(("packet.unknown_resolved", {"track_id": track, "identity": a["identity"]}))
        if alloc == reg.last:
            return
        for pid, a in alloc.items():
            old = reg.last.get(pid)
            e = reg.get(pid)
            data = {"track_id": e.tracks[-1] if e.tracks else None, "physical_id": pid, "identity": a["identity"],
                    "box": [round(v, 1) for v in e.box] if e.box else None, "evidence": e.evidence()}
            if a["status"] in (COUNTED, DUPLICATE, UNEXPECTED):
                said = self._announced.get(pid)
                if said is None:
                    if e.inferred:
                        data["inferred"] = e.inferred
                    out.append(("packet.transfer_confirmed", {**data, "identity_evidence": e.evidence()}))
                elif said != a["identity"]:
                    out.append(("packet.identity_corrected", {**data, "from": said}))
                self._announced[pid] = a["identity"]
            if a["status"] == PIECE and (old is None or old["status"] != PIECE):
                out.append(("packet.piece_joined", {**data, "piece_of": a["piece_of"]}))
            if a["status"] == DUPLICATE and (old is None or old["status"] != DUPLICATE):
                out.append(("packet.duplicate_detected", {"identity": a["identity"], "track_id": data["track_id"], "physical_id": pid}))
            if a["status"] == UNEXPECTED and (old is None or old["status"] != UNEXPECTED):
                out.append(("packet.unexpected", {"identity": a["identity"], "track_id": data["track_id"], "physical_id": pid}))
        reg.last = alloc
        out.append(("cycle.allocation", alloc))

    def _relabelled(self, tr, matched):
        """Another track covered this track's last box right when it was last seen (within relabel_window_s): the
        detector only changed the label of the same object (test-1: P3 in the hand read as P1) - nothing vanished."""
        lb, last = tr.box, tr.history[-1][0]
        c = center(lb)
        for other, _ in matched:
            if other is tr:
                continue
            for ht, b, _, _ in other.history:
                if last - self.relabel_s <= ht <= last + self.relabel_s and (
                        iou(lb, b) >= 0.2 or (b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3])):
                    return True
        return False
