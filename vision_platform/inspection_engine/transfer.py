"""TransferEventProcessor: per-track placement state machine -> ONE transfer event per physical packet.

    DETECTED -> TRACKED -> IN_HAND / MOVING_TO_INVERTER -> ABOVE_INVERTER -> STABLE_ABOVE_INVERTER
             -> (identity confirmed) -> TRANSFER_CONFIRMED -> COUNTED (by the cycle)
    side exits: UNKNOWN (placed but identity unresolved), REJECTED (left the view without placement evidence)

* "Stable" = the box stayed within `jitter_margin` x the MEASURED detector jitter (centre shift / diagonal, relative
  area change) for `stable_s` seconds - not a fixed guess; the region (if configured) is context only.
* Seeing a packet in the hand is never a transfer; a packet that leaves the view while moving is REJECTED (reported,
  not counted); a stable packet whose identity never resolves is UNKNOWN (unresolved -> the cycle cannot PASS).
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
from .physical import COUNTED, DUPLICATE, UNCERTAIN, UNEXPECTED, PhysicalRegistry, signature
from .tracking import center, diag, iou


class TransferEventProcessor:
    def __init__(self, cfg, identity, router, required=None):
        p = cfg["placement"]
        self.region = p["region"]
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
        self._uncertain, self._announced = set(), {}
        self.identity, self.router = identity, router
        self.registry = PhysicalRegistry(cfg, required or {})
        self.min_votes = cfg["identity"]["min_votes"]
        self.unknown_min_conf = p.get("unknown_min_conf", 0.0)  # a still box never above this is noise, not a packet

    def reset(self):
        self.registry.reset()
        self.pending_hidden, self._pending_resolved, self._uncertain, self._announced = [], [], set(), {}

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
        """Still for stable_s: every box of the last stable_s seconds within the jitter bounds of the newest one."""
        hist = track.history
        if t - hist[0][0] < self.stable_s:
            return False
        ref = hist[-1][1]
        d, ra = max(diag(ref), 1.0), max((ref[2] - ref[0]) * (ref[3] - ref[1]), 1.0)
        rc = center(ref)
        window = [h for h in hist if t - h[0] <= self.stable_s]
        if len(window) < 2 or window[-1][0] - window[0][0] < 0.5 * self.stable_s:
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
        for tr in created:
            tr.meta["transfer"] = {"state": C.DETECTED, "region_since": None, "transferred": False, "unknown": False,
                                   "pid": None}
            out.append(("packet.detected", {"track_id": tr.track_id, "class_name": tr.history[0][2],
                                            "conf": round(tr.history[0][3], 3)}))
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
            inside = self.in_region(tr.box, frame_wh)
            placed = inside and self.stable(tr, t)
            sig_fn = (lambda b=det.box: signature(crop_for(b))) if crop_for else None
            spot = reg.find_spot(det.box, t, sig_fn) if inside else None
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
            on_place = placed or spot is not None
            vote = self.router.vote(det, on_place, t, (lambda b=det.box: crop_for(b)) if crop_for else None)
            self.identity.add_vote(tr, vote)
            status, ident = self.identity.state(tr)
            if status == "CONFIRMED" and not st.get("identity_emitted"):
                st["identity_emitted"] = True
                out.append(("packet.identity_confirmed", {"track_id": tr.track_id, "identity": ident,
                                                          "context": vote["context"]}))
            linked = reg.get(st["pid"]) if st.get("pid") else None
            if spot is None and linked is not None and placed:
                spot = linked                              # the same track settled elsewhere: the packet was moved
            if spot is not None:
                self._link(tr, spot, det, vote, t, sig_fn, out)
            elif linked is not None:
                linked.last_seen, linked.seen_now = t, True  # carried again: same packet, no evidence while moving
            elif placed:
                votes = [v for v in self.identity.evidence(tr)["votes"] if v["accepted"] and v["identity"]]
                if len(votes) >= self.min_votes:
                    self._register(tr, t, sig_fn=sig_fn)
                elif not st["unknown"]:
                    st.setdefault("stable_since", t)
                    if t - st["stable_since"] >= self.unresolved_s and self._may_be_packet(tr):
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
        self._publish(t, out)
        return out

    def _may_be_packet(self, tr):
        return max(h[3] for h in tr.history) >= self.unknown_min_conf

    def _link(self, tr, e, det, vote, t, sig_fn, out):
        st = tr.meta["transfer"]
        self.registry.touch(e, det.box, t, tr.track_id, sig_fn)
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
                out.append(("packet.unknown", {"track_id": e.tracks[-1] if e.tracks else None, "candidate": a["identity"],
                                               "physical_id": pid, "reason": "evidence split between required packets",
                                               "identity": e.evidence()}))
            elif a["status"] != UNCERTAIN and pid in self._uncertain:
                self._uncertain.discard(pid)
                out.append(("packet.unknown_resolved", {"track_id": e.tracks[-1] if e.tracks else None,
                                                        "identity": a["identity"]}))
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
