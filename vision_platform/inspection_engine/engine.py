"""InspectionEngine (InspectionController): wires the services for ONE product variant.

    frame -> DetectionService -> TrackingService -> TransferEventProcessor (RecognitionRouter + PacketIdentityService)
          -> CycleManager -> ValidationEngine -> CycleStore / events

`process_detections(dets, t)` is the deterministic core (unit-testable with synthetic detections);
`process_frame(frame, t)` adds the detector. Thread-safe: one lock around every state change.
"""
from __future__ import annotations

import threading
import time
import uuid

from . import contracts as C
from .config import prefix_of
from .cycle import CycleManager
from .identity import PacketIdentityService
from .router import RecognitionRouter
from .size_check import find_part
from .store import CycleStore
from .tracking import TrackingService, iou
from .transfer import TransferEventProcessor
from .validation import mandatory


class InspectionEngine:
    def __init__(self, cfg, product_id, variant_id, recipe, store_root, detector=None, classifier=None, geometry=None,
                 auto_complete_s=3.0):
        self.cfg = cfg
        self.product_id, self.variant_id = product_id, variant_id
        self.recipe = recipe
        self.detector = detector
        self.store = CycleStore(store_root)
        self.identity = PacketIdentityService(cfg)
        self.tracking = TrackingService(cfg, self._compatible)
        self.router = RecognitionRouter(cfg, recipe.get("min_confidence"), classifier, geometry)
        self.transfer = TransferEventProcessor(cfg, self.identity, self.router, recipe["required"])
        self.cycle = CycleManager(cfg, product_id, variant_id, recipe)
        self.auto_complete_s = auto_complete_s
        self.cycle_time_s = 0.0                   # operator's cycle time limit (0 = none); taken by each new cycle
        self.trace = None                        # callable -> {"model", "source"} saved with each finished cycle
        self.running = False
        self.listeners = []                       # callables(event_dict) - e.g. the live session
        self.recent = []                          # last events for the UI
        self._seq = 0
        self._last_count_t = None
        self._pid_events = {}
        self._lock = threading.RLock()
        self.frame_wh = (1920, 1080)
        self.last_dets = []
        self.last_frame = None
        self._best_view = None                    # data log: (score, frame, frame_wh, in-view boxes) of this cycle
        self._recover()

    def _compatible(self, track, det):
        """A track with a CONFIRMED identity does not take a confident detection of another class (a new packet
        moving past a just-hidden one must not be absorbed by its track)."""
        ident = (track.meta.get("identity") or {}).get("confirmed")
        return not ident or det.class_name == ident or det.conf < self.router.min_conf

    # ================================================================ events
    def _emit(self, etype, t, data=None):
        ev = C.Event(uuid.uuid4().hex, etype, (self.cycle.state or {}).get("cycle_id"), t,
                     time.strftime("%Y-%m-%dT%H:%M:%S"), self._next_seq(), data or {}).to_dict()
        if self.store.append_event(ev):
            self.recent = (self.recent + [ev])[-50:]
            for fn in list(self.listeners):
                try:
                    fn(ev)
                except Exception:  # noqa: BLE001 - a UI listener never breaks inspection
                    pass
        return ev

    def _sizes(self):
        """Size-check verdicts with the part's name, for the validation and the page."""
        return {c: {**r, "label": (self.cfg.get("size_checks") or {}).get(c, {}).get("label", prefix_of(c))}
                for c, r in self.transfer.size_results().items()}

    def _next_seq(self):
        self._seq += 1
        return self._seq

    def _checkpoint(self):
        if self.cycle.state is not None and self.cycle.state["status"] == C.CYCLE_IN_PROGRESS:
            self.store.checkpoint(self.product_id, self.variant_id, self.cycle.state)

    def _recover(self):
        """An in-progress cycle survives a backend restart: it is restored (flagged `recovered`, which the validation
        reports - packets handled while the engine was down are unknown) and the operator decides how to continue."""
        st = self.store.load_checkpoint(self.product_id, self.variant_id)
        if st and st.get("status") == C.CYCLE_IN_PROGRESS:
            st["recovered"] = True
            st["started_t"] = 0.0
            self.cycle.state = st
            self.cycle.box_state = C.BOX_PRESENT
            for c, n in st.get("counts", {}).items():      # counted before the restart: positions are unknown
                for _ in range(n):
                    self.transfer.registry.seed(c)
            self.transfer.registry.last = self.transfer.registry.allocate(0.0)

    # ================================================================ controls
    def start(self, t=None):
        t = time.monotonic() if t is None else t
        with self._lock:
            if self.cycle.state is None or (not self.cycle.in_progress and self.cycle.can_start_next()[0]):
                self._new_cycle(t)
            self.running = True
            self._emit("inspection.started", t)
            return self.snapshot()

    def stop(self, t=None):
        t = time.monotonic() if t is None else t
        with self._lock:
            self.running = False
            self._emit("inspection.stopped", t)
            self._checkpoint()
            return self.snapshot()

    def _new_cycle(self, t):
        self.tracking.reset()
        self.transfer.reset()
        self._last_count_t = None
        self._pid_events = {}
        self._best_view = None
        self.cycle.new_cycle(t)
        self.cycle.state["time_limit_s"] = self.cycle_time_s or None
        self._emit("cycle.started", t, {"required": self.cycle.state["required"],
                                        "time_limit_s": self.cycle.state["time_limit_s"]})
        self._checkpoint()

    def finish(self, t=None, by="operator"):
        t = time.monotonic() if t is None else t
        with self._lock:
            if not self.cycle.in_progress:
                raise ValueError("no cycle in progress")
            return self._close(t, by)

    def check_time_limit(self, t=None):
        """The operator's cycle time limit: when it runs out and a required packet is still missing, the cycle closes
        (FAIL - cycle time exceeded). All counted at the deadline -> the normal auto-complete closes it (a short grace
        for it; past that the cycle closes anyway, e.g. an identity that never resolves)."""
        t = time.monotonic() if t is None else t
        with self._lock:
            s = self.cycle.state
            if not (self.running and self.cycle.in_progress) or s.get("recovered") or not s.get("time_limit_s"):
                return False
            over = t - s["started_t"] - s["time_limit_s"]
            if over < 0 or (self.cycle.all_required_counted() and over < self._close_after() + 2.0):
                return False
            self._close(t, f"time limit {s['time_limit_s']:g} s")
            return True

    def _close(self, t, by):
        s = self.cycle.state
        s["last_count_s"] = (None if self._last_count_t is None or s.get("recovered")
                             else round(self._last_count_t - s["started_t"], 2))
        self.cycle.state["sizes"] = self._sizes()
        if self.trace:
            self.cycle.state.update(self.trace())
        v = self.cycle.close(t, by)
        self._snapshot_evidence()
        self.cycle.state["events"] = self.store.events(cycle_id=self.cycle.state["cycle_id"])
        self.store.save_cycle(self.cycle.state)
        self.store.clear_checkpoint(self.product_id, self.variant_id)
        self._emit("cycle.completed", t, {"result": v["result"], "reason": v["reason"]})
        self._emit({C.PASS: "cycle.pass", C.TRIAL_PASS: "cycle.trial_pass"}.get(v["result"], "cycle.fail"), t,
                   {"reason": v["reason"]})
        return self.snapshot()

    def _keep_best_view(self):
        """Data log: the ONE frame of the cycle that shows it best - the most placed packets visible at once, nothing
        being carried (a still scene); the latest such frame wins a tie. Not the frame of the closing moment (by then
        a hand may be over the box, or the box already taken away)."""
        if self.last_frame is None:
            return
        reg = self.transfer.registry
        placed = sum(1 for e in reg.entries if e.seen_now and e.box is not None and e.pid in reg.last)
        if not placed:
            return
        moving = sum(1 for tr in self.tracking.active()
                     if (tr.meta.get("transfer") or {}).get("state") in (C.IN_HAND, C.MOVING_TO_INVERTER, C.ABOVE_INVERTER))
        score = (placed, -moving)
        if self._best_view is None or score >= self._best_view[0]:
            from .datalog import evidence
            seen = [b for b in evidence(reg, self.tracking) if b["status"] == "seen"]
            self._best_view = (score, self.last_frame, list(self.frame_wh), seen)

    def _snapshot_evidence(self):
        """Data log: the cycle's best still view (see _keep_best_view) + every packet box with its FINAL status."""
        from . import datalog
        s = self.cycle.state
        try:
            if self._best_view is not None:
                _, frame, wh, seen = self._best_view
            else:
                frame, seen = self.last_frame, None
                wh = [frame.shape[1], frame.shape[0]] if frame is not None else list(self.frame_wh)
            boxes = datalog.evidence(self.transfer.registry, self.tracking)
            if seen is not None:                          # tracks in view belong to the frame shown
                boxes = [b for b in boxes if b["status"] != "seen"] + seen
            day = (s.get("completed_at") or s["started_at"])[:10]
            s["snapshot"] = {"image": datalog.save_frame(self.store.root, day, s["cycle_id"], frame),
                             "frame_wh": wh, "boxes": boxes, "at": s.get("completed_at"),
                             "view": "best still view" if self._best_view is not None else "decision frame"}
        except Exception as e:  # noqa: BLE001 - evidence only, never blocks the result
            s["snapshot"] = {"error": repr(e)[:200]}

    def confirm_box_cleared(self, t=None, view_available=True):
        """view_available=False: no frames arrive (test video ended / camera stopped) - the camera cannot observe the
        area, so the operator's confirmation alone clears it (recorded as such)."""
        t = time.monotonic() if t is None else t
        with self._lock:
            before = self.cycle.box_state
            if not view_available and self.cycle.state is not None and self.cycle.state["status"] == C.CYCLE_COMPLETED:
                self.cycle.box_state = C.BOX_EMPTY
                self.cycle.state["box_cleared_note"] = "operator confirmation without camera view (source not running)"
            st = self.cycle.confirm_box_cleared()
            if st == C.READY_FOR_NEXT_CYCLE and before != st:
                self._box_cleared(t)
            return self.snapshot()

    def _box_cleared(self, t):
        """Box clearance is part of the cycle record (saved again with the time it was confirmed)."""
        self.cycle.state["box_cleared_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.cycle.state["box_cleared_by"] = "operator" if self.cycle.operator_confirmed else "camera"
        self.store.save_cycle(self.cycle.state)
        self._emit("inspection.ready_for_next_cycle", t)

    def next_cycle(self, t=None):
        t = time.monotonic() if t is None else t
        with self._lock:
            ok, why = self.cycle.can_start_next()
            if not ok:
                raise ValueError(f"next cycle refused: {why}")
            self._new_cycle(t)
            return self.snapshot()

    def reset(self, t=None, user="", reason=""):
        """Authorized recovery: an unfinished cycle is closed as FAIL ('reset by <user>: <reason>', kept in history),
        then a new cycle starts. Never deletes history."""
        t = time.monotonic() if t is None else t
        if not str(reason).strip():
            raise ValueError("a reason is required for a reset")
        with self._lock:
            if self.cycle.in_progress:
                self._close(t, f"reset by {user}: {reason}")
            self._emit("cycle.reset", t, {"user": user, "reason": reason})
            self._new_cycle(t)
            return self.snapshot()

    # ================================================================ per frame
    def process_frame(self, frame_bgr, t=None):
        t = time.monotonic() if t is None else t
        self.last_frame = frame_bgr                       # the data log keeps the frame of the decision
        dets = self._with_color_parts(frame_bgr, self.detector.detect(frame_bgr))
        h, w = frame_bgr.shape[:2]

        clf = self.router.classifier

        def crop_for(box):
            if hasattr(clf, "crop"):                       # the classifier's own crop (same padding as its training)
                return clf.crop(frame_bgr, box)
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            return frame_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        return self.process_detections(dets, t, (w, h), crop_for)

    def _with_color_parts(self, frame, dets):
        """A part recognised by colour and shape (size_check.find_part) replaces whatever the detector says at its place
        (a weak or missing box): tight box, confident identity."""
        self.transfer.part_lengths = {}
        for cls, check in (self.cfg.get("size_checks") or {}).items():
            if not check.get("detect_by_color"):
                continue
            found = find_part(frame, check)
            if found is not None:
                box, self.transfer.part_lengths[cls] = found
                dets = [d for d in dets if iou(d.box, box) < 0.2 and not (d.class_name == cls and iou(d.box, box) > 0)]
                dets.append(C.Det(tuple(float(v) for v in box), cls, float(check.get("color_conf", 0.8))))
        return dets

    def process_detections(self, dets, t, frame_wh=None, crop_for=None):
        with self._lock:
            if frame_wh:
                self.frame_wh = frame_wh
            self.last_dets = dets
            if self.cycle.state is not None and self.cycle.state["status"] == C.CYCLE_COMPLETED:
                visible = any(self.transfer.in_region(d.box, self.frame_wh) for d in dets)
                changed = self.cycle.observe_area(visible, t)
                if changed == C.BOX_EMPTY:
                    self._emit("box.empty", t)
                elif changed == C.READY_FOR_NEXT_CYCLE:
                    self._emit("box.empty", t)
                    self._box_cleared(t)
                    if self.running and self.cfg["box"].get("auto_next_cycle"):
                        self._new_cycle(t)            # continuous production: the next box is inspected at once
                        self._emit("cycle.auto_started", t, {"after": "placement area clear"})
                elif changed == C.BOX_PRESENT:
                    self._emit("box.present", t)
                return []
            if not self.running or not self.cycle.in_progress:
                return []
            matched, created, lost = self.tracking.update(dets, t)
            evs = self.transfer.on_frame(matched, created, lost, t, self.frame_wh, crop_for)
            changed = False
            for etype, data in evs:
                if etype == "packet.transfer_confirmed":
                    ev = self._emit(etype, t, data)
                    self._pid_events[data["physical_id"]] = ev["event_id"]
                elif etype == "packet.identity_corrected":
                    self._emit(etype, t, data)
                    self.cycle.state.setdefault("corrections", []).append(
                        {k: data.get(k) for k in ("physical_id", "from", "identity")})
                elif etype == "cycle.allocation":
                    before = dict(self.cycle.state["counts"])
                    for pid, a in data.items():
                        inf = self.transfer.registry.get(pid).inferred
                        if inf:
                            a["inferred"] = inf
                    self.cycle.apply_allocation(data, self._pid_events)
                    if self.cycle.state["counts"] != before:
                        self._last_count_t = t
                    changed = True
                elif etype == "packet.unknown":
                    ev = self._emit(etype, t, data)
                    self.cycle.on_unknown(ev["event_id"], data)
                    changed = True
                elif etype == "packet.unknown_resolved":
                    self.cycle.on_unknown_resolved(data["track_id"])
                    self._emit(etype, t, data)
                    changed = True
                elif etype == "packet.rejected":
                    ev = self._emit(etype, t, data)
                    self.cycle.on_rejected(ev["event_id"], data)
                    changed = True
                else:
                    self._emit(etype, t, data)
            if changed:
                self._emit("cycle.updated", t, {"counts": dict(self.cycle.state["counts"])})
                self._checkpoint()
            self._keep_best_view()
            if (self.auto_complete_s is not None and self._last_count_t is not None and self.cycle.all_required_counted()
                    and not any(not u["resolved"] for u in self.cycle.state["unknown_events"])
                    and not self.transfer.registry.has_pending(self.transfer.registry.last)
                    and not self.transfer.size_pending(t)
                    and t - self._last_count_t >= self._close_after()):
                self._close(t, "auto (all required packets confirmed)")
            else:
                self.check_time_limit(t)
            return evs

    def _close_after(self):
        if not self.cycle.optional_outstanding():
            return self.auto_complete_s
        return max(self.auto_complete_s, self.cfg.get("auto_complete_optional_s", self.auto_complete_s))

    # ================================================================ state for API / UI
    def indicators(self):
        s = self.cycle.state
        if s is None:
            return {}
        out = {}
        live = {}
        for tr in self.tracking.active():
            live.setdefault(tr.history[-1][2], True)
        unresolved = {u.get("candidate") for u in s["unknown_events"] if not u["resolved"]}
        dups = {d["identity"] for d in s["duplicates"]}
        opt = self.recipe.get("optional") or {}
        for c in s["required"]:
            if c in dups:
                st = C.DUPLICATE
            elif s["counts"].get(c, 0) >= (1 if c in opt else s["required"][c]):
                st = C.CONFIRMED
            elif c in unresolved:
                st = C.IND_UNKNOWN
            elif c in live:
                st = C.IND_DETECTED
            else:
                st = C.NOT_RECEIVED
            out[c] = {"state": st, "short": prefix_of(c), "count": s["counts"].get(c, 0), "required": s["required"][c],
                      "optional": c in opt}
        return out

    def _track_row(self, tr):
        ev = tr.meta.get("identity") or {}
        votes = ev.get("votes") or []
        last = votes[-1] if votes else {}
        spec = next((v["specialist"] for v in reversed(votes) if v.get("specialist")), None)
        return {"track_id": tr.track_id, "class": tr.history[-1][2], "conf": round(tr.history[-1][3], 3),
                "state": (tr.meta.get("transfer") or {}).get("state"), "identity": ev.get("confirmed"),
                "identity_status": self.identity.state(tr)[0], "context": last.get("context"),
                "vote_reason": last.get("reason"), "conflict_votes": sum(1 for v in votes if v.get("conflict")),
                "corrected_votes": sum(1 for v in votes if v.get("corrected_from")),
                "specialist": None if spec is None else {k: spec.get(k) for k in ("status", "top_prob", "margin",
                                                                                     "reason", "quality")}}

    def snapshot(self):
        with self._lock:
            s = self.cycle.state
            v = (s or {}).get("validation") or {}
            must = mandatory(self.recipe)
            missing = {c: q - s["counts"].get(c, 0) for c, q in must.items() if s["counts"].get(c, 0) < q} if s else {}
            return {
                "engine": "inspection_engine_v2", "running": self.running,
                "product_id": self.product_id, "variant_id": self.variant_id,
                "recipe_revision": self.recipe.get("revision"),
                "cycle": None if s is None else {
                    "cycle_id": s["cycle_id"], "status": s["status"], "result": s.get("result"),
                    "reason": v.get("reason"), "started_at": s["started_at"], "completed_at": s.get("completed_at"),
                    "confirmed": sum(min(s["counts"].get(c, 0), q) for c, q in must.items()),
                    "required_total": sum(must.values()),
                    "counts": dict(s["counts"]), "missing": missing,
                    "duplicates": [d["identity"] for d in s["duplicates"]],
                    "pieces": {c: 1 + sum(p["identity"] == c for p in s.get("pieces", []))
                               for c in {p["identity"] for p in s.get("pieces", [])}},
                    "unexpected": [d["identity"] for d in s["unexpected"]],
                    "unknown": [u for u in s["unknown_events"] if not u["resolved"]],
                    "rejected": len(s["rejected"]), "recovered": s.get("recovered", False),
                    "corrections": len(s.get("corrections", [])),
                    "time_limit_s": s.get("time_limit_s"),
                    "sizes": s.get("sizes") if s.get("closed") else self._sizes()},
                "indicators": self.indicators(),
                "box_state": self.cycle.box_state,
                "box_confirmed": self.cycle.operator_confirmed,
                "auto_next_cycle": bool(self.cfg["box"].get("auto_next_cycle")),
                "can_start_next": self.cycle.can_start_next(),
                "tracks": [self._track_row(tr) for tr in self.tracking.active()],
                "events": self.recent[-15:],
                "placement": {"stable_s": self.transfer.stable_s, "max_shift_frac": round(self.transfer.max_shift, 4),
                              "max_size_frac": round(self.transfer.max_size, 4), "region": self.transfer.region},
                "lookalike_classifier_mode": self.router.clf_mode}
