"""CycleManager: the ONE authoritative state of the current inspection cycle (any packet order) + box / next-cycle
gating. It changes only through confirmed engine events; the UI never computes counts or results.

Box handling after completion: BOX_PRESENT -> BOX_EMPTY (no packet visible in the placement area for clear_s) ->
READY_FOR_NEXT_CYCLE (+ operator confirmation when `require_operator_confirmation`, because the camera cannot tell
"box removed" from "packets hidden under the inverter"). The next cycle cannot start before READY (except an
authorized reset, which is recorded).
"""
from __future__ import annotations

import time
import uuid

from . import contracts as C
from .validation import ValidationEngine, mandatory


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class CycleManager:
    def __init__(self, cfg, product_id, variant_id, recipe):
        self.cfg = cfg
        self.product_id, self.variant_id = product_id, variant_id
        self.recipe = recipe                          # {"revision", "required", "optional", "fail_on_unexpected"}
        self.state = None
        self.box_state = C.READY_FOR_NEXT_CYCLE
        self._clear_since = None
        self.operator_confirmed = False

    # ---------------------------------------------------------------- lifecycle
    def new_cycle(self, t, number=None):
        self.state = {"cycle_id": f"{time.strftime('%Y%m%d')}-{uuid.uuid4().hex[:8]}" + (f"-{number}" if number else ""),
                      "product_id": self.product_id, "variant_id": self.variant_id,
                      "recipe_revision": self.recipe.get("revision"), "required": dict(self.recipe["required"]),
                      "optional": dict(self.recipe.get("optional") or {}), "counts": {}, "confirmed": [], "duplicates": [], "unexpected": [], "unknown_events": [],
                      "rejected": [], "status": C.CYCLE_IN_PROGRESS, "started_at": _now(), "started_t": t,
                      "completed_at": None, "completed_t": None, "closed": False, "result": None, "recovered": False}
        self.box_state, self._clear_since, self.operator_confirmed = C.BOX_PRESENT, None, False
        return self.state

    @property
    def in_progress(self):
        return self.state is not None and self.state["status"] == C.CYCLE_IN_PROGRESS

    # ---------------------------------------------------------------- confirmed events
    def on_transfer(self, identity, event_id, data):
        """-> 'counted' | 'duplicate' | 'unexpected'"""
        s = self.state
        rec = {"identity": identity, "event_id": event_id, "track_id": data.get("track_id"),
               "physical_id": data.get("physical_id"), "at": _now()}
        if data.get("inferred"):
            rec["inferred"] = data["inferred"]
        if identity not in s["required"]:
            s["unexpected"].append(rec)
            return "unexpected"
        if s["counts"].get(identity, 0) >= s["required"][identity]:
            s["duplicates"].append(rec)
            return "duplicate"
        s["counts"][identity] = s["counts"].get(identity, 0) + 1
        s["confirmed"].append(rec)
        return "counted"

    def apply_allocation(self, alloc, event_ids):
        """The registry's current allocation {pid: {identity, status, corrected_from}} -> the cycle's counts. Recomputed
        as a whole, so an auto-corrected identity moves its count and a false duplicate disappears."""
        s = self.state
        keep = {r["physical_id"]: r for r in s["confirmed"] + s["duplicates"] + s["unexpected"]}
        s["counts"], s["confirmed"], s["duplicates"], s["unexpected"] = {}, [], [], []
        s["pieces"] = []                              # further pieces / bags of a counted multi-piece packet
        for pid, a in alloc.items():
            if a["status"] == "piece":
                s["pieces"].append({"identity": a["identity"], "physical_id": pid, "piece_of": a["piece_of"]})
                continue
            if a["status"] not in ("counted", "duplicate", "unexpected"):
                continue
            rec = {**keep.get(pid, {"at": _now()}), "identity": a["identity"], "physical_id": pid,
                   "event_id": event_ids.get(pid)}
            if a.get("inferred"):
                rec["inferred"] = a["inferred"]
            if a["status"] == "counted":
                s["counts"][a["identity"]] = s["counts"].get(a["identity"], 0) + 1
                s["confirmed"].append(rec)
            else:
                s["duplicates" if a["status"] == "duplicate" else "unexpected"].append(rec)

    def on_unknown(self, event_id, data):
        self.state["unknown_events"].append({"event_id": event_id, "track_id": data.get("track_id"),
                                             "candidate": data.get("candidate"), "reason": data.get("reason"),
                                             "resolved": False, "at": _now()})

    def on_unknown_resolved(self, track_id):
        for u in self.state["unknown_events"]:
            if u["track_id"] == track_id and not u["resolved"]:
                u["resolved"] = True

    def on_rejected(self, event_id, data):
        self.state["rejected"].append({"event_id": event_id, **{k: data.get(k) for k in ("track_id", "candidate",
                                                                                        "reason")}, "at": _now()})

    def all_required_counted(self):
        s = self.state
        return all(s["counts"].get(c, 0) >= q for c, q in mandatory(self.recipe).items())

    def optional_outstanding(self):
        return any(not self.state["counts"].get(c) for c in self.recipe.get("optional") or {})

    # ---------------------------------------------------------------- closing + validation
    def close(self, t, closed_by):
        s = self.state
        s["closed"], s["status"] = True, C.CYCLE_COMPLETED
        s["completed_at"], s["completed_t"], s["closed_by"] = _now(), t, closed_by
        v = ValidationEngine.evaluate(s, self.recipe)
        if v["result"] == C.PASS and not (self.cfg.get("release") or {}).get("automatic_pass", False):
            v = {**v, "result": C.TRIAL_PASS, "released": False,
                 "reason": v["reason"] + " - TRIAL: automatic production PASS is disabled until real-camera acceptance"}
        s["result"], s["validation"] = v["result"], v
        # a recovered cycle's start time belongs to the previous process: its duration is unknown
        s["duration_s"] = None if s.get("recovered") else round(t - s["started_t"], 2)
        self.box_state, self._clear_since, self.operator_confirmed = C.BOX_PRESENT, None, False
        return v

    # ---------------------------------------------------------------- box / next cycle
    def observe_area(self, packets_visible, t):
        """After completion: track whether the placement area is clear. -> new box state if it changed."""
        if self.state is None or self.state["status"] != C.CYCLE_COMPLETED:
            return None
        before = self.box_state
        if packets_visible:
            self._clear_since = None
            self.box_state = C.BOX_PRESENT
        else:
            self._clear_since = self._clear_since if self._clear_since is not None else t
            if t - self._clear_since >= self.cfg["box"]["clear_s"]:
                need_op = self.cfg["box"]["require_operator_confirmation"]
                self.box_state = C.READY_FOR_NEXT_CYCLE if (self.operator_confirmed or not need_op) else C.BOX_EMPTY
        return self.box_state if self.box_state != before else None

    def confirm_box_cleared(self):
        """Operator: the finished box was removed / the next empty box is in place."""
        if self.state is None or self.state["status"] != C.CYCLE_COMPLETED:
            raise ValueError("no completed cycle to clear")
        self.operator_confirmed = True
        if self.box_state == C.BOX_EMPTY or not self.cfg["box"]["require_operator_confirmation"]:
            self.box_state = C.READY_FOR_NEXT_CYCLE
        return self.box_state

    def can_start_next(self):
        if self.state is None:
            return True, ""
        if self.state["status"] == C.CYCLE_IN_PROGRESS:
            return False, "the current cycle is still in progress - finish it first"
        if self.box_state != C.READY_FOR_NEXT_CYCLE:
            why = {C.BOX_PRESENT: "packets are still visible in the placement area",
                   C.BOX_EMPTY: "confirm that the finished box was removed"}.get(self.box_state, self.box_state)
            return False, why
        return True, ""
