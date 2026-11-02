"""Inspection cycle.

Phases:  READY (created, no camera frame yet) -> COLLECTING (timer running) -> RESULT (PASS | FAIL)
         NEXT CYCLE replaces the whole Cycle object (new id), so nothing can leak into the next cycle.

* `required` is the operator's applied packet configuration (the packets of the selected product). Only required
  classes take part in the decision; other classes may still be detected and are reported as
  "detected but not required" - they never cause a FAIL.
* The auto-finish timer belongs to this cycle only: it starts at the cycle's first processed frame
  (`timer_start`) and fires at timer_start + auto_finish_s (auto_finish_s = 0: no timer, the operator presses
  FINISH). FINISH (manual or automatic) happens at most once.
* A class counts as confirmed once any physical object LOCKS with it and stays confirmed for the rest of the
  cycle even when no longer visible (P6 placed inside the inverter, a packet outside the view).
* IDENTITY_CORRECTION: when the tracker corrects the identity of one locked physical track (old -> new), that
  track's confirmation moves from the old class to the new one (the old class stays confirmed only if another
  track also holds it). It is recorded as an identity correction - never as a duplicate.
* DUPLICATE (required classes only): two different locked tracks (physical packets) that CURRENTLY hold the same
  class were seen at the same time, clearly separated, for at least `min_covisible_frames` frames. Rebuilt from the
  tracks every frame, so a corrected identity can never leave a stale duplicate behind; a changed track id or a
  re-appearing packet is never a duplicate (the two ids were never visible together).
* MISSING is computed at FINISH: required - confirmed. PASS = nothing missing and no duplicate.
  Reasons use the operator's packet numbers: "MISSING: P3, P5" and "DUPLICATE PACKET: P2".
"""
import time
from dataclasses import dataclass, field
from itertools import combinations

from .products import packet_label, packets_text

COLLECTING, PASS, FAIL = "COLLECTING", "PASS", "FAIL"
READY, RESULT = "READY", "RESULT"
MANUAL_FINISH, AUTO_FINISH = "MANUAL_FINISH", "AUTO_FINISH"


@dataclass
class Cycle:
    cycle_id: int
    started_at: float                                  # pipeline clock (monotonic or media time)
    required: list
    auto_finish_s: float = 45.0
    product: str = None                                # 3.6kW / 5.4kW / 10kW (None: explicit class list)
    confirmed: dict = field(default_factory=dict)      # class name -> {"conf", "at", "object_ids"} (all classes)
    duplicates: set = field(default_factory=set)       # every class with duplicate evidence (filtered on output)
    state: str = COLLECTING
    timer_start: float = None                          # pipeline clock of the first processed frame
    wall_start: float = None                           # time.time() at timer start (for logs)
    wall_finish: float = None
    finished_at: float = None
    finish_reason: str = None
    missing: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    corrections: list = field(default_factory=list)    # IDENTITY_CORRECTION events {"at", "object_id", "from", "to"}

    # ---------------------------------------------------------------- phase / timer
    @property
    def phase(self):
        if self.state != COLLECTING:
            return RESULT
        return READY if self.timer_start is None else COLLECTING

    def start_timer(self, t):
        if self.timer_start is None and self.state == COLLECTING:
            self.timer_start = t
            self.started_at = t
            self.wall_start = time.time()

    def deadline(self):
        if self.timer_start is None or not self.auto_finish_s:     # 0 = no automatic finish
            return None
        return self.timer_start + self.auto_finish_s

    def due(self, now):
        d = self.deadline()
        return self.state == COLLECTING and d is not None and now >= d

    # ---------------------------------------------------------------- configuration
    def set_required(self, required, product=None):
        """Change the required set (product) of a cycle that is still collecting. Locks already made are kept."""
        if self.state != COLLECTING:
            return False
        self.required = list(required)
        self.product = product
        return True

    # ---------------------------------------------------------------- evidence
    def on_lock(self, obj, class_name, t):
        entry = self.confirmed.setdefault(class_name, {"conf": obj.locked_conf, "at": t - self.started_at, "object_ids": []})
        if obj.id not in entry["object_ids"]:
            entry["object_ids"].append(obj.id)

    def drop_object(self, oid):
        """A tracker object that turned out not to be a packet (ByteTrack 1-frame ghost): forget its confirmation."""
        for name in list(self.confirmed):
            ids = self.confirmed[name]["object_ids"]
            if oid in ids:
                ids.remove(oid)
                if not ids:
                    del self.confirmed[name]

    def on_correction(self, obj, old_name, new_name, t):
        """IDENTITY_CORRECTION of one physical track: its confirmation moves from old_name to new_name."""
        old = self.confirmed.get(old_name)
        if old and obj.id in old["object_ids"]:
            old["object_ids"].remove(obj.id)
            if not old["object_ids"]:
                del self.confirmed[old_name]
        self.on_lock(obj, new_name, t)
        self.corrections.append({"at": t - self.started_at, "object_id": obj.id, "from": old_name, "to": new_name})

    def refresh_duplicates(self, tracker, min_covisible):
        dups = set()
        for name, entry in self.confirmed.items():
            for a, b in combinations(entry["object_ids"], 2):
                if tracker.covisible_frames(a, b) >= min_covisible:
                    dups.add(name)
        self.duplicates = dups

    def required_duplicates(self):
        return sorted(d for d in self.duplicates if d in self.required)

    # ---------------------------------------------------------------- decision (at most once)
    def finish(self, t, reason=MANUAL_FINISH):
        """Returns True if this call produced the result, False if the cycle was already finished."""
        if self.state != COLLECTING:
            return False
        if self.timer_start is None:                   # finished before any frame: duration 0
            self.started_at = t
            self.wall_start = time.time()
        self.finished_at = t
        self.wall_finish = time.time()
        self.finish_reason = reason
        self.missing = [c for c in self.required if c not in self.confirmed]
        dups = self.required_duplicates()
        self.reasons = []
        if self.missing:
            self.reasons.append("MISSING: " + packets_text(self.missing))
        if dups:
            self.reasons.append("DUPLICATE PACKET: " + packets_text(dups))
        self.state = FAIL if self.reasons else PASS
        return True

    def snapshot(self, now):
        conf = {k: {"conf": round(v["conf"], 3), "at_s": round(v["at"], 2)} for k, v in sorted(self.confirmed.items())}
        d = self.deadline()
        return {
            "cycle_id": self.cycle_id,
            "product": self.product,
            "state": self.state,
            "phase": self.phase,
            "elapsed_s": round(((self.finished_at if self.finished_at is not None else now) - self.started_at)
                               if self.timer_start is not None or self.finished_at is not None else 0.0, 1),
            "auto_finish_s": self.auto_finish_s,
            "time_left_s": (round(max(0.0, d - now), 1) if d is not None and self.state == COLLECTING else None),
            "required": list(self.required),
            "confirmed": {k: v for k, v in conf.items() if k in self.required},
            "detected_not_required": {k: v for k, v in conf.items() if k not in self.required},
            "duplicates": self.required_duplicates(),
            "missing": list(self.missing) if self.state != COLLECTING else [c for c in self.required if c not in self.confirmed],
            "missing_final": self.state != COLLECTING,
            "reasons": list(self.reasons),
            "identity_corrections": [{"from": c["from"], "to": c["to"], "at_s": round(c["at"], 2), "object_id": c["object_id"],
                                      "text": f"{packet_label(c['from'])} → {packet_label(c['to'])}"} for c in self.corrections],
            "finish_reason": self.finish_reason,
            "wall_start": self.wall_start,
            "wall_finish": self.wall_finish,
        }
