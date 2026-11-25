"""Data contracts shared by the engine modules, the API and the UI (names are part of the API - do not rename)."""
from __future__ import annotations

from dataclasses import dataclass, field

# ---- packet track states (transfer / placement state machine)
DETECTED = "DETECTED"
TRACKED = "TRACKED"
IN_HAND = "IN_HAND"
MOVING_TO_INVERTER = "MOVING_TO_INVERTER"
ABOVE_INVERTER = "ABOVE_INVERTER"
STABLE_ABOVE_INVERTER = "STABLE_ABOVE_INVERTER"
IDENTITY_CONFIRMED = "IDENTITY_CONFIRMED"
TRANSFER_CONFIRMED = "TRANSFER_CONFIRMED"
COUNTED = "COUNTED"
UNKNOWN = "UNKNOWN"
REJECTED = "REJECTED"
TRACK_STATES = (DETECTED, TRACKED, IN_HAND, MOVING_TO_INVERTER, ABOVE_INVERTER, STABLE_ABOVE_INVERTER,
                IDENTITY_CONFIRMED, TRANSFER_CONFIRMED, COUNTED, UNKNOWN, REJECTED)

# ---- cycle / box states
IDLE = "IDLE"
CYCLE_IN_PROGRESS = "CYCLE_IN_PROGRESS"
CYCLE_COMPLETED = "CYCLE_COMPLETED"
BOX_PRESENT = "BOX_PRESENT"
BOX_EMPTY = "BOX_EMPTY"
BOX_REMOVED = "BOX_REMOVED"
READY_FOR_NEXT_CYCLE = "READY_FOR_NEXT_CYCLE"

# ---- per-packet indicator states shown in the UI
NOT_RECEIVED = "NOT_RECEIVED"
IND_DETECTED = "DETECTED"
CONFIRMED = "CONFIRMED"
DUPLICATE = "DUPLICATE"
IND_UNKNOWN = "UNKNOWN"

# ---- event types (API / real-time contract)
EVENT_TYPES = ("inspection.started", "inspection.stopped", "packet.detected", "packet.identity_confirmed",
               "packet.transfer_confirmed", "packet.identity_corrected", "packet.piece_joined",
               "packet.duplicate_detected", "packet.unexpected", "packet.unknown",
               "packet.unknown_resolved", "packet.rejected",
               "cycle.started", "cycle.updated", "cycle.completed", "cycle.pass", "cycle.trial_pass", "cycle.fail",
               "box.present",
               "box.empty", "inspection.ready_for_next_cycle", "cycle.reset")

PASS, FAIL, TRIAL_PASS = "PASS", "FAIL", "TRIAL_PASS"


@dataclass
class Det:
    """One detector output in frame pixels. class_name is the model class (recipe class name), never an index."""
    box: tuple
    class_name: str
    conf: float

    @property
    def center(self):
        return ((self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0)

    @property
    def diag(self):
        return float(((self.box[2] - self.box[0]) ** 2 + (self.box[3] - self.box[1]) ** 2) ** 0.5)


@dataclass
class Event:
    event_id: str
    type: str
    cycle_id: str | None
    t: float                       # engine time (seconds, monotonic or video time)
    wall_time: str                 # ISO local time
    seq: int
    data: dict = field(default_factory=dict)

    def to_dict(self):
        return {"event_id": self.event_id, "type": self.type, "cycle_id": self.cycle_id, "t": round(self.t, 3),
                "time": self.wall_time, "seq": self.seq, **({"data": self.data} if self.data else {})}
