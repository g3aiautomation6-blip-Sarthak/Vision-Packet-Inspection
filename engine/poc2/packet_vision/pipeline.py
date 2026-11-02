"""The complete inspection pipeline, shared by the video harness and the UIs.

    frame (copy) -> detector (once) -> camera-motion estimate -> motion-compensated track association (track id,
                 IoU, centre distance, continuity) -> identity (P6 immediate CONFIRMED; FAST LOCK -> PROVISIONAL, usable at
                 once; temporal rule -> CONFIRMED; fast IDENTITY_CORRECTION of the same continuous track)
                 -> cycle (confirmed / provisional / corrected / duplicate / missing / PASS / FAIL)
P2/P3 specialist (optional, CPU ONNX, p2p3_specialist.py): runs in this same AI step, only on detections YOLO labels
P2/P3 with a class valid for the product; the fused P2/P3 identity replaces the detection's class/conf BEFORE tracking,
so tracking, correction, duplicates, the box label and PASS/FAIL all use one identity. Missing/broken model -> YOLO only.
Tracking backend (config tracking.backend): "builtin" (motion-compensated IoU tracker, default) or "bytetrack"
(Ultralytics BYTETracker, bytetrack_tracker.py; the physical track ID is ByteTrack's own ID). Both feed the same
identity logic. A ByteTrack failure is reported (tracking_error) - never silently replaced by the built-in tracker.
FINISH is computed at once from the current best identity of every locked track (PROVISIONAL tracks count) - it never
waits for more frames; frames arriving after FINISH are not added to the finished cycle.

Detector: the 12-class YOLOv8n V2 model; the operator selects a product (3.6 / 5.4 / 10 kW) and the product's
packets P1..Pn become the required classes (products.py). With require_start=True (the live UIs) a cycle collects
evidence only after START INSPECTION; before that (and after FINISH) every frame gets one detector pass and the RAW
detections are shown - they never count as locked packets.

Time always comes from the caller: time.monotonic() for live cameras, the decoder timestamp for video files.
All public methods are thread-safe (UI buttons, the AI worker and the auto-finish watchdog run on different
threads). Every request that targets a cycle may carry `expected_cycle_id`; a request for a cycle that is no
longer current is ignored, so a late timer or a double click can never finish or skip the wrong cycle.
"""
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import load_config
from .cycle import Cycle, COLLECTING, MANUAL_FINISH, AUTO_FINISH
from .detector import Detector
from .motion import CameraMotionEstimator, Motion, IDENTITY
from .objects import ObjectTracker, LOCKED, PROVISIONAL
from .p2p3_specialist import VARIANTS, YOLO_FAMILY, fuse, load_specialist
from .paths import ROOT
from .paths import CLASS_NAMES
from .products import PRODUCTS, packet_label, product_classes, validate_product

AUTO_FINISH_CHOICES = (0, 30, 45, 60)          # 0 = no automatic finish (operator presses FINISH INSPECTION)
RAW = "RAW"                                    # a detection shown while no cycle is collecting (never a lock)

# one distinct colour per packet number (BGR), shared by all product variants of that packet; used by the UIs
PACKET_COLORS_BGR = {
    "P1": (230, 120, 20),     # blue
    "P2": (0, 165, 255),      # orange
    "P3": (60, 60, 230),      # red
    "P4": (60, 190, 60),      # green
    "P5": (200, 70, 200),     # magenta / violet
    "P6": (0, 215, 235),      # yellow
    "P7": (200, 200, 0),      # teal
    "P8": (130, 60, 160),     # purple
}
CLASS_COLORS_BGR = {c: PACKET_COLORS_BGR[packet_label(c)] for c in CLASS_NAMES}
NOT_REQUIRED_BGR = (150, 150, 150)


def bgr_to_hex(c):
    return "#%02x%02x%02x" % (c[2], c[1], c[0])


CLASS_COLORS_HEX = {k: bgr_to_hex(v) for k, v in CLASS_COLORS_BGR.items()}


@dataclass
class TrackView:
    box: tuple
    class_name: str
    conf: float
    status: str
    required: bool = True
    track_id: int = None        # physical track id (shown on the box when show_track_ids, e.g. ByteTrack)
    spec: tuple = None          # (family, prob) of the P2/P3 specialist on this detection, if it ran this frame
    show_id: bool = False

    @property
    def state_text(self):
        if self.status == RAW:
            return "RAW"
        if not self.required:
            return "NOT IN PRODUCT"
        return {LOCKED: "✓ CONFIRMED", PROVISIONAL: "~ PROVISIONAL"}.get(self.status, "ANALYZING")

    @property
    def label(self):
        tid = f"#{self.track_id} " if self.show_id and self.track_id is not None else ""
        sp = f" | spec {self.spec[0]} {int(round(self.spec[1] * 100))}%" if self.spec else ""
        return f"{tid}{self.class_name} {int(round(self.conf * 100))}% {self.state_text}{sp}"


def validate_required(packets):
    """Canonical-order, de-duplicated required list. Raises ValueError for an empty or unknown selection."""
    packets = list(packets)
    unknown = [p for p in packets if p not in CLASS_NAMES]
    if unknown:
        raise ValueError(f"unknown packet class(es): {unknown}")
    chosen = [c for c in CLASS_NAMES if c in set(packets)]
    if not chosen:
        raise ValueError("at least one packet must be required")
    return chosen


def validate_auto_finish(seconds):
    s = int(seconds)
    if s not in AUTO_FINISH_CHOICES:
        raise ValueError(f"auto-finish must be one of {AUTO_FINISH_CHOICES} s (0 = off), got {seconds}")
    return s


class InspectionPipeline:
    def __init__(self, cfg=None, detector=None, first_cycle_number=1, require_start=False):
        self.cfg = cfg or load_config()
        self.detector = detector or Detector(self.cfg.detector)
        self.specialist, self.specialist_status = load_specialist(getattr(self.cfg, "p2p3_specialist", None), ROOT)
        trk = getattr(self.cfg, "tracking", None)
        self.tracking_backend = getattr(trk, "backend", "builtin") if trk else "builtin"
        if self.tracking_backend not in ("builtin", "bytetrack"):
            raise ValueError(f"STARTUP CHECK FAILED - tracking.backend must be builtin or bytetrack, got {self.tracking_backend!r}")
        self.tracking_error = None                # last ByteTrack runtime error (shown in the UI, never hidden)
        self.tracking_errors = 0
        self.live_debug = None                    # callable(str) for debug.live_identity
        self._live_last = {}                      # track id -> (signature, t) of the last live-identity line
        self.specialist_errors = 0
        self._lock = threading.Lock()
        self._cycle_counter = first_cycle_number - 1
        self.last_frame_stats = {}
        self.result_listeners = []            # callables(record) run once per finished cycle, outside the lock
        self.last_record = None
        self.debug_sink = None                # callable(dict): identity debug records (config debug.identity_log)
        # operator configuration: survives NEXT CYCLE, changed only by apply_configuration()
        self.product = validate_product(self.cfg.product) if getattr(self.cfg, "product", None) else None
        self.required_packets = (product_classes(self.product) if self.product
                                 else validate_required(self.cfg.required_packets))
        # START INSPECTION gate (live UIs). False = collect from the first frame (video harness, tests)
        self.require_start = bool(require_start)
        self.armed = not self.require_start
        cyc_cfg = getattr(self.cfg, "cycle", None)
        self.auto_finish_s = validate_auto_finish(getattr(cyc_cfg, "auto_finish_s", 45))
        self.config_version = 1
        self._new_cycle(time.monotonic())

    # ---------------------------------------------------------------- configuration
    def apply_configuration(self, required_packets=None, auto_finish_s=None, product=None):
        """APPLY CHANGES. A product (3.6kW / 5.4kW / 10kW) - or an explicit list of required classes - and optionally
        the auto-finish time become the setting of the current cycle if it has not finished yet (locks already made
        are kept; the timer keeps its start) and of every following cycle. A finished cycle keeps its result; the
        new setting applies from NEXT CYCLE."""
        if product is not None:
            prod = validate_product(product)
            req = product_classes(prod)
        elif required_packets is not None:
            req = validate_required(required_packets)
            prod = next((k for k in PRODUCTS if product_classes(k) == req), None)
        else:
            prod, req = self.product, list(self.required_packets)
        afs = validate_auto_finish(auto_finish_s) if auto_finish_s is not None else None
        with self._lock:
            self.product = prod
            self.required_packets = req
            if afs is not None:
                self.auto_finish_s = afs
            self.config_version += 1
            applied_now = self.cycle.set_required(req, prod)
            if applied_now:
                self.tracker.set_valid_classes(req)
            if applied_now and afs is not None:
                self.cycle.auto_finish_s = afs
            return {"product": prod, "required": list(req), "count": len(req), "auto_finish_s": self.auto_finish_s,
                    "version": self.config_version, "applied_to_current_cycle": applied_now}

    def start_inspection(self, t=None, expected_cycle_id=None):
        """START INSPECTION: the current cycle starts collecting now (its timer starts). The station stays armed
        across NEXT CYCLE, so every following cycle starts with the next camera frame (the camera keeps running).
        Returns False for a stale cycle id."""
        now = time.monotonic() if t is None else t
        with self._lock:
            if expected_cycle_id is not None and expected_cycle_id != self.cycle.cycle_id:
                return False
            self.armed = True
            self.cycle.start_timer(now)
            return True

    # ---------------------------------------------------------------- cycle control
    def _new_cycle(self, t):
        self._cycle_counter += 1
        self.cycle = Cycle(self._cycle_counter, t, list(self.required_packets), auto_finish_s=self.auto_finish_s,
                           product=self.product)
        args = (self.cfg.association, self.cfg.confirmation, self.cfg.duplicate, getattr(self.cfg, "correction", None))
        kw = {"valid_classes": self.required_packets, "p6_cfg": getattr(self.cfg, "p6", None)}
        if self.tracking_backend == "bytetrack":
            from .bytetrack_tracker import ByteTrackTracker          # raises a clear error if unavailable
            self.tracker = ByteTrackTracker(*args, **kw, bt_cfg=getattr(self.cfg.tracking, "bytetrack", None))
        else:
            self.tracker = ObjectTracker(*args, **kw)
        if self.specialist is not None:
            self.tracker.p2p3_min_share = getattr(self.cfg.p2p3_specialist, "confirm_min_share", None)
        self.motion = CameraMotionEstimator(self.cfg.motion)
        self.views = []
        self.lock_log = []
        self.last_pairs = []   # (PhysicalObject, Detection) of the last processed frame, for diagnostics
        self.cstats = {"frames": 0, "inference_ms_sum": 0.0, "first_t": None, "last_t": None}

    def _finish_locked(self, t, reason):
        """Must hold self._lock. Returns the finished-cycle record, or None if the cycle was already finished."""
        t_fin = time.perf_counter()
        if not self.cycle.finish(t, reason):
            return None
        c, s = self.cycle, self.cstats
        active = (s["last_t"] - s["first_t"]) if s["frames"] > 1 else 0.0
        locked_all = sorted(c.confirmed)
        rec = {
            "cycle_number": c.cycle_id,
            "product": c.product,
            "model_name": self.detector.info.get("name", "?") if hasattr(self.detector, "info") else "?",
            "wall_start": c.wall_start, "wall_finish": c.wall_finish,
            "duration_s": round(max(0.0, c.finished_at - c.started_at), 2),
            "required": list(c.required),
            "locked_required": [k for k in locked_all if k in c.required],
            "detected_not_required": [k for k in locked_all if k not in c.required],
            "missing": list(c.missing), "duplicates": c.required_duplicates(),
            "result": c.state, "finish_reason": c.finish_reason, "reasons": list(c.reasons),
            "auto_finish_s": c.auto_finish_s,
            "detector": self.detector.info.get("model_dir", "?") if hasattr(self.detector, "info") else "?",
            "detector_weights": self.detector.info.get("weights", "?") if hasattr(self.detector, "info") else "?",
            "device": self.detector.info.get("device", "?") if hasattr(self.detector, "info") else "?",
            "specialist": (getattr(self.specialist, "info", {}).get("weights", "custom")
                           if self.specialist is not None else "disabled"),
            "frames_processed": s["frames"],
            "ai_fps": round((s["frames"] - 1) / active, 1) if active > 0 else 0.0,
            "avg_inference_ms": round(s["inference_ms_sum"] / s["frames"], 1) if s["frames"] else 0.0,
            "packets_locked": sum(len(v["object_ids"]) for v in c.confirmed.values()),
            "identity_corrections": [x["text"] + f" ({x['from']} → {x['to']})"
                                     for x in c.snapshot(t)["identity_corrections"]],
        }
        rec["finish_compute_ms"] = round((time.perf_counter() - t_fin) * 1000, 3)
        rec["tracks"] = self.track_records()
        rec["tracking_backend"] = self.tracking_backend
        self.last_record = rec
        if self.debug_sink:
            for o in self.tracker.objects.values():
                self._debug("TRACK_SUMMARY", o, t, result=c.state)
        return rec

    def _debug(self, event, obj, t, **extra):
        """Identity debug record (only when debug.identity_log is on). Never raises into the inspection."""
        try:
            self.debug_sink({"event": event, "t": round(t, 3), "cycle_id": self.cycle.cycle_id,
                             "product": self.cycle.product, **extra, **obj.record()})
        except Exception as e:
            print("identity debug log error:", repr(e))

    def _notify(self, rec):
        for fn in list(self.result_listeners):
            try:
                fn(rec)
            except Exception as e:                    # a logging failure must never break the inspection
                print("result listener error:", repr(e))

    def finish_inspection(self, t=None, reason=MANUAL_FINISH, expected_cycle_id=None):
        """FINISH INSPECTION (manual) - or AUTO_FINISH from the timer. Idempotent: a finished cycle is not
        finished again, and a request for a cycle that is no longer current is ignored."""
        now = time.monotonic() if t is None else t
        with self._lock:
            rec = None
            if expected_cycle_id is None or expected_cycle_id == self.cycle.cycle_id:
                rec = self._finish_locked(now, reason)
            snap = self.cycle.snapshot(now)
        if rec:
            self._notify(rec)
        return snap

    def check_auto_finish(self, now=None, expected_cycle_id=None):
        """Called by the per-frame path and by the watchdog. True if this call finished the cycle."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if expected_cycle_id is not None and expected_cycle_id != self.cycle.cycle_id:
                return False
            rec = self._finish_locked(now, AUTO_FINISH) if self.cycle.due(now) else None
        if rec:
            self._notify(rec)
        return rec is not None

    def next_cycle(self, t=None, expected_cycle_id=None):
        """NEXT CYCLE. Returns False (and does nothing) if `expected_cycle_id` is no longer current, so a double
        click cannot skip a cycle. The applied configuration is kept."""
        with self._lock:
            if expected_cycle_id is not None and expected_cycle_id != self.cycle.cycle_id:
                return False
            self._new_cycle(time.monotonic() if t is None else t)
            return True

    def reset_clock(self, t):
        """Video files start at t=0; align the cycle start with the media clock (before any frame)."""
        with self._lock:
            self.cycle.started_at = t

    # ---------------------------------------------------------------- per frame
    def process(self, frame, t):
        """frame: BGR image owned by the caller (never modified). t: seconds, monotonic or media time."""
        with self._lock:
            if self.armed:
                self.cycle.start_timer(t)             # collection starts with the first frame of the cycle
            collecting = self.armed and self.cycle.state == COLLECTING
        if collecting and self.check_auto_finish(t):
            return list(self.views)
        t0 = time.perf_counter()
        dets = self.detector.detect(frame)
        tc = time.perf_counter()
        if not collecting:                            # waiting for START / result shown: raw detections only
            with self._lock:
                req = set(self.cycle.required)
                self.views = [TrackView(tuple(float(v) for v in d.box), CLASS_NAMES[d.cls], float(d.conf), RAW,
                                        CLASS_NAMES[d.cls] in req) for d in dets]
                self.last_frame_stats = {"inference_ms": (tc - t0) * 1000, "detector_ms": (tc - t0) * 1000,
                                         "motion_ms": 0.0, "logic_ms": 0.0,
                                         "total_ms": (tc - t0) * 1000, "detections": len(dets), "raw_mode": True,
                                         "motion_valid": None, "camera_shift_px": None}
                return list(self.views)
        ts0 = time.perf_counter()
        n_spec = self._apply_specialist(frame, dets) if self.specialist is not None and dets else 0
        t1 = time.perf_counter()
        # ByteTrack does its own motion prediction (Kalman): the camera-motion estimate is only needed by "builtin"
        motion = self.motion.update(frame) if self.tracking_backend == "builtin" else Motion(IDENTITY.copy(), False, 0, 0.0)
        t2 = time.perf_counter()
        with self._lock:
            t_trk = t2
            if self.cycle.state == COLLECTING:
                tr = self.tracker
                try:
                    self.last_pairs = tr.update(dets, motion, t, frame.shape)
                except Exception as e:                        # report, never switch trackers silently
                    self.tracking_errors += 1
                    self.tracking_error = f"{self.tracking_backend.upper()} ERROR: {e!r}"
                    if self.tracking_errors <= 3:
                        print("tracking error:", self.tracking_error)
                    self.last_frame_stats = {"inference_ms": (t1 - t0) * 1000, "detector_ms": (tc - t0) * 1000,
                                             "total_ms": (time.perf_counter() - t0) * 1000, "detections": len(dets),
                                             "raw_mode": False, "tracking_error": self.tracking_error}
                    return list(self.views)
                t_trk = time.perf_counter()
                for oid in getattr(tr, "dropped_ids", ()):
                    self.cycle.drop_object(oid)
                for o in tr.lock_events:
                    self.cycle.on_lock(o, CLASS_NAMES[o.locked_cls], t)
                    self.lock_log.append({"t": t, "event": "CONFIRMED" if o.confirmed_at is not None else "PROVISIONAL",
                                          "class_name": CLASS_NAMES[o.locked_cls], "object_id": o.id,
                                          "conf": o.locked_conf, "first_seen": o.first_seen,
                                          "first_strong_t": o.first_strong_t, "box": [float(v) for v in o.box]})
                for o in tr.promote_events:
                    self.lock_log.append({"t": t, "event": "PROMOTED", "class_name": CLASS_NAMES[o.locked_cls],
                                          "object_id": o.id, "conf": o.locked_conf, "first_seen": o.first_seen,
                                          "box": [float(v) for v in o.box]})
                for o, old, new in tr.correction_events:
                    self.cycle.on_correction(o, CLASS_NAMES[old], CLASS_NAMES[new], t)
                    self.lock_log.append({"t": t, "event": "IDENTITY_CORRECTION", "class_name": CLASS_NAMES[new],
                                          "from_class": CLASS_NAMES[old], "object_id": o.id, "conf": o.locked_conf,
                                          "first_seen": o.first_seen, "box": [float(v) for v in o.box]})
                if self.debug_sink:
                    for o in tr.new_events:
                        self._debug("TRACK_NEW", o, t)
                    for o in tr.lock_events:
                        self._debug("CONFIRMED" if o.confirmed_at is not None else "PROVISIONAL_LOCK", o, t)
                    for o in tr.promote_events:
                        self._debug("PROMOTED_TO_CONFIRMED", o, t)
                    for o, old, new in tr.correction_events:
                        self._debug("IDENTITY_CORRECTION", o, t, corrected_from=CLASS_NAMES[old], corrected_to=CLASS_NAMES[new])
                self.cycle.refresh_duplicates(self.tracker, self.cfg.duplicate.min_covisible_frames)
                self.views = []
                spec_now = {id(d): d.spec for _, d in self.last_pairs if d.spec}
                d_of = {o.id: d for o, d in self.last_pairs}
                show = self.tracking_backend == "bytetrack"
                for o in self.tracker.objects.values():
                    if o.visible:
                        name, conf, status = o.display()      # the ONE identity used by the cycle
                        d = d_of.get(o.id)
                        sp = spec_now.get(id(d)) if d is not None else None
                        spec = (("P3", sp["p3"]) if sp["p3"] >= 0.5 else ("P2", 1 - sp["p3"])) if sp else None
                        self.views.append(TrackView(tuple(float(v) for v in o.box), name, float(conf), status,
                                                    name in self.cycle.required, o.id, spec, show))
                if self.live_debug:
                    self._live_identity(t)
                s = self.cstats
                s["frames"] += 1
                s["inference_ms_sum"] += (t1 - t0) * 1000
                s["first_t"] = t if s["first_t"] is None else s["first_t"]
                s["last_t"] = t
            t3 = time.perf_counter()
            trk_ms = (t_trk - t2) * 1000
            self.last_frame_stats = {
                "inference_ms": (t1 - t0) * 1000, "detector_ms": (tc - t0) * 1000,
                "motion_ms": (t2 - t1) * 1000, "logic_ms": (t3 - t2) * 1000,
                "total_ms": (t3 - t0) * 1000, "detections": len(dets), "raw_mode": False, "motion_valid": motion.valid,
                "specialist_ms": (t1 - ts0) * 1000 if n_spec else 0.0, "specialist_crops": n_spec,
                "tracker_ms": trk_ms, "bytetrack_ms": getattr(self.tracker, "last_bt_ms", None),
                "tracking_backend": self.tracking_backend,
                "camera_shift_px": motion.shift_px,
            }
            return list(self.views)

    def _apply_specialist(self, frame, dets):
        """P2/P3 specialist on the P2/P3 detections of this frame (one batched call). The fused family is mapped to the
        product's variant; detections whose YOLO class is not valid for the product are left to the existing rules.
        Returns the number of crops evaluated. Any error -> this frame keeps YOLO's identity (never raises)."""
        req = set(self.cycle.required)
        if "P2_10KW" in req or "P3_10KW" in req:
            variant = VARIANTS["_10KW"]
        elif "P2_36_54KW" in req or "P3_36_54KW" in req:
            variant = VARIANTS["_36_54KW"]
        else:
            variant = None                                            # product without P2/P3: keep YOLO's variant
        todo = [d for d in dets if CLASS_NAMES[d.cls] in YOLO_FAMILY and (variant is None or CLASS_NAMES[d.cls] in req)]
        if not todo:
            return 0
        try:
            p3 = self.specialist.predict_p3(frame, [d.box for d in todo])
        except Exception as e:
            self.specialist_errors += 1
            if self.specialist_errors <= 3:
                print("P2/P3 specialist error (YOLO identity kept for this frame):", repr(e))
            return 0
        sc = self.cfg.p2p3_specialist
        for d, q in zip(todo, p3):
            if not np.isfinite(q):
                continue
            yname = CLASS_NAMES[d.cls]
            fam, conf = fuse(YOLO_FAMILY[yname], d.conf, float(q), sc.w_yolo, sc.w_spec)
            v = variant or VARIANTS["_10KW" if yname.endswith("_10KW") else "_36_54KW"]
            d.spec = {"yolo_class": yname, "yolo_conf": float(d.conf), "p3": float(q)}
            d.cls, d.conf = CLASS_NAMES.index(v[fam]), conf
        return len(todo)

    def track_records(self, only_visible=False):
        """Per physical track: the resolved identity (the same one the cycle uses) + its YOLO / specialist evidence."""
        out = []
        dups = set(self.cycle.required_duplicates())
        for o in sorted(self.tracker.objects.values(), key=lambda o: o.first_seen):
            if only_visible and not o.visible:
                continue
            if o.locked_cls is None and not o.visible:
                continue
            name, conf, status = o.display()
            ev = o.p2p3[-1] if o.p2p3 else None
            same_class = [x for x in self.tracker.objects.values() if x.locked_cls is not None and x.locked_cls == o.locked_cls]
            out.append({"track_id": o.id, "final_class": name, "packet": packet_label(name) if name in CLASS_NAMES else "?",
                        "final_conf": round(float(conf), 3),
                        "state": {LOCKED: "CONFIRMED", PROVISIONAL: "PROVISIONAL"}.get(status, "TENTATIVE"),
                        "yolo_class": CLASS_NAMES[o.last_cls] if o.last_cls >= 0 else None, "yolo_conf": round(float(o.last_conf), 3),
                        "spec_class": (("P3" if ev[3] >= 0.5 else "P2") if ev else None),
                        "spec_conf": (round(float(max(ev[3], 1 - ev[3])), 3) if ev else None),
                        "yolo_raw_class": ev[1] if ev else None, "yolo_raw_conf": round(float(ev[2]), 3) if ev else None,
                        "visible": bool(o.visible), "frames": o.n_obs_total, "bbox": [round(float(v), 1) for v in o.box],
                        "corrections": [f"{packet_label(CLASS_NAMES[c['from']])}->{packet_label(CLASS_NAMES[c['to']])}" for c in o.corrections],
                        "duplicate": bool(name in dups and len(same_class) > 1)})
        return out

    def _live_identity(self, t):
        """debug.live_identity: one line per visible track when its evidence/identity/state changes (or every 1 s)."""
        for r in self.track_records(only_visible=True):
            sig = (r["yolo_raw_class"] or r["yolo_class"], r["spec_class"], r["final_class"], r["state"])
            last = self._live_last.get(r["track_id"])
            if last and last[0] == sig and t - last[1] < 1.0:
                continue
            self._live_last[r["track_id"]] = (sig, t)
            yc = r["yolo_raw_class"] or r["yolo_class"]
            yf = r["yolo_raw_conf"] if r["yolo_raw_conf"] is not None else r["yolo_conf"]
            spec = f"SPECIALIST {r['spec_class']} {r['spec_conf']:.2f}" if r["spec_class"] else "SPECIALIST -"
            try:
                self.live_debug(f"cycle {self.cycle.cycle_id} t={t:8.2f} TRACK {r['track_id']:>4}: YOLO {yc} {yf:.2f} | {spec} | "
                                f"FINAL {r['final_class']} {r['final_conf']:.2f} | STATE {r['state']}"
                                + (f" | CORRECTED {','.join(r['corrections'])}" if r["corrections"] else "")
                                + (" | DUPLICATE" if r["duplicate"] else ""))
            except Exception as e:
                print("live identity log error:", repr(e))

    def specialist_info(self):
        s = self.specialist
        return {"enabled": s is not None, "status": self.specialist_status, "errors": self.specialist_errors,
                **({"latency": s.latency(), "imgsz": s.size} if s is not None else {})}

    def snapshot(self, now=None):
        with self._lock:
            s = self.cycle.snapshot(time.monotonic() if now is None else now)
            s["objects_visible"] = [{"class_name": v.class_name, "conf": round(v.conf, 3), "status": v.status,
                                     "required": v.required, "label": v.label,
                                     "box": [round(c, 1) for c in v.box]} for v in self.views] if s["state"] == COLLECTING else []
            s["association"] = dict(self.tracker.assoc_stats)
            s["objects_tracked"] = len(self.tracker.objects)
            s["active_required"] = list(self.required_packets)
            s["active_product"] = self.product
            s["armed"] = self.armed
            s["require_start"] = self.require_start
            s["raw_detections"] = self.last_frame_stats.get("detections", 0)
            s["raw_mode"] = bool(self.last_frame_stats.get("raw_mode", not self.armed))
            s["display_state"] = (s["state"] if s["state"] != COLLECTING
                                  else "INSPECTING" if self.armed else "WAITING")
            # per-packet status in product order (both UIs render exactly this)
            visible = {}
            for v in self.views:
                if v.status != RAW and (v.class_name not in visible or v.conf > visible[v.class_name]):
                    visible[v.class_name] = v.conf
            # DUPLICATE / CORRECTED (identity reached by a correction) / CONFIRMED / PROVISIONAL (fast lock, counts,
            # still correctable) / WAITING / MISSING (only after FINISH). The class shown is the track's CURRENT best
            # identity, so the panel follows a correction at once.
            corrected_to = {x["to"] for x in s["identity_corrections"]}
            pk = []
            for c in s["required"]:
                ids = self.cycle.confirmed.get(c, {}).get("object_ids", [])
                track_states = [self.tracker.objects[i].status for i in ids if i in self.tracker.objects]
                if c in s["duplicates"]:
                    st, cf = "DUPLICATE", s["confirmed"].get(c, {}).get("conf")
                elif c in s["confirmed"]:
                    st = ("CORRECTED" if c in corrected_to
                          else "CONFIRMED" if (LOCKED in track_states or not track_states) else "PROVISIONAL")
                    cf = s["confirmed"][c]["conf"]
                elif s["missing_final"] and c in s["missing"]:
                    st, cf = "MISSING", None
                else:
                    st, cf = "WAITING", (round(visible[c], 3) if s["state"] == COLLECTING and c in visible else None)
                pk.append({"packet": packet_label(c), "class_name": c, "state": st, "conf": cf})
            s["packets"] = pk
            s["other_locked"] = [{"packet": packet_label(c), "class_name": c} for c in s["detected_not_required"]]
            s["active_auto_finish_s"] = self.auto_finish_s
            s["config_version"] = self.config_version
            s["specialist"] = self.specialist_info()
            s["tracking"] = {"backend": self.tracking_backend, "active": self.tracking_error is None,
                             "impl": getattr(self.tracker, "impl", "built-in motion-compensated IoU tracker"),
                             "error": self.tracking_error, "errors": self.tracking_errors,
                             "params": vars(self.tracker.bt_args) if hasattr(self.tracker, "bt_args") else None}
            s["tracks"] = self.track_records() if s["state"] == COLLECTING or self.tracking_backend == "bytetrack" else []
            s["timing"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.last_frame_stats.items()
                           if k in ("detector_ms", "specialist_ms", "specialist_crops", "tracker_ms", "bytetrack_ms", "motion_ms", "total_ms")}
            s["frames_processed"] = self.cstats["frames"]
            s["last_record"] = dict(self.last_record) if (self.last_record and s["state"] != COLLECTING
                                                         and self.last_record["cycle_number"] == s["cycle_id"]) else None
            return s


def _dash_rect(img, p1, p2, col, th, dash=6, gap=6):
    (x1, y1), (x2, y2) = p1, p2
    for xa in range(x1, x2, dash + gap):
        cv2.line(img, (xa, y1), (min(xa + dash, x2), y1), col, th)
        cv2.line(img, (xa, y2), (min(xa + dash, x2), y2), col, th)
    for ya in range(y1, y2, dash + gap):
        cv2.line(img, (x1, ya), (x1, min(ya + dash, y2)), col, th)
        cv2.line(img, (x2, ya), (x2, min(ya + dash, y2)), col, th)


def draw_overlay(frame, views, scale=1.0):
    """Draw boxes/labels in place on the frame that is shown to the operator.
    Required packets: class colour, solid box (thicker when CONFIRMED, with a drawn check mark), class + confidence.
    Classes of another product: grey dashed box, 'NOT IN PRODUCT'. RAW detections (no cycle collecting): thin box,
    class + confidence only. `scale` maps AI-frame coords to this frame."""
    th = max(1, int(round(2 * max(frame.shape[:2]) / 900)))
    fs = max(0.45, 0.55 * max(frame.shape[:2]) / 900)
    for v in views:
        x1, y1, x2, y2 = (int(round(c * scale)) for c in v.box)
        raw = v.status == RAW
        if not v.required and not raw:
            col = NOT_REQUIRED_BGR
            _dash_rect(frame, (x1, y1), (x2, y2), col, th)
        else:
            col = CLASS_COLORS_BGR.get(v.class_name, (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), col,
                          max(1, th - 1) if raw else th + (1 if v.status in (LOCKED, PROVISIONAL) else 0))
        tid = f"#{v.track_id} " if v.show_id and v.track_id is not None else ""
        prefix = f"{tid}{v.class_name} {int(round(v.conf * 100))}% "
        locked = v.required and v.status == LOCKED
        rest = "CONFIRMED" if locked else ("" if raw else v.state_text.lstrip("~ "))
        if v.spec and v.show_id:
            rest += f" S:{v.spec[0]} {int(round(v.spec[1] * 100))}%"
        (pw, ph), _ = cv2.getTextSize(prefix, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        (rw, _), _ = cv2.getTextSize(rest, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        check_w = ph + 4 if locked else 0
        ty = max(ph + 4, y1)
        cv2.rectangle(frame, (x1, ty - ph - 6), (x1 + pw + check_w + rw + 6, ty), col, -1)
        cv2.putText(frame, prefix, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
        if locked:                                   # Hershey fonts have no '✓': draw the check mark
            cx = x1 + 3 + pw
            pts = np.array([[cx, ty - ph // 2 - 2], [cx + ph // 3, ty - 4], [cx + ph, ty - ph - 2]], np.int32)
            cv2.polylines(frame, [pts], False, (0, 0, 0), max(1, th), cv2.LINE_AA)
        cv2.putText(frame, rest, (x1 + 3 + pw + check_w, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return frame
