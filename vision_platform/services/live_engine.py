"""Configuration-driven live inspection on top of the UNCHANGED POC2 engine.

What POC2 already does (reused as-is): YOLO detection, P2/P3 MobileNet ONNX specialist + fusion, ByteTrack physical
tracks, temporal identity (fast lock / confirmation / correction), P6 rule, co-visibility bookkeeping, cycle FINISH,
its own daily inspection_log.csv.

What the platform adds (generic, recipe-driven, no product-specific branches):
  * any packet classes: models whose classes differ from the frozen 12 run through PlatformDetector, their class names
    are appended to the engine's class list (pipeline_adapter.ensure_classes); a model with exactly the 12 frozen
    classes keeps POC2's own Detector, so existing POC2 recipes run exactly as before;
  * any expected quantity: count(C) = the largest set of confirmed tracks of class C that were pairwise seen together,
    clearly separated, for >= min_covisible_frames (the engine's own duplicate evidence). For quantity 1 this is
    exactly POC2's DUPLICATE rule (count >= 2 <=> duplicate);
  * one rule set with image mode (services.rules.evaluate_counts): missing / duplicate / unexpected / UNCERTAIN.
    UNCERTAIN (never PASS): a tentative (never confirmed) track whose candidate is a recipe class that is short;
  * explicit blockers instead of silent PASS: missing model classes, specialist unavailable for a P2/P3 recipe;
  * POC2's class-name-keyed tracking rules as PLATFORM MAPPINGS (no POC2 file changed): packets configured
    "hidden_after_placement" (catalog placement rules) join POC2's immediate-confirmation rule (p6.classes, via a
    config override); classes declared as aliases of POC2's P2/P3 classes join its stricter P2/P3 confirmation
    (tracker.p2p3_ids, re-applied to every new cycle's tracker);
  * the cycle verdict comes from the platform's CycleState (services.cycle_state): confirmed placements are kept for
    the cycle (a hidden packet after it disappears, a visible packet while occluded), one packet re-acquired as a
    new track counts once, nothing is carried into the next cycle, an unconfirmed hidden placement is UNCERTAIN;
  * existence vs identity: with the platform detector adapter, a fused P2/P3 identity confidence replaces the
    detection's confidence only when the detector's own confidence >= fusion.min_existence_for_identity_lift.
"""
import itertools
import time

from ..engine import _ensure_path
from ..pipeline_adapter import PlatformDetector, ensure_classes, existence_gate, install_aliases, p2p3_classes
from .rules import evaluate_counts


def max_covisible_set(ids, covisible, min_frames):
    """Largest subset of track ids whose every pair was seen together for >= min_frames (exact for <= 12 tracks,
    greedy above - a count is never invented, only possibly under-counted)."""
    ids = list(ids)
    if len(ids) <= 1:
        return len(ids)
    ok = lambda a, b: covisible(a, b) >= min_frames
    if len(ids) <= 12:
        for k in range(len(ids), 1, -1):
            for combo in itertools.combinations(ids, k):
                if all(ok(a, b) for a, b in itertools.combinations(combo, 2)):
                    return k
        return 1
    best = []
    for i in sorted(ids, key=lambda x: -sum(ok(x, y) for y in ids if y != x)):
        if all(ok(i, j) for j in best):
            best.append(i)
    return max(1, len(best))


def recipe_verdict(pipe, expected, rules, labels, live_cfg, blockers=()):
    """Platform verdict of the current engine cycle (call with the cycle finished or at any time)."""
    state = getattr(pipe, "platform_cycle", None)
    if state is not None:
        if state.cycle_id != pipe.cycle.cycle_id:          # no frame of this cycle processed yet: nothing counted
            state._reset(pipe.cycle.cycle_id, None)
        from packet_vision.cycle import COLLECTING
        v = state.verdict(pipe, rules["fail_on_unexpected"], labels, list(blockers), optional=rules.get("optional"),
                          final=pipe.cycle.state != COLLECTING)
        v["engine_result"] = pipe.cycle.state
        v["engine_reasons"] = list(pipe.cycle.reasons)
        return v
    from packet_vision.objects import TENTATIVE
    from packet_vision.products import CLASS_NAMES
    cyc, trk = pipe.cycle, pipe.tracker
    min_cov = int(live_cfg["min_covisible_frames"])
    counts = {}
    for name, entry in cyc.confirmed.items():
        ids = [i for i in entry["object_ids"]]
        counts[name] = max_covisible_set(ids, trk.covisible_frames, min_cov) if ids else 0
    counts = {k: v for k, v in counts.items() if v > 0}
    uncertain = {}
    for o in trk.objects.values():
        if o.status == TENTATIVE and o.n_obs_total >= 2:
            c, _, _ = o.leading()
            name = CLASS_NAMES[c] if c >= 0 else None
            if name in expected and counts.get(name, 0) < expected[name]:
                uncertain[name] = uncertain.get(name, 0) + 1
    v = evaluate_counts(expected, counts, rules["fail_on_unexpected"], labels, uncertain, list(blockers),
                        optional=rules.get("optional"))
    v["engine_result"] = cyc.state
    v["engine_reasons"] = list(cyc.reasons)
    return v


class EngineBuildError(RuntimeError):
    pass


def hidden_rule_overrides(expected, placement, default_conf=None):
    """The engine's hidden-after-placement rule (its config key is historically named "p6") from the PRODUCT's
    configuration only: exactly the expected classes whose placement is hidden_after_placement - none of the legacy
    engine's own defaults, and an empty list when the product has none. Lock confidence: the strictest configured."""
    from .cycle_state import HIDDEN
    hidden = [c for c, r in (placement or {}).items() if (r or {}).get("mode") == HIDDEN and c in expected]
    out = {"p6.classes": hidden}
    if hidden:
        if default_conf is None:
            from packet_vision.config import load_config
            default_conf = getattr(load_config().p6, "lock_confidence", 0.6)
        out["p6.lock_confidence"] = max(float(placement[c].get("min_conf") or 0.0) for c in hidden) or float(default_conf)
    return out, hidden


def build_pipeline(cfg, model, weights, loaded_model, expected, rules, specialist_weights=None, require_start=True,
                   first_cycle_number=1, force_adapter=False, aliases=None, placement=None, detector=None):
    """InspectionPipeline (POC2 class) configured for a platform recipe. Returns (pipeline, blockers, mode).
    placement: catalog.placement_rules(revision, cfg) - {class: {mode, min_conf, min_frames}}."""
    _ensure_path(cfg)
    from packet_vision.config import load_config
    from packet_vision.pipeline import InspectionPipeline
    from packet_vision.products import CLASS_NAMES, NUM_CLASSES
    from .cycle_state import HIDDEN, CycleState
    frozen = list(CLASS_NAMES[:NUM_CLASSES])
    over = {"detector.weights": str(weights), "detector.name": f"{model['name']} v{model['version']}"}
    if specialist_weights:
        over["p2p3_specialist.weights"] = str(specialist_weights)
    placement = dict(placement or {})
    hidden_over, hidden = hidden_rule_overrides(expected, placement)
    over.update(hidden_over)
    from ..tracking_settings import detector_settings, engine_overrides
    tracking = rules.get("tracking") or {}
    tuned = engine_overrides(tracking)                   # the recipe's detection / ByteTrack / IoU overrides
    over.update(tuned)
    ecfg = load_config(**over)
    missing = [c for c in expected if c not in model["classes"]]
    if missing:
        raise EngineBuildError("the model cannot detect " + ", ".join(missing) + " - train a model with these classes")
    # POC2's own Detector checks the model against the engine's WHOLE class list; once this process has appended
    # platform classes (any non-POC2 model was used), that check fails for the 12-class POC2 model as well - the
    # platform detector adapter then runs the same weights through the same pipeline
    if detector is not None:                             # an explicitly supplied detector (the POC2 engine's own)
        mode = f"POC2 detector - proven pipeline ({getattr(detector, 'info', {}).get('name', 'POC2')}, md5 " \
               f"{getattr(detector, 'info', {}).get('md5', '?')[:8]})"
    elif list(model["classes"]) == frozen and not force_adapter and len(CLASS_NAMES) == NUM_CLASSES:
        detector, mode = None, "POC2 detector (12 frozen classes)"
    else:
        detector, mode = PlatformDetector(cfg, loaded_model, detector_settings(tracking)),             f"platform detector ({len(model['classes'])} classes)"
    supplied = detector is not None and not isinstance(detector, PlatformDetector)
    ensure_classes(cfg, list(expected) + hidden)
    pipe = InspectionPipeline(ecfg, detector=detector, first_cycle_number=first_cycle_number,
                              require_start=require_start)
    afs = int(rules.get("auto_finish_s", 0) or 0)
    from packet_vision.pipeline import AUTO_FINISH_CHOICES as ENGINE_CHOICES
    pipe.apply_configuration(required_packets=list(expected), auto_finish_s=afs if afs in ENGINE_CHOICES else None)
    if afs not in ENGINE_CHOICES:                        # e.g. 15 s: a platform duration the engine's own UI does not
        pipe.auto_finish_s = pipe.cycle.auto_finish_s = afs   # offer (attributes only - POC2 code unchanged)
    pipe.platform_settings = {"applied": {k: v for k, v in tracking.items()
                                          if not (supplied and k in ("min_conf", "nms_iou", "nms_mode"))},
                              "not_applied": {k: "the proven POC2 engine uses its own shared detector settings"
                                              for k in tracking if supplied and k in ("min_conf", "nms_iou", "nms_mode")},
                              "auto_finish_s": afs}
    platform_mode = isinstance(detector, PlatformDetector)
    if pipe.specialist is not None:                      # platform classes declared = POC2 P2/P3 classes
        install_aliases(pipe, aliases, existence_gate(cfg) if platform_mode else None)
    _map_tracking_rules(pipe, aliases)
    pipe.platform_aliases = dict(aliases or {})          # platform class -> specialist (POC2 family) class name
    _attach_cycle_state(pipe, cfg, expected, placement, tracking.get("dup_min_covisible_frames"), rules.get("cycle"))
    blockers = []
    if set(expected) & p2p3_classes(cfg, aliases) and pipe.specialist is None:
        blockers.append(f"P2/P3 specialist unavailable ({pipe.specialist_status}) - P2/P3 identity is YOLO-only")
    return pipe, blockers, mode


def _map_tracking_rules(pipe, aliases):
    """Classes declared as aliases of POC2's P2/P3 classes get POC2's stricter P2/P3 confirmation (instance attribute
    of each cycle's tracker; POC2's code is unchanged)."""
    import packet_vision.p2p3_specialist as spec
    from packet_vision.products import CLASS_NAMES
    ids = {CLASS_NAMES.index(k) for k, v in (aliases or {}).items() if v in spec.YOLO_FAMILY and k in CLASS_NAMES}
    if not ids:
        return

    def apply():
        pipe.tracker.p2p3_ids = set(pipe.tracker.p2p3_ids) | ids
    orig = pipe._new_cycle

    def new_cycle(t):
        orig(t)
        apply()
    pipe._new_cycle = new_cycle
    apply()


def verifier_view_labels(views, rows):
    """The overlay label of a product identity verifier: ITS label and confidence on the matching detection
    ("P3_kw 92%", "P2_kw? 61%" when uncertain, "not a packet" when rejected). Without this, the POC2 overlay reads the
    verifier's confidence as a P2/P3 probability and labels every packet "P2" / "P3" (the POC2 two-class specialist's
    display) - a wrong identity on screen and in the candidate-test trace. The views' classes are not changed."""
    import dataclasses
    from .cycle_state import _box_iou
    out = []
    for v in views or []:
        box = list(getattr(v, "box", ()) or ())
        best = max(((_box_iou(box, r["box"]), r) for r in rows or [] if len(box) == 4), default=(0.0, None),
                   key=lambda x: x[0])
        spec = None
        if best[1] is not None and best[0] >= 0.3:
            r = best[1]
            lab = r.get("label") or r.get("class") or "?"
            if r.get("verification") == "REJECTED":
                lab = "not a packet"
            elif r.get("verification") == "UNCERTAIN":
                lab = f"{lab}?"
            spec = (lab, float(r.get("label_conf") or 0.0))
        try:
            v = dataclasses.replace(v, spec=spec) if dataclasses.is_dataclass(v) else v
        except (TypeError, ValueError):
            pass
        out.append(v)
    return out


def _attach_cycle_state(pipe, cfg, expected, placement, min_covisible=None, cycle_rules=None):
    """Feed the platform CycleState after every processed frame; optional auto-next (cycle.auto_next_after_finish_s:
    after FINISH, no recipe packet in view for that long = the next cycle has begun)."""
    from packet_vision.cycle import COLLECTING
    from .cycle_state import CycleState
    state = CycleState(expected, placement, int(min_covisible or cfg["live"]["min_covisible_frames"]),
                       min_existence=float(((cfg.get("fusion") or {}).get("min_existence_for_identity_lift")) or 0),
                       reacquire_gap_s=float(getattr(getattr(pipe.cfg, "association", None), "lost_after_s", 1.0)),
                       cycle_rules=cycle_rules)
    pipe.platform_cycle = state
    auto = float(((cfg.get("cycle") or {}).get("auto_next_after_finish_s")) or 0)
    orig = pipe.process
    seen = {"t": None}

    def process(frame, t):
        pipe.platform_t = t                              # the frame time an identity verifier hook records with
        pipe.platform_frame_verification = []
        if getattr(frame, "shape", None) is not None:
            state.frame_size = (int(frame.shape[1]), int(frame.shape[0]))
        views = orig(frame, t)
        if getattr(pipe, "platform_verifier", None) is not None:
            views = verifier_view_labels(views, pipe.platform_frame_verification)
        if pipe.cycle.state == COLLECTING:
            state.observe(pipe, t)
            seen["t"] = None
            tmo = float(state.cyc.get("timeout_s") or 0)
            if tmo > 0 and state.started_t is not None and t - state.started_t >= tmo:
                state.timed_out = True                   # finalized NG / TIMEOUT - never left in progress
                pipe.finish_inspection(t=t)
        elif auto > 0:
            if seen["t"] is None or any(getattr(v, "required", False) for v in pipe.views):
                seen["t"] = t
            elif t - seen["t"] >= auto:
                pipe.next_cycle(t)
                seen["t"] = None
        return views
    pipe.process = process
    return state


def run_video_cycle(cfg, model, weights, loaded_model, video_path, expected, rules, labels, specialist_weights=None,
                    stride=3, cancel=None, force_adapter=False, aliases=None, placement=None, detector=None,
                    verifier=None):
    """One recorded packing cycle through the live engine, deterministically: every `stride`-th frame with the
    media timestamp (POC2's validation method), START at the first frame, FINISH after the last.
    verifier: a product identity verifier handle (services/verification.py), attached exactly as Live Inspection
    attaches it. Returns the platform verdict + the engine's own verdict + timing."""
    import cv2
    pipe, blockers, mode = build_pipeline(cfg, model, weights, loaded_model, expected, rules, specialist_weights,
                                          require_start=False, force_adapter=force_adapter, aliases=aliases,
                                          placement=placement, detector=detector)
    if verifier is not None:
        verifier.engine_hook(pipe, None, existence_gate(cfg))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise EngineBuildError(f"cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i, n_ai, t_ai = 0, 0, 0.0
    t0 = time.perf_counter()
    try:
        while True:
            if cancel and cancel():
                raise EngineBuildError("cancelled")
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                ta = time.perf_counter()
                pipe.process(frame, i / fps)
                t_ai += time.perf_counter() - ta
                n_ai += 1
            i += 1
    finally:
        cap.release()
    if i == 0:
        raise EngineBuildError(f"{video_path}: no frames decoded")
    pipe.finish_inspection(t=i / fps)
    v = recipe_verdict(pipe, expected, rules, labels, cfg["live"], blockers)
    v.update(frames=i, ai_frames=n_ai, mean_ai_ms=round(1000 * t_ai / max(1, n_ai), 1),
             seconds=round(time.perf_counter() - t0, 1), detector_mode=mode,
             specialist=pipe.specialist_status, tracking=pipe.tracking_backend,
             identity_corrections=[x["text"] for x in pipe.cycle.snapshot(i / fps)["identity_corrections"]],
             # the engine's own lock events (media time) - cycle evaluation compares them with labelled events
             lock_events=[{k: x.get(k) for k in ("t", "event", "class_name", "object_id")}
                          for x in list(getattr(pipe, "lock_log", []))[-500:]],
             detections=list(getattr(getattr(pipe, "platform_cycle", None), "detections", []) or []))
    return v
