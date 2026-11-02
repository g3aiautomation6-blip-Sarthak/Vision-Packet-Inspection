"""Per-recipe detection & tracking settings (recipe rules["tracking"]): overrides of the live engine's defaults.

The live engine is POC2's InspectionPipeline (YOLO -> optional MobileNet identity verification -> ByteTrack -> IoU
continuity / temporal identity confirmation / evidence-based identity correction -> co-visibility duplicates -> cycle).
Its defaults live in POC2's packet_vision/config.yaml (never edited); a recipe stores only the values it changes and
build_pipeline applies them as config overrides for that product's session. No product-specific code: every product
uses the same keys.

Each setting: (engine config key, type, minimum, maximum, unit, meaning).
"""
SETTINGS = {
    # ---- detection (applies to POC2's detector and the platform detector adapter)
    "min_conf": ("detector.min_conf", float, 0.01, 0.95, "confidence 0-1",
                 "detections below this are discarded before tracking"),
    "nms_iou": ("detector.nms_iou", float, 0.10, 0.95, "IoU 0-1",
                "non-maximum suppression: overlapping boxes above this IoU are merged"),
    "nms_mode": ("detector.agnostic_nms", str, None, None, "class_agnostic | class_aware",
                 "class_agnostic: one physical packet gives one box even when two classes compete (engine default); "
                 "class_aware: boxes of different classes are suppressed separately"),
    # ---- ByteTrack (track identities across frames, incl. low-confidence second-stage matches)
    "track_high_thresh": ("tracking.bytetrack.track_high_thresh", float, 0.01, 0.95, "confidence 0-1",
                          "first-stage association threshold"),
    "track_low_thresh": ("tracking.bytetrack.track_low_thresh", float, 0.01, 0.95, "confidence 0-1",
                         "second-stage (low-score) association threshold"),
    "new_track_thresh": ("tracking.bytetrack.new_track_thresh", float, 0.01, 0.95, "confidence 0-1",
                         "a new track needs at least this confidence"),
    "track_buffer": ("tracking.bytetrack.track_buffer", int, 1, 600, "AI frames",
                     "how long a lost track is kept for re-identification (occlusion)"),
    "match_thresh": ("tracking.bytetrack.match_thresh", float, 0.05, 0.99, "cost 0-1 (1 - IoU, fused with score)",
                     "ByteTrack association gate"),
    # ---- IoU continuity / lost tracks (identity evidence of one physical packet)
    "track_iou_threshold": ("association.track_iou_threshold", float, 0.01, 0.95, "IoU 0-1",
                            "a detection continues a track's identity evidence at IoU >= this (or a short centre move)"),
    "lost_after_s": ("association.lost_after_s", float, 0.1, 30.0, "seconds",
                     "not matched for this long -> LOST (re-acquisition needs consistent evidence)"),
    "forget_unconfirmed_s": ("association.forget_unconfirmed_s", float, 0.1, 60.0, "seconds",
                             "unconfirmed tracks unseen for this long are dropped (confirmed ones are kept)"),
    # ---- temporal identity confirmation
    "fast_lock_confidence": ("confirmation.fast_lock_confidence", float, 0.05, 0.99, "confidence 0-1",
                             "a detection >= this makes the packet usable at once (PROVISIONAL, still correctable)"),
    "confirm_min_frames": ("confirmation.min_frames", int, 1, 100, "observations",
                           "observations before a track can be CONFIRMED"),
    "lock_conf": ("confirmation.lock_conf", float, 0.05, 0.99, "confidence 0-1",
                  "a 'strong' observation for confirmation has at least this confidence"),
    # ---- automatic identity correction (only with clear, continuous evidence)
    "correction_enabled": ("correction.enabled", bool, None, None, "true / false",
                           "allow evidence-based automatic correction of a confirmed packet's class"),
    "correction_min_confidence": ("correction.correction_min_confidence", float, 0.05, 0.99, "confidence 0-1",
                                  "the new class needs observations at least this confident"),
    "correction_min_strong_frames": ("correction.correction_min_strong_frames", int, 1, 50, "observations",
                                     "number of such observations among the recent continuous ones"),
    "correction_lead_ratio": ("correction.correction_lead_ratio", float, 0.5, 1.0, "vote share 0.5-1",
                              "the new class's share of the recent weighted vote"),
    # ---- duplicates: two physical packets of one class (repeated detections of one packet never count twice)
    "dup_min_covisible_frames": ("duplicate.min_covisible_frames", int, 1, 100, "AI frames",
                                 "two tracks count as two packets only after being seen together this long"),
    "dup_max_iou": ("duplicate.max_iou", float, 0.0, 0.9, "IoU 0-1",
                    "... with at most this overlap"),
    "dup_min_center_sep": ("duplicate.min_center_sep", float, 0.0, 10.0, "box sides",
                           "... and centres at least this far apart"),
}


class SettingsError(ValueError):
    pass


def validate(values):
    """{key: value} -> cleaned overrides (unknown keys / out-of-range values refused). None / "" = engine default."""
    out = {}
    for k, v in (values or {}).items():
        if v is None or v == "":
            continue
        if k not in SETTINGS:
            raise SettingsError(f"unknown detection / tracking setting {k!r}")
        _, typ, lo, hi, unit, _ = SETTINGS[k]
        if k == "nms_mode":
            if v not in ("class_agnostic", "class_aware"):
                raise SettingsError("nms_mode must be class_agnostic or class_aware")
            out[k] = v
            continue
        if typ is bool:
            out[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
            continue
        try:
            x = typ(v)
        except (TypeError, ValueError):
            raise SettingsError(f"{k} must be a number ({unit})")
        if not lo <= x <= hi:
            raise SettingsError(f"{k} must be between {lo} and {hi} ({unit})")
        out[k] = x
    if "track_low_thresh" in out and "track_high_thresh" in out and out["track_low_thresh"] > out["track_high_thresh"]:
        raise SettingsError("track_low_thresh must not be above track_high_thresh")
    return out


def engine_overrides(values):
    """Recipe settings -> POC2 config overrides (dotted keys for packet_vision.config.load_config)."""
    out = {}
    for k, v in validate(values).items():
        key = SETTINGS[k][0]
        out[key] = (v == "class_agnostic") if k == "nms_mode" else v
    return out


def detector_settings(values):
    """The recipe's detector overrides for the platform detector adapter: {min_conf, nms_iou, agnostic_nms}, only the
    keys the recipe sets (the model's inference settings apply otherwise)."""
    v = validate(values)
    out = {}
    if "min_conf" in v:
        out["min_conf"] = float(v["min_conf"])
    if "nms_iou" in v:
        out["nms_iou"] = float(v["nms_iou"])
    if "nms_mode" in v:
        out["agnostic_nms"] = v["nms_mode"] == "class_agnostic"
    return out


def schema(engine_cfg=None):
    """Every setting with its unit, meaning, allowed range and the engine default (for the recipe editor)."""
    def default(key):
        node = engine_cfg
        for part in key.split("."):
            node = getattr(node, part, None) if node is not None else None
        if key == "detector.agnostic_nms" and node is not None:
            return "class_agnostic" if node else "class_aware"
        return node
    return [{"key": k, "engine_key": s[0], "type": s[1].__name__, "min": s[2], "max": s[3], "unit": s[4],
             "meaning": s[5], "default": default(s[0]) if engine_cfg is not None else None}
            for k, s in SETTINGS.items()]
