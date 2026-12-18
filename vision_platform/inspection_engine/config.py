"""Engine settings: built-in defaults, overridden by platform_config.yaml `inspection_engine`.

Values marked (calibrate) must be checked against REAL detector output of the variant's model on recorded cycles
(tools/measure_box_jitter.py) - they are starting points, never proven production values.
"""
from __future__ import annotations

import copy

DEFAULTS = {
    "variants": {},                      # "product/variant": "v2" | "v2_candidate" | "legacy"
    "default_engine": "legacy",          # engine of a variant not listed in `variants` (a product added later)
    "variant_settings": {},              # "product/variant": {...} - product-specific overrides of this dict
    "new_product_settings": {},          # the same overrides for a variant in neither `variants` nor `variant_settings`
    "detection": {"min_conf": 0.25,      # detector floor: packet CANDIDATES
                  "nms_iou": 0.5, "agnostic_nms": True},
    "identity": {"min_conf": 0.50,       # an identity vote needs this confidence (recipe min_confidence wins)
                 "window": 10, "min_votes": 3, "min_share": 0.70},
    "tracking": {"match_iou": 0.25, "max_center_dist_frac": 0.6,
                 "occlusion_s": 1.5},    # (calibrate) a track survives this long without detections
    "placement": {
        "mode": "placed",                # placed: counted when still above the inverter (transfer.py)
                                         # seen: counted as soon as the model has confirmed it in view
        "region": None,                  # optional [x1,y1,x2,y2] (0-1, frame-relative) of the box / inverter area:
                                         # CONTEXT only - a box inside it is not counted for being there
        "stable_s": 0.8,                 # (calibrate) still for this long = placed above the inverter
        "stable_shift_frac": None,       # (calibrate) max centre shift / box diagonal while still; None = measured
        "stable_size_frac": None,        # (calibrate) max relative area change while still; None = measured
        "measured_jitter": {"shift_frac_p95": 0.04, "size_frac_p95": 0.10},   # replaced by the jitter measurement
        "jitter_margin": 2.0,            # still if movement <= margin x the measured p95 detector jitter
        "unresolved_after_s": 4.0,       # stable but identity still unconfirmed this long -> UNKNOWN event
        "reassociate_s": 3.0,            # a lost COUNTED packet re-appearing near its place = same physical packet
        "reassociate_dist_frac": 1.0,
        "infer_hidden_placement": False,  # count a confirmed packet that vanishes inside the box (flagged inferred)
        "hidden_confirm_s": 2.0,         # ... after not being seen again for this long
        "edge_margin_frac": 0.04},       # ... and only if it was not lost at the frame edge (= carried out of view)
    "recognition": {                     # PRODUCT configuration (variant_settings) - never packet names in code
        "no_identity_in_hand": [],       # recipe classes whose identity is NOT accepted while held / moving
        "lookalike_classes": [],         # classes a dedicated look-alike classifier may decide between
        "lookalike_other_class": None,   # a box read as a look-alike that the classifier FIRMLY calls "not a look-alike"
                                         # is this class (physical.py; needs the look-alike classifier)
        "multi_piece_classes": [],       # recipe classes whose contents may arrive as 1, 2, 3 ... separate pieces /
                                         # bags: every further object read as that class is a PIECE of the packet
                                         # already counted (joins it at once) - never a duplicate (physical.py)
        "lookalike_classifier": {"mode": "disabled",   # disabled | advisory | correct | authoritative
                                 "checkpoint": None, "threads": 2, "device": None},
        "geometry": "advisory"},         # OpenCV shape / colour evidence: never decides
    "box": {"clear_s": 2.0,              # no packet visible for this long after completion = placement area clear
            "require_operator_confirmation": True,    # the camera cannot tell "box removed" from "packets hidden"
            "auto_next_cycle": False},   # continuous production: area seen clear -> the next cycle starts by itself
    "size_checks": {},                   # class: {"max_long_frac", "label"} - physical length limit (size_check.py)
    "auto_complete_s": 3.0,              # all required packets confirmed + nothing unresolved this long -> close
    "auto_complete_optional_s": 5.0,     # the same while an optional packet is not there yet: time to place it last
    "storage": {"dir": "inspection_engine"},         # under the workspace
    "recording": {"enabled": False,      # raw live frames per cycle -> <storage>/recordings (replay / training data)
                  "fps": 15, "keep_days": 7},
    "release": {"automatic_pass": False},  # False: a passing cycle is TRIAL_PASS until real-camera acceptance
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def engine_config(platform_cfg=None, overrides=None, variant=None):
    """Defaults <- platform_config.yaml inspection_engine <- its variant_settings[variant] <- overrides."""
    cfg = _merge(DEFAULTS, (platform_cfg or {}).get("inspection_engine") or {})
    if variant:
        own = cfg.get("variant_settings") or {}
        new = variant not in own and variant not in (cfg.get("variants") or {})
        cfg = _merge(cfg, cfg.get("new_product_settings") if new else own.get(variant))
    return _merge(cfg, overrides)


def engine_for_variant(platform_cfg, pid, vid, candidate=False):
    """'v2' = engine v2 for production and candidate sessions; 'v2_candidate' = engine v2 ONLY for candidate tests
    (an undeployed model), production keeps the legacy engine; anything else = legacy."""
    cfg = engine_config(platform_cfg)
    mode = (cfg["variants"] or {}).get(f"{pid}/{vid}", cfg["default_engine"])
    if mode == "v2" or (mode == "v2_candidate" and candidate):
        return "v2"
    return "legacy"


def prefix_of(class_name):
    """'<packet>_<product>' -> '<packet>' (packet identity independent of the product suffix)."""
    return str(class_name).split("_", 1)[0]
