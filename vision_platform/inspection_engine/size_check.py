"""SizeCheck: is a still packet physically too long? (`size_checks` in the variant's settings, per class)

The detector's box is loose around an object and varies between frames, so it is not used as a ruler. The part itself is
found inside the crop by its colour (`color_hsv`, OpenCV ranges); the length is the long side of the minimum-area rectangle
of the largest region (independent of rotation), as a fraction of the frame height. A camera at another height or zoom
needs a new limit, measured on the correct part.
"""
from __future__ import annotations

import statistics

import cv2
import numpy as np

MIN_AREA_FRAC, MIN_MEASUREMENTS = 0.01, 3


def measure_long_side(crop, color):
    """Long side in crop pixels, or None when no region of the part's colour is found, or it runs through the whole crop
    (then its end is not visible and its length is unknown)."""
    if crop is None or crop.size == 0:
        return None
    contours, _ = cv2.findContours(_color_mask(crop, color, 15), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    k = max(contours, key=cv2.contourArea)
    H, W = crop.shape[:2]
    if cv2.contourArea(k) < MIN_AREA_FRAC * H * W:
        return None
    x, y, w, ht = cv2.boundingRect(k)
    if (y <= 0 and y + ht >= H) or (x <= 0 and x + w >= W):
        return None
    return float(max(cv2.minAreaRect(k)[1]))


def _color_mask(img, color, close):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    lo, hi = color["hue"]
    mask = ((h >= lo) & (h <= hi) & (s >= color["min_sat"]) & (v >= color["min_val"])).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))


def calibrated_frame(frame_wh, check):
    """The limit was measured on one camera geometry: it says nothing about e.g. a portrait video."""
    return frame_wh[0] / max(frame_wh[1], 1) >= check.get("min_frame_aspect", 1.5)


def find_part(frame, check):
    """A part recognised directly by colour and shape (`detect_by_color`), independent of the detector -> (tight box,
    length as a fraction of the frame height) or None. Only when it is the one clear object of this colour: elongated, solid, small, in the middle of the view, and not
    in a scene full of that colour (foam, a sleeve). Limits measured on correct, wrong and no-stand recordings."""
    H, W = frame.shape[:2]
    if not calibrated_frame((W, H), check):
        return None
    k = 480 / max(H, W)
    small = cv2.resize(frame, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    blobs = []
    for c in cv2.findContours(_color_mask(small, check["color_hsv"], 7), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        touches_edge = x <= 0 or y <= 0 or x + w >= sw or y + h >= sh    # floor at the corners, a sleeve, foam
        blobs.append((cv2.contourArea(c), touches_edge, c))
    inner = [b for b in blobs if not b[1]]
    if not inner:
        return None
    area, _, c = max(inner, key=lambda b: b[0])
    (cx, cy), (a, b), _ = cv2.minAreaRect(c)
    long_side, short_side = max(a, b), max(min(a, b), 1.0)
    lo, hi = check.get("aspect", (2.8, 7.0))
    total = sw * sh
    ok = (check.get("min_long_frac", 0.38) <= long_side / k / H <= check.get("max_detect_frac", 0.70)
          and lo <= long_side / short_side <= hi
          and area / max(a * b, 1.0) >= 0.5
          and area / total <= check.get("max_area_frac", 0.035)
          and sum(x[0] for x in inner) - area <= 0.5 * area
          and sum(x[0] for x in blobs if x[1]) / total <= 0.2
          and 0.3 * sw <= cx <= 0.7 * sw and 0.2 * sh <= cy <= 0.8 * sh)
    x, y, w, h = cv2.boundingRect(c)
    return ((x / k, y / k, (x + w) / k, (y + h) / k), long_side / k / H) if ok else None


def verdict(sizes, limits):
    """-> {"length", "max", "ok", "measurements"} from an entry's measurements (median: one bad frame never decides)."""
    if len(sizes) < MIN_MEASUREMENTS:
        return {"length": None, "max": limits["max_long_frac"], "ok": None, "measurements": len(sizes)}
    length = statistics.median(sizes)
    return {"length": round(length, 3), "max": limits["max_long_frac"], "ok": length <= limits["max_long_frac"],
            "measurements": len(sizes)}
