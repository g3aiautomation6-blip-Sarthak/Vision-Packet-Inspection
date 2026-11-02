"""OpenCV shape verification - an INDEPENDENT, non-learned-by-backprop identity signal for look-alike packet classes.

    detection box -> crop (box + small margin) -> quality checks -> aspect-preserving normalisation
                  -> dark-object mask (the packet's dark parts inside a clear bag; adaptive to lighting)
                  -> generic measurements (rotation- and scale-invariant):
                       geometry  elongation, solidity, rectangular fill, separate dark parts and their share,
                                 elongation of all parts together, end taper / end asymmetry along the main axis,
                                 edge (rib) density on the body, body size in the crop
                       colour    red pixels touching the body (a coloured ring), bright unsaturated thin metal
                  -> per-class likelihood from a SHAPE PROFILE (robust per-class statistics measured on the product's
                     TRAINING crops, stored as data - workspace/verification/shape_profiles/<id>.json)
                  -> {status, probs, evidence, reasons}

Nothing here names a product or a class: which classes are shape-verified, what each class is expected to show and
the statistics all come from the profile. The decision rules guard against single-feature decisions:
  * every feature's contribution is capped (|z| <= Z_CLAMP) and colour / metal features are down-weighted (a red
    patch or a loose silver pin can never decide on its own - they are loose parts / shared by several classes);
  * a verdict needs >= min_valid_features geometric measurements (else INCONCLUSIVE);
  * a CONTRADICTION must survive leaving out its single most influential feature (leave-one-out).
Shape evidence never creates, removes or moves a detection and never picks a class by itself: fusion with the detector
and classifier (fuse) can only CONFIRM their identity or turn it UNCERTAIN.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

NORM_SIDE = 256                 # crops are normalised to this long side (aspect kept) before measuring
CROP_MARGIN = 0.05              # context around the box (the box already encloses the packet)
MIN_CROP_SIDE = 24              # px in the source frame: below it no shape can be measured
MIN_BLUR_VAR = 15.0             # Laplacian variance of the normalised crop: below = motion blur / out of focus
MAX_SATURATED = 0.35            # share of clipped (glare) pixels above which the crop is not measurable
DARK_MIN, DARK_MAX = 0.015, 0.85   # dark share of the crop: none = no dark object; almost all = no figure / ground
Z_CLAMP = 3.0                   # one feature's |z| is capped: its log-likelihood contribution is bounded
SCALE_FLOOR = 0.15              # per-feature scale floor as a share of the pooled spread (no zero-width classes)

GEOMETRY = ("elongation", "solidity", "fill", "parts", "parts_share", "union_elongation", "end_taper", "end_asym",
            "rib_density", "body_size")
COLOUR = ("red_share", "metal_share")
FEATURES = GEOMETRY + COLOUR
# red_share: measured and logged, weight 0 by default - on the kW training crops (2026-10-30) red near the body was
# found as often on classes WITHOUT a red ring (reddish skin / reflections) as on the class with one, so it carried no
# identity information; a profile may set a weight once a camera / lighting setup shows the ring reliably
DEFAULT_WEIGHTS = {**{f: 1.0 for f in GEOMETRY}, "red_share": 0.0, "metal_share": 0.4}

VALID, INVALID_CROP, INCONCLUSIVE = "VALID", "INVALID_CROP", "INCONCLUSIVE"
SUPPORTS, CONTRADICTS = "SUPPORTS", "CONTRADICTS"


class ShapeProfileError(ValueError):
    pass


# ==================================================================== measurement
def _crop(img, box, margin=CROP_MARGIN):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
    a, b, c, d = int(max(0, x1 - mw)), int(max(0, y1 - mh)), int(min(W, x2 + mw)), int(min(H, y2 + mh))
    return img[b:d, a:c] if c > a and d > b else None


def crop_quality(img, box):
    """(normalised BGR crop | None, problems[], quality{}) - the reasons a crop cannot be measured are reported."""
    import cv2
    if img is None:
        return None, ["source image unreadable"], {}
    x1, y1, x2, y2 = [float(v) for v in box]
    if not (x2 > x1 and y2 > y1):
        return None, ["empty box"], {}
    H, W = img.shape[:2]
    if x2 <= 0 or y2 <= 0 or x1 >= W or y1 >= H:
        return None, ["box outside the image"], {}
    c = _crop(img, box)
    if c is None or min(c.shape[:2]) < MIN_CROP_SIDE:
        return None, [f"crop smaller than {MIN_CROP_SIDE} px"], {}
    s = NORM_SIDE / max(c.shape[:2])
    n = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    g = cv2.cvtColor(n, cv2.COLOR_BGR2GRAY)
    q = {"src_w": int(c.shape[1]), "src_h": int(c.shape[0]), "blur_var": round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1),
         "saturated": round(float((g >= 250).mean()), 4), "mean_v": round(float(g.mean()), 1),
         "clipped_box": bool(x1 < 1 or y1 < 1 or x2 > W - 1 or y2 > H - 1)}
    probs = []
    if float(g.std()) < 4.0:
        probs.append("blank crop (no image content)")
    if q["blur_var"] < MIN_BLUR_VAR:
        probs.append(f"blurred (Laplacian variance {q['blur_var']} < {MIN_BLUR_VAR})")
    if q["saturated"] > MAX_SATURATED:
        probs.append(f"glare: {q['saturated']:.0%} of the crop is clipped white")
    return n, probs, q


def dark_mask(bgr):
    """The packet's dark parts: dark AND near-neutral (low Lab chroma - black plastic is colourless under any light
    colour; a hand, even in shadow, cardboard and coloured panels keep their hue). Darkness threshold adapted to the
    crop (Otsu on L, at most 0.55 x the crop's median lightness, clamped). Measured on review sheets: a value-only
    threshold took the hand and the shadows for the packet."""
    import cv2
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    a, b = lab[..., 1].astype(np.int16) - 128, lab[..., 2].astype(np.int16) - 128
    chroma = np.sqrt((a * a + b * b).astype(np.float32))
    otsu, _ = cv2.threshold(cv2.GaussianBlur(L, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(min(otsu, 0.55 * float(np.median(L))), 35, 100))
    m = ((L < thr) & (chroma < 14 + 0.15 * L.astype(np.float32))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return m, hsv, thr


def _rect_elong(points):
    import cv2
    (_, _), (w, h), ang = cv2.minAreaRect(points)
    lo, hi = sorted((max(w, 1.0), max(h, 1.0)))
    return math.log(hi / lo), lo * hi, ang


def _width_profile(mask):
    """Widths of the mask across its principal axis, in 20 bins along it (rotation invariant)."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    pts -= pts.mean(0)
    _, vecs = np.linalg.eigh(np.cov(pts.T))
    major, minor = vecs[:, 1], vecs[:, 0]
    a, b = pts @ major, pts @ minor
    edges = np.linspace(a.min(), a.max() + 1e-6, 21)
    w = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = b[(a >= lo) & (a < hi)]
        w.append(float(sel.max() - sel.min() + 1) if sel.size else 0.0)
    return np.array(w)


def measure(img, box):
    """All measurements of one detection -> {"status": VALID | INVALID_CROP, "features": {...}, "quality": {...},
    "reasons": [...]} (feature None = not measurable on this crop). Never raises: an unexpected measurement error is
    an INVALID_CROP with its reason (the live loop keeps running, the detection becomes UNCERTAIN)."""
    t0 = time.perf_counter()
    try:
        return _measure(img, box, t0)
    except Exception as e:
        return {"status": INVALID_CROP, "features": {}, "quality": {},
                "reasons": [f"measurement error ({type(e).__name__}: {e})"[:200]],
                "ms": round((time.perf_counter() - t0) * 1000, 2)}


def _measure(img, box, t0):
    import cv2
    n, probs, q = crop_quality(img, box)
    if n is None or probs:
        return {"status": INVALID_CROP, "features": {}, "quality": q, "reasons": probs,
                "ms": round((time.perf_counter() - t0) * 1000, 2)}
    m, hsv, thr = dark_mask(n)
    area = m.size
    share = float(m.mean())
    q["dark_threshold"], q["dark_share"] = round(thr, 1), round(share, 4)
    if not DARK_MIN <= share <= DARK_MAX:
        why = "no dark object found in the box" if share < DARK_MIN else "no object / background separation"
        return {"status": INVALID_CROP, "features": {}, "quality": q, "reasons": [why],
                "ms": round((time.perf_counter() - t0) * 1000, 2)}
    k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    main_i = int(np.argmax(areas)) + 1
    main_a = float(areas.max())
    sig = sorted({main_i} | {i + 1 for i, a in enumerate(areas) if a >= max(0.01 * area, 0.12 * main_a)})
    if main_a < 0.005 * area:
        return {"status": INVALID_CROP, "features": {}, "quality": q,
                "reasons": ["dark parts too fragmented (largest < 0.5 % of the crop)"],
                "ms": round((time.perf_counter() - t0) * 1000, 2)}
    main = (lab == main_i).astype(np.uint8)
    cnts, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    hull_a = float(cv2.contourArea(cv2.convexHull(cnt))) or 1.0
    el, rect_a, _ = _rect_elong(cnt)
    union = np.isin(lab, sig).astype(np.uint8)
    upts = cv2.findNonZero(union)
    uel, _, _ = _rect_elong(upts)
    f = {"elongation": el, "solidity": main_a / hull_a, "fill": main_a / max(rect_a, 1.0),
         "parts": float(min(len(sig), 4)), "parts_share": 1.0 - main_a / max(float(union.sum()), 1.0),
         "union_elongation": uel, "body_size": math.sqrt(main_a / area)}
    w = _width_profile(main)
    med = float(np.median(w[w > 0])) if (w > 0).any() else 0.0
    if med > 0:
        e1, e2 = float(np.mean(w[:3])), float(np.mean(w[-3:]))
        f["end_taper"] = min(e1, e2) / med
        f["end_asym"] = abs(e1 - e2) / med
    else:
        f["end_taper"] = f["end_asym"] = None
    g = cv2.cvtColor(n, cv2.COLOR_BGR2GRAY)
    inner = cv2.erode(main, np.ones((5, 5), np.uint8))
    if inner.sum() >= 50:
        ed = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 20, 60)
        f["rib_density"] = float((ed[inner > 0] > 0).mean())
    else:
        f["rib_density"] = None
    # colour evidence ON the object only: red / metal pixels within a band around the dark parts (never the whole
    # crop - a red background or bag glare elsewhere is not the packet)
    rad = max(3, int(0.06 * NORM_SIDE))
    near = cv2.dilate(union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h <= 10) | (h >= 170)) & (s >= 100) & (v >= 50) & (near > 0)
    f["red_share"] = float(red.sum()) / max(float(union.sum()), 1.0)
    metal = (s < 45) & (v > 200) & (near > 0) & (union == 0)
    mk, mlab, mst, _ = cv2.connectedComponentsWithStats(metal.astype(np.uint8), connectivity=8)
    thin = 0.0
    for i in range(1, mk):                                    # thin elongated bright parts only (not broad bag glare)
        bw, bh = mst[i, cv2.CC_STAT_WIDTH], mst[i, cv2.CC_STAT_HEIGHT]
        if mst[i, cv2.CC_STAT_AREA] >= 15 and max(bw, bh) >= 3 * max(1, min(bw, bh)):
            thin += mst[i, cv2.CC_STAT_AREA]
    f["metal_share"] = thin / max(float(union.sum()), 1.0)
    f = {k2: (None if v2 is None else round(float(v2), 5)) for k2, v2 in f.items()}
    return {"status": VALID, "features": f, "quality": q, "reasons": [],
            "ms": round((time.perf_counter() - t0) * 1000, 2)}


# ==================================================================== profile (data) + likelihood
def build_profile(samples, classes, name, source, weights=None, notes=None, min_per_class=10):
    """samples: [{"class_name", "features"}] measured on TRAINING crops only -> profile dict (robust statistics).
    Classes with fewer than min_per_class valid crops are refused (no statistics from a handful of crops)."""
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    stats, counts = {}, {}
    pooled = {f: [s["features"][f] for s in samples if s["class_name"] in classes and
                  s["features"].get(f) is not None] for f in FEATURES}
    spread = {f: (float(np.percentile(v, 90) - np.percentile(v, 10)) if len(v) >= 5 else 0.0) for f, v in pooled.items()}
    for c in classes:
        rows = [s["features"] for s in samples if s["class_name"] == c]
        counts[c] = len(rows)
        if len(rows) < min_per_class:
            raise ShapeProfileError(f"{c}: {len(rows)} measurable training crops (< {min_per_class})")
        stats[c] = {}
        for f in FEATURES:
            v = np.array([r[f] for r in rows if r.get(f) is not None], float)
            if v.size < max(5, min_per_class // 2):
                continue
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med))) * 1.4826
            stats[c][f] = {"median": round(med, 5), "scale": round(max(mad, SCALE_FLOOR * spread[f], 1e-3), 5),
                           "n": int(v.size)}
    return {"name": name, "classes": list(classes), "features": list(FEATURES), "weights": weights,
            "stats": stats, "train_crops": counts, "source": source, "notes": notes or {},
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "format": 1}


def load_profile(path):
    p = Path(path)
    if not p.exists():
        raise ShapeProfileError(f"shape profile not found: {p}")
    try:
        prof = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise ShapeProfileError(f"shape profile unreadable ({type(e).__name__}: {e})")
    if prof.get("format") != 1 or not prof.get("classes") or set(prof["classes"]) - set(prof.get("stats") or {}):
        raise ShapeProfileError("shape profile incomplete (format / classes / statistics)")
    return prof


def likelihoods(profile, feats, drop=()):
    """{class: log-likelihood}, {feature: {class: contribution}} over the profile's classes (features absent on the
    crop or without statistics are skipped; `drop` = features left out)."""
    ll = {c: 0.0 for c in profile["classes"]}
    contrib = {}
    for f in profile["features"]:
        x = feats.get(f)
        if x is None or f in drop:
            continue
        per = {}
        for c in profile["classes"]:
            s = profile["stats"][c].get(f)
            if s is None:
                break
            z = min(abs(x - s["median"]) / s["scale"], Z_CLAMP)
            per[c] = -0.5 * float(profile["weights"].get(f, 1.0)) * z * z
        else:
            contrib[f] = per
            for c, v in per.items():
                ll[c] += v
    return ll, contrib


def _softmax(ll):
    m = max(ll.values())
    e = {c: math.exp(v - m) for c, v in ll.items()}
    z = sum(e.values())
    return {c: v / z for c, v in e.items()}


class ShapeVerifier:
    """A loaded shape profile + decision settings (validated; calibrated on VALIDATION crops - tools/
    eval_shape_pipeline.py)."""

    def __init__(self, profile, veto_below=0.1, min_valid_features=6, require_support=False, support_min=0.5):
        self.profile = profile
        self.classes = list(profile["classes"])
        self.veto_below, self.support_min = float(veto_below), float(support_min)
        self.min_valid = int(min_valid_features)
        self.require_support = bool(require_support)

    def evaluate(self, m, claimed):
        """measure() result + the class the detector / classifier claim -> shape verdict for that claim:
        SUPPORTS | CONTRADICTS | INCONCLUSIVE | INVALID_CROP, with probabilities and readable evidence."""
        out = {"claimed": claimed, "probs": None, "looks_like": None, "evidence": [], "reasons": list(m["reasons"]),
               "quality": m.get("quality"), "ms": m.get("ms")}
        if m["status"] != VALID:
            return {**out, "status": INVALID_CROP}
        if claimed not in self.classes:
            return {**out, "status": INCONCLUSIVE, "reasons": [f"{claimed} is not shape-verified by this profile"]}
        feats = m["features"]
        n_geo = sum(1 for f in GEOMETRY if feats.get(f) is not None)
        ll, contrib = likelihoods(self.profile, feats)
        p = _softmax(ll)
        top = max(p, key=p.get)
        out.update(probs={c: round(v, 4) for c, v in p.items()}, looks_like=top,
                   evidence=sorted(({"feature": f, "value": feats[f], "favours": max(v, key=v.get),
                                     "weight": round(float(self.profile["weights"].get(f, 1.0)), 2)}
                                    for f, v in contrib.items()), key=lambda e: e["feature"]))
        if n_geo < self.min_valid:
            return {**out, "status": INCONCLUSIVE,
                    "reasons": [f"only {n_geo} geometric measurements (< {self.min_valid})"]}
        if p[claimed] < self.veto_below:
            # robust: the contradiction must hold without its most influential single feature
            gain = {f: v[top] - v[claimed] for f, v in contrib.items()}
            key = max(gain, key=gain.get) if gain else None
            p2 = _softmax(likelihoods(self.profile, feats, drop=(key,))[0]) if key else p
            if p2[claimed] < self.veto_below:
                return {**out, "status": CONTRADICTS,
                        "reasons": [f"shape looks like {top} ({p[top]:.2f}); {claimed} only {p[claimed]:.2f} "
                                    f"(< {self.veto_below:.2f}, also without '{key}')"]}
            return {**out, "status": INCONCLUSIVE,
                    "reasons": [f"{claimed} {p[claimed]:.2f} rests on one feature ('{key}') - not decided by it"]}
        if p[claimed] >= self.support_min:
            return {**out, "status": SUPPORTS, "reasons": [f"shape consistent with {claimed} ({p[claimed]:.2f})"]}
        return {**out, "status": INCONCLUSIVE, "reasons": [f"shape neither confirms nor contradicts {claimed} "
                                                           f"({p[claimed]:.2f})"]}

    def check(self, img, box, claimed):
        return self.evaluate(measure(img, box), claimed)


# ==================================================================== fusion with detector + classifier
CONFIRMED = "CONFIRMED"
IDENTITY_OK = ("VERIFIED", "KEPT", "CORRECTED")


def outcome_label(cls, labels=None):
    return f"{CONFIRMED}_{(labels or {}).get(cls) or cls}"


def fuse(identity_status, final_class, shape, require_support=False, labels=None):
    """Classifier/detector identity (verification.decide status + class) + shape verdict -> (outcome, reason).
    outcome: CONFIRMED_<label> | UNCERTAIN | INVALID_CROP. The shape check can only keep or withdraw an identity."""
    if identity_status not in IDENTITY_OK:
        return "UNCERTAIN", "detector / classifier did not establish the identity"
    st = shape["status"]
    if st == INVALID_CROP:
        return INVALID_CROP, "shape not measurable: " + "; ".join(shape["reasons"] or ["invalid crop"])
    if st == CONTRADICTS:
        return "UNCERTAIN", "OpenCV shape disagrees: " + "; ".join(shape["reasons"])
    if st == INCONCLUSIVE and require_support:
        return "UNCERTAIN", "OpenCV shape support required but inconclusive: " + "; ".join(shape["reasons"])
    return outcome_label(final_class, labels), ("shape supports" if st == SUPPORTS else "shape inconclusive (not "
                                                "contradicting)") + f" - {'; '.join(shape['reasons'])}"


def from_config(shape_cfg, profiles_dir):
    """Version config {"enabled", "profile", "veto_below", "min_valid_features", "require_support"} -> ShapeVerifier
    (raises ShapeProfileError: a configured but unloadable profile is reported, never silently skipped)."""
    prof = load_profile(Path(profiles_dir) / f"{shape_cfg['profile']}.json")
    return ShapeVerifier(prof, shape_cfg.get("veto_below", 0.1), shape_cfg.get("min_valid_features", 6),
                         shape_cfg.get("require_support", False), shape_cfg.get("support_min", 0.5))


def normalize_config(shape, group_classes):
    """Validate a proposal's "shape" block (None / disabled -> {"enabled": False})."""
    if not shape or not shape.get("enabled"):
        return {"enabled": False}
    prof = str(shape.get("profile") or "").strip()
    if not prof or any(ch in prof for ch in "/\\:") or prof.startswith("."):
        raise ShapeProfileError("shape.profile must be a profile id (file name without path)")
    out = {"enabled": True, "profile": prof}
    for k, lo, hi, d in (("veto_below", 0.0, 0.5, 0.1), ("support_min", 0.2, 0.99, 0.5)):
        x = float(shape.get(k, d))
        if not lo <= x <= hi:
            raise ShapeProfileError(f"shape.{k} must be between {lo} and {hi}")
        out[k] = x
    mv = int(shape.get("min_valid_features", 6))
    if not 3 <= mv <= len(GEOMETRY):
        raise ShapeProfileError(f"shape.min_valid_features must be between 3 and {len(GEOMETRY)}")
    out["min_valid_features"] = mv
    out["require_support"] = bool(shape.get("require_support", False))
    out["calibration"] = shape.get("calibration")
    return out
