"""Product-specific dataset augmentation and the automatic Augment & Train workflow.

Order (never changed): 1 validate the ORIGINAL images (unique, annotated, >= the configured minimum) -> 2 group them
(recording session / video / burst / near-duplicates) and split the GROUPS train / val / test -> 3 freeze a dataset
version -> 4 augment the version's TRAIN images only -> 5 train (the existing worker; augmented variants are added to
the job's exported train folder) -> 6 evaluate on the untouched validation split; the test split stays untouched for
independent comparison (Model Check). Augmented variants are never split on their own: each one inherits the train
split of its source; validation / test images are never augmented.

Augmentation = realistic, label-preserving transformations: small rotation / scale / shift (boxes transformed with
the image, a sample whose box would be cut off is redrawn, never relabelled), brightness / contrast / colour, slight
blur and sensor noise; horizontal flip only when the product's preset allows it (packets can be orientation-specific).
Outputs live in workspace/augmented/<set id>/ (originals and their annotations are never touched); a manifest records
for every output its source image, product, variant, dataset version, seed, operations and SHA-1. Identical outputs
are dropped. The set id is a hash of (version, settings, seed): the same inputs give the same set (reproducible).
Nothing product-specific in code: classes, counts and settings come from the product's configuration.
"""
import hashlib
import json
import threading
from pathlib import Path

import cv2
import numpy as np

from ..storage import current_user, new_id, now_iso, read_json, write_json

PRESETS = {
    "conservative": {"rotate": 3.0, "scale": 0.05, "translate": 0.03, "brightness": 0.10, "contrast": 0.10,
                     "hue": 3, "saturation": 0.10, "blur_p": 0.15, "noise_p": 0.20, "noise_sigma": 3.0, "hflip": False},
    "standard": {"rotate": 7.0, "scale": 0.10, "translate": 0.05, "brightness": 0.18, "contrast": 0.18,
                 "hue": 5, "saturation": 0.20, "blur_p": 0.25, "noise_p": 0.30, "noise_sigma": 5.0, "hflip": False},
    "strong": {"rotate": 12.0, "scale": 0.18, "translate": 0.08, "brightness": 0.25, "contrast": 0.25,
               "hue": 8, "saturation": 0.30, "blur_p": 0.35, "noise_p": 0.40, "noise_sigma": 7.0, "hflip": False},
    # the station: transparent bags under room light - standard geometry plus colour temperature, uneven light /
    # soft shadows and controlled specular glare on the packet (see lighting(); glare never hides the packet's detail)
    "station": {"rotate": 15.0, "scale": 0.12, "translate": 0.06, "brightness": 0.18, "contrast": 0.18,
                "hue": 4, "saturation": 0.20, "blur_p": 0.25, "noise_p": 0.30, "noise_sigma": 5.0, "hflip": False,
                "colour_temp": 0.08, "shade_p": 0.35, "shade_strength": 0.30, "glare_p": 0.35, "glare_max": 2},
}
GLARE_DETAIL_KEEP = 0.75    # the packet keeps >= 75 % of its edge energy under a synthetic glare, else it is weakened
GLARE_SATURATED_MAX = 0.08  # and at most 8 % of the box may become fully saturated
CROP_KEYS = ("full_frame", "packet_crops", "crop_share", "crop_padding", "crops_per_packet", "rotation_angles")
MIN_VISIBLE = 0.85          # a transformed box must keep >= 85 % of its area inside the image, else the sample is redrawn
MIN_SIDE = 4.0              # pixels
OUTSIDE = 0.001             # a box with at most this fraction inside a crop window counts as outside it


class AugmentError(ValueError):
    pass


def class_balanced_counts(train_classes, weights, target, cap, seed):
    """Variants per TRAIN original so that each class's PRESENTATIONS (originals + variants) are proportional to its
    weight (default 1; e.g. {"<class>": 1.75} gives that class 1.75x the exposure of another class): a class with many originals
    gets fewer variants, never fewer than 0. train_classes: {image id: [class names]} - an image counts for its
    highest-weighted class. The per-image cap is kept, so a class with few originals can stay short (reported)."""
    w = {c: float((weights or {}).get(c, 1.0)) for cs in train_classes.values() for c in cs}
    owner = {i: max(cs, key=lambda c: (w[c], c)) if cs else None for i, cs in train_classes.items()}
    by = {}
    for i, c in owner.items():
        by.setdefault(c, []).append(i)
    total = len(train_classes) + int(target)
    wsum = sum(w[c] for c in by if c is not None) or 1.0
    want = {c: max(0.0, total * w[c] / wsum - len(ids)) for c, ids in by.items() if c is not None}
    k = int(target) / sum(want.values()) if sum(want.values()) else 0.0
    out = {i: 0 for i in train_classes}
    for c, ids in by.items():
        if c is not None:
            out.update(per_image_counts(ids, int(round(want[c] * k)), cap, f"{seed}:{c}"))
    return out


def per_image_counts(train_ids, target, cap, seed):
    """How many variants each TRAIN original gets so that the run generates about `target` variants in total:
    target / originals per image, the remainder spread over a seeded (reproducible) subset, never more than `cap` per
    image. Few originals -> the cap limits the total (the target is not reached); many originals -> some get none."""
    n = len(train_ids)
    if n == 0 or target <= 0 or cap <= 0:
        return {i: 0 for i in train_ids}
    base, extra = divmod(int(target), n)
    rank = sorted(train_ids, key=lambda i: hashlib.md5(f"{seed}:{i}".encode(), usedforsecurity=False).hexdigest())
    return {i: min(int(cap), base + (1 if r < extra else 0)) for r, i in enumerate(rank)}


def _angle(rng, p):
    """A configured angle (the product's list, e.g. -15..+15 in 5 degree steps) or, without a list, a random angle in
    the preset's range."""
    angles = [float(a) for a in (p.get("angles") or [])]
    return float(angles[int(rng.integers(len(angles)))]) if angles else float(rng.uniform(-p["rotate"], p["rotate"]))


def box_corners(b):
    return np.array([[b["x1"], b["y1"], 1], [b["x2"], b["y1"], 1], [b["x2"], b["y2"], 1], [b["x1"], b["y2"], 1]],
                    np.float64)


def warp_box(b, M):
    """The axis-aligned box around the four transformed corners (x1, y1, x2, y2) - unclipped."""
    pts = box_corners(b) @ np.asarray(M, np.float64).T
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def clip_box(xyxy, x0, y0, x1, y1):
    """(clipped box, visible fraction of its area) inside the window (x0, y0)-(x1, y1)."""
    a1, b1, a2, b2 = xyxy
    c1, d1, c2, d2 = max(x0, a1), max(y0, b1), min(x1, a2), min(y1, b2)
    full = max(1e-6, (a2 - a1) * (b2 - b1))
    vis = max(0.0, c2 - c1) * max(0.0, d2 - d1) / full
    return (c1, d1, c2, d2), vis


def transform(img, boxes, rng, p):
    """One label-preserving FULL-FRAME variant. boxes: [{class_name, x1, y1, x2, y2}] in pixels. Returns (image,
    boxes, ops) or None when a box would be cut off / too small (the caller draws another sample - a label is never
    dropped). Rotation uses a safe canvas (p["safe_canvas"], default on): the frame is scaled so that the WHOLE rotated
    picture fits, so a rotation never cuts a packet; only the small shift / scale can and is then rejected."""
    h, w = img.shape[:2]
    ang = _angle(rng, p)
    sc = float(rng.uniform(1 - p["scale"], 1 + p["scale"]))
    tx, ty = float(rng.uniform(-p["translate"], p["translate"]) * w), float(rng.uniform(-p["translate"], p["translate"]) * h)
    flip = bool(p.get("hflip")) and bool(rng.random() < 0.5)
    fit = 1.0
    if p.get("safe_canvas", True) and ang:
        r = np.deg2rad(abs(ang))
        bw, bh = w * np.cos(r) + h * np.sin(r), w * np.sin(r) + h * np.cos(r)
        fit = float(min(1.0, w / bw, h / bh))               # the rotated frame fits completely
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc * fit)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(114, 114, 114))          # neutral fill: no mirrored (unlabelled) content
    nb = []
    for b in boxes:
        (cx1, cy1, cx2, cy2), vis = clip_box(warp_box(b, M), 0.0, 0.0, float(w), float(h))
        if cx2 - cx1 < MIN_SIDE or cy2 - cy1 < MIN_SIDE or vis < MIN_VISIBLE:
            return None
        nb.append({"class_name": b["class_name"], "x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2,
                   "visible": round(min(1.0, vis), 3)})
    if flip:
        out = out[:, ::-1].copy()
        nb = [{**b, "x1": w - b["x2"], "x2": w - b["x1"]} for b in nb]
    out, pops = photometric(out, rng, p, nb)
    ops = {"mode": "full", "rotate_deg": round(ang, 2), "scale": round(sc * fit, 3), "shift_px": [round(tx, 1), round(ty, 1)],
           "hflip": flip, "safe_canvas": fit < 1.0, **pops}
    return out, [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in b.items()} for b in nb], ops


def crop_variant(img, boxes, k, rng, p):
    """One PACKET-FOCUSED variant of annotated box k: the image is rotated about the packet's centre (configured
    angle, mild scale), then cut to the rotated packet + padding (clamped to the image). Every other annotated packet
    that is fully (>= MIN_VISIBLE) inside keeps its label; a neighbour that the window would cut is taken in whole by
    widening the window, and when that is impossible the variant is rejected - a visible packet is never left
    unlabelled and a label is never dropped. Returns (crop, boxes, ops, info) or (None, reason)."""
    h, w = img.shape[:2]
    t = boxes[k]
    bw, bh = t["x2"] - t["x1"], t["y2"] - t["y1"]
    if bw < MIN_SIDE or bh < MIN_SIDE:
        return None, "packet box too small"
    ang = _angle(rng, p)
    sc = float(rng.uniform(1 - p.get("crop_scale", 0.05), 1 + p.get("crop_scale", 0.05)))
    cx, cy = (t["x1"] + t["x2"]) / 2, (t["y1"] + t["y2"]) / 2
    M = cv2.getRotationMatrix2D((cx, cy), ang, sc)
    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(114, 114, 114))
    wb = [warp_box(b, M) for b in boxes]
    tb, tvis = clip_box(wb[k], 0.0, 0.0, float(w), float(h))
    if tvis < MIN_VISIBLE:
        return None, "the packet would leave the image at this angle"
    pad = float(p.get("crop_padding", 0.25)) * max(tb[2] - tb[0], tb[3] - tb[1])
    win = [max(0.0, tb[0] - pad), max(0.0, tb[1] - pad), min(float(w), tb[2] + pad), min(float(h), tb[3] + pad)]
    for _ in range(2 * len(boxes) + 2):                       # a neighbour the window would cut:
        changed = False
        for j, b in enumerate(wb):
            if j == k:
                continue
            _, vis = clip_box(b, *win)
            if not OUTSIDE < vis < MIN_VISIBLE:
                continue
            # 1) move the nearest window edge out of it when it lies beside the packet (keeps the crop focused) ...
            opts = []
            if b[2] <= tb[0]:
                opts.append((0, b[2]))
            if b[0] >= tb[2]:
                opts.append((2, b[0]))
            if b[3] <= tb[1]:
                opts.append((1, b[3]))
            if b[1] >= tb[3]:
                opts.append((3, b[1]))
            if opts:
                side, val = min(opts, key=lambda o: abs(win[o[0]] - o[1]))
                win[side] = val
            else:                                             # 2) ... else (it overlaps the packet) take it in whole
                win = [max(0.0, min(win[0], b[0])), max(0.0, min(win[1], b[1])),
                       min(float(w), max(win[2], b[2])), min(float(h), max(win[3], b[3]))]
            changed = True
        if not changed:
            break
    x0, y0, x1, y1 = [int(round(v)) for v in win]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 2 * MIN_SIDE or y1 - y0 < 2 * MIN_SIDE:
        return None, "empty crop"
    nb = []
    for j, b in enumerate(wb):
        (c1, d1, c2, d2), vis = clip_box(b, float(x0), float(y0), float(x1), float(y1))
        if vis <= OUTSIDE:
            continue                                         # outside the crop (not visible in it)
        if vis < MIN_VISIBLE:
            return None, f"neighbouring {boxes[j]['class_name']} would be cut by the crop"
        if c2 - c1 < MIN_SIDE or d2 - d1 < MIN_SIDE:
            return None, "a packet would be too small in the crop"
        nb.append({"class_name": boxes[j]["class_name"], "x1": c1 - x0, "y1": d1 - y0, "x2": c2 - x0, "y2": d2 - y0,
                   "visible": round(min(1.0, vis), 3), "target": j == k})
    out = warped[y0:y1, x0:x1].copy()
    out, pops = photometric(out, rng, p, nb)
    ops = {"mode": "crop", "rotate_deg": round(ang, 2), "scale": round(sc, 3), "padding": p.get("crop_padding", 0.25),
           "window_px": [x0, y0, x1, y1], **pops}
    info = {"parent_box": {"index": k, "class_name": t["class_name"],
                           "pixels": [round(t["x1"], 1), round(t["y1"], 1), round(t["x2"], 1), round(t["y2"], 1)]},
            "matrix": [[round(float(v), 6) for v in row] for row in M]}
    return out, [{kk: (round(v, 1) if isinstance(v, float) else v) for kk, v in b.items()} for b in nb], ops, info


def _edge_energy(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean())


def lighting(out, rng, p, boxes):
    """Station lighting (only for presets that define it, so older sets stay reproducible): colour temperature, a
    smooth illumination gradient with a soft shadow band, and 1..glare_max soft elongated specular highlights ON a
    packet (transparent plastic). A highlight is screen-blended, never painted white: if it would remove more than
    1 - GLARE_DETAIL_KEEP of the packet's edge energy or saturate more than GLARE_SATURATED_MAX of the box, its
    strength is halved (at most 3 times) and otherwise dropped - glare never erases the packet's distinguishing parts."""
    ops = {}
    h, w = out.shape[:2]
    if p.get("colour_temp"):
        t = float(rng.uniform(-p["colour_temp"], p["colour_temp"]))
        out = np.clip(out.astype(np.float32) * np.array([1 - t, 1.0, 1 + t], np.float32), 0, 255).astype(np.uint8)
        ops["colour_temp"] = round(t, 3)
    if p.get("shade_p") and rng.random() < p["shade_p"]:
        ang, s = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0.1, p.get("shade_strength", 0.3)))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = ((xx - w / 2) * np.cos(ang) + (yy - h / 2) * np.sin(ang)) / max(w, h)       # -0.5 .. 0.5
        band = np.exp(-((d - float(rng.uniform(-0.3, 0.3))) / 0.12) ** 2) * 0.5       # a soft shadow band
        field = np.clip(1.0 - s * (d + 0.5) - s * band, 0.3, 1.2)
        out = np.clip(out.astype(np.float32) * field[..., None], 0, 255).astype(np.uint8)
        ops["shade"] = round(s, 3)
    if p.get("glare_p") and boxes and rng.random() < p["glare_p"]:
        made = []
        for _ in range(int(rng.integers(1, int(p.get("glare_max", 2)) + 1))):
            b = boxes[int(rng.integers(len(boxes)))]
            x1, y1, x2, y2 = (int(round(b[k])) for k in ("x1", "y1", "x2", "y2"))
            bw, bh = x2 - x1, y2 - y1
            if bw < 8 or bh < 8:
                continue
            cx, cy = float(rng.uniform(x1, x2)), float(rng.uniform(y1, y2))
            ax, ay = float(rng.uniform(0.08, 0.25)) * max(bw, bh), float(rng.uniform(0.02, 0.07)) * max(bw, bh)
            theta = float(rng.uniform(0, 180))
            mask = np.zeros((h, w), np.float32)
            cv2.ellipse(mask, (int(cx), int(cy)), (max(1, int(ax)), max(1, int(ay))), theta, 0, 360, 1.0, -1)
            k = int(max(3, ay) * 2) | 1
            mask = cv2.GaussianBlur(mask, (k, k), 0)
            strength = float(rng.uniform(0.35, 0.75))
            before = out[y1:y2, x1:x2]
            e0 = _edge_energy(before)
            for _try in range(3):
                f = out.astype(np.float32)
                cand = np.clip(f + (255 - f) * (strength * mask)[..., None], 0, 255).astype(np.uint8)
                after = cand[y1:y2, x1:x2]
                sat = float(((after.min(axis=2) >= 250) & (before.min(axis=2) < 250)).mean())
                if (e0 == 0 or _edge_energy(after) >= GLARE_DETAIL_KEEP * e0) and sat <= GLARE_SATURATED_MAX:
                    out = cand
                    made.append(round(strength, 2))
                    break
                strength /= 2
        if made:
            ops["glare"] = made
    return out, ops


def photometric(out, rng, p, boxes=None):
    """Mild brightness / contrast / colour, slight blur and sensor noise (never geometry); station lighting
    (colour temperature, shading, glare) for presets that define it."""
    lops = {}
    if any(p.get(k) for k in ("colour_temp", "shade_p", "glare_p")):
        out, lops = lighting(out, rng, p, boxes or [])
    alpha = float(1 + rng.uniform(-p["contrast"], p["contrast"]))
    beta = float(rng.uniform(-p["brightness"], p["brightness"]) * 255)
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    dh, ds = int(round(rng.uniform(-p["hue"], p["hue"]))), float(1 + rng.uniform(-p["saturation"], p["saturation"]))
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + dh) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * ds, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    blur = bool(rng.random() < p["blur_p"])
    if blur:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    sigma = float(rng.uniform(1.0, p["noise_sigma"])) if rng.random() < p["noise_p"] else 0.0
    if sigma:
        out = np.clip(out.astype(np.float32) + rng.normal(0, sigma, out.shape), 0, 255).astype(np.uint8)
    return out, {"contrast": round(alpha, 3), "brightness": round(beta, 1), "hue": dh, "saturation": round(ds, 3),
                 "blur": blur, "noise_sigma": round(sigma, 2), **lops}


class AugmentService:
    def __init__(self, ws, cfg, datasets):
        self.ws, self.cfg, self.datasets = ws, cfg, datasets
        self.root = ws.root / "augmented"
        (self.root / "settings").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def acfg(self):
        return {"min_original_images": 100, "target_variants": 750, "multiplier": 10, "preset": "standard", "seed": 0,
                "ratios": {"train": 70, "val": 15, "test": 15}, "max_attempts": 4, "default_epochs": 50,
                # packet-focused crops (a share of the target) and the rotation angles used by both modes
                "full_frame": True, "packet_crops": True, "crop_share": 0.3, "crop_padding": 0.25,
                "crops_per_packet": 3, "rotation_angles": [-15, -10, -5, 5, 10, 15],
                **(self.cfg.get("augmentation") or {})}

    # ---------------------------------------------------------------- per product settings
    def _settings_path(self, pid, vid):
        return self.root / "settings" / f"{pid}__{vid}.json"

    def settings(self, pid, vid):
        a = self.acfg
        s = read_json(self._settings_path(pid, vid), {}) or {}
        # target_variants: generated variants per run (the per-image count is derived from the training originals);
        # multiplier: the MAXIMUM variants of one original (older saved settings keep their value as this cap)
        return {"min_original_images": int(s.get("min_original_images", a["min_original_images"])),
                "target_variants": int(s.get("target_variants", a["target_variants"])),
                "multiplier": int(s.get("multiplier", a["multiplier"])), "preset": s.get("preset", a["preset"]),
                "seed": int(s.get("seed", a["seed"])), "ratios": dict(s.get("ratios") or a["ratios"]),
                "hflip": bool(s.get("hflip", False)),
                "full_frame": bool(s.get("full_frame", a["full_frame"])),
                "packet_crops": bool(s.get("packet_crops", a["packet_crops"])),
                "crop_share": float(s.get("crop_share", a["crop_share"])),
                "crop_padding": float(s.get("crop_padding", a["crop_padding"])),
                "crops_per_packet": int(s.get("crops_per_packet", a["crops_per_packet"])),
                "rotation_angles": [float(x) for x in (s.get("rotation_angles", a["rotation_angles"]) or [])],
                "updated_by": s.get("updated_by"), "updated_at": s.get("updated_at")}

    def set_settings(self, pid, vid, values, reason):
        """Authorized change of this product's augmentation settings (recorded with user, time and reason)."""
        if not str(reason or "").strip():
            raise AugmentError("a reason is required")
        self.datasets.catalog.get_variant(pid, vid)
        s = {**self.settings(pid, vid), **{k: v for k, v in (values or {}).items() if v is not None}}
        if not 1 <= int(s["min_original_images"]) <= 100000:
            raise AugmentError("the minimum number of original images must be between 1 and 100000")
        if not 0 <= int(s["multiplier"]) <= 50:
            raise AugmentError("the maximum variants per image must be between 0 (no augmentation) and 50")
        if not 0 <= int(s["target_variants"]) <= 100000:
            raise AugmentError("the target number of generated variants must be between 0 and 100000")
        if s["preset"] not in PRESETS:
            raise AugmentError(f"preset must be one of {', '.join(PRESETS)}")
        if not (s["full_frame"] or s["packet_crops"]):
            raise AugmentError("enable full-frame variants, packet crops or both")
        if not 0.0 <= float(s["crop_share"]) <= 1.0:
            raise AugmentError("the packet-crop share of the target must be between 0 and 1")
        if not 0.0 <= float(s["crop_padding"]) <= 1.0:
            raise AugmentError("crop padding must be between 0 and 1 (fraction of the packet size on each side)")
        if not 1 <= int(s["crops_per_packet"]) <= 20:
            raise AugmentError("crops per packet must be between 1 and 20")
        angles = [float(x) for x in (s.get("rotation_angles") or [])]
        if any(abs(a) > 45 for a in angles) or len(angles) > 24:
            raise AugmentError("rotation angles must be within -45..+45 degrees (at most 24 angles) - larger turns "
                               "make packet appearance unrealistic")
        s["rotation_angles"] = sorted(set(angles))
        r = {k: int((s.get("ratios") or {}).get(k, 0)) for k in ("train", "val", "test")}
        if sum(r.values()) != 100 or r["train"] <= 0 or r["val"] <= 0 or min(r.values()) < 0:
            raise AugmentError("split ratios must sum to 100 with train > 0 and val > 0")
        rec = {"min_original_images": int(s["min_original_images"]), "multiplier": int(s["multiplier"]),
               "target_variants": int(s["target_variants"]),
               "preset": s["preset"], "seed": int(s["seed"]), "ratios": r, "hflip": bool(s["hflip"]),
               "full_frame": bool(s["full_frame"]), "packet_crops": bool(s["packet_crops"]),
               "crop_share": float(s["crop_share"]), "crop_padding": float(s["crop_padding"]),
               "crops_per_packet": int(s["crops_per_packet"]), "rotation_angles": s["rotation_angles"],
               "updated_by": current_user(), "updated_at": now_iso(), "reason": str(reason).strip()}
        write_json(self._settings_path(pid, vid), rec)
        self.ws.audit("augmentation.settings", f"{pid}/{vid}", **{k: rec[k] for k in rec if k != "updated_at"})
        return self.settings(pid, vid)

    # ---------------------------------------------------------------- originals
    def originals(self, pid, vid):
        """Unique ORIGINAL images of the variant's dataset (augmented variants are never dataset images, so they can
        never count). Annotated = reviewed with boxes or as negative."""
        imgs = self.datasets.scope_images((pid, vid))
        uniq, ann = {}, {}
        for m in imgs:
            uniq.setdefault(m["sha1"], m)
            if self.datasets.status_of(m["id"]) in ("annotated", "negative"):
                ann.setdefault(m["sha1"], m)
        s = self.settings(pid, vid)
        need = s["min_original_images"]
        n, a = len(uniq), len(ann)
        return {"originals": n, "annotated": a, "coverage": round(a / n, 3) if n else 0.0, "minimum": need,
                "ok": a >= need,
                "shortfall": max(0, need - a),
                "message": (f"{a} annotated original images (of {n}) - the minimum is {need}" if a >= need else
                            f"{need - a} more annotated ORIGINAL image(s) needed: {a} of the required {need} "
                            f"({n} original images, {n - a} not yet annotated). Augmented copies never count.")}

    # ---------------------------------------------------------------- generation
    def set_id(self, version, s):
        key = {"v": int(version["version"]), "m": s["multiplier"], "t": s.get("target_variants"),
               "p": s["preset"], "f": s["hflip"], "seed": s["seed"]}
        key["c"] = {k: s.get(k) for k in CROP_KEYS}           # crop / rotation settings are part of the identity
        if s.get("class_weights"):                            # only when used: older set ids stay unchanged
            key["w"] = {c: float(x) for c, x in sorted(s["class_weights"].items())}
        if s.get("exclude_sources"):
            key["x"] = hashlib.sha1(",".join(sorted(s["exclude_sources"])).encode(), usedforsecurity=False).hexdigest()
        if s.get("group_weights"):
            key["g"] = {k: float(x) for k, x in sorted(s["group_weights"].items())}
        key = json.dumps(key, sort_keys=True)
        return f"aug_v{int(version['version']):04d}_{hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:10]}"

    def get_set(self, set_id):
        m = read_json(self.root / set_id / "manifest.json")
        if m is None:
            raise AugmentError(f"unknown augmentation set {set_id}")
        return m

    def generate(self, version_no, pid, vid, progress=None, cancel=None, settings=None):
        """Augment the TRAIN images of frozen dataset version `version_no` (detection) with the product's settings
        (or `settings`: a run's snapshot, so a later settings change never alters a run). About `target_variants`
        variants in total, at most `multiplier` per original. Re-uses an identical existing set."""
        v = self.datasets.get_version(int(version_no))
        if (v.get("task_type") or "detection") != "detection":
            raise AugmentError("augmentation is available for object-detection datasets")
        sc = self.datasets.version_scope(v) or {}
        if (sc.get("product_id"), sc.get("variant_id")) != (pid, vid):
            raise AugmentError("the dataset version belongs to another product variant")
        s = {**self.settings(pid, vid), **(settings or {})}
        s.setdefault("target_variants", self.acfg["target_variants"])
        sid = self.set_id(v, s)
        with self._lock:
            existing = read_json(self.root / sid / "manifest.json")
            if existing and existing.get("complete"):
                return existing
            d = self.root / sid
            (d / "images").mkdir(parents=True, exist_ok=True)
            p = PRESETS[s["preset"]] | {"hflip": s["hflip"], "angles": s.get("rotation_angles") or [],
                                        "crop_padding": float(s.get("crop_padding", 0.25)), "safe_canvas": True}
            # exclude_sources: train originals left out of an export (e.g. near-identical to a held-out image) -
            # they are never augmented, so class weights apply to what is actually trained on
            skip = set(s.get("exclude_sources") or ())
            train = [it for it in v["images"] if it["split"] == "train" and it["id"] not in skip]
            target = int(s["target_variants"])
            crops_on = bool(s.get("packet_crops")) and bool(s.get("crops_per_packet", 0))
            full_on = bool(s.get("full_frame", True))
            crop_target = (target if not full_on else int(round(target * float(s.get("crop_share", 0))))) if crops_on else 0
            full_target = target - crop_target if full_on else 0
            if s.get("class_weights"):
                cls_of = {it["id"]: sorted({b["class_name"] for b in (self.datasets.version_annotation(it) or {})
                                            .get("boxes") or []}) for it in train}
                want = class_balanced_counts(cls_of, s["class_weights"], full_target, s["multiplier"], s["seed"])
            else:
                want = per_image_counts([it["id"] for it in train], full_target, s["multiplier"], s["seed"])
            # group_weights {group prefix: factor}: originals of a scarce capture condition (e.g. production-video
            # frames among many photos) get proportionally more variants - only when set
            for pfx, w in (s.get("group_weights") or {}).items():
                for it in train:
                    if it["id"] in want and str(self.datasets.get_meta(it["id"]).get("group") or "").startswith(pfx):
                        want[it["id"]] = int(round(want[it["id"]] * float(w)))
            seen = {it["sha1"] for it in v["images"]}                       # never reproduce any original
            outputs, short = [], []
            dupes = [0]
            rejected = {"full": {}, "crop": {}}

            def reject(mode, why):
                rejected[mode][why] = rejected[mode].get(why, 0) + 1

            def save(img_out, boxes, ops, it, n_i, k, name, extra=None):
                ok, buf = cv2.imencode(".jpg", img_out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                sha = hashlib.sha1(buf.tobytes(), usedforsecurity=False).hexdigest()
                if not ok or sha in seen:
                    dupes[0] += int(ok)
                    return False                                            # identical output: dropped
                seen.add(sha)
                (d / "images" / name).write_bytes(buf.tobytes())
                outputs.append({"file": name, "kind": ops["mode"], "sha1": sha, "source_image_id": it["id"],
                                "source_sha1": it["sha1"], "product_id": pid, "variant_id": vid,
                                "dataset_version": int(v["version"]), "split": it["split"],
                                "seed": [int(s["seed"]), int(v["version"]), n_i, k], "ops": ops, "boxes": boxes,
                                "width": int(img_out.shape[1]), "height": int(img_out.shape[0]), **(extra or {})})
                return True
            cache = {}

            def load(it):
                if it["id"] not in cache:
                    cache.clear()                                           # one image in memory at a time
                    m = self.datasets.get_meta(it["id"])
                    cache[it["id"]] = (cv2.imread(str(self.datasets.root / "images" / m["file"])),
                                       self.datasets.version_annotation(it) or {"boxes": []})
                return cache[it["id"]]
            # ---- 1. full-frame variants
            for n_i, it in enumerate(train):
                if cancel and cancel():
                    raise AugmentError("cancelled")
                made, k, need = 0, 0, want[it["id"]]
                if not need:
                    continue
                img, ann = load(it)
                if img is None:
                    short.append({"source": it["id"], "made": 0, "mode": "full", "reason": "image could not be read"})
                    continue
                rng = np.random.default_rng([int(s["seed"]), int(v["version"]), n_i])
                while made < need and k < need * int(self.acfg["max_attempts"]):
                    k += 1
                    r = transform(img, ann["boxes"], rng, p)
                    if r is None:
                        reject("full", "a packet would be cut off / too small")
                        continue
                    if save(*r, it, n_i, k, f"{it['id']}__a{made:02d}.jpg"):
                        made += 1
                if made < need:
                    short.append({"source": it["id"], "made": made, "mode": "full", "reason": "too few valid "
                                  "transformations (boxes near the image border are never cut off) or duplicate outputs"})
                if progress:
                    progress(n_i + 1, len(train), f"full-frame variants {n_i + 1}/{len(train)}")
            # ---- 2. packet-focused crops (each annotated packet of a TRAIN original; labels in the crop's pixels)
            packets = []
            if crop_target:
                for n_i, it in enumerate(train):
                    packets += [(n_i, it, b) for b in range(len(load(it)[1]["boxes"]))]
            # seeded order over all packets; each gets up to crops_per_packet crops until the crop target is
            # reached - a packet whose crops are all rejected passes its share on (the target is never raised)
            cap = int(s.get("crops_per_packet", 3))
            order = sorted(packets, key=lambda x: hashlib.md5(f"{s['seed']}:{x[1]['id']}#{x[2]}".encode(), usedforsecurity=False).hexdigest())
            cwant, n_crops = {}, 0
            for q, (n_i, it, b) in enumerate(order):
                if n_crops >= crop_target:
                    break
                if cancel and cancel():
                    raise AugmentError("cancelled")
                need = min(cap, crop_target - n_crops)
                cwant[f"{it['id']}#{b}"] = need
                img, ann = load(it)
                if img is None:
                    continue
                rng = np.random.default_rng([int(s["seed"]), int(v["version"]), n_i, 1000 + b])
                made, k = 0, 0
                while made < need and k < need * int(self.acfg["max_attempts"]):
                    k += 1
                    r = crop_variant(img, ann["boxes"], b, rng, p)
                    if r[0] is None:
                        reject("crop", r[1])
                        continue
                    out, boxes, ops, info = r
                    if save(out, boxes, ops, it, n_i, 1000 * (b + 1) + k, f"{it['id']}__c{b:02d}_{made:02d}.jpg",
                            {"parent_box": info["parent_box"], "matrix": info["matrix"]}):
                        made += 1
                n_crops += made
                if progress:
                    progress(min(n_crops, crop_target), crop_target, f"packet crops {n_crops}/{crop_target}")
            if crop_target and n_crops < crop_target:
                short.append({"mode": "crop", "made": n_crops, "requested": crop_target,
                              "reason": f"only {n_crops} valid packet crops from {len(packets)} training packets (a "
                                        "crop that would cut a packet is rejected, never relabelled)"})
            cwant = {"requested": crop_target} if crop_target else {}
            n_full = sum(1 for o in outputs if o["kind"] == "full")
            man = {"id": sid, "dataset_version": int(v["version"]), "product_id": pid, "variant_id": vid,
                   "settings": {k: s[k] for k in ("target_variants", "multiplier", "preset", "seed", "hflip",
                                                  "class_weights") + CROP_KEYS if k in s},
                   "excluded_sources": sorted(skip),
                   "transform": p, "train_originals": len(train), "requested": sum(want.values()) + sum(cwant.values()),
                   "requested_full": sum(want.values()), "requested_crops": sum(cwant.values()),
                   "train_packets": len(packets), "target_variants": target,
                   "per_image": {"min": min(want.values(), default=0), "max": max(want.values(), default=0),
                                 "average": round(sum(want.values()) / max(1, len(train)), 2)},
                   "generated": len(outputs), "generated_full": n_full, "generated_crops": len(outputs) - n_full,
                   "rejected": rejected, "short": short, "outputs": outputs, "val_test_augmented": 0,
                   "duplicates_dropped": dupes[0], "label_classes": list(v["classes"]), "complete": True,
                   "created_at": now_iso(), "created_by": current_user()}
            self.write_labels(man)
            man["validation"] = self.validate(man)
            write_json(d / "manifest.json", man)
        self.ws.audit("augmentation.generate", sid, version=int(v["version"]), generated=len(outputs))
        return man

    # ---------------------------------------------------------------- the label files training consumes
    @staticmethod
    def label_text(boxes, W, H, classes):
        idx = {c: i for i, c in enumerate(classes)}
        lines = [f"{idx[b['class_name']]} {(b['x1'] + b['x2']) / 2 / W:.6f} {(b['y1'] + b['y2']) / 2 / H:.6f} "
                 f"{(b['x2'] - b['x1']) / W:.6f} {(b['y2'] - b['y1']) / H:.6f}" for b in boxes if b["class_name"] in idx]
        return "\n".join(lines) + ("\n" if lines else "")

    def write_labels(self, man):
        """labels/<image stem>.txt of every output (YOLO, the version's class order) - the exact files training
        copies and the preview draws (older sets get them from their manifest, the same writer)."""
        d = self.root / man["id"] / "labels"
        d.mkdir(parents=True, exist_ok=True)
        classes = man.get("label_classes") or self.datasets.get_version(man["dataset_version"])["classes"]
        man["label_classes"] = list(classes)
        for o in man["outputs"]:
            f = d / f"{Path(o['file']).stem}.txt"
            if not f.exists():
                f.write_text(self.label_text(o["boxes"], o["width"], o["height"], classes), encoding="utf-8")

    def ensure_ready(self, set_id):
        """A set generated before label files / validation existed: add them (originals are never touched)."""
        man = self.get_set(set_id)
        if "validation" not in man or not (self.root / set_id / "labels").exists():
            self.write_labels(man)
            man["validation"] = self.validate(man)
            write_json(self.root / set_id / "manifest.json", man)
        return man

    @staticmethod
    def parse_labels(text):
        """[(class id, cx, cy, w, h)] of a YOLO label file; raises ValueError on a malformed line."""
        out = []
        for n, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"line {n}: expected 5 values, got {len(parts)}")
            cid = parts[0]
            if not cid.lstrip("-").isdigit():
                raise ValueError(f"line {n}: class id {cid!r} is not an integer")
            out.append((int(cid), *[float(x) for x in parts[1:]]))
        return out

    # ---------------------------------------------------------------- quality validation (every output)
    def validate(self, man, job_label_dir=None):
        """Valid / Warning / Invalid per output with the specific reasons. Checks the files training consumes:
        image readable with the recorded size and hash, label file present and parseable, class ids valid for the
        version and the product, boxes normalised, inside the image, positive and not cut off, box count and classes
        equal to the source's own annotation (an empty label only for a source reviewed as negative), no duplicate
        file, lineage to a TRAIN original of this product's version."""
        sid, classes = man["id"], man.get("label_classes") or []
        allowed = set(self.datasets.variant_classes(man["product_id"], man["variant_id"]) or classes)
        v = self.datasets.get_version(man["dataset_version"])
        items = {it["id"]: it for it in v["images"]}
        seen, out = {}, {}
        for o in man["outputs"]:
            errs, warns = [], []
            ip, lp = self.root / sid / "images" / o["file"], self.root / sid / "labels" / f"{Path(o['file']).stem}.txt"
            data = ip.read_bytes() if ip.exists() else None
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
            if data is None:
                errs.append("image file missing")
            elif img is None:
                errs.append("image file cannot be read")
            else:
                H, W = img.shape[:2]
                if W <= 0 or H <= 0 or (W, H) != (o["width"], o["height"]):
                    errs.append(f"image size {W}x{H} differs from the recorded {o['width']}x{o['height']}")
                sha = hashlib.sha1(data, usedforsecurity=False).hexdigest()
                if sha != o["sha1"]:
                    errs.append("image file changed after generation")
                if sha in seen:
                    errs.append(f"duplicate of {seen[sha]}")
                seen.setdefault(sha, o["file"])
            boxes = None
            if not lp.exists():
                errs.append("annotation file missing")
            else:
                try:
                    boxes = self.parse_labels(lp.read_text(encoding="utf-8"))
                except (ValueError, UnicodeDecodeError) as e:
                    errs.append(f"annotation file cannot be parsed ({e})")
                if job_label_dir is not None:
                    jf = Path(job_label_dir) / lp.name
                    if jf.exists() and jf.read_bytes() != lp.read_bytes():
                        errs.append("the training job's label file differs from the set's")
            src = items.get(o["source_image_id"])
            if src is None or src["split"] != "train":
                errs.append("source is not a TRAIN image of this dataset version")
            sm = self.datasets.get_meta(o["source_image_id"]) if src else None
            if sm and self.datasets.owner_of(sm) != (man["product_id"], man["variant_id"]) and \
                    (man["product_id"], man["variant_id"]) not in self.datasets.shares_of(sm):
                errs.append("source image belongs to another product's dataset")
            if boxes is not None:
                names = []
                for k, (cid, cx, cy, bw, bh) in enumerate(boxes, 1):
                    if not 0 <= cid < len(classes):
                        errs.append(f"box {k}: class id {cid} is not a class of this dataset version")
                        continue
                    names.append(classes[cid])
                    if classes[cid] not in allowed:
                        errs.append(f"box {k}: {classes[cid]} is not a packet of this product")
                    eps = 1e-6
                    if not (bw > 0 and bh > 0):
                        errs.append(f"box {k}: zero or negative size")
                    elif cx - bw / 2 < -eps or cy - bh / 2 < -eps or cx + bw / 2 > 1 + eps or cy + bh / 2 > 1 + eps:
                        errs.append(f"box {k}: outside the image")
                    elif img is not None and (bw * img.shape[1] < MIN_SIDE or bh * img.shape[0] < MIN_SIDE):
                        warns.append(f"box {k}: very small ({bw * img.shape[1]:.0f}x{bh * img.shape[0]:.0f} px)")
                for k, b in enumerate(o.get("boxes") or [], 1):
                    if b.get("visible", 1.0) < 0.97:
                        warns.append(f"box {k} ({b['class_name']}): partly cut at the image border "
                                     f"({100 * b['visible']:.0f} % visible)")
                if src is not None and o.get("kind") == "crop":
                    errs += self._check_crop(o, boxes, classes, self.datasets.version_annotation(src) or {"boxes": []})
                elif src is not None:
                    sa = self.datasets.version_annotation(src) or {"boxes": []}
                    src_names = sorted(b["class_name"] for b in sa["boxes"] if b["class_name"] in classes)
                    if not names and src_names:
                        errs.append("annotation empty although the source has boxes")
                    elif sorted(names) != src_names:
                        errs.append(f"boxes differ from the source ({len(names)} vs {len(src_names)}: "
                                    f"{', '.join(sorted(names)) or 'none'} / {', '.join(src_names) or 'none'})")
            out[o["file"]] = {"status": "invalid" if errs else "warning" if warns else "valid",
                              "reasons": errs + warns}
        summary = {s: sum(1 for x in out.values() if x["status"] == s) for s in ("valid", "warning", "invalid")}
        return {"checked_at": now_iso(), "summary": summary, "items": out,
                "duplicates_dropped": man.get("duplicates_dropped", 0), "generated": len(man["outputs"])}

    @staticmethod
    def _check_crop(o, label_boxes, classes, src_ann):
        """A packet crop against its SOURCE annotation: the parent packet exists there with this class, and every
        source box re-projected with the recorded rotation and crop window gives exactly the label file's boxes
        (those inside the crop; none cut) - the image and its labels were transformed together."""
        errs = []
        pb = o.get("parent_box") or {}
        src_boxes = src_ann.get("boxes") or []
        k = pb.get("index")
        if k is None or not 0 <= k < len(src_boxes) or src_boxes[k]["class_name"] != pb.get("class_name"):
            return ["the parent packet is not an annotated box of the source (class / index differ)"]
        M, win = o.get("matrix"), (o.get("ops") or {}).get("window_px")
        if not M or not win:
            return ["crop geometry not recorded"]
        x0, y0, x1, y1 = win
        expect = []
        for j, b in enumerate(src_boxes):
            (c1, d1, c2, d2), vis = clip_box(warp_box(b, M), float(x0), float(y0), float(x1), float(y1))
            if vis <= OUTSIDE:
                continue
            if vis < MIN_VISIBLE:
                errs.append(f"source box {j} ({b['class_name']}) is cut by the crop ({100 * vis:.0f} % inside)")
            expect.append((b["class_name"], c1 - x0, d1 - y0, c2 - x0, d2 - y0))
        W, H = o["width"], o["height"]
        if (W, H) != (x1 - x0, y1 - y0):
            errs.append("crop size differs from its recorded window")
        got = []
        for cid, cx, cy, bw, bh in label_boxes or []:
            if 0 <= cid < len(classes):
                got.append((classes[cid], (cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H))
        if sorted(g[0] for g in got) != sorted(e[0] for e in expect):
            errs.append(f"labels ({', '.join(sorted(g[0] for g in got)) or 'none'}) differ from the source packets "
                        f"inside the crop ({', '.join(sorted(e[0] for e in expect)) or 'none'})")
        else:
            left = list(got)
            for e in expect:
                m = min((g for g in left if g[0] == e[0]), key=lambda g: sum(abs(a - b) for a, b in zip(g[1:], e[1:])))
                if max(abs(a - b) for a, b in zip(m[1:], e[1:])) > 2.0:
                    errs.append(f"{e[0]}: label box is not where the transformed source box lies")
                left.remove(m)
        if pb.get("class_name") not in [g[0] for g in got]:
            errs.append("the crop's own packet is not labelled")
        return errs

    def export_into(self, set_id, data_dir, classes):
        """Add a set's variants to an exported YOLO dataset's TRAIN folder: the set's own label files (the ones the
        preview shows and the validation checked), never an INVALID image / annotation pair."""
        man = self.ensure_ready(set_id)
        if list(classes) != list(man["label_classes"]):
            raise AugmentError("the set's label class order differs from the training export")
        img_dir, lbl_dir = Path(data_dir) / "images" / "train", Path(data_dir) / "labels" / "train"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        val = man["validation"]["items"]
        n, skipped = 0, 0
        for o in man["outputs"]:
            if (val.get(o["file"]) or {}).get("status") == "invalid":
                skipped += 1
                continue
            stem = Path(o["file"]).stem
            (img_dir / o["file"]).write_bytes((self.root / set_id / "images" / o["file"]).read_bytes())
            (lbl_dir / f"{stem}.txt").write_bytes((self.root / set_id / "labels" / f"{stem}.txt").read_bytes())
            n += 1
        return {"copied": n, "skipped_invalid": skipped}

    # ---------------------------------------------------------------- preview (read-only)
    def sets(self, pid, vid):
        out = []
        for f in sorted(self.root.glob("aug_*/manifest.json")):
            m = read_json(f)
            if m and (m["product_id"], m["variant_id"]) == (pid, vid):
                out.append({k: m.get(k) for k in ("id", "dataset_version", "settings", "train_originals", "requested",
                                                  "generated", "generated_full", "generated_crops", "requested_full",
                                                  "requested_crops", "duplicates_dropped", "created_at")} |
                           {"validation": (m.get("validation") or {}).get("summary")})
        return sorted(out, key=lambda x: x["created_at"] or "", reverse=True)

    def items(self, set_id, page=1, per_page=24, source=None, cls=None, status=None, kind=None):
        man = self.ensure_ready(set_id)
        val = man["validation"]["items"]
        rows = []
        for o in man["outputs"]:
            st = val.get(o["file"]) or {"status": "invalid", "reasons": ["not validated"]}
            if source and o["source_image_id"] != source:
                continue
            if cls and cls not in {b["class_name"] for b in o["boxes"]}:
                continue
            if status and st["status"] != status:
                continue
            if kind and o.get("kind", "full") != kind:
                continue
            rows.append({"file": o["file"], "source_image_id": o["source_image_id"], "status": st["status"],
                         "reasons": st["reasons"], "ops": o["ops"], "seed": o["seed"], "sha1": o["sha1"],
                         "kind": o.get("kind", "full"), "angle": (o.get("ops") or {}).get("rotate_deg"),
                         "packet": (o.get("parent_box") or {}).get("class_name"),
                         "classes": sorted({b["class_name"] for b in o["boxes"]})})
        per_page = max(1, min(int(per_page), 100))
        pages = max(1, -(-len(rows) // per_page))
        page = max(1, min(int(page), pages))
        srcs = sorted({o["source_image_id"] for o in man["outputs"]})
        return {"set": {k: man.get(k) for k in ("id", "dataset_version", "product_id", "variant_id", "settings",
                                               "train_originals", "requested", "generated", "duplicates_dropped",
                                               "requested_full", "requested_crops", "generated_full",
                                               "generated_crops", "train_packets", "rejected",
                                               "label_classes", "created_at")},
                "summary": man["validation"]["summary"], "total": len(rows), "page": page, "pages": pages,
                "per_page": per_page, "items": rows[(page - 1) * per_page: page * per_page],
                "sources": srcs, "classes": man["label_classes"]}

    def item(self, set_id, file):
        """Everything about one output: lineage, settings, seed, the label file's boxes (pixels + normalised)."""
        man = self.ensure_ready(set_id)
        o = next((x for x in man["outputs"] if x["file"] == file), None)
        if o is None:
            raise AugmentError(f"{file} is not an output of {set_id}")
        lp = self.root / set_id / "labels" / f"{Path(file).stem}.txt"
        boxes = []
        try:
            for cid, cx, cy, bw, bh in self.parse_labels(lp.read_text(encoding="utf-8")):
                W, H = o["width"], o["height"]
                boxes.append({"class_id": cid, "class_name": man["label_classes"][cid]
                              if 0 <= cid < len(man["label_classes"]) else None,
                              "normalized": [round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)],
                              "pixels": [round((cx - bw / 2) * W, 1), round((cy - bh / 2) * H, 1),
                                         round((cx + bw / 2) * W, 1), round((cy + bh / 2) * H, 1)]})
        except (OSError, ValueError):
            pass
        src_meta = self.datasets.get_meta(o["source_image_id"])
        v = self.datasets.get_version(man["dataset_version"])
        src_item = next((it for it in v["images"] if it["id"] == o["source_image_id"]), None)
        src_boxes = (self.datasets.version_annotation(src_item) or {}).get("boxes", []) if src_item else []
        return {"file": file, "set_id": set_id, "path": f"augmented/{set_id}/images/{file}",
                "kind": o.get("kind", "full"), "parent_box": o.get("parent_box"),
                "label_file": f"augmented/{set_id}/labels/{lp.name}", "ops": o["ops"], "seed": o["seed"],
                "sha1": o["sha1"], "width": o["width"], "height": o["height"], "boxes": boxes,
                "validation": man["validation"]["items"].get(file),
                "lineage": {"source_image_id": o["source_image_id"], "source_name": src_meta.get("original_name"),
                            "source_sha1": o["source_sha1"], "product_id": o["product_id"],
                            "variant_id": o["variant_id"], "dataset_version": o["dataset_version"],
                            "split": o["split"]},
                "source_boxes": [{"class_name": b["class_name"],
                                  "pixels": [round(b["x1"], 1), round(b["y1"], 1), round(b["x2"], 1), round(b["y2"], 1)]}
                                 for b in src_boxes]}

    @staticmethod
    def draw(img, boxes, max_w=None):
        """Boxes drawn on the FULL image in its own pixels, then (optionally) the whole picture is resized - so the
        boxes stay where the training labels put them at any display size."""
        out = img.copy()
        th = max(2, out.shape[1] // 400)
        for b in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in b["pixels"]]
            col = (0, 140, 255) if b.get("highlight") else (0, 220, 0)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, th * (2 if b.get("highlight") else 1))
            cv2.putText(out, str(b["class_name"]), (x1 + 3, max(14, y1 + 16 * th // 2)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * th, col, th)
        if max_w and out.shape[1] > max_w:
            out = cv2.resize(out, (int(max_w), int(round(out.shape[0] * max_w / out.shape[1]))),
                             interpolation=cv2.INTER_AREA)
        return out

    def render(self, set_id, file, which="variant", max_w=None):
        """JPEG of a variant (boxes from its label file) or of its source original (boxes from the source's frozen
        annotation) - read-only."""
        it = self.item(set_id, file)
        if which == "source":
            path = self.datasets.image_path(it["lineage"]["source_image_id"])
            boxes = it["source_boxes"]
            if it.get("parent_box"):                              # the cropped packet, marked on its original
                boxes = boxes + [{"class_name": f"cropped: {it['parent_box']['class_name']}",
                                  "pixels": it["parent_box"]["pixels"], "highlight": True}]
        else:
            path = self.root / set_id / "images" / file
            boxes = [b for b in it["boxes"] if b["class_name"] is not None]
        img = cv2.imread(str(path))
        if img is None:
            raise AugmentError("image cannot be read")
        ok, buf = cv2.imencode(".jpg", self.draw(img, boxes, max_w), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes()

    def preview_target(self, pid, vid, runs=None):
        """What the preview shows for THIS product variant: its current (latest) dataset version, the latest
        Augment & Train run of exactly that version and that run's saved set - or nothing (an empty state with the
        reason). Never another product's set and never silently an older version's."""
        vs = [v for v in self.datasets.list_versions()
              if (self.datasets.version_scope(v)["product_id"], self.datasets.version_scope(v)["variant_id"]) == (pid, vid)]
        cur = max(vs, key=lambda v: int(v["version"])) if vs else None
        mine = self.sets(pid, vid)
        out = {"product_id": pid, "variant_id": vid, "dataset_version": int(cur["version"]) if cur else None,
               "run": None, "set": None, "older_sets": [], "reason": None}
        if cur is None:
            out["reason"] = "this product has no dataset version yet - run Augment & Train"
            out["older_sets"] = mine
            return out
        rs = [r for r in (runs or []) if (r.get("product_id"), r.get("variant_id")) == (pid, vid)
              and r.get("dataset_version") is not None and int(r["dataset_version"]) == int(cur["version"])]
        run = max(rs, key=lambda r: r.get("created_at") or "") if rs else None
        if run is not None:
            out["run"] = {k: run.get(k) for k in ("id", "status", "created_at", "dataset_version")} | {
                "augment": {k: (run.get("stages") or {}).get("augment", {}).get(k)
                            for k in ("status", "set_id", "generated", "requested", "message")}}
        sid = ((run or {}).get("stages") or {}).get("augment", {}).get("set_id")
        cands = [x for x in mine if int(x["dataset_version"]) == int(cur["version"])]
        pick = next((x for x in cands if x["id"] == sid), None) or (cands[0] if cands and run is None else None)
        out["set"] = pick
        out["older_sets"] = [x for x in mine if not pick or x["id"] != pick["id"]]
        if pick is None:
            out["reason"] = (f"the latest run's augmentation set {sid} is not in the workspace (deleted or moved)"
                             if sid else f"the latest run for this dataset version is {run['status']} and has not "
                             "saved an augmentation set" + (" yet" if run["status"] == "running" else "")
                             if run else "no augmentation has been generated for the current dataset version yet")
        return out

    def sample(self, pid, vid, n_sources=4, per_source=3):
        """BEFORE training: representative variants with the product's CURRENT settings from its current TRAIN
        originals (seeded, nothing written) - each with its boxes drawn and the same validation rules."""
        import base64
        s = self.settings(pid, vid)
        p = PRESETS[s["preset"]] | {"hflip": s["hflip"]}
        imgs = [m for m in self.datasets.scope_images((pid, vid), owned_only=True)
                if m["split"] == "train" and self.datasets.status_of(m["id"]) in ("annotated", "negative")]
        imgs = sorted(imgs, key=lambda m: hashlib.md5(f"{s['seed']}:{m['id']}".encode(), usedforsecurity=False).hexdigest())[:int(n_sources)]
        enc = lambda im: "data:image/jpeg;base64," + base64.b64encode(              # noqa: E731
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()
        out = []
        for n, m in enumerate(imgs):
            img = cv2.imread(str(self.datasets.image_path(m["id"])))
            boxes = (self.datasets.get_annotation(m["id"]) or {}).get("boxes", [])
            pix = [{"class_name": b["class_name"], "pixels": [b["x1"], b["y1"], b["x2"], b["y2"]]} for b in boxes]
            rng = np.random.default_rng([int(s["seed"]), 999, n])
            variants, k = [], 0
            while len(variants) < int(per_source) and k < int(per_source) * int(self.acfg["max_attempts"]):
                k += 1
                r = transform(img, boxes, rng, p)
                if r is None:
                    continue
                vi, vb, ops = r
                warns = [f"{b['class_name']}: {100 * b['visible']:.0f} % visible" for b in vb if b["visible"] < 0.97]
                variants.append({"image": enc(self.draw(vi, [{"class_name": b["class_name"],
                                                             "pixels": [b["x1"], b["y1"], b["x2"], b["y2"]]}
                                                            for b in vb], 640)), "ops": ops,
                                 "boxes": len(vb), "status": "warning" if warns else "valid", "reasons": warns})
            out.append({"source_image_id": m["id"], "source_name": m.get("original_name"),
                        "original": enc(self.draw(img, pix, 640)), "boxes": len(boxes), "variants": variants})
        return {"settings": s, "sources": out, "note": "preview only - nothing is saved; the real set is generated "
                                                     "from the frozen dataset version when Augment & Train runs"}


# ==================================================================== Augment & Train runs (persistent)
STAGES = ("validate", "split", "version", "augment", "train", "evaluate", "test", "qualify", "deploy")
FINAL = ("done", "qualified", "not_qualified", "failed", "reused", "unchanged", "cancelled", "experimental")


def content_key(v, settings, overrides, architecture=None):
    """What a training result depends on: the frozen images (+ their label revisions and splits), the class map, the
    augmentation settings, the operator's explicit training choices and the detector architecture trained - a new
    version NUMBER alone is not new data, another network is (YOLOv8n keeps the key it always had)."""
    items = sorted((it["sha1"], int(it.get("annotation_revision") or 0), it["split"]) for it in v["images"])
    key = {"classes": list(v["classes"]), "items": items,
           "aug": {k: settings.get(k) for k in ("target_variants", "multiplier", "preset", "seed", "hflip") + CROP_KEYS},
           "overrides": {k: overrides.get(k) for k in sorted(overrides or {})}}
    if architecture and architecture != "yolov8n":
        key["architecture"] = architecture
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode(), usedforsecurity=False).hexdigest()


class AugmentTrainRuns:
    """One click, bounded: validate -> split groups -> freeze version -> (same data already trained? reuse / stop) ->
    plan for this PC -> augment train -> train -> evaluate validation -> evaluate the untouched TEST split -> qualify ->
    (qualified) approve + deploy + verify per policy | (not qualified) diagnose -> at most max_attempts, a retry only
    for a concrete, evidence-based correction. Every run is a record in workspace/augment_runs/<id>.json; the server
    advances it in the background (it never depends on an open browser). Never starts a duplicate job."""

    def __init__(self, ws, cfg, datasets, augment, training, evaluation):
        self.ws, self.cfg, self.datasets, self.augment = ws, cfg, datasets, augment
        self.training, self.evaluation = training, evaluation
        self.qualification = self.inspection = self.models = None      # wired by core.Platform
        self.dir = ws.root / "augment_runs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._advance_lock = threading.RLock()     # advance() is polled from several threads: one at a time

    def get(self, rid):
        r = read_json(self.dir / f"{rid}.json")
        if r is None:
            raise AugmentError(f"unknown run {rid}")
        for st in STAGES:                                          # older records: the new stages as pending
            r.setdefault("stages", {}).setdefault(st, {"status": "pending"})
        return r

    def list(self, pid=None, vid=None):
        out = [read_json(f) for f in self.dir.glob("*.json")]
        out = [r for r in out if r and (pid is None or (r["product_id"], r["variant_id"]) == (pid, vid))]
        for r in out:
            for st in STAGES:
                r.setdefault("stages", {}).setdefault(st, {"status": "pending"})
        return sorted(out, key=lambda r: r["created_at"], reverse=True)

    def _save(self, r):
        write_json(self.dir / f"{r['id']}.json", r)
        return r

    def _stage(self, r, name, status, **info):
        r["stages"][name] = {"status": status, "at": now_iso(), **info}
        r["status"] = "failed" if status == "failed" else r["status"]
        return self._save(r)

    def _finish(self, r, status, message):
        r.update(status=status, finished_at=now_iso(), outcome=message)
        self.ws.audit("augment_train.finish", r["id"], status=status, outcome=message[:300])
        return self._save(r)

    def create(self, pid, vid, base, train_params=None, auto=None, force=False, budget_min=None, experimental=False):
        """A new run - refused while this product has an unfinished run or any training job is running (CPU
        training runs one at a time; a second click never starts a duplicate). auto (default: the platform setting):
        the training plan for this PC chooses the parameters the operator did not set explicitly."""
        self.datasets.catalog.get_variant(pid, vid)
        with self._lock:
            busy = next((r for r in self.list(pid, vid) if r["status"] in ("running", "paused")), None)
            if busy is not None:
                raise AugmentError(f"Augment & Train is already {busy['status']} for this product ({busy['id']}) - "
                                   "wait for it, resume it or cancel its training job")
            job = self.training.running_job() if self.training is not None else None
            if job is not None:
                raise AugmentError(f"a training job is already running ({job['name']}) - wait for it or cancel it")
            if self.training is not None:                       # before splitting / augmenting anything
                probs = self.training.base_compatibility(base, self.datasets.variant_classes(pid, vid))
                if probs:
                    raise AugmentError("; ".join(probs))
            if experimental:                              # strict production first: experimental only when impossible
                dg = self.datasets.split_diagnosis((pid, vid), self.augment.settings(pid, vid)["ratios"])
                if dg["qualification_possible"]:
                    raise AugmentError("a production split with an independent test IS possible for this product - "
                                       "use the normal Augment & Train (it can be qualified)")
                if not dg["experimental_possible"]:
                    raise AugmentError("not even an experimental run is possible: " + (dg["smallest_action"] or
                                                                                      "some classes have no image"))
            auto = bool((self.cfg.get("training_plan") or {}).get("enabled", True)) if auto is None else bool(auto)
            rid = new_id("augtrain")
            tp = {k: v for k, v in dict(train_params or {}).items() if v not in (None, "")}
            if not auto:
                tp["epochs"] = int(tp.get("epochs") or self.augment.acfg["default_epochs"])   # explicit: shown and passed
            r = {"id": rid, "product_id": pid, "variant_id": vid, "label": self.datasets.catalog.variant_label(pid, vid),
                 "status": "running", "created_at": now_iso(), "created_by": current_user(), "base": base,
                 "architecture": self.training.base_architecture(base) if self.training is not None else None,
                 "train_params": tp, "auto": auto, "force": bool(force), "budget_min": budget_min,
                 "experimental": bool(experimental),
                 "settings": self.augment.settings(pid, vid), "attempts": [],
                 "stages": {s: {"status": "pending"} for s in STAGES}}
            return self._save(r)

    def _previous_same_data(self, r, key):
        """The latest FINISHED run of this product on exactly the same data + settings (another run). A run with a
        QUALIFIED model always wins (run times have one-second resolution: 'latest' alone is ambiguous)."""
        same = [x for x in self.list(r["product_id"], r["variant_id"])
                if x["id"] != r["id"] and x.get("content_key") == key and x["status"] in ("done", "not_qualified", "reused")]
        qualified = [x for x in same if x.get("model_id") and (x.get("qualification") or {}).get("qualified")]
        return (qualified or same or [None])[0]

    def run(self, rid, progress=None, cancel=None):
        """Stages 1-5 (until the training job is started). Stops at the first failing stage with its reason."""
        r = self.get(rid)
        pid, vid, s = r["product_id"], r["variant_id"], r["settings"]
        import os
        r["prepared_by"] = {"pid": os.getpid(), "at": now_iso()}        # startup recovery: is the preparer alive?
        self._save(r)
        try:
            # 1 originals
            o = self.augment.originals(pid, vid)
            self._stage(r, "validate", "done" if o["ok"] else "failed", **o)
            if not o["ok"]:
                return r
            # 2 split the ORIGINAL groups (the working split is updated; frozen versions keep their snapshot)
            plan = self.datasets.plan_split(s["ratios"], seed=s["seed"], scope=(pid, vid))
            feas = plan.get("feasibility") or {}
            diag = self.datasets.split_diagnosis((pid, vid), s["ratios"], s["seed"])
            if plan["coverage"]["empty_splits"] or feas.get("status") == "insufficient" or r.get("experimental") or                     not diag["qualification_possible"]:            # production needs verified independent evidence
                if not r.get("experimental"):                    # -> train anyway, as EXPERIMENTAL (recorded why)
                    r["experimental"] = True
                    r["experimental_auto"] = (f"production qualification is not possible on this data "
                                              f"({diag['status']}) - trained as EXPERIMENTAL")
                if not diag["experimental_possible"]:
                    self._stage(r, "split", "failed", message="not even an experimental run is possible: "
                                + (diag["smallest_action"] or "some classes have no annotated image"))
                    return r
                plan = self.datasets.plan_experimental_split((pid, vid), seed=s["seed"], ratios=s["ratios"])
                feas = {"status": "experimental", "messages": plan["warnings"]}
                r["experimental_validation"] = plan["experimental_validation"]
                r["experimental_mode"] = plan["experimental_mode"]
                r["data_needed"] = diag["smallest_action"]
                r["experimental_reason"] = diag["status"] + " - " + (diag["smallest_action"] or "")
            applied = None
            if plan["changed"] or plan.get("experimental"):      # an experimental split is always recorded as such
                applied = self.datasets.apply_split(plan["id"], confirm_overwrite=True)
            self._stage(r, "split", "done", units=plan["units"], summary=plan["summary"], feasibility=feas,
                        changed=plan["changed"], split_revision=(applied or {}).get("revision"),
                        warnings=plan["warnings"][:6])
            # 3 freeze the originals as a dataset version (its own readiness gate)
            v = self.datasets.create_version(None, f"Augment & Train {rid}", scope=(pid, vid))
            counts = {sp: sum(1 for it in v["images"] if it["split"] == sp) for sp in ("train", "val", "test")}
            self._stage(r, "version", "done", version=v["version"], counts=counts)
            r["dataset_version"] = v["version"]
            # 3b same data and settings as an earlier run? reuse its qualified model / do not repeat a failed training
            key = content_key(v, s, {k: x for k, x in r["train_params"].items() if k != "name"}, r.get("architecture"))
            r["content_key"] = key
            prev = self._previous_same_data(r, key)
            if prev is not None and not r.get("force"):
                if prev.get("model_id") and (prev.get("qualification") or {}).get("qualified"):
                    r["model_id"] = prev["model_id"]
                    for st in ("augment", "train", "evaluate", "test", "qualify"):
                        self._stage(r, st, "skipped", message=f"same data as run {prev['id']}")
                    r["qualification"] = prev["qualification"]
                    self._save(r)
                    return self._deploy_qualified(r, reused_from=prev["id"])
                for st in ("augment", "train", "evaluate", "test", "qualify", "deploy"):
                    self._stage(r, st, "skipped", message=f"same data and settings as run {prev['id']}")
                return self._finish(r, "unchanged", f"not trained: the same images, labels, splits and settings "
                                    f"already produced {prev.get('model_id') or 'no model'} in run {prev['id']} "
                                    f"({prev['status']}: {(prev.get('outcome') or '')[:200]}). "
                                    + ((prev.get('diagnosis') or {}).get('recommendation') or "Change the data or "
                                       "settings first") + " - or start again with 'train anyway'.")
            # 3c the training plan for this PC (operator choices are kept as given)
            if r.get("auto"):
                from .training_plan import plan as make_plan
                tp = r["train_params"]
                pl = make_plan(self.cfg, self.training, self.training.registry, counts["train"], counts["val"],
                               s["target_variants"], overrides={**{k: tp.get(k) for k in ("epochs", "imgsz", "batch",
                                                                                        "patience", "threads")},
                                                                "augment_target": tp.get("augment_target")},
                               budget_min=r.get("budget_min"), product_configured=bool(s.get("updated_at")),
                               architecture=r.get("architecture"))
                r["plan"] = pl
                if pl.get("blockers"):                     # e.g. not enough memory: stop now, explain, no retry
                    self._save(r)
                    for st in ("augment", "train", "evaluate", "test", "qualify", "deploy"):
                        self._stage(r, st, "skipped", message="training plan blocked")
                    return self._finish(r, "failed", "not started: " + "; ".join(pl["blockers"]))
                s = {**s, "target_variants": int(pl["augment_target"])}
                r["settings"] = s
                self._save(r)
            # 4 augment TRAIN only
            man = self.augment.generate(v["version"], pid, vid, progress=progress, cancel=cancel, settings=s)
            vs = man["validation"]["summary"]
            self._stage(r, "augment", "done", set_id=man["id"], requested=man["requested"],
                        target=man.get("target_variants"), per_image=man.get("per_image"),
                        generated=man["generated"], train_originals=man["train_originals"],
                        duplicates_dropped=man.get("duplicates_dropped", 0), valid=vs["valid"], warning=vs["warning"],
                        invalid=vs["invalid"], short=len(man["short"]), val=counts["val"], test=counts["test"],
                        reached=man["generated"] >= man["requested"],
                        requested_full=man.get("requested_full"), requested_crops=man.get("requested_crops"),
                        generated_full=man.get("generated_full"), generated_crops=man.get("generated_crops"),
                        rejected=man.get("rejected"))
            r["augmentation_report"] = {"set_id": man["id"], **vs, "generated": man["generated"],
                                        "requested": man["requested"],
                                        "duplicates_dropped": man.get("duplicates_dropped", 0),
                                        "invalid_examples": [{"file": f, "reasons": x["reasons"]} for f, x in
                                                             man["validation"]["items"].items()
                                                             if x["status"] == "invalid"][:20]}
            r["augmentation_set"] = man["id"]
            self._save(r)
            # 5 train (the existing worker; one job; a retry only through the bounded rule in finish())
            return self._start_training(r, r["base"], reason="first training")
        except Exception as e:                                         # the stage that failed says why
            name = next((k for k in STAGES if r["stages"][k]["status"] == "pending"), "validate")
            self._stage(r, name, "failed", message=str(e))
            return r

    def _start_training(self, r, base, reason, epochs=None, patience=None):
        tp = r["train_params"]
        pp = (r.get("plan") or {}).get("params") or {}
        pick = lambda k: tp.get(k) if tp.get(k) not in (None, "") else pp.get(k)           # noqa: E731
        man = self.augment.get_set(r["augmentation_set"]) if r.get("augmentation_set") else None
        arch = self.training.base_architecture(base)
        from ..architectures import DEFAULT_ARCHITECTURE, pretty
        arch_tag = f" - {pretty(arch)}" if arch and arch != DEFAULT_ARCHITECTURE else ""
        j = self.training.start(r["dataset_version"], base, epochs=epochs or pick("epochs"), imgsz=pick("imgsz"),
                                batch=pick("batch"), patience=patience if patience is not None else pick("patience"),
                                threads=pick("threads"),
                                device=pp.get("device"), plan=r.get("plan"),
                                name=tp.get("name") or f"{r['label']}{arch_tag} - attempt {len(r['attempts']) + 1}"
                                + (f" ({man['generated']} variants)" if man else ""),
                                augmentation=r.get("augmentation_set"))
        ja = j.get("augmentation") or {}
        self._stage(r, "train", "running", job_id=j["id"], params=j["params"], architecture=j.get("architecture"),
                    requested_params={k: v for k, v in tp.items() if k != "name"},
                    original_train=ja.get("original_train"), augmented_train=ja.get("augmented_train"),
                    effective_train=(ja.get("original_train") or 0) + (ja.get("augmented_train") or 0),
                    attempt=len(r["attempts"]) + 1)
        for st in ("evaluate", "test", "qualify", "deploy"):
            r["stages"][st] = {"status": "pending"}
        r["attempts"].append({"attempt": len(r["attempts"]) + 1, "job_id": j["id"], "reason": reason,
                              "base": {k: base.get(k) for k in ("type", "model_id", "path")}, "started_at": now_iso()})
        r["job_id"] = j["id"]
        return self._save(r)

    # ================================================================ background progression (server-driven)
    def pause(self, rid, reason="paused by the operator"):
        """Pause the run's training: it continues later from its last epoch checkpoint (resume). The run is marked
        paused FIRST, so no poller treats the stopping job as cancelled or resumes it automatically."""
        with self._advance_lock:
            r = self.get(rid)
            if r["status"] != "running" or r["stages"]["train"]["status"] != "running":
                raise AugmentError(f"only a run that is training can be paused (run {r['status']}, training "
                                   f"{r['stages']['train']['status']})")
            prev = dict(r["stages"]["train"])
            r["status"] = "paused"
            r["stages"]["train"] = {**prev, "status": "paused", "at": now_iso(), "message": reason}
            self._save(r)
            try:
                j = self.training.pause(r["job_id"], reason)
            except Exception as e:                        # not paused: back to training as it was
                r["status"], r["stages"]["train"] = "running", prev
                self._save(r)
                raise AugmentError(str(e))
            r.setdefault("pauses", []).append({"at": now_iso(), "job_id": j["id"], "reason": reason,
                                               "epoch": (self.training.progress(j["id"]) or {}).get("epoch")})
            self.ws.audit("augment_train.pause", rid, job=j["id"], reason=reason)
            return self._save(r)

    def resume(self, rid):
        """Continue a paused run from its job's last epoch checkpoint (same job, data and lineage)."""
        with self._advance_lock:
            r = self.get(rid)
            if r["status"] != "paused":
                raise AugmentError(f"only a paused run can be resumed (this one is {r['status']})")
            try:
                self.training.resume(r["job_id"])
            except Exception as e:
                raise AugmentError(str(e))
            r["status"] = "running"
            r["stages"]["train"] = {**r["stages"]["train"], "status": "running", "at": now_iso(),
                                    "message": "resumed from the last epoch checkpoint"}
            r["pauses"][-1]["resumed_at"] = now_iso()
            self.ws.audit("augment_train.resume", rid, job=r["job_id"])
            return self._save(r)

    def advance(self, rid, start_finish):
        """Training finished? -> start the (background) finishing step once: evaluate, qualify, deploy or diagnose.
        A run waiting for live inspection to stop retries its deployment here. Serialised: the run driver, the UI
        poll and API reads call it concurrently - each call re-reads the record inside the lock, so a stale copy can
        never overwrite a retry's new job id (which would start the retry again)."""
        with self._advance_lock:
            return self._advance(rid, start_finish)

    def _advance(self, rid, start_finish):
        r = self.get(rid)
        if r["status"] != "running":
            return r
        if r["stages"]["deploy"]["status"] == "waiting":
            if not (self.training.live_inspection_active and self.training.live_inspection_active()):
                return self._deploy_qualified(r)
            return r
        if r["stages"]["train"]["status"] == "done" and r["stages"]["evaluate"]["status"] == "pending" and r.get("model_id"):
            self._stage(r, "evaluate", "running")              # (re)start the finishing step once
            start_finish(r)
            return self.get(rid)
        if r["stages"]["train"]["status"] != "running":
            return r
        j = self.training.refresh(r["job_id"])
        if j["status"] in ("queued", "running"):
            r["stages"]["train"]["progress"] = self.training.progress(j["id"])
            return self._save(r)
        att = r["attempts"][-1] if r.get("attempts") else None
        if att is not None:
            att.update(status=j["status"], model_id=j.get("result_model_id"), finished_at=j.get("finished_at"))
        if j["status"] == "interrupted" and len(j.get("resumes") or []) < 2:
            # the application / PC stopped mid-training: continue the SAME job from its last checkpoint (bounded)
            try:
                self.training.resume(j["id"])
                r.setdefault("recoveries", []).append({"at": now_iso(), "job_id": j["id"], "action": "resumed from "
                                                       "the last checkpoint after an interruption"})
                r["stages"]["train"]["progress"] = self.training.progress(j["id"])
                return self._save(r)
            except Exception as e:                       # no checkpoint / another job running: reported below
                j = {**j, "error": f"{j.get('error')}; automatic resume not possible: {e}"}
        if j["status"] != "completed" or not j.get("result_model_id"):
            kind = (j.get("termination") or {}).get("kind")
            b = int((j.get("params") or {}).get("batch") or 0)
            n_att = len(r.get("attempts") or [])
            limit = int((self.qualification.policy(r["product_id"], r["variant_id"]) if self.qualification else
                         {"max_attempts": 2})["max_attempts"])
            links = read_json(self.dir / "retries" / f"{rid}.json", {})     # failed job -> its retry (survives a stale save)
            retried = j["id"] in links or any(x.get("retry_of") == j["id"] for x in r.get("attempts") or [])
            other = self.training.running_job()
            if j["status"] == "failed" and kind == "resource" and b > 2 and n_att < limit and not retried                     and other is None:
                r["train_params"] = {**r["train_params"], "batch": max(2, b // 2)}
                try:                                       # bounded: one retry per failed job, recorded
                    r = self._start_training(r, r["base"], reason=f"resource failure at batch {b} "
                                             f"({(j.get('error') or '')[:120]}) - retry with batch {max(2, b // 2)}")
                    r["attempts"][-1]["retry_of"] = j["id"]
                    write_json(self.dir / "retries" / f"{rid}.json", {**links, j["id"]: r["job_id"]})
                    return self._save(r)
                except Exception as e:
                    j = {**j, "error": f"{j.get('error')}; retry not possible: {e}"}
            elif retried:                                  # the retry exists: follow it, never start a second one
                r["job_id"] = links.get(j["id"]) or next(x["job_id"] for x in r["attempts"] if x.get("retry_of") == j["id"])
                if not any(x["job_id"] == r["job_id"] for x in r["attempts"]):
                    r["attempts"].append({"attempt": len(r["attempts"]) + 1, "job_id": r["job_id"], "retry_of": j["id"],
                                          "reason": "retry (record restored after a concurrent save)", "at": now_iso()})
                self._stage(r, "train", "running", job_id=r["job_id"], attempt=len(r["attempts"]))
                return self._save(r)
            elif other is not None and kind == "resource" and b > 2 and n_att < limit:
                return r                                   # another job runs: retry later, never two at a time
            self._stage(r, "train", "failed", job_id=j["id"], message=j.get("error") or j["status"],
                        resumable=j["status"] == "interrupted")
            return self._finish(r, "cancelled" if j["status"] == "cancelled" else "failed",
                                f"training {j['status']}: {j.get('error') or ''}".strip())
        self._stage(r, "train", "done", job_id=j["id"], model_id=j["result_model_id"], actual=j.get("actual"),
                    attempt=len(r.get("attempts") or []))
        r["model_id"] = j["result_model_id"]
        self._stage(r, "evaluate", "running")
        start_finish(r)
        return self.get(rid)

    def evaluate(self, rid):                                    # kept for callers of the older name
        return self.finish(rid)

    def finish(self, rid):
        """Validation + untouched TEST evaluation, the product's deployed model on the same test images (when it never
        saw them), qualification, then deploy (qualified) or diagnose + at most one evidence-based retry."""
        r = self.get(rid)
        pid, vid, mid, ver = r["product_id"], r["variant_id"], r["model_id"], r["dataset_version"]
        try:
            v0 = self.datasets.get_version(ver)
            if r.get("experimental") or (v0.get("split_manifest") or {}).get("experimental"):
                self.models.mark_experimental(mid, f"run {rid}: no independent validation / test split")
            val = self.evaluation.run(mid, {"type": "dataset_version", "version": ver, "splits": ["val"]},
                                      include_videos=False)
            r = self.get(rid)
            self._stage(r, "evaluate", "done", evaluation_id=val["id"], simple=val.get("simple"))
            v = self.datasets.get_version(ver)
            if (v.get("split_manifest") or {}).get("experimental") or r.get("experimental"):
                test = None
                if any(it["split"] == "test" for it in v["images"]):   # an untouched independent test of an earlier version
                    test = self.evaluation.run(mid, {"type": "dataset_version", "version": ver, "splits": ["test"]},
                                               include_videos=False)
                    r = self.get(rid)
                    self._stage(r, "test", "done", evaluation_id=test["id"], simple=test.get("simple"))
                r["experimental_report"] = self._experimental_report(r, val, test, v)
                for st in (("qualify", "deploy") if test else ("test", "qualify", "deploy")):
                    self._stage(r, st, "skipped", message="experimental run: never qualified, approved or deployed")
                r["qualification"] = {"qualified": False, "experimental": True,
                                      "summary": "EXPERIMENTAL - not qualifiable: validation shares capture sessions "
                                                 "with training", "checks": []}
                return self._finish(r, "experimental", "EXPERIMENTAL training finished: the validation scores show "
                                    "training fit only (same sessions as training). Not approvable or deployable. "
                                    "Next: " + (r.get("experimental_reason") or "collect independent sessions"))
            if not any(it["split"] == "test" for it in v["images"]):
                self._stage(r, "test", "failed", message="this dataset version has no test images")
                return self._not_qualified(r, None, {"cause": "data", "retry": None, "recommendation": "the split "
                                           "produced no test images - add independent recordings so a test split exists"})
            self._stage(r, "test", "running")
            test = self.evaluation.run(mid, {"type": "dataset_version", "version": ver, "splits": ["test"]},
                                       include_videos=False)
            dep_rep, dep_id = None, self._deployed_model_id(pid, vid)
            if dep_id and dep_id != mid and self.models is not None:
                seen = self.models.training_image_sha1(dep_id)
                test_sha = {it["sha1"] for it in v["images"] if it["split"] == "test"}
                if seen and not (seen & test_sha):                  # comparable: it never saw these images
                    dep_rep = self.evaluation.run(dep_id, {"type": "dataset_version", "version": ver, "splits": ["test"]},
                                                  include_videos=False)
            r = self.get(rid)
            self._stage(r, "test", "done", evaluation_id=test["id"], simple=test.get("simple"),
                        deployed_comparison={"model_id": dep_id, "evaluation_id": (dep_rep or {}).get("id")}
                        if dep_id else None)
            m = self.models.get_model(mid)
            q = self.qualification.qualify(m, test, pid, vid, deployed_rep=dep_rep, val_rep=val)
            r["qualification"] = q
            self.models.attach_qualification(mid, q)
            self._stage(r, "qualify", "done" if q["qualified"] else "failed_check", qualified=q["qualified"],
                        summary=q["summary"])
            r["status"] = "running"
            self._save(r)
            if q["qualified"]:
                return self._deploy_qualified(r)
            job = self.training.get_job(r["job_id"])
            return self._not_qualified(r, q, self.qualification.diagnose(q, m, job))
        except Exception as e:
            r = self.get(rid)
            name = next((k for k in ("evaluate", "test", "qualify") if r["stages"][k]["status"] in ("pending", "running")),
                        "qualify")
            self._stage(r, name, "failed", message=str(e))
            return self._finish(r, "failed", f"{name} failed: {e}")

    def _experimental_report(self, r, val, test, v):
        """Per class: annotated instances, found, false, missed, precision / recall - detector alone and the final
        pipeline - with what the numbers mean, the limitations and the data needed for production."""
        def rows(rep):
            out = []
            det, pipe = rep.get("per_class_detector") or {}, rep.get("per_class") or {}
            for c in sorted(set(det) | set(pipe)):
                d, f = det.get(c) or {}, pipe.get(c) or {}
                pr, rc = d.get("precision"), d.get("recall")
                out.append({"class": c, "instances": d.get("gt", f.get("gt", 0)), "found": d.get("tp"),
                            "false": d.get("fp"), "missed": d.get("fn"), "precision": pr, "recall": rc,
                            "f1": round(2 * pr * rc / (pr + rc), 4) if pr and rc else (0.0 if rc == 0 else None),
                            "map50": ((rep.get("map") or {}).get("per_class") or {}).get(c, {}).get("map50"),
                            "final_precision": f.get("precision"), "final_recall": f.get("recall")})
            return out
        same = (v.get("split_manifest") or {}).get("experimental_validation") == "same_session"
        j = self.training.get_job(r["job_id"])
        vk = (v.get("split_manifest") or {}).get("experimental_validation")
        return {"validation_kind": "same-session - NOT independent" if vk == "same_session" else
                "inferred capture units - independence UNVERIFIED" if vk == "inferred_sessions" else
                "independent sessions (no test split)",
                "validation": rows(val), "validation_evaluation_id": val["id"],
                "validation_confusion": val.get("confusion_detector"),
                "test_confusion": (test or {}).get("confusion_detector"),
                "validation_map50": (val.get("map") or {}).get("map50"), "validation_images": (val.get("summary") or {}).get("images"),
                "test": rows(test) if test else None, "test_evaluation_id": (test or {}).get("id"),
                "test_kind": None if not test else (
                    "same-session temporal hold-out - NOT independent"
                    if (v.get("split_manifest") or {}).get("experimental_test") == "same_session" else
                    "inferred capture units - independence UNVERIFIED" if vk == "inferred_sessions" else
                    "untouched test of an earlier version"),
                "test_map50": (test or {}).get("map", {}).get("map50") if test else None,
                "training": {k: j.get(k) for k in ("actual", "peak_memory_gb", "params")} | {
                    "best_epoch": ((self.models.get_model(r["model_id"]).get("training_metrics") or {}).get("best_epoch"))},
                "limitations": (["validation images come from the SAME capture sessions as training (later frames of "
                                 "each session): the scores show how well the model fits these sessions, not how it "
                                 "performs on a new session or a new day"] + (
                                    ["the TEST split is the latest frames of the same sessions (temporal hold-out, "
                                     "near-duplicates of training frames removed): unseen frames, but NOT an "
                                     "independent test"] if test else []) if same else
                                ["validation / test are whole capture units, but the units are INFERRED from video "
                                 "names and capture times (no recorded sessions): their independence from training is "
                                 "not established"] if vk == "inferred_sessions" else
                                ["validation sessions are independent, but there is no test split: no final, untouched "
                                 "evaluation exists"]) + ["the model is EXPERIMENTAL: it cannot be qualified, approved or "
                                                          "deployed"],
                "data_needed": r.get("data_needed") or "independent capture sessions for every class"}

    def _deployed_model_id(self, pid, vid):
        try:
            a = self.datasets.catalog.get_variant(pid, vid)[1].get("inspection_assignment") or {}
            return a.get("model_id")
        except Exception:
            return None

    def _not_qualified(self, r, q, d):
        r["diagnosis"] = d
        pol = self.qualification.policy(r["product_id"], r["variant_id"])
        n = len(r.get("attempts") or [])
        if d.get("retry") and n < int(pol["max_attempts"]):
            self._stage(r, "deploy", "skipped", message="not qualified - the previous deployment stays active")
            base = {"type": "continue", "model_id": r["model_id"]} if d["retry"].get("continue_from_candidate") \
                else r["base"]
            try:
                return self._start_training(r, base, reason=d["retry_reason"], epochs=d["retry"].get("epochs"),
                                            patience=d["retry"].get("patience"))
            except Exception as e:
                d = {**d, "retry_error": str(e)}
                r["diagnosis"] = d
        why = (q or {}).get("summary") or "not qualified"
        self._stage(r, "deploy", "skipped", message="not qualified - the previous deployment stays active")
        extra = "" if not d.get("retry") else (f" (retry budget of {pol['max_attempts']} attempt(s) used)"
                                                if n >= int(pol["max_attempts"]) else f" (retry failed: {d.get('retry_error')})")
        return self._finish(r, "not_qualified", f"{why}. Next: {d['recommendation']}{extra}")

    # ================================================================ deploy a QUALIFIED model (policy) + verify
    def _deploy_qualified(self, r, reused_from=None):
        pid, vid, mid = r["product_id"], r["variant_id"], r["model_id"]
        pol = self.qualification.policy(pid, vid)
        m = self.models.get_model(mid)
        if self._deployed_model_id(pid, vid) == mid:
            self._stage(r, "deploy", "done", message="already the deployed model of this product", model_id=mid,
                        verified=self._verify(mid, pid, vid, version=r.get("dataset_version")))
            return self._finish(r, "reused" if reused_from else "done",
                                f"{m['name']} v{m['version']} is qualified and deployed" + (f" (same data as run {reused_from})"
                                                                                           if reused_from else ""))
        if not pol["auto_approve"] or not pol["auto_deploy"]:
            if pol["auto_approve"] and m["status"] == "candidate":
                self.models.approve(mid, f"automatic: qualified in run {r['id']} ({r['qualification']['test_evaluation_id']})",
                                    {"id": r["qualification"]["test_evaluation_id"]})
            self._stage(r, "deploy", "skipped", message="automatic deployment is off for this product - deploy it in "
                        "Model Registry")
            return self._finish(r, "reused" if reused_from else "done", f"{m['name']} v{m['version']} is QUALIFIED; "
                                "automatic deployment is off for this product (policy)")
        if self.training.live_inspection_active and self.training.live_inspection_active():
            self._stage(r, "deploy", "waiting", message="live inspection is running - deployment follows when it stops")
            return r
        pre = self._verify(mid, pid, vid, deployed=False, version=r.get("dataset_version"))   # BEFORE switching
        if not pre["ok"]:
            self._stage(r, "deploy", "failed", message="pre-deployment verification failed: " + "; ".join(pre["problems"]),
                        verified=pre)
            return self._finish(r, "qualified", "QUALIFIED but NOT deployed: the deployment verification failed - the "
                                "previous deployment stays active: " + "; ".join(pre["problems"]))
        prev = self._deployed_model_id(pid, vid)
        if m["status"] == "candidate":
            self.models.approve(mid, f"automatic: qualified in run {r['id']} (test evaluation "
                                f"{r['qualification']['test_evaluation_id']})", {"id": r["qualification"]["test_evaluation_id"]})
        self.inspection.deploy(mid, pid, vid, reason=f"automatic: qualified in run {r['id']}"
                               + (f" (same data as run {reused_from})" if reused_from else ""))
        post = self._verify(mid, pid, vid, version=r.get("dataset_version"))
        if not post["ok"]:                                              # roll back to the previous working model
            rolled = None
            if prev:
                try:
                    self.inspection.deploy(prev, pid, vid, reason=f"automatic rollback: {mid} failed verification")
                    rolled = prev
                except Exception as e:
                    post["problems"].append(f"rollback failed: {e}")
            self._stage(r, "deploy", "failed", message="post-deployment verification failed: " + "; ".join(post["problems"]),
                        verified=post, rolled_back_to=rolled)
            return self._finish(r, "failed", "deployment verification failed; " + (f"rolled back to {rolled}"
                                                                                  if rolled else "no previous model"))
        self._stage(r, "deploy", "done", model_id=mid, previous_model_id=prev, verified=post)
        return self._finish(r, "reused" if reused_from else "done",
                            f"{m['name']} v{m['version']} QUALIFIED, approved and deployed to {r['label']}; verified "
                            f"(loads, class map fits the recipe, inference ran on a test image)"
                            + (f"; previous model {prev} kept for rollback" if prev else ""))

    def _verify(self, mid, pid, vid, deployed=True, version=None):
        """The product's inspection setup really uses `mid`: deployment checks (file loads, task, recipe classes),
        the resolved production model of the product is `mid` (after deploying), and one inference runs."""
        out = {"ok": False, "problems": [], "model_id": mid, "checked_at": now_iso()}
        try:
            chk = self.inspection.deployment_checks(mid, pid, vid)
            out["problems"] += [f"{c['label']}: {msg}" for c in chk["checks"] if not c["ok"] and not c["optional"]
                                for msg in c["messages"]]
            if deployed:
                st = self.inspection.task_status(pid, vid)
                got = (st.get("model") or {}).get("id")
                if got != mid:
                    out["problems"].append(f"the product's inspection resolves model {got}, not {mid}")
                out["live_blockers"] = st.get("live_blockers") or []
            ver = version or (self.models.get_model(mid).get("lineage") or {}).get("dataset_version")
            v = self.datasets.get_version(int(ver))
            it = next((x for x in v["images"] if x["split"] == "test"), None) or v["images"][0]
            import cv2 as _cv2
            img = _cv2.imread(str(self.datasets.image_path(it["id"])))
            dets = self.inspection.models.get(mid).predict(img)
            out["inference"] = {"image": it["id"], "detections": len(dets) if dets is not None else None}
        except Exception as e:
            out["problems"].append(f"{type(e).__name__}: {e}")
        out["ok"] = not out["problems"]
        return out

