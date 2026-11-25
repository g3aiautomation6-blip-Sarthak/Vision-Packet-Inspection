"""Train the six-class packet crop classifier (GPU) and export it in the platform's verifier format.

    python train_classifier.py --data /kaggle/input/<package>/classification --out outputs/classifier
        [--imgsz 320]        # one resolution instead of comparing config imgsz_candidates on validation
        [--smoke]            # pipeline check: 2 steps on a few crops, no pretrained download, nothing worth using

Preprocessing = the platform's (adapters/onnx_classifier.to_tensor): crop (already padded) -> letterbox to imgsz with
grey 114 (aspect kept: silhouette and proportions are never stretched) -> RGB -> ImageNet normalisation; logits.
Selection (resolution, epoch) on VALIDATION macro F1. Reject path, also from VALIDATION only: per class the lowest
confidence at which that class's predictions reach the configured precision (none -> the class is never accepted)
and a top-1 / top-2 margin; below either the crop is UNCERTAIN, never forced into a class. The test split is scored
once at the end with those fixed values. Outputs: model.onnx + config.json (+ platform_package.json), metrics.json,
environment.json.
"""
import argparse
import io
import json
import platform as _platform
import random
import shutil
from pathlib import Path

import numpy as np
import yaml

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)          # = the platform's verification.CLASS_GRID


def glare(img, rng):
    """Soft elongated specular highlight, screen-blended (the structure below stays visible)."""
    import cv2
    a = np.asarray(img).astype(np.float32)
    h, w = a.shape[:2]
    m = np.zeros((h, w), np.float32)
    ax, ay = rng.uniform(0.08, 0.3) * max(h, w), rng.uniform(0.02, 0.07) * max(h, w)
    cv2.ellipse(m, (int(rng.uniform(0, w)), int(rng.uniform(0, h))), (max(1, int(ax)), max(1, int(ay))),
                rng.uniform(0, 180), 0, 360, 1.0, -1)
    k = int(max(3, ay) * 2) | 1
    m = cv2.GaussianBlur(m, (k, k), 0) * rng.uniform(0.3, 0.65)
    return np.clip(a + (255 - a) * m[..., None], 0, 255).astype(np.uint8)


def shade(img, rng):
    a = np.asarray(img).astype(np.float32)
    h, w = a.shape[:2]
    ang, s = rng.uniform(0, 2 * np.pi), rng.uniform(0.1, 0.35)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = ((xx - w / 2) * np.cos(ang) + (yy - h / 2) * np.sin(ang)) / max(w, h)
    return np.clip(a * np.clip(1 - s * (d + 0.5), 0.3, 1.2)[..., None], 0, 255).astype(np.uint8)


def augment(img, a):
    from PIL import Image, ImageFilter
    import torchvision.transforms as T
    rng = np.random.default_rng(random.getrandbits(32))
    if random.random() < 0.9:
        img = img.rotate(random.uniform(-a["rotation_deg"], a["rotation_deg"]), resample=Image.BILINEAR, expand=True,
                         fillcolor=(114, 114, 114))
    if random.random() < a.get("hflip", 0):
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < a.get("vflip", 0):
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    if random.random() < a.get("shade_p", 0):
        img = Image.fromarray(shade(img, rng))
    if random.random() < a.get("glare_p", 0):
        img = Image.fromarray(glare(img, rng))
    img = T.ColorJitter(*a["color_jitter"])(img)
    if random.random() < a["grayscale_p"]:
        img = img.convert("L").convert("RGB")
    if random.random() < a["lowres_p"]:
        side = random.uniform(80, 200) / max(img.size)
        if side < 1:
            small = img.resize((max(8, round(img.size[0] * side)), max(8, round(img.size[1] * side))), Image.BILINEAR)
            img = small.resize(img.size, Image.BILINEAR)
    if random.random() < a["jpeg_p"]:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(40, 90))
        img = Image.open(buf).convert("RGB")
    if random.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))
    return img


def to_tensor(img, size):
    """EXACTLY the platform's preprocessing (vision_platform/adapters/onnx_classifier.to_tensor): letterbox with
    OpenCV (INTER_AREA when shrinking, INTER_LINEAR when enlarging), grey 114, RGB, ImageNet normalisation - a
    different resize would shift the probabilities the platform's calibrated thresholds rely on."""
    import cv2
    import torch
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    out = np.full((size, size, 3), 114, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    x = out.astype(np.float32) / 255.0
    x = (x - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def reject_thresholds(probs, truth, classes, precision):
    """= the platform's verification.class_thresholds on (probabilities, true class) of VALIDATION crops."""
    out, detail = {}, {}
    for k, c in enumerate(classes):
        rows = [(float(p[k]), t == k) for p, t in zip(probs, truth) if int(np.argmax(p)) == k]
        thr = None
        for t in GRID:
            kept = [ok for q, ok in rows if q >= t]
            if kept and sum(kept) / len(kept) >= precision:
                thr = t
                break
        out[c] = thr
        detail[c] = {"predicted": len(rows), "correct": int(sum(ok for _, ok in rows)), "threshold": thr,
                     "reliable": len(rows) >= 30}
    return out, detail


def score(probs, truth, classes, thr=None, margin=None):
    """Per class precision / recall / F1 + confusion. With thresholds: a crop below its class threshold or the margin
    is UNCERTAIN (last confusion column) - counted as not recalled, never as a wrong class."""
    n = len(classes)
    conf = np.zeros((n, n + 1), int)
    for p, t in zip(probs, truth):
        k = int(np.argmax(p))
        if thr is not None:
            s = np.sort(p)
            if thr.get(classes[k]) is None or p[k] < thr[classes[k]] or (margin and s[-1] - s[-2] < margin):
                k = n
        conf[t, k] += 1
    per = {}
    for k, c in enumerate(classes):
        tp, cnt, pp = conf[k, k], conf[k].sum(), conf[:n, k].sum()
        P, R = (tp / pp if pp else 0.0), (tp / cnt if cnt else 0.0)
        per[c] = {"n": int(cnt), "precision": round(float(P), 4), "recall": round(float(R), 4),
                  "f1": round(float(2 * P * R / (P + R)) if P + R else 0.0, 4), "uncertain": int(conf[k, n])}
    f1s = [v["f1"] for v in per.values() if v["n"]]
    return {"accuracy": round(float(np.trace(conf[:, :n]) / max(1, conf.sum())), 4),
            "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
            "uncertain_rate": round(float(conf[:, n].sum() / max(1, conf.sum())), 4), "per_class": per,
            "confusion": conf.tolist(), "confusion_columns": classes + ["UNCERTAIN"]}


def train_one(cfg, size, tr, va, classes, dev, out, smoke):
    import torch
    import torch.nn as nn
    import torchvision
    from PIL import Image
    model = torchvision.models.mobilenet_v3_large(weights=None if smoke else "IMAGENET1K_V1")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model.to(dev)
    lossf = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    epochs = 1 if smoke else cfg["epochs"]
    # class-aware sampler: every class presented equally often x its configured weight (P3 more), originals only
    cnt = np.bincount([y for _, y in tr], minlength=len(classes)).astype(np.float64)
    cw = np.array([float((cfg.get("class_sampling") or {}).get(c, 1.0)) for c in classes])
    w = [cw[y] / max(cnt[y], 1) for _, y in tr]
    per_epoch = len(tr)
    steps = epochs * max(1, (per_epoch + cfg["batch"] - 1) // cfg["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=max(steps, 2), pct_start=0.15)
    cache = {}

    def load(f):
        if f not in cache:
            cache[f] = Image.open(f).convert("RGB")
        return cache[f]

    def predict(rs):
        model.eval()
        ps = []
        with torch.no_grad():
            for i in range(0, len(rs), 64):
                x = torch.stack([to_tensor(load(f), size) for f, _ in rs[i:i + 64]]).to(dev)
                ps.append(torch.softmax(model(x), 1).cpu().numpy())
        return np.concatenate(ps) if ps else np.zeros((0, len(classes)))
    best, bad, hist = -1.0, 0, []
    rng = np.random.default_rng(0)
    for ep in range(1, epochs + 1):
        model.train()
        idx = rng.choice(len(tr), size=per_epoch, replace=True, p=np.asarray(w) / np.sum(w))
        batches = [idx[i:i + cfg["batch"]] for i in range(0, len(idx), cfg["batch"])]
        for bi, b in enumerate(batches[:2] if smoke else batches):
            x = torch.stack([to_tensor(augment(load(tr[j][0]), cfg["augment"]), size) for j in b]).to(dev)
            y = torch.tensor([tr[j][1] for j in b]).to(dev)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
        ev = score(predict(va), [y for _, y in va], classes)
        hist.append({"epoch": ep, "loss": round(float(loss), 4), "val_accuracy": ev["accuracy"],
                     "val_macro_f1": ev["macro_f1"],
                     "sampled_per_class": np.bincount([tr[j][1] for j in idx], minlength=len(classes)).tolist()})
        print(size, hist[-1])
        if ev["macro_f1"] > best:
            best, bad = ev["macro_f1"], 0
            torch.save(model.state_dict(), out / f"best_{size}.pth")
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(torch.load(out / f"best_{size}.pth", map_location=dev))
    return model, best, hist, predict


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/classifier")
    ap.add_argument("--config", default=str(Path(__file__).with_name("recommended_config.yaml")))
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    full = yaml.safe_load(Path(a.config).read_text())
    cfg = full["classifier"]
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pkg_f = data.parent / "platform_package.json"
    pkg = json.loads(pkg_f.read_text()) if pkg_f.exists() else {}
    classes = pkg.get("classes") or sorted(d.name for d in (data / "train").iterdir() if d.is_dir())
    seed = int(full.get("seed", 0))
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)

    def rows(split):
        return [(f, classes.index(c)) for c in classes if (data / split / c).exists()
                for f in sorted((data / split / c).glob("*.jpg"))]
    tr, va, te = rows("train"), rows("val"), rows("test")
    if a.smoke:
        tr, va, te = tr[:16], va[:8], te[:8]
    sizes = [a.imgsz] if a.imgsz else ([64] if a.smoke else list(cfg.get("imgsz_candidates") or [cfg.get("imgsz", 320)]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"crops train {len(tr)} val {len(va)} test {len(te)} | classes {classes} | sizes {sizes} | {dev}")
    if not va:
        raise SystemExit("no validation crops - selection and thresholds need a validation split")
    results = {}
    for size in sizes:                               # resolution chosen on VALIDATION macro F1
        model, best, hist, predict = train_one(cfg, size, tr, va, classes, dev, out, a.smoke)
        results[size] = {"val_macro_f1": best, "history": hist}
        if best >= max(r["val_macro_f1"] for r in results.values()):
            chosen = (size, model, predict)
    size, model, predict = chosen
    pv, tv = predict(va), [y for _, y in va]
    thr, detail = reject_thresholds(pv, tv, classes, cfg["reject"]["class_precision"])
    margin = float(cfg["reject"]["margin"])
    res = {"classes": classes, "chosen_imgsz": size, "selection": "validation macro F1",
           "candidates": {str(k): v["val_macro_f1"] for k, v in results.items()},
           "reject": {"class_thresholds": thr, "margin": margin, "detail": detail,
                      "precision_target": cfg["reject"]["class_precision"], "fixed_on": "validation"},
           "validation": {"forced": score(pv, tv, classes), "with_reject": score(pv, tv, classes, thr, margin)},
           "history": {str(k): v["history"] for k, v in results.items()}, "smoke": a.smoke}
    if te:                                           # once, with everything fixed
        pt, tt = predict(te), [y for _, y in te]
        res["test"] = {"forced": score(pt, tt, classes), "with_reject": score(pt, tt, classes, thr, margin),
                       "note": pkg.get("experimental") or "test split of the package"}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    model.eval().cpu()
    import inspect                                       # torch >= 2.9 defaults to the dynamo exporter (needs onnxscript):
    legacy = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}   # same as the app
    torch.onnx.export(model, torch.randn(1, 3, size, size), str(out / "model.onnx"), input_names=["x"],
                      output_names=["logits"], dynamic_axes={"x": {0: "b"}, "logits": {0: "b"}}, opset_version=17, **legacy)
    (out / "config.json").write_text(json.dumps({
        "classes": classes, "imgsz": size, "pad": float(pkg.get("crop_pad", cfg["crop_pad"])),
        "preprocessing": {"resize": "letterbox", "pad_value": 114, "channels": "RGB", "mean": MEAN, "std": STD,
                          "scale": 255.0, "output": "logits"},
        "reject": {"class_thresholds": thr, "margin": margin, "fixed_on": "validation"}}, indent=1))
    if pkg_f.exists():
        shutil.copy2(pkg_f, out / "platform_package.json")
    import torchvision
    (out / "environment.json").write_text(json.dumps({
        "python": _platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "seed": seed, "config": cfg}, indent=1))
    print(json.dumps({k: res[k] for k in ("chosen_imgsz", "candidates", "reject")}, indent=1))
    return res


if __name__ == "__main__":
    main()
