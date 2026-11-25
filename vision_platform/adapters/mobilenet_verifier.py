"""Trainable MobileNetV3 crop classifier (torchvision, CPU, offline) for product-specific identity verification.

Recipe of POC2's proven P2/P3 specialist (try-packet/training/p2p3_specialist/train.py - read, not imported):
MobileNetV3 (ImageNet init from the local torch cache), crop = YOLO box + `pad` x box size, letterbox to `imgsz`
(aspect kept, grey 114 border - no stretching that would distort the packet), RGB, ImageNet normalisation; logits.
Training augmentation: box jitter, margin jitter, flips, HSV, mild blur ("video" adds rotation + webcam degradation).
Model selection = best VALIDATION balanced accuracy (early stop with patience). The manifest handed to the trainer
contains train + val crops only - test crops never reach this module.

Output: model.onnx + config.json (classes in output order, imgsz, pad, preprocessing) -> loaded for inference by the
same predictor as any ONNX classifier (adapters.onnx_classifier), so training and inference preprocessing are one
definition. Also metrics.json and training_log.json.
"""
import json
import random
import time
from pathlib import Path

import numpy as np

from . import ModelAdapter, register_adapter
from .onnx_classifier import DEFAULT_PRE, OnnxClassifierPredictor, crop_box, read_config, to_tensor

ARCHS = {"mnv3l": ("mobilenet_v3_large", "MobileNet_V3_Large_Weights"),
         "mnv3s": ("mobilenet_v3_small", "MobileNet_V3_Small_Weights")}
CACHE_SIDE = 320


def pretrained_available(arch):
    """(ok, message): ImageNet weights of `arch` are in the local torch cache (no download is ever attempted)."""
    if arch not in ARCHS:
        return False, f"unknown architecture {arch} (use {', '.join(ARCHS)})"
    try:
        import torch.hub
        import torchvision
        w = getattr(torchvision.models, ARCHS[arch][1]).IMAGENET1K_V1
        f = Path(torch.hub.get_dir()) / "checkpoints" / Path(w.url).name
        return (True, f"ImageNet weights cached ({f.name})") if f.exists() else \
            (False, f"ImageNet weights for {arch} not in the offline cache ({f}) - copy them there")
    except Exception as e:
        return False, f"torchvision unavailable: {e}"


def build_model(arch, n_classes, pretrained=True):
    import torch.nn as nn
    import torchvision
    fn, wname = ARCHS[arch]
    w = getattr(torchvision.models, wname).IMAGENET1K_V1 if pretrained else None
    m = getattr(torchvision.models, fn)(weights=w)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    return m


def _load_rows(rows):
    import cv2
    cache, out = {}, []
    for r in rows:
        if r["path"] not in cache:
            cache.clear()                                    # rows are grouped by image -> one image in memory
            cache[r["path"]] = cv2.imread(r["path"])
        img = cache[r["path"]]
        x1, y1, x2, y2 = r["box"]
        w, h = x2 - x1, y2 - y1
        # keep a wide context window (rotation / jitter need it), downscaled so the box side <= CACHE_SIDE
        cx1, cy1 = int(max(0, x1 - w)), int(max(0, y1 - h))
        cx2, cy2 = int(min(img.shape[1], x2 + w)), int(min(img.shape[0], y2 + h))
        win = img[cy1:cy2, cx1:cx2]
        box = [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]
        s = min(1.0, CACHE_SIDE / max(w, h))
        if s < 1:
            win = cv2.resize(win, (max(1, round(win.shape[1] * s)), max(1, round(win.shape[0] * s))),
                             interpolation=cv2.INTER_AREA)
            box = [v * s for v in box]
        out.append((win, box, int(r["label"]), r["id"]))
    return out


def _augment(img, box, pad, imgsz, mode, pre, gray_p=0.0, lowres_p=0.0, lowres_px=(80, 200)):
    import cv2
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if mode == "video" and np.random.rand() < 0.7:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        M = cv2.getRotationMatrix2D((cx, cy), np.random.uniform(0, 360), 1.0)
        img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
    dx, dy, s = np.random.uniform(-0.08, 0.08) * w, np.random.uniform(-0.08, 0.08) * h, np.random.uniform(0.9, 1.12)
    cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
    c = crop_box(img, [cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2],
                 max(0.0, pad + np.random.uniform(-0.05, 0.08)))
    c = img if c is None else c
    if np.random.rand() < 0.5:
        c = c[:, ::-1]
    if np.random.rand() < 0.5:
        c = c[::-1]
    c = np.ascontiguousarray(c)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + np.random.uniform(-4, 4)) % 180
    hsv[..., 1] *= np.random.uniform(0.75, 1.25)
    hsv[..., 2] *= np.random.uniform(0.7, 1.3)
    c = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if lowres_p and np.random.rand() < lowres_p:  # the packet as small as the station camera sees it (measured
        side = np.random.uniform(*lowres_px) / max(c.shape[:2])   # 80-200 px boxes in the workflow videos), then up
        if side < 1:
            small = cv2.resize(c, (max(8, round(c.shape[1] * side)), max(8, round(c.shape[0] * side))),
                               interpolation=cv2.INTER_AREA)
            c = cv2.resize(small, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
    if gray_p and np.random.rand() < gray_p:      # shape, not colour: the packet must be recognised without colour
        c = cv2.cvtColor(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if mode == "video" and np.random.rand() < 0.6:
        ok, b = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, int(np.random.uniform(40, 85))])
        c = cv2.imdecode(b, cv2.IMREAD_COLOR)
    elif np.random.rand() < 0.2:
        c = cv2.GaussianBlur(c, (3, 3), 0)
    return to_tensor(c, imgsz, pre)


def evaluate_crops(model, data, pad, imgsz, pre, n_classes):
    """{acc, bal_acc, loss, per_class: {i: {precision, recall, n}}, confusion} on un-augmented crops."""
    import torch
    import torch.nn as nn
    if not data:
        return {}
    xs, ys = [], []
    for img, box, y, _ in data:
        c = crop_box(img, box, pad)
        xs.append(to_tensor(img if c is None else c, imgsz, pre))
        ys.append(y)
    model.eval()
    x, y = torch.from_numpy(np.stack(xs)), torch.tensor(ys)
    with torch.inference_mode():
        lo = torch.cat([model(x[i:i + 64]) for i in range(0, len(x), 64)])
    pred, yy = lo.argmax(1).numpy(), y.numpy()
    conf = [[int(((yy == t) & (pred == p)).sum()) for p in range(n_classes)] for t in range(n_classes)]
    per = {}
    for k in range(n_classes):
        tp, n_true, n_pred = conf[k][k], sum(conf[k]), sum(r[k] for r in conf)
        per[k] = {"n": n_true, "recall": tp / n_true if n_true else None, "precision": tp / n_pred if n_pred else None}
    rec = [v["recall"] for v in per.values() if v["recall"] is not None]
    return {"loss": round(float(nn.functional.cross_entropy(lo, y)), 4), "acc": round(float((pred == yy).mean()), 4),
            "bal_acc": round(float(np.mean(rec)), 4) if rec else None, "per_class": per, "confusion": conf}


class MobileNetVerifier(ModelAdapter):
    id = "torchvision_mobilenet"
    label = "MobileNetV3 crop classifier (torchvision -> ONNX, CPU) - product identity verification"
    task_type = "classification"
    suffixes = (".onnx",)
    weights_name = "model.onnx"
    requires = ("torch", "torchvision", "onnxruntime", "onnx")
    trainable = True
    dataset_format = "crop_manifest"

    def read_classes(self, path):
        return read_config(path)["classes"]

    def preprocessing(self, path):
        c = read_config(path)
        return {k: c[k] for k in ("imgsz", "crop_pad", "resize", "pad_value", "channels", "mean", "std", "output")}

    def sidecar_files(self, path):
        return [Path(path).with_name("config.json")]

    def load(self, record, path, inference_cfg):
        return OnnxClassifierPredictor(record, path, inference_cfg)

    def train(self, job, job_dir, hooks):
        import torch
        import torch.nn as nn
        p = job["params"]
        seed = int(p.get("seed", 0))
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        rows = json.loads(Path(job["manifest"]).read_text(encoding="utf-8"))
        if any(r["split"] not in ("train", "val") for r in rows):
            raise ValueError("the training manifest may only contain train / val crops")
        classes = list(job["classes"])
        pre = {**DEFAULT_PRE}
        pad, imgsz = float(p["pad"]), int(p["imgsz"])
        tr = _load_rows(sorted((r for r in rows if r["split"] == "train"), key=lambda r: r["path"]))
        va = _load_rows(sorted((r for r in rows if r["split"] == "val"), key=lambda r: r["path"]))
        hooks["log"](f"crops: train {len(tr)}, val {len(va)} | {p['arch']} {imgsz}px pad {pad} aug {p['augment']}")
        model = build_model(p["arch"], len(classes), pretrained=True)
        lr, bs, epochs = float(p["lr"]), int(p["batch"]), int(p["epochs"])
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        steps = max(1, epochs * ((len(tr) + bs - 1) // bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
        # class-balanced loss: look-alike groups are often unbalanced
        cnt = np.bincount([y for _, _, y, _ in tr], minlength=len(classes)).astype(np.float32)
        wts = torch.tensor(cnt.sum() / np.maximum(cnt, 1) / len(classes))
        lossf = nn.CrossEntropyLoss(weight=wts, label_smoothing=0.05)
        out = Path(job_dir) / "run"
        out.mkdir(parents=True, exist_ok=True)
        log, best, best_ep, bad, t0 = [], -1e9, 0, 0, time.time()
        for ep in range(1, epochs + 1):
            model.train()
            idx, tot = np.random.permutation(len(tr)), 0.0
            for i in range(0, len(idx), bs):
                if hooks["cancelled"]():
                    return None, {}
                b = [tr[j] for j in idx[i:i + bs]]
                x = torch.from_numpy(np.stack([_augment(im, bx, pad, imgsz, p["augment"], pre,
                                                            float(p.get("gray_p") or 0.0),
                                                            float(p.get("lowres_p") or 0.0)) for im, bx, _, _ in b]))
                y = torch.tensor([yy for _, _, yy, _ in b])
                opt.zero_grad()
                loss = lossf(model(x), y)
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(b)
            ev = evaluate_crops(model, va, pad, imgsz, pre, len(classes))
            e = {"epoch": ep, "train_loss": round(tot / max(1, len(tr)), 4), "val": ev,
                 "elapsed_s": round(time.time() - t0)}
            log.append(e)
            hooks["log"](f"epoch {ep}/{epochs} loss {e['train_loss']} val acc {ev.get('acc')} bal {ev.get('bal_acc')}")
            hooks["progress"](epoch=ep, epochs=epochs, metrics={"val_acc": ev.get("acc"), "val_bal_acc": ev.get("bal_acc"),
                                                              "train_loss": e["train_loss"]})
            score = (ev.get("bal_acc") or 0.0) - 1e-3 * (ev.get("loss") or 0.0)
            if score > best + 1e-6:
                best, best_ep, bad = score, ep, 0
                torch.save(model.state_dict(), out / "best.pt")
            else:
                bad += 1
                if bad >= int(p["patience"]):
                    hooks["log"](f"early stop at epoch {ep}, best epoch {best_ep}")
                    break
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
        model.eval()
        onnx = out / "model.onnx"
        torch.onnx.export(model, torch.randn(1, 3, imgsz, imgsz), str(onnx), input_names=["x"], output_names=["logits"],
                          dynamic_axes={"x": {0: "b"}, "logits": {0: "b"}}, opset_version=17, dynamo=False)
        (out / "config.json").write_text(json.dumps(
            {"classes": classes, "imgsz": imgsz, "pad": pad, "preprocessing": {k: pre[k] for k in pre}}, indent=1),
            encoding="utf-8")
        at = next(e for e in log if e["epoch"] == best_ep)
        named = lambda d: {classes[int(k)]: v for k, v in (d or {}).items()}       # noqa: E731
        metrics = {"best_epoch": best_ep, "epochs_trained": len(log), "train_crops": len(tr), "val_crops": len(va),
                   "val": {**at["val"], "per_class": named(at["val"].get("per_class"))}, "selection": "val bal_acc",
                   "params_M": round(sum(x.numel() for x in model.parameters()) / 1e6, 2),
                   "onnx_MB": round(onnx.stat().st_size / 1e6, 2), "device": "cpu",
                   "torch_threads": torch.get_num_threads()}
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        (out / "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        return onnx, metrics


register_adapter(MobileNetVerifier())
