"""Train + calibrate + evaluate the 3.6 kW look-alike specialist (P2 / P3 / OTHER_UNKNOWN) on CPU.

  1. MobileNetV3-Small (ImageNet weights), new 3-way head; stage 1 = frozen features, stage 2 = last feature blocks
     (kept only when validation macro-F1 improves); class-weighted loss; early stopping on validation macro-F1.
  2. Acceptance thresholds on VALIDATION only: a P2 / P3 answer needs top probability >= tau AND margin over the
     second class >= m; (tau, m) = the most permissive pair whose accepted P2 and P3 decisions both reach
     --target-precision with >= --min-accepted decisions each. Otherwise the specialist stays advisory.
  3. Quality gates (abstain, never an identity): crop smaller than --min-side px; blur score below the 5th
     percentile of training P2/P3 crops.
  4. Reported ONCE afterwards: untouched test split (incl. its production-video crops), synthetic glare / finger
     occlusion stress on test crops, latency on this CPU.

  python tools/p2p3_specialist/train.py --data workspace/p2p3_specialist/dataset --out workspace/p2p3_specialist/runs
"""
import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["P2", "P3", "OTHER_UNKNOWN"]     # --classes: identity classes first, OTHER_UNKNOWN always last
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def items(data, split):
    rows = list(csv.DictReader(open(Path(data) / "manifest.csv", encoding="utf-8")))
    return [r | {"path": str(Path(data) / r["crop"]), "y": CLASSES.index(r["class"])} for r in rows if r["split"] == split]


def blur_score(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def glare(img, rng):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy, r = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h, 0.22 * w
    blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))[..., None]
    return np.clip(img + 110 * blob, 0, 255).astype(np.uint8)


def finger(img, rng):
    h, w = img.shape[:2]
    out = img.copy()
    x = int(rng.uniform(0.3, 0.7) * w)
    cv2.line(out, (x, 0), (x + int(rng.uniform(-0.15, 0.15) * w), int(rng.uniform(0.35, 0.55) * h)), (95, 120, 170),
             int(0.16 * w), cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="workspace/p2p3_specialist/dataset")
    ap.add_argument("--out", default="workspace/p2p3_specialist/runs")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (keep the inspection platform usable)")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--head-epochs", type=int, default=8)
    ap.add_argument("--ft-epochs", type=int, default=14)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--target-precision", type=float, default=0.97)
    ap.add_argument("--min-accepted", type=int, default=20)
    ap.add_argument("--min-side", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", default="P2,P3", help="identity classes (OTHER_UNKNOWN is added last), e.g. P1,P2,P3")
    ap.add_argument("--class-map", default="P2=P2_3.6kw,P3=P3_3.6kw", help="short label=recipe class name")
    a = ap.parse_args()
    global CLASSES
    CLASSES = [c.strip() for c in a.classes.split(",") if c.strip()] + ["OTHER_UNKNOWN"]
    K, O = len(CLASSES), len(CLASSES) - 1                 # number of classes, index of OTHER_UNKNOWN
    class_map = dict(x.split("=", 1) for x in a.class_map.split(",") if "=" in x)

    import torch
    import torch.nn as nn
    import torchvision.models as tvm
    import torchvision.transforms as T
    from PIL import Image
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    data = {s: items(a.data, s) for s in ("train", "val", "test")}

    tf_train = T.Compose([
        # any angle: an operator may lay a packet any way round (with +-15 degrees an upright P3 was never seen)
        T.RandomRotation(180, fill=(114, 114, 114)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomResizedCrop(a.size, scale=(0.88, 1.0), ratio=(0.92, 1.08)),          # mild: never cuts packet ends
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15, hue=0.0),        # NO hue: red ring stays red
        T.RandomApply([T.GaussianBlur(5, sigma=(0.3, 1.2))], p=0.2),
        T.ToTensor(), T.Normalize(MEAN, STD)])
    tf_eval = T.Compose([T.Resize((a.size, a.size)), T.ToTensor(), T.Normalize(MEAN, STD)])

    class DS(torch.utils.data.Dataset):
        def __init__(self, its, tf):
            self.its, self.tf = its, tf

        def __len__(self):
            return len(self.its)

        def __getitem__(self, i):
            return self.tf(Image.open(self.its[i]["path"]).convert("RGB")), self.its[i]["y"]

    ytr = np.array([r["y"] for r in data["train"]])
    w = torch.tensor([len(ytr) / (K * max(1, (ytr == c).sum())) for c in range(K)], dtype=torch.float32)
    train_dl = torch.utils.data.DataLoader(DS(data["train"], tf_train), batch_size=a.batch, shuffle=True)
    val_dl = torch.utils.data.DataLoader(DS(data["val"], tf_eval), batch_size=64)

    m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, K)
    lossf = nn.CrossEntropyLoss(weight=w)

    @torch.no_grad()
    def predict(dl):
        m.eval()
        P, Y = [], []
        for x, y in dl:
            P.append(torch.softmax(m(x), 1).numpy())
            Y.append(y.numpy())
        return np.concatenate(P), np.concatenate(Y)

    def macro_f1(P, Y):
        pred = P.argmax(1)
        f = []
        for c in range(K):
            tp = ((pred == c) & (Y == c)).sum()
            pp, sp = (pred == c).sum(), (Y == c).sum()
            pr, rc = (tp / pp if pp else 0), (tp / sp if sp else 0)
            f.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
        return float(np.mean(f)), [round(float(x), 4) for x in f]

    history, best = [], {"f1": -1, "state": None, "epoch": None, "stage": None}
    t_start = time.time()

    def run_stage(stage, params, epochs, lr):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        stale = 0
        for ep in range(epochs):
            m.train()
            tl, n, t0 = 0.0, 0, time.time()
            for x, y in train_dl:
                opt.zero_grad()
                loss = lossf(m(x), y)
                loss.backward()
                opt.step()
                tl, n = tl + loss.item() * len(y), n + len(y)
            sch.step()
            P, Y = predict(val_dl)
            vl = float(lossf(torch.tensor(np.log(np.clip(P, 1e-9, 1))), torch.tensor(Y)).item())
            f1, per = macro_f1(P, Y)
            history.append({"stage": stage, "epoch": ep + 1, "train_loss": round(tl / n, 4), "val_loss": round(vl, 4),
                            "val_macro_f1": round(f1, 4), "val_f1_per_class": dict(zip(CLASSES, per)), "seconds": round(time.time() - t0, 1)})
            print(history[-1], flush=True)
            if f1 > best["f1"]:
                best.update(f1=f1, state={k: v.clone() for k, v in m.state_dict().items()}, epoch=ep + 1, stage=stage)
                stale = 0
            else:
                stale += 1
                if stale >= a.patience:
                    print(f"early stop ({stage})", flush=True)
                    break

    for p in m.features.parameters():
        p.requires_grad = False
    run_stage("head", m.classifier.parameters(), a.head_epochs, 1e-3)
    head_best = best["f1"]
    m.load_state_dict(best["state"])
    for p in m.features[-4:].parameters():
        p.requires_grad = True
    run_stage("finetune", [p for p in m.parameters() if p.requires_grad], a.ft_epochs, 2e-4)
    m.load_state_dict(best["state"])
    train_s = time.time() - t_start

    # ---------------- calibration on VALIDATION
    Pv, Yv = predict(val_dl)
    lookalike_blur = [blur_score(cv2.imread(r["path"])) for r in data["train"] if r["y"] < O]
    blur_min = float(np.percentile(lookalike_blur, 5))

    def decide(P, tau, mg):
        top = P.argmax(1)
        s = np.sort(P, 1)
        ok = (top < O) & (P.max(1) >= tau) & ((s[:, -1] - s[:, -2]) >= mg)
        return np.where(ok, top, O)                     # not accepted -> OTHER_UNKNOWN / abstain

    grid = []
    for tau in np.arange(0.50, 0.995, 0.01):
        for mg in np.arange(0.0, 0.95, 0.05):
            d = decide(Pv, tau, mg)
            g = {"tau": round(float(tau), 2), "margin": round(float(mg), 2)}
            for c in range(O):
                n_acc = int((d == c).sum())
                g[f"accepted_{CLASSES[c]}"] = n_acc
                g[f"precision_{CLASSES[c]}"] = round(float(((d == c) & (Yv == c)).sum() / n_acc), 4) if n_acc else 0.0
            g["coverage_lookalike"] = round(float(((d < O) & (Yv < O)).sum() / max(1, (Yv < O).sum())), 4)
            grid.append(g)
    ids = CLASSES[:O]
    ok = [g for g in grid if all(g[f"precision_{c}"] >= a.target_precision and g[f"accepted_{c}"] >= a.min_accepted
                                 for c in ids)]
    if ok:
        chosen = max(ok, key=lambda g: (g["coverage_lookalike"], -g["tau"], -g["margin"]))
        calibrated = True
    else:
        chosen = max(grid, key=lambda g: (min(g[f"precision_{c}"] for c in ids), g["coverage_lookalike"]))
        calibrated = False

    def report(P, Y, its, tau, mg, title):
        d = decide(P, tau, mg)
        cm = [[int(((Y == t) & (d == q)).sum()) for q in range(K)] for t in range(K)]
        raw = [[int(((Y == t) & (P.argmax(1) == q)).sum()) for q in range(K)] for t in range(K)]
        per = {}
        for c, name in enumerate(CLASSES):
            tp, pp, sp = cm[c][c], sum(cm[t][c] for t in range(K)), sum(cm[c])
            per[name] = {"support": sp, "precision": round(tp / pp, 4) if pp else None, "recall": round(tp / sp, 4) if sp else None}
        look = Y < O
        acc_mask = look & (d < O)
        errs = [{"crop": its[i]["crop"], "true": CLASSES[Y[i]], "pred": CLASSES[d[i]], "p": [round(float(v), 3) for v in P[i]],
                 "kind": its[i]["kind"], "source": its[i]["source_image"]} for i in range(len(Y)) if d[i] != Y[i] and d[i] < O]
        return {"title": title, "n": int(len(Y)), "confusion_after_gates_rows_true_cols_pred": cm,
                "confusion_raw_argmax": raw, "labels": CLASSES, "per_class": per,
                "confusions": {f"{CLASSES[t]}_as_{CLASSES[q]}": cm[t][q] for t in range(O) for q in range(O) if t != q},
                "OTHER_accepted_as_identity": sum(cm[O][q] for q in range(O)),
                "lookalike_abstention_rate": round(float((look & (d == O)).sum() / max(1, look.sum())), 4),
                "accuracy_among_accepted_lookalike": round(float((d[acc_mask] == Y[acc_mask]).mean()), 4) if acc_mask.any() else None,
                "accepted_errors": errs}

    tau, mg = chosen["tau"], chosen["margin"]
    rep = {"hardware": {"cpu": platform.processor(), "threads": a.threads, "torch": torch.__version__,
                        "device": "cpu", "cores": os.cpu_count()},
           "counts": {s: {c: int(sum(1 for r in data[s] if r["class"] == c)) for c in CLASSES} for s in data},
           "training_seconds": round(train_s, 1), "best": {"stage": best["stage"], "epoch": best["epoch"],
                                                           "val_macro_f1": round(best["f1"], 4)},
           "head_only_best_val_macro_f1": round(head_best, 4), "history": history,
           "calibration": {"target_precision": a.target_precision, "min_accepted_per_class": a.min_accepted,
                           "calibrated": calibrated, "chosen": chosen, "blur_min": round(blur_min, 1),
                           "min_side": a.min_side},
           "val": report(Pv, Yv, data["val"], tau, mg, "validation (thresholds chosen here)")}

    # ---------------- untouched TEST, once
    test_dl = torch.utils.data.DataLoader(DS(data["test"], tf_eval), batch_size=64)
    Pt, Yt = predict(test_dl)
    rep["test"] = report(Pt, Yt, data["test"], tau, mg, "TEST (untouched until now)")
    prod = [i for i, r in enumerate(data["test"]) if r["kind"] == "gt_production"]
    if prod:
        rep["test_production_video_only"] = report(Pt[prod], Yt[prod], [data["test"][i] for i in prod], tau, mg,
                                                   "TEST production-video crops (test-2.mp4)")

    @torch.no_grad()
    def stress(fn, title):
        P, Y = [], []
        for r in data["test"]:
            if r["y"] == O and r["kind"] != "gt_other_packet":
                continue
            im = fn(cv2.imread(r["path"]), rng)
            P.append(torch.softmax(m(tf_eval(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))).unsqueeze(0)), 1)[0].numpy())
            Y.append(r["y"])
        sub = [r for r in data["test"] if not (r["y"] == O and r["kind"] != "gt_other_packet")]
        return report(np.array(P), np.array(Y), sub, tau, mg, title)
    m.eval()
    rep["stress_test_glare"] = stress(glare, "TEST + synthetic glare spot")
    rep["stress_test_finger"] = stress(finger, "TEST + synthetic finger occlusion")

    x = tf_eval(Image.open(data["test"][0]["path"]).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        for _ in range(10):
            m(x)
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            m(x)
            ts.append((time.perf_counter() - t0) * 1000)
    rep["latency_ms_per_crop"] = {"mean": round(float(np.mean(ts)), 2), "p95": round(float(np.percentile(ts, 95)), 2),
                                  "threads": a.threads}
    ckpt = {"arch": "mobilenet_v3_small", "classes": CLASSES, "state_dict": m.state_dict(), "input_size": a.size,
            "mean": MEAN, "std": STD, "letterbox_size": 256, "crop_pad": 0.15,
            "accept": {"tau": tau, "margin": mg, "calibrated": calibrated, "target_precision": a.target_precision},
            "quality": {"min_side": a.min_side, "blur_min": round(blur_min, 1)},
            "classes_map": class_map, "trained": time.strftime("%Y-%m-%d %H:%M:%S"),
            "data": str(a.data), "val_macro_f1": round(best["f1"], 4)}
    torch.save(ckpt, out / "p2p3_specialist.pt")
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"out": str(out), "seconds": rep["training_seconds"], "best": rep["best"],
                      "calibration": rep["calibration"]["chosen"] | {"calibrated": calibrated},
                      "val": {k: rep["val"][k] for k in ("per_class", "confusions", "OTHER_accepted_as_identity",
                                                         "lookalike_abstention_rate", "accuracy_among_accepted_lookalike")},
                      "test": {k: rep["test"][k] for k in ("per_class", "confusions", "OTHER_accepted_as_identity",
                                                           "lookalike_abstention_rate", "accuracy_among_accepted_lookalike")},
                      "latency": rep["latency_ms_per_crop"]}, indent=1))


if __name__ == "__main__":
    main()
