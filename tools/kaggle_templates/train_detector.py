"""Train the six-class packet detector (Ultralytics YOLO11s) on the package's YOLO dataset (GPU).

    python train_detector.py --data /kaggle/input/<package>/detection --out outputs/detector --sanity   # first
    python train_detector.py --data /kaggle/input/<package>/detection --out outputs/detector            # full run
        [--imgsz 1024] [--model yolo11s.pt] [--check]   # --check: dataset + class order only, no training

The model must be of the configured family (recommended_config.yaml detector.required_family = yolo11): any other
checkpoint (YOLO26, YOLOv8, ...) is refused, and the loaded architecture is verified and recorded in environment.json.

The batch size comes from the detected GPU's memory (never hard-coded); best.pt = the best VALIDATION checkpoint.
The full run evaluates the test split ONCE at the end (nothing is chosen with it). Outputs: best.pt (+
training_images.json / platform_package.json for the platform import), metrics.json, environment.json, the
Ultralytics run directory (results.csv = complete training log).
"""
import argparse
import json
import platform as _platform
import shutil
from pathlib import Path

import yaml


def gpu_batch(imgsz):
    """A batch that fits the detected GPU (YOLO11s at imgsz, ~60 % of memory, conservative), else Ultralytics'
    auto-batch (-1). CPU: 2 (only for --sanity on a laptop - full training on CPU is not supported here)."""
    import torch
    if not torch.cuda.is_available():
        return 2, "cpu"
    name = torch.cuda.get_device_name(0)
    gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    per_img = 0.55 * (imgsz / 640) ** 2                     # GB per image for an s-size model incl. gradients
    b = int(max(2, min(64, (gb * 0.6) // per_img)))
    return b, f"{name} {gb:.1f} GB"


def architecture(model):
    """The model's architecture name from its config (e.g. 'yolo11s.yaml'), else from its building blocks: C3k2 +
    C2PSA are YOLO11's (YOLOv8 uses C2f only)."""
    y = getattr(model.model, "yaml", None) or {}
    name = str(y.get("yaml_file") or "").lower()
    if name:
        return Path(name).name
    mods = {type(m).__name__ for m in model.model.modules()}
    return "yolo11 (C3k2/C2PSA)" if {"C3k2", "C2PSA"} <= mods else f"unknown ({sorted(mods)[:5]})"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/detector")
    ap.add_argument("--config", default=str(Path(__file__).with_name("recommended_config.yaml")))
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--model")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    full = yaml.safe_load(Path(a.config).read_text())
    cfg = dict(full["detector"])
    data = Path(a.data)
    y = yaml.safe_load((data / "data.yaml").read_text())
    y["path"] = str(data.resolve())                      # absolute path for Kaggle's read-only input
    work = Path(a.out) / ("sanity" if a.sanity else "")
    work.mkdir(parents=True, exist_ok=True)
    (work / "data.yaml").write_text(yaml.safe_dump(y, sort_keys=False))
    names = [y["names"][i] for i in sorted(y["names"])]
    pkg_f = data.parent / "platform_package.json"
    if pkg_f.exists():
        assert json.loads(pkg_f.read_text())["classes"] == names, "data.yaml class order differs from the package"
    counts = {}
    for sp in ("train", "val", "test"):
        lab = data / "labels" / sp
        files = list(lab.glob("*.txt")) if lab.exists() else []
        c = [0] * len(names)
        for f in files:
            for ln in f.read_text().split("\n"):
                if ln.strip():
                    k = int(ln.split()[0])
                    assert 0 <= k < len(names), f"{f}: class id {k}"
                    c[k] += 1
        counts[sp] = {"label_files": len(files), "images": len(list((data / "images" / sp).glob("*"))) if
                      (data / "images" / sp).exists() else 0, "objects": dict(zip(names, c))}
    print(json.dumps(counts, indent=1))
    if a.check:
        return counts
    from ultralytics import YOLO
    import ultralytics
    import torch
    imgsz = a.imgsz or cfg["imgsz"]
    batch, device = gpu_batch(imgsz) if cfg.get("batch") in (None, "auto") else (int(cfg["batch"]), "configured")
    params = {k: v for k, v in cfg.items() if k not in ("model", "batch", "sanity", "imgsz", "required_family")}
    weights = a.model or cfg["model"]
    family = cfg.get("required_family")
    if family and not Path(weights).name.lower().startswith(family):
        raise SystemExit(f"detector must be {family} (got {weights}) - see recommended_config.yaml")
    params.update(imgsz=imgsz, batch=batch, seed=int(full.get("seed", 0)), deterministic=True)
    if a.sanity:
        params.update(epochs=cfg["sanity"]["epochs"], fraction=cfg["sanity"]["fraction"], patience=100)
    env = {"python": _platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
           "cuda": torch.version.cuda, "device": device, "params": params, "model": weights,
           "classes": names, "counts": counts, "sanity": a.sanity}
    model = YOLO(weights)
    arch = architecture(model)
    if family and family not in arch:
        raise SystemExit(f"loaded checkpoint {weights} is '{arch}', not {family} - refused")
    env["architecture"] = arch
    (work / "environment.json").write_text(json.dumps(env, indent=1))
    print(json.dumps(env, indent=1))
    model.train(data=str(work / "data.yaml"), project=str(work), name="run", exist_ok=True, **params)
    best = work / "run" / "weights" / "best.pt"
    trained = YOLO(str(best))
    assert [trained.names[i] for i in sorted(trained.names)] == names, "class order of the weights differs"
    assert not family or family in architecture(trained), "trained weights are not of the required family"
    res = {}
    for split in (("val",) if a.sanity else ("val", "test")):
        if not counts[split]["images"]:
            continue
        m = trained.val(data=str(work / "data.yaml"), split=split, imgsz=imgsz, batch=batch, project=str(work),
                        name=f"eval_{split}", exist_ok=True)
        res[split] = {"map50": float(m.box.map50), "map50_95": float(m.box.map),
                      "per_class": {trained.names[int(c)]: {"precision": float(p), "recall": float(r),
                                                            "map50": float(ap50)}
                                    for c, p, r, ap50 in zip(m.box.ap_class_index, m.box.p, m.box.r, m.box.ap50)}}
    (work / "metrics.json").write_text(json.dumps(res, indent=1))
    shutil.copy2(best, work / "best.pt")
    if pkg_f.exists():
        shutil.copy2(pkg_f, work / "platform_package.json")
    tr = data.parent / "manifests" / "training_images.json"
    if tr.exists():
        shutil.copy2(tr, work / "training_images.json")
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
