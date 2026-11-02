"""Automatic, evidence-based training plan for THIS machine and THIS dataset.

Measured on the production PC (completed detection jobs, CPU, 640 px): training time is ~0.29-0.37 s per image per
epoch whatever the batch (4-16) or thread count (4-8) - time is driven by (images per epoch x epochs). JPEG decoding is
~10 ms of those ~300 ms, so image caching would save at most ~3 % and is not used. The best 3.6 kW detector so far
(v9) needed ~80 epochs on the original images (Ultralytics' online augmentation runs every epoch); runs that spent
the time on 750 offline copies stopped after 10-18 epochs (patience 5-15) and never learned the look-alike classes.

So the plan spends the time budget on EPOCHS first and adds offline variants only with the time left:
  seconds per image-epoch  - median of this machine's recent completed jobs (scaled by image size^2), else 0.33
  epochs                   - target (default 100) when it fits the budget, else as many as fit (minimum 30)
  offline variants         - what the budget leaves after the target epochs (never above the product's own target)
  patience                 - max(20, 30 % of the epochs): small validation sets are noisy; early stopping on them
                             stopped previous runs before the hard classes were learned
  batch                    - the largest of 16 / 8 / 4 / 2 whose memory estimate fits the free RAM with a margin
  threads                  - 8 (capped at the physical cores): every measured job actually ran with 8 threads -
                             Ultralytics overrode the requested value until the worker re-applied it - so 8 is the
                             configuration behind the measured speed; training and live inspection never run together
  device                   - CUDA when PyTorch reports it, else CPU (the device actually used is recorded by the worker)
Every choice is returned with its reason and an honest duration estimate (range, from the measured spread).
"""
import statistics
from pathlib import Path

from ..storage import read_json

FALLBACK_S_PER_IMG = 0.33          # measured median on the production PC (see above)


def hardware():
    import os
    out = {"logical_cores": os.cpu_count() or 1, "physical_cores": None, "ram_total_gb": None,
           "ram_available_gb": None, "cuda": False, "torch": None}
    try:
        import psutil
        out["physical_cores"] = psutil.cpu_count(logical=False)
        vm = psutil.virtual_memory()
        out["ram_total_gb"], out["ram_available_gb"] = round(vm.total / 2 ** 30, 1), round(vm.available / 2 ** 30, 1)
    except Exception:
        pass
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    out["physical_cores"] = out["physical_cores"] or max(1, out["logical_cores"] // 2)
    return out


def measured_speed(training, registry, imgsz=640, last=6, architecture=None):
    """[seconds per image-epoch] of this machine's recent completed detection jobs, scaled to `imgsz`. architecture:
    only jobs that trained that network (jobs from before the choice existed trained YOLOv8n)."""
    from ..architectures import DEFAULT_ARCHITECTURE
    vals = []
    try:
        jobs = [j for j in training.list_jobs() if j["status"] == "completed" and j.get("result_model_id")
                and (j.get("task_type") or "detection") == "detection"
                and (architecture is None or (j.get("architecture") or DEFAULT_ARCHITECTURE) == architecture)]
    except Exception:
        jobs = []
    for j in jobs[:last * 3]:
        try:
            tm = registry.get_model(j["result_model_id"]).get("training_metrics") or {}
        except Exception:
            continue
        sp = j.get("dataset_splits") or {}
        n = sp.get("train", 0) + (j.get("augmentation") or {}).get("augmented_train", 0) + sp.get("val", 0)
        ep, sec, sz = tm.get("epochs_trained"), tm.get("train_seconds"), (j.get("params") or {}).get("imgsz") or 640
        if ep and sec and n:
            vals.append(sec / ep / n * (imgsz / float(sz)) ** 2)
        if len(vals) >= last:
            break
    return vals


def plan(cfg, training, registry, train_originals, val_images, product_target_variants, overrides=None,
         budget_min=None, product_configured=False, architecture=None):
    """{params, augment_target, eta_min: [lo, hi], reasons, hardware, speed}. `overrides`: values the operator set
    explicitly (kept as given, recorded as such). architecture: the detector being trained (default YOLOv8n) - its
    own measured speed, else the YOLOv8n speed scaled by the published GFLOPs (stated as an estimate)."""
    from . import resources
    from ..architectures import DEFAULT_ARCHITECTURE, GFLOPS, pretty
    architecture = architecture or DEFAULT_ARCHITECTURE
    ov = {k: v for k, v in (overrides or {}).items() if v not in (None, "", 0) or k == "patience" and v == 0}
    t = cfg["training"]
    tp = cfg.get("training_plan") or {}
    hw = hardware()
    budget_min = float(budget_min or tp.get("time_budget_min", 180))
    target_epochs = int(tp.get("target_epochs", 100))
    min_epochs = int(tp.get("min_epochs", 30))
    max_epochs = int(tp.get("max_epochs", 150))
    imgsz = int(ov.get("imgsz") or t["imgsz"])
    reasons, blockers = [], []
    speeds = measured_speed(training, registry, imgsz, architecture=architecture)
    scale, estimated = 1.0, not speeds and architecture != DEFAULT_ARCHITECTURE
    if estimated:
        # this PC has not trained this network yet: the YOLOv8n measurements scaled by compute (an estimate)
        speeds = measured_speed(training, registry, imgsz, architecture=DEFAULT_ARCHITECTURE)
        scale = GFLOPS.get(architecture, GFLOPS[DEFAULT_ARCHITECTURE]) / GFLOPS[DEFAULT_ARCHITECTURE]
        speeds = [x * scale for x in speeds]
    s_img = statistics.median(speeds) if speeds else FALLBACK_S_PER_IMG * scale * (imgsz / 640) ** 2
    spread = (min(speeds), max(speeds)) if len(speeds) >= 2 else (s_img * 0.85, s_img * 1.2)
    reasons.append(f"{pretty(architecture)} training: speed {s_img:.3f} s per image per epoch at {imgsz} px "
                   + ((f"(ESTIMATE: no {pretty(architecture)} job measured on this PC yet - YOLOv8n speed x {scale:.2f}"
                       f" for its compute{'' if architecture in GFLOPS else ', unknown network: not scaled'})")
                      if estimated else
                      f"(median of {len(speeds)} completed {pretty(architecture)} jobs on this PC)" if speeds else
                      "(platform default - no completed job measured yet)"))
    if GFLOPS.get(architecture, 0) > GFLOPS[DEFAULT_ARCHITECTURE] * 1.5:
        reasons.append(f"{pretty(architecture)} is a larger network than YOLOv8n: memory estimates below were measured "
                       "with YOLOv8n; the worker stops safely if free RAM falls below its floor")
    device = "cuda:0" if hw["cuda"] else "cpu"
    reasons.append("GPU (CUDA) available" if hw["cuda"] else
                   f"no GPU: CPU training ({hw['physical_cores']} physical / {hw['logical_cores']} logical cores, "
                   f"PyTorch {hw['torch']})")
    # ---- threads
    tp_cfg = cfg.get("training_plan") or {}
    threads = int(ov.get("threads") or max(2, min(int(tp_cfg.get("threads", 6)), hw["physical_cores"])))
    reasons.append(f"{threads} CPU threads" + (" (your choice)" if ov.get("threads") else
                   " - measured fastest on this PC (batch 8, 640 px: 4 threads 0.134 s, 6 threads 0.125 s, 8 threads "
                   "0.143 s per image); more threads only compete with Windows and the platform"))
    # ---- batch from memory
    if ov.get("batch"):
        batch = int(ov["batch"])
        reasons.append(f"batch {batch} (your choice)")
    else:
        free = hw["ram_available_gb"]
        reserve = float(tp_cfg.get("ram_reserve_gb", 2.0))       # Windows, the platform, browser, image decoding
        cap = int(tp_cfg.get("max_batch", 8))                    # bigger was not faster per image here, only fuller RAM
        batch, need = None, None
        for b in [x for x in (16, 8, 4, 2) if x <= cap]:
            need = resources.estimate_gb(cfg, "detector_training", {"batch": b, "imgsz": imgsz})
            if free is None or need + reserve <= free:
                batch = b
                break
        if batch is None:                                        # nothing fits: stop, never start and hope
            batch = 2
            need = resources.estimate_gb(cfg, "detector_training", {"batch": 2, "imgsz": imgsz})
            blockers.append(f"not enough free memory: {free} GB free, batch 2 needs about {need} GB plus a {reserve:g} "
                            f"GB reserve - close programs to free {need + reserve - free:.1f} GB (e.g. browsers / "
                            "editors), then plan again")
        reasons.append(f"batch {batch} - needs about {need} GB of the {free} GB free now and leaves >= {reserve:g} GB "
                       f"for Windows and the platform (measured: batch 8 2.5 GB, batch 16 4.0 GB; batch size did not "
                       "change the speed per image)")
    # ---- epochs first, offline variants with the time left
    per_epoch_orig = s_img * (train_originals + val_images)
    budget_s = budget_min * 60
    if ov.get("epochs"):
        epochs = int(ov["epochs"])
        reasons.append(f"{epochs} epochs (your choice)")
    else:
        epochs = int(max(min_epochs, min(max_epochs, target_epochs, budget_s // max(per_epoch_orig, 1e-6))))
        reasons.append(f"{epochs} epochs - " + (f"the target {target_epochs} fits the {budget_min:.0f}-minute budget"
                       if epochs >= target_epochs else f"as many as fit the {budget_min:.0f}-minute budget (target "
                       f"{target_epochs}; earlier runs needed ~80 epochs to separate look-alike packets)"))
    left_s = budget_s - epochs * per_epoch_orig
    if ov.get("augment_target") is not None:
        aug = int(ov["augment_target"])
        reasons.append(f"{aug} offline variants (your choice)")
    elif product_configured and int(product_target_variants or 0) > 0:
        # the product's SAVED augmentation target is an explicit choice: honoured; the epochs are planned with the
        # copies included, and the target is reduced only when even the minimum epochs would not fit the budget
        aug = int(product_target_variants)
        fit = lambda a: budget_s // max(s_img * (train_originals + a + val_images), 1e-6)   # noqa: E731
        if not ov.get("epochs"):
            epochs = int(max(min_epochs, min(max_epochs, target_epochs, fit(aug))))
        if fit(aug) < min_epochs and not ov.get("epochs"):
            keep = max(0, int(budget_s / (s_img * min_epochs) - train_originals - val_images))
            reasons.append(f"{keep} offline variants - the product's target {aug} reduced so that {min_epochs} epochs "
                           f"fit the {budget_min:.0f}-minute budget")
            aug = min(aug, keep)
        elif fit(aug) >= epochs:
            reasons.append(f"{aug} offline variants - the product's saved augmentation target (training images "
                           f"only); {epochs} epochs fit the {budget_min:.0f}-minute budget with them")
        else:                                                    # the user's epochs: never claim they fit
            reasons.append(f"{aug} offline variants - the product's saved augmentation target (training images "
                           f"only); with them only ~{int(fit(aug))} of the {epochs} epochs fit the "
                           f"{budget_min:.0f}-minute budget (early stopping may end it sooner)")
    else:
        aug = 0                                                  # only on request: no demonstrated benefit here
        reasons.append("no offline augmented variants - Ultralytics already augments every training image in every "
                       "epoch (mosaic, scale, shift, colour) in memory, streamed from disk; offline copies cost disk "
                       "and epoch time and showed no benefit here (750 copies: epochs ~4x longer, runs stopped after "
                       "10-18 epochs). Set a number explicitly to add them")
    patience = int(ov["patience"]) if "patience" in ov else max(20, round(0.3 * epochs))
    reasons.append(f"early stopping after {patience} epochs without improvement" + (" (your choice)" if "patience" in ov
                   else " - small validation sets are noisy; shorter patience stopped earlier runs too soon") +
                   "; the BEST validation checkpoint is kept")
    per_epoch = s_img * (train_originals + aug + val_images)
    eta = [round(spread[0] * (train_originals + aug + val_images) * epochs / 60),
           round(spread[1] * (train_originals + aug + val_images) * epochs / 60)]
    reasons.append(f"estimated {eta[0]}-{eta[1]} min for {epochs} epochs (~{per_epoch / 60:.1f} min per epoch; early "
                   "stopping can end it sooner)")
    if eta[0] > budget_min * 1.1:
        reasons.append(f"WARNING: even the minimum of {min_epochs} epochs exceeds the {budget_min:.0f}-minute budget "
                       "on this dataset - the estimate is shown honestly; raise the budget or train at a smaller size")
    params = {"epochs": epochs, "imgsz": imgsz, "batch": batch, "patience": patience, "threads": threads,
              "device": device, "workers": 0, "cache": False}
    return {"params": params, "augment_target": aug, "eta_min": eta, "budget_min": budget_min, "reasons": reasons,
            "blockers": blockers,
            "hardware": hw, "speed": {"s_per_image_epoch": round(s_img, 4), "samples": [round(x, 4) for x in speeds],
                                      "architecture": architecture, "estimated_from_yolov8n": estimated},
            "overrides": sorted(ov)}
