"""Shared resource preflight for CPU workloads (training, classifier training, evaluation, live inspection).

    snapshot()                       available / total RAM, CPU load, cores
    estimate_gb(workload, params)    configured estimate (config "resources.estimates": base + per batch item, scaled
                                     by (imgsz / reference)^2) - an estimate, shown as such
    preflight(workload, params)      {level ok | warning | blocker, checks, snapshot, estimate_gb, reduced}
                                     blocker: estimated need > available RAM - margin; warning: < 2x the need, a high
                                     CPU load or another training job; `reduced` = the largest smaller batch that fits
    classify_failure(text)           "resource" | "timeout" | "environment" | "functional" for job errors and tests
Nothing here is product-specific; thresholds live in config "resources".
"""
import os
import re

DEFAULT = {"margin_gb": 0.3, "cpu_busy_percent": 85,
           # measured 2026-10-26 on this PC (YOLOv8n, 640 px, 1920x1080 sources, workers 0): peak RSS of the training
           # process 1.57 GB at batch 4, 2.48 GB at batch 8, 3.99 GB at batch 16 -> ~1.0 GB + 0.19 GB per image
           "estimates": {"detector_training": {"base_gb": 1.0, "per_batch_gb": 0.19, "ref_imgsz": 640},
                         "classifier_training": {"base_gb": 0.6, "per_batch_gb": 0.03, "ref_imgsz": 224},
                         "evaluation": {"base_gb": 0.6, "per_batch_gb": 0.0, "ref_imgsz": 640},
                         "live": {"base_gb": 0.8, "per_batch_gb": 0.0, "ref_imgsz": 640}},
           "live_during_training": "warn"}


def _cfg(cfg):
    r = {**DEFAULT, **((cfg or {}).get("resources") or {})}
    r["estimates"] = {**DEFAULT["estimates"], **(r.get("estimates") or {})}
    return r


def snapshot():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"ram_available_gb": round(vm.available / 2 ** 30, 2), "ram_total_gb": round(vm.total / 2 ** 30, 2),
                "cpu_percent": psutil.cpu_percent(interval=0.2), "cores": os.cpu_count() or 1, "measured": True}
    except Exception:
        return {"ram_available_gb": None, "ram_total_gb": None, "cpu_percent": None, "cores": os.cpu_count() or 1,
                "measured": False}


def estimate_gb(cfg, workload, params=None):
    e = _cfg(cfg)["estimates"].get(workload) or {"base_gb": 0.5, "per_batch_gb": 0.0, "ref_imgsz": 640}
    p = params or {}
    scale = (float(p.get("imgsz") or e["ref_imgsz"]) / float(e["ref_imgsz"])) ** 2
    return round(float(e["base_gb"]) + float(e["per_batch_gb"]) * int(p.get("batch") or 1) * scale, 2)


def preflight(cfg, workload, params=None, other_training_running=False, snap=None):
    r = _cfg(cfg)
    s = snap or snapshot()
    need = estimate_gb(cfg, workload, params)
    checks, level = [], "ok"

    def add(lvl, check, msg):
        nonlocal level
        checks.append({"level": lvl, "check": check, "message": msg})
        if lvl == "blocker" or (lvl == "warning" and level == "ok"):
            level = lvl if level != "blocker" else level
    reduced = None
    if not s["measured"]:
        add("warning", "memory", "RAM could not be measured (psutil unavailable) - the workload may run out of memory")
    else:
        avail = s["ram_available_gb"]
        if avail < need + float(r["margin_gb"]):
            add("blocker", "memory", f"{avail:.1f} GB RAM available, the {workload.replace('_', ' ')} needs about "
                                     f"{need:.1f} GB (+{float(r['margin_gb']):.1f} GB margin) - close other programs or "
                                     "use the reduced configuration")
            b = int((params or {}).get("batch") or 0)
            while b > 1:
                b //= 2
                if estimate_gb(cfg, workload, {**(params or {}), "batch": b}) + float(r["margin_gb"]) <= avail:
                    reduced = {"batch": b}
                    break
        elif avail < 2 * need:
            add("warning", "memory", f"{avail:.1f} GB RAM available for an estimated {need:.1f} GB - little headroom")
        else:
            add("ok", "memory", f"{avail:.1f} GB RAM available (estimate {need:.1f} GB), {s['cores']} CPU cores")
        if s["cpu_percent"] is not None and s["cpu_percent"] >= float(r["cpu_busy_percent"]):
            add("warning", "cpu", f"CPU {s['cpu_percent']:.0f} % busy - the workload will be slow")
    if other_training_running:
        add("warning", "concurrency", "a training job is running - it competes for the CPU (live inspection may "
                                      "drop frames; results of time-critical tests are not representative)")
    return {"workload": workload, "level": level, "checks": checks, "snapshot": s, "estimate_gb": need,
            "reduced": reduced}


_PATTERNS = [("resource", r"RAM available|MemoryError|out of memory|Cannot allocate|std::bad_alloc|"
                          r"exited with code (-9|3221225477|137)|DefaultCPUAllocator"),
             ("timeout", r"TimeoutError|timed out|condition not met within"),
             ("environment", r"camera|No such file|cannot open video|psutil unavailable|weights file missing|"
                             r"ConnectionRefused|Permission denied")]


def classify_failure(text, ai_fps=None, min_ai_fps=None):
    """Kind of a failure from its text; a live test that failed while the AI analysed fewer than `min_ai_fps`
    frames/s is classified "resource" (frames were dropped - the verdict is not representative)."""
    t = str(text or "")
    if ai_fps is None:
        m = re.search(r"'ai_fps': ([0-9.]+)", t)
        ai_fps = float(m.group(1)) if m else None
    if ai_fps is not None and min_ai_fps is not None and ai_fps < float(min_ai_fps):
        return "resource"
    for kind, pat in _PATTERNS:
        if re.search(pat, t, re.I):
            return kind
    return "functional"
