"""Entry point of the packaged exe (VisionInspectionPlatform.spec). From source, use run_platform.py.

What only a frozen build has to do itself:
  * training runs as `sys.executable -m vision_platform.jobs.train_worker <job_dir>`; an exe has no `-m`, so without this
    dispatch every training would start a second platform instead;
  * the build folder carries the deployed products, so it runs anywhere it is copied to (find_workspace);
  * an error at start must stay readable: the console window would close with it.

    VisionInspectionPlatform.exe [--port N] [--no-browser]
    VisionInspectionPlatform.exe --self-check      checks this PC without a camera; exit code 0 = ready

Exit codes (vision_platform/exit_codes.py): 0 only after the work is complete - a clean stop of the server, or a
self-check that found nothing wrong; 1 failed / not ready; 3 already running (nothing started); 4 configuration
file missing, empty or invalid. Before anything else the configuration built into the exe (platform_config.yaml) and
the workspace's settings.json are verified - VAPT checkpoint "verify the configuration file after installation".
"""
import multiprocessing
import os
import sys
from pathlib import Path

from vision_platform.exit_codes import CONFIG_INVALID, FAILED, OK

TRAIN_WORKER = "vision_platform.jobs.train_worker"
BUNDLED_WORKSPACE = "workspace_bundled"                    # filled by VisionInspectionPlatform.spec


def has_products(ws):
    return any((ws / "catalog" / "products").glob("*.json"))   # an empty workspace of an earlier start does not count


def find_workspace(exe_dir):
    """The nearest workspace with products, beside the exe or in any folder above it: a build inside the project uses
    the project's live workspace, which a rebuild never touches. A copy anywhere else uses the workspace it carries.
    POC_PLATFORM_WORKSPACE overrides this."""
    for d in (exe_dir, *exe_dir.parents):
        if has_products(d / "workspace"):
            return d / "workspace"
    if has_products(exe_dir / BUNDLED_WORKSPACE):
        return exe_dir / BUNDLED_WORKSPACE
    print(f"No workspace with products found: starting an EMPTY one in {exe_dir / 'workspace'}", flush=True)
    return exe_dir / "workspace"


def verify_installation(ws):
    """Problems of the installed configuration: platform_config.yaml exists, is not empty and is valid, and the
    workspace's settings.json (when present) is a non-empty JSON object. [] = valid."""
    import json
    from vision_platform.config import verify_config_file
    _, problems = verify_config_file()
    settings = Path(ws) / "settings.json"
    if settings.exists():
        try:
            d = json.loads(settings.read_text(encoding="utf-8-sig") or "null")
            if not isinstance(d, dict) or not d:
                problems.append(f"{settings} is empty or not a JSON object")
            elif not isinstance(d.get("values", {}), dict):
                problems.append(f"{settings}: 'values' must be an object")
        except ValueError as e:
            problems.append(f"{settings} is not valid JSON: {e}")
    return problems


def self_check():
    """Every deployed product on this PC: recipe, model, classifier and speed on a real inference. No camera needed."""
    import time
    import numpy as np
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    from vision_platform.inspection_engine.config import engine_config, engine_for_variant
    from vision_platform.inspection_engine.detection import ModelLoader
    from vision_platform.inspection_engine.live_session import load_specialist
    platform = Platform(load_config())
    print(f"Workspace: {platform.ws.root}", flush=True)
    print("Configuration: platform_config.yaml and settings.json verified", flush=True)
    problems, checked = [], 0
    for prod, var in platform.catalog.variants():
        name, pid, vid = f"{prod['name']} / {var['name']}", prod["id"], var["id"]
        st = platform.inspection.task_status(pid, vid)
        if not st["live_ready"]:
            problems.append(f"{name}: not ready: {'; '.join(st['live_blockers'])}")
            continue
        checked += 1
        loader = ModelLoader(platform.inspection, st["model"])
        model = loader.load(list(st["expected"]))
        if model is None:
            problems.append(f"{name}: {loader.health['error']}")
            continue
        frame = np.zeros((720, 1280, 3), np.uint8)
        model.predict(frame, 0.25)                         # the first one compiles the model on the device
        t = time.perf_counter()
        for _ in range(5):
            model.predict(frame, 0.25)
        ms = (time.perf_counter() - t) * 200
        print(f"{name}: model {st['model']['name']}, {getattr(model, 'runtime', '?')} on {getattr(model, 'device', '?')}, "
              f"{ms:.0f} ms per frame", flush=True)
        if ms > 200:
            print(f"  WARNING: {1000 / ms:.0f} frames per second is slow for live inspection", flush=True)
        cfg = engine_config(platform.cfg, variant=f"{pid}/{vid}")
        print(f"  engine: {engine_for_variant(platform.cfg, pid, vid)}, detection: {cfg['placement']['mode']}", flush=True)
        wanted = cfg["recognition"]["lookalike_classifier"]
        spec, mode, health = load_specialist(cfg, platform.ws.root)
        if wanted.get("mode", "disabled") != "disabled" and spec is None:
            problems.append(f"{name}: classifier not loaded: {health.get('error')}")
        elif spec is not None:
            print(f"  classifier: loaded, mode {mode}", flush=True)
    if not checked:
        problems.append("no product is ready to inspect")
    for p in problems:
        print(f"PROBLEM: {p}", flush=True)
    print("RESULT: READY" if not problems else "RESULT: NOT READY", flush=True)
    return FAILED if problems else OK


def main():
    multiprocessing.freeze_support()                       # worker processes re-enter this exe
    os.environ.setdefault("TORCH_HOME", str(Path(sys._MEIPASS) / "assets" / "torch"))   # built-in ImageNet weights
    if sys.argv[1:3] == ["-m", TRAIN_WORKER]:
        from vision_platform.jobs.train_worker import main as train
        return train(sys.argv[3])
    ws = os.environ.setdefault("POC_PLATFORM_WORKSPACE", str(find_workspace(Path(sys.executable).resolve().parent)))
    os.environ.setdefault("PACKET_LOG_DIR", str(Path(ws) / "logs" / "poc2"))    # default is inside the build folder
    problems = verify_installation(ws)
    for p in problems:
        print(f"CONFIGURATION ERROR: {p}", flush=True)
    if problems:
        print("The platform was not started. Copy the software folder again from the verified release and run the self-check (SOP section 9).", flush=True)
        return CONFIG_INVALID
    if "--self-check" in sys.argv[1:]:
        return self_check()
    from run_web import main as web
    return web()


def guarded_main():
    try:
        return main()
    except Exception:                                      # double-clicked: the window would close with the reason
        import traceback
        traceback.print_exc()
        if sys.stdin and sys.stdin.isatty():
            input("The platform could not start. Press Enter to close this window.")
        return FAILED


if __name__ == "__main__":
    sys.exit(guarded_main())
