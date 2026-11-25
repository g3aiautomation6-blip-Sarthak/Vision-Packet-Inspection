"""Flask web UI + REST API for the Industrial Vision Platform (replaces the PySide6 desktop UI).

    python run_platform.py            -> http://127.0.0.1:7880

Security model (local, single PC, no accounts):
  * the server binds to 127.0.0.1 only; requests whose Host is not localhost are refused (DNS-rebinding guard);
  * every state-changing /api request must carry the header  X-VP-Request: 1  - browsers cannot add a custom header
    to a cross-site request without a CORS preflight, and CORS is not enabled, so other web pages cannot drive the API;
  * uploads go to a staging folder under the workspace with sanitised relative names and per-purpose type lists;
    no endpoint accepts a server file path; files are served only by record id;
  * request size is limited (MAX_CONTENT_LENGTH);
  * inside the Quality Inspection Platform every request must also carry the portal's sign-in gate token
    (platform_gate.py at the platform root): the utility cannot be used without the portal's Admin login.
"""
import logging
import sys
import threading
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, request

from .util import ApiError, NumpyJSON, clean_stale_uploads, jsonify

LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
log = logging.getLogger("vision_platform.web")


def _platform_gate():
    """The platform's gate module (platform_gate.py beside the portal), or None when this utility runs on its own."""
    try:
        import platform_gate
        return platform_gate
    except ImportError:
        root = Path(__file__).resolve().parents[3]          # <platform>/Vision-Packet-Inspection/vision_platform/web
        if (root / "platform_gate.py").is_file():
            sys.path.append(str(root))
            import platform_gate
            return platform_gate
    return None


class RingHandler(logging.Handler):
    """Last N log records for the Logs page (application errors / warnings / task events)."""

    def __init__(self, n=500):
        super().__init__(logging.INFO)
        self.records = deque(maxlen=n)

    def emit(self, record):
        self.records.append({"at": datetime.fromtimestamp(record.created).isoformat(timespec="seconds"),
                             "level": record.levelname, "logger": record.name, "message": record.getMessage()[:4000]})


def _setup_logging(ws_root):
    ring = RingHandler()
    d = Path(ws_root) / "logs"
    d.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(d / f"web_{datetime.now():%Y-%m-%d}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    fh.setLevel(logging.INFO)
    root = logging.getLogger("vision_platform")
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        if isinstance(h, (RingHandler, logging.FileHandler)):
            root.removeHandler(h)
    root.addHandler(ring)
    root.addHandler(fh)
    return ring


def _service_error_status(e):
    from ..services.catalog import CatalogError
    from ..services.datasets import AnnotationConflict, DatasetError, SplitConfirmRequired
    from ..services.evaluation import EvaluationError
    from ..services.inference import InferenceError
    from ..services.inspection import InspectionUnavailable, RecordWriteError
    from ..services.live_engine import EngineBuildError
    from ..services.models import ModelError
    from ..services.cleanup import CleanupError
    from ..services.taxonomy import TaxonomyError
    from ..services.training import TrainingError
    from ..settings import SettingsError
    from .live import CameraBusy
    from ..services.deletion import DeletionError
    from ..services.purge import PurgeError
    from .tasks import TaskBusy
    from ..services.verification import VerificationError
    from ..services.cycles import CycleError
    table = [(VerificationError, 400, "rejected"), (CycleError, 400, "rejected"), (AnnotationConflict, 409, "conflict"), (SplitConfirmRequired, 409, "confirm_required"),
             (TaskBusy, 409, "busy"), (CameraBusy, 409, "camera_busy"),
             (InspectionUnavailable, 409, "unavailable"), (EngineBuildError, 409, "unavailable"),
             (RecordWriteError, 507, "storage_error"), (InferenceError, 422, "inference_error"),
             (CatalogError, 400, "rejected"), (DatasetError, 400, "rejected"), (ModelError, 400, "rejected"),
             (TrainingError, 400, "rejected"), (EvaluationError, 400, "rejected"), (SettingsError, 400, "invalid"),
             (TaxonomyError, 400, "rejected"), (CleanupError, 400, "rejected"), (DeletionError, 400, "rejected"), (PurgeError, 400, "rejected"),
             (FileNotFoundError, 404, "not_found")]
    for cls, status, code in table:
        if isinstance(e, cls):
            return status, code
    return None


def code_stamp():
    """{relative .py file: mtime} of the backend code - compared with the stamp taken at start-up to tell the user
    that a running server is still executing an older version of the code (a restart is needed)."""
    pkg = Path(__file__).resolve().parent.parent
    return {str(f.relative_to(pkg)).replace("\\", "/"): f.stat().st_mtime for f in pkg.rglob("*.py")}


def create_app(platform=None, testing=False):
    from ..core import Platform
    from . import build                                    # noqa: F401  (records the code fingerprint at start)
    from .live import LiveHub
    from .tasks import TaskManager
    here = Path(__file__).resolve().parent
    app = Flask("vision_platform_web", template_folder=str(here / "templates"), static_folder=str(here / "static"),
                static_url_path="/static")
    app.json = NumpyJSON(app)
    app.config.update(MAX_CONTENT_LENGTH=1024 * 2 ** 20, TESTING=testing, SEND_FILE_MAX_AGE_DEFAULT=0,
                      JSON_SORT_KEYS=False)
    p = platform or Platform()
    app.config["VP_PLATFORM"] = p
    app.config["VP_TASKS"] = TaskManager()
    app.config["VP_LIVE"] = LiveHub(p)
    app.config["VP_LOG"] = _setup_logging(p.ws.root)
    app.config["VP_LOCK"] = threading.Lock()
    app.config["VP_CODE_STAMP"] = code_stamp()
    with app.app_context():
        clean_stale_uploads()
    if not testing:
        try:
            from ..bootstrap import ensure_poc2_specialist, link_poc2_training_images
            for mid in link_poc2_training_images(p):
                logging.getLogger("vision_platform.web").info("attached POC2 training images to %s", mid)
            x = ensure_poc2_specialist(p)
            if x:
                logging.getLogger("vision_platform.web").info("registered the POC2 P2/P3 specialist %s (md5 %s) as baseline", x["id"],
                                          x["md5"])
        except Exception as e:                                  # engine missing: evaluation reports it explicitly
            logging.getLogger("vision_platform.web").warning("POC2 specialist not registered: %s", e)

    gate = _platform_gate()

    @app.before_request
    def guard():
        raw = request.host or ""
        host = raw[:raw.index("]") + 1] if raw.startswith("[") and "]" in raw else raw.split(":")[0]
        if host not in LOCAL_HOSTS:
            raise ApiError("this server only accepts local requests", status=403, code="forbidden")
        if gate is not None:                                   # platform sign-in (portal login) required
            allowed, status, reason = gate.check_request(request.host, request.cookies.get(gate.COOKIE_NAME, ""),
                                                         request.headers.get(gate.HEADER_NAME, ""))
            if not allowed:
                gate.audit_refusal("packet", request.path, status, reason)
                body, content_type = gate.denied_response_parts(status, reason, request.path)
                return Response(body, status=status, content_type=content_type)
        elif getattr(sys, "frozen", False):                    # packaged without the gate: never serve
            return Response("platform gate missing", status=503, content_type="text/plain")
        if request.path.startswith("/api/") and request.method not in ("GET", "HEAD", "OPTIONS"):
            if request.headers.get("X-VP-Request") != "1":
                raise ApiError("missing X-VP-Request header (cross-site requests are refused)", status=403,
                               code="csrf")
            origin = request.headers.get("Origin")
            if origin and origin.split("//", 1)[-1].rsplit(":", 1)[0] not in LOCAL_HOSTS:
                raise ApiError("cross-origin request refused", status=403, code="forbidden")

    @app.after_request
    def headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Content-Security-Policy",
                                "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
                                "connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
        return resp

    @app.errorhandler(ApiError)
    def api_error(e):
        return jsonify({"ok": False, "error": {"message": e.message, "code": e.code, "details": e.details}}), e.status

    @app.errorhandler(413)
    def too_large(_e):
        return jsonify({"ok": False, "error": {"message": "upload too large (limit 1 GB per request - send files in "
                                                          "smaller batches)", "code": "too_large"}}), 413

    @app.errorhandler(404)
    def not_found(e):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": {"message": f"no such endpoint: {request.path}",
                                                   "code": "not_found"}}), 404
        return e

    @app.errorhandler(Exception)
    def any_error(e):
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return jsonify({"ok": False, "error": {"message": e.description, "code": e.name.lower().replace(" ", "_")}}), e.code
        mapped = _service_error_status(e)
        if mapped:
            log.warning("%s %s -> %s: %s", request.method, request.path, mapped[0], e)
            return jsonify({"ok": False, "error": {"message": str(e) or repr(e), "code": mapped[1]}}), mapped[0]
        log.error("%s %s failed: %r\n%s", request.method, request.path, e, traceback.format_exc())
        return jsonify({"ok": False, "error": {"message": f"internal error: {e!r}", "code": "internal"}}), 500

    from .api_catalog import bp as catalog_bp
    from .api_data import bp as data_bp
    from .api_inspect import bp as inspect_bp
    from .api_models import bp as models_bp
    from .api_system import bp as system_bp
    from .api_verification import bp as verification_bp
    from .api_cycles import bp as cycles_bp
    from .api_engine import bp as engine_bp
    from .pages import bp as pages_bp
    for b in (system_bp, catalog_bp, data_bp, models_bp, inspect_bp, verification_bp, cycles_bp, engine_bp, pages_bp):
        app.register_blueprint(b)
    log.info("web app created (workspace %s)", p.ws.root)
    return app


def _preparer_alive(r):
    """Another process (e.g. a second platform server) is still preparing this run: never close it from here."""
    import os
    pid = (r.get("prepared_by") or {}).get("pid")
    if not pid or int(pid) == os.getpid():
        return False
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except Exception:
        return True                                          # unknown: leave the run alone (never close a live run)


def start_run_driver(app, interval=15.0):
    """Server-side progression of Augment & Train runs: a finished training is evaluated, qualified and (by policy)
    deployed even when no browser is open. One daemon thread; each step is idempotent (advance() starts the finishing
    step once; a busy evaluation lane is simply retried on the next tick)."""
    import logging
    import threading
    stop = threading.Event()
    app.config["VP_RUN_DRIVER_STOP"] = stop
    log = logging.getLogger("vision_platform.web")
    with app.app_context():                                   # a step interrupted by a restart runs again
        p = app.config["VP_PLATFORM"]
        for r in p.augment_runs.list():
            if r["status"] == "running" and not r.get("job_id") and not _preparer_alive(r):
                # interrupted while PREPARING (validate / split / version / augment run in a server task that died with
                # the server): nothing was trained - closed with the reason, so it never blocks the product forever
                at = next((k for k in ("validate", "split", "version", "augment", "train")
                           if r["stages"][k]["status"] != "done"), "validate")
                p.augment_runs._finish(r, "failed", f"interrupted before training started (server stopped during "
                                                    f"'{at}') - nothing was trained; start the run again")
                continue
            if r["status"] == "running" and any(r["stages"][k]["status"] == "running" for k in ("evaluate", "test",
                                                                                              "qualify")):
                for k in ("evaluate", "test", "qualify"):
                    r["stages"][k] = {"status": "pending"}
                p.augment_runs._save(r)

    def loop():
        from .api_models import _advance
        while not stop.wait(interval):
            try:
                with app.app_context():
                    p = app.config["VP_PLATFORM"]
                    for r in p.augment_runs.list():
                        if r["status"] == "running" and r["stages"]["validate"]["status"] != "pending":
                            _advance(p, r["id"], tasks=app.config["VP_TASKS"])
            except Exception as e:                               # never kills the server; logged and retried
                log.warning("run driver: %s", e)
    t = threading.Thread(target=loop, name="augment-run-driver", daemon=True)
    t.start()
    return t


def shutdown(app):
    """Clean shutdown: stop live / camera, ask background tasks to stop, cancel nothing on disk."""
    if app.config.get("VP_RUN_DRIVER_STOP"):
        app.config["VP_RUN_DRIVER_STOP"].set()
    try:
        app.config["VP_LIVE"].close()
    except Exception:
        pass
    app.config["VP_TASKS"].wait_all(timeout=5)
