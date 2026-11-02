"""Background tasks for long operations (imports, evaluation, readiness, bootstrap, backup, benchmark, live start).

The browser starts a task, gets its id, and polls GET /api/tasks/<id>. Tasks survive page reloads (they live in the
server process); GET /api/tasks?active=1 lets any page re-attach. Training itself is NOT a task: it already runs as
its own process (services/training.py) and is followed through /api/training/jobs.

Conflicts: tasks with the same `lane` run one at a time (e.g. two dataset imports, or an import and a split). A
second request for a busy lane is refused with HTTP 409 instead of queuing silently.
"""
import inspect
import logging
import threading
import time
import traceback
import uuid
from collections import OrderedDict

log = logging.getLogger("vision_platform.web")

LANES = {"import": "dataset", "split": "dataset", "version": "dataset", "bootstrap": "dataset",
         "readiness": "readiness", "evidence": "readiness", "evaluation": "evaluation", "backup": "backup",
         "restore": "backup", "benchmark": "benchmark", "live_open": "live", "model_import": "registry",
         "specialist_import": "registry", "training_cancel": "training", "p2p3_report": "reports",
         "specialist_check": "evaluation", "verification_crops": "dataset", "verification_calibrate": "evaluation",
         "verification_compare": "evaluation", "cycle_evaluation": "evaluation"}


class TaskBusy(RuntimeError):
    pass


class Task:
    def __init__(self, kind, label):
        self.id = uuid.uuid4().hex[:16]
        self.kind, self.label = kind, label
        self.status = "running"
        self.progress = [0, 0]
        self.message = ""
        self.result = None
        self.error = None
        self.cancel_requested = False
        self.started = time.time()
        self.finished = None

    def to_dict(self):
        return {"id": self.id, "kind": self.kind, "label": self.label, "status": self.status,
                "progress": {"done": self.progress[0], "total": self.progress[1]}, "message": self.message,
                "result": self.result, "error": self.error, "cancellable": self.status == "running",
                "cancel_requested": self.cancel_requested, "started": self.started, "finished": self.finished,
                "seconds": round((self.finished or time.time()) - self.started, 1)}


class TaskManager:
    def __init__(self, keep=200):
        self._tasks = OrderedDict()
        self._lock = threading.Lock()
        self.keep = keep

    def busy_lane(self, lane):
        return any(t.status == "running" and LANES.get(t.kind, t.kind) == lane for t in self._tasks.values())

    def start(self, kind, label, fn, *args, summarize=None, **kwargs):
        """fn(*args, **kwargs) on a thread; progress / cancel callbacks are injected when fn accepts them."""
        lane = LANES.get(kind, kind)
        with self._lock:
            if self.busy_lane(lane):
                running = next(t for t in self._tasks.values() if t.status == "running" and LANES.get(t.kind, t.kind) == lane)
                raise TaskBusy(f"'{running.label}' is still running - wait for it or cancel it")
            t = Task(kind, label)
            self._tasks[t.id] = t
            while len(self._tasks) > self.keep:
                oldest = next(iter(self._tasks))
                if self._tasks[oldest].status == "running":
                    break
                self._tasks.pop(oldest)
        params = inspect.signature(fn).parameters
        if "progress" in params:
            kwargs["progress"] = lambda i, n, msg=None: self._progress(t, i, n, msg)
        if "cancel" in params:
            kwargs["cancel"] = lambda: t.cancel_requested

        def run():
            try:
                res = fn(*args, **kwargs)
                t.result = summarize(res) if summarize else res
                t.status = "cancelled" if t.cancel_requested and isinstance(res, dict) and res.get("cancelled") else "done"
            except Exception as e:                           # reported to the page, never swallowed
                t.error = str(e) or repr(e)
                t.status = "cancelled" if t.cancel_requested else "failed"
                if t.status == "failed":
                    log.error("task %s (%s) failed: %s\n%s", t.id, t.label, t.error, traceback.format_exc())
            finally:
                t.finished = time.time()
        threading.Thread(target=run, name=f"task-{kind}", daemon=True).start()
        log.info("task %s started: %s", t.id, label)
        return t

    @staticmethod
    def _progress(t, i, n, msg=None):
        t.progress = [int(i), int(n)]
        if msg:
            t.message = str(msg)

    def get(self, tid):
        return self._tasks.get(tid)

    def list(self, active_only=False, kind=None):
        out = [t for t in reversed(self._tasks.values()) if (not active_only or t.status == "running")
               and (kind is None or t.kind == kind)]
        return [t.to_dict() for t in out]

    def cancel(self, tid):
        t = self._tasks.get(tid)
        if t is None:
            return None
        if t.status == "running":
            t.cancel_requested = True
        return t

    def wait_all(self, timeout=5.0):
        end = time.time() + timeout
        for t in list(self._tasks.values()):
            t.cancel_requested = True
        while time.time() < end and any(t.status == "running" for t in self._tasks.values()):
            time.sleep(0.1)
