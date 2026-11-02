"""Shared resource preflight (services/resources.py), job termination records, failure classification, and the
operator-visible live warnings (resources, configuration changed mid-session, INCOMPLETE cycles).

Run:  python -m pytest tests/test_resources_operator.py -q
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

from vision_platform.services import resources as R

ROOT = Path(__file__).resolve().parent.parent
LOW = {"ram_available_gb": 0.6, "ram_total_gb": 16, "cpu_percent": 20, "cores": 8, "measured": True}
MID = {**LOW, "ram_available_gb": 2.0}
HIGH = {**LOW, "ram_available_gb": 12.0, "cpu_percent": 95}


def test_preflight_levels_reduced_configuration_and_concurrency(platform):
    cfg = platform.cfg
    b = R.preflight(cfg, "detector_training", {"batch": 8, "imgsz": 640}, snap=LOW)
    assert b["level"] == "blocker" and "needs about" in b["checks"][0]["message"] and b["reduced"] is None
    b = R.preflight(cfg, "detector_training", {"batch": 16, "imgsz": 640}, snap=MID)
    assert b["level"] == "blocker" and b["reduced"] and b["reduced"]["batch"] < 16        # a smaller batch fits
    w = R.preflight(cfg, "classifier_training", {"batch": 16, "imgsz": 224}, snap={**MID, "ram_available_gb": 1.6})
    assert w["level"] == "warning"
    h = R.preflight(cfg, "evaluation", None, snap=HIGH, other_training_running=True)
    assert h["level"] == "warning" and {c["check"] for c in h["checks"]} >= {"cpu", "concurrency"}
    assert R.estimate_gb(cfg, "detector_training", {"batch": 8, "imgsz": 320}) < R.estimate_gb(
        cfg, "detector_training", {"batch": 8, "imgsz": 640})


def test_failure_classification():
    assert R.classify_failure("TrainingError: memory: 0.4 GB RAM available, 16 logical CPU cores") == "resource"
    assert R.classify_failure("training process exited with code 3221225477") == "resource"
    assert R.classify_failure("TimeoutError: condition not met within 60s") == "timeout"
    assert R.classify_failure("live: FAIL ['MISSING: P5 x1'] {'ai_fps': 6.3, 'frames_processed': 139}",
                              min_ai_fps=10) == "resource"
    assert R.classify_failure("live: FAIL {'ai_fps': 19.1}", min_ai_fps=10) == "functional"
    assert R.classify_failure("AssertionError: assert 'FAIL' == 'PASS'") == "functional"


def test_training_preflight_uses_the_shared_check_and_jobs_record_termination(platform, monkeypatch):
    p = platform
    monkeypatch.setattr(R, "snapshot", lambda: LOW)
    from vision_platform.services import training as T
    d = p.training.dir / "train_x"
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"id": "train_x", "status": "running", "pid": 999999999,
                                            "name": "x", "created_at": "2026-01-01T00:00:00"}), encoding="utf-8")
    j = p.training.refresh("train_x")
    assert j["status"] == T.INTERRUPTED and j["termination"]["kind"] == "interrupted"


def test_training_preflight_memory_blocker(platform, tmp_path, monkeypatch):
    from test_evaluation_gates import _setup
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=4)
    monkeypatch.setattr(R, "snapshot", lambda: LOW)
    base = p.training.base_options("ultralytics_detect")[-1][1]
    checks, _ = p.training.preflight(v["version"], base)
    mem = next(c for c in checks if c["check"] == "memory")
    assert mem["level"] == "blocker" and "needs about" in mem["message"]


def test_live_warns_when_training_runs_and_reports_resources_and_config_changes(platform, tmp_path):
    from test_evaluation_gates import _setup
    from vision_platform.web.live import LiveHub
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=4, recipe=True)
    d = p.training.dir / "train_live"
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"id": "train_live", "status": "running", "pid": os.getpid(), "name": "x",
                                            "created_at": "2026-01-01T00:00:00"}), encoding="utf-8")
    st = p.inspection.task_status(pid, vid, {"revision": 1})
    assert any("training job is running" in w for w in st["warnings"])
    p.cfg.setdefault("resources", {})["live_during_training"] = "block"
    assert any("training job is running" in b for b in p.inspection.task_status(pid, vid, {"revision": 1})["blockers"])
    hub = LiveHub(p)
    assert hub._resource_warning({"stats": {"ai_fps": 2.0, "frames_processed": 50}}).startswith("The computer is too busy")
    assert hub._resource_warning({"stats": {"ai_fps": 20.0, "frames_processed": 50}}) is None
    live = SimpleNamespace(st={**st, "selection": st["selection"]}, fingerprint="something-else")
    assert hub._config_changed(live) is True


def test_operator_ui_shows_incomplete_and_warnings():
    js = (ROOT / "vision_platform/web/static/js/inspection.js").read_text(encoding="utf-8")
    assert '"INCOMPLETE"' in js and "renderLiveWarnings" in js and "resource_warning" in js and "config_changed" in js
    assert "this is not a PASS" in js
    html = (ROOT / "vision_platform/web/templates/evaluation.html").read_text(encoding="utf-8")
    assert 'id="cyc-panel"' in html and 'id="cycles"' in html
