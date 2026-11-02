"""The bounded Augment & Train workflow: plan for this PC -> train -> validation + untouched TEST evaluation ->
qualification -> automatic approval / deployment / verification (policy) | diagnosis -> at most one evidence-based retry.

Training is replaced by a stand-in (no subprocess) and evaluation by a model that predicts the annotations (optionally
missing one class), so every branch runs in seconds. These are SIMULATED trainings - the real CPU training is covered
by the slow suite (tests/test_web_e2e.py A3/A4, tests/test_e2e_real.py m11).

Run:  python -m pytest tests/test_qualified_workflow.py -q
"""
import json
import os
from pathlib import Path

import pytest

from test_augment_train import _no_subprocess
from test_services import FakeCache, FakeModel
from test_split_grouping import _add
from vision_platform.services import training_plan as tplan
from vision_platform.services.augment import AugmentError


def _kit(p, tmp_path, name="Qualify kit", codes=("Q1", "Q2", "Q3"), sessions=14):
    pr = p.catalog.add_product(name)
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in codes]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    p.catalog.submit(pid, vid, 1)
    cls = [x["class_name"] for x in pts]
    for g in range(sessions):
        for k in range(2):
            _add(p, tmp_path, pid, vid, f"{pid}_{g}_{k}.png", cls, group=f"{pid}_s{g}")
    p.augment.set_settings(pid, vid, {"min_original_images": 10, "target_variants": 10, "multiplier": 1,
                                      "packet_crops": False}, "small test product")
    return pid, vid, cls


@pytest.fixture
def wf(platform, tmp_path, monkeypatch):
    p = platform
    _no_subprocess(monkeypatch, p)
    monkeypatch.setattr(tplan, "hardware", lambda: {"logical_cores": 16, "physical_cores": 10, "ram_total_gb": 16.0,
                                                    "ram_available_gb": 6.0, "cuda": False, "torch": "2.x+cpu"})
    kit = _kit(p, tmp_path)
    fake = FakeModel(p)
    p.evaluation.models = FakeCache(fake)
    p.inspection.models = FakeCache(fake)
    return p, kit, fake, tmp_path


def _complete(p, r, tmp_path, name="cand", curve=None):
    """The training job finishes: a candidate is registered (lineage: this version) and the job completes."""
    j = p.training.get_job(r["job_id"])
    w = tmp_path / f"{name}_{j['id']}.pt"
    w.write_bytes(name.encode() * 40)
    m = p.models.register(w, name, {"type": "trained", "dataset_version": r["dataset_version"],
                                    "training_job_id": j["id"]}, classes=j["classes"],
                          training_image_sha1=json.loads((p.training.job_dir(j["id"]) / "training_images.json").read_text()),
                          lineage={"dataset_version": r["dataset_version"], "training_job_id": j["id"],
                                   "base_model_id": (j["base"] or {}).get("model_id")})
    if curve:                                                  # validation curve of this job (results.csv)
        run = p.training.job_dir(j["id"]) / "run" / "train"                   # where Ultralytics writes it
        run.mkdir(parents=True, exist_ok=True)
        rows = ["epoch,metrics/mAP50(B),metrics/mAP50-95(B)"] + [f"{i + 1},{v},{v * 0.6}" for i, v in enumerate(curve)]
        (run / "results.csv").write_text("\n".join(rows), encoding="utf-8")
    j.update(status="completed", result_model_id=m["id"], finished_at="2026-10-23T12:00:00")
    from vision_platform.storage import write_json
    write_json(p.training.job_dir(j["id"]) / "job.json", j)
    return m


CONVERGED = [round(0.5 + 0.02 * i, 3) for i in range(15)] + [0.78] * 25      # plateau after ~15 of 40 epochs
RISING = [round(0.1 + 0.02 * i, 3) for i in range(40)]                         # still improving at epoch 40


def _go(p, rid):
    """advance() with the finishing step run synchronously (the server runs it in its evaluation lane)."""
    return p.augment_runs.advance(rid, lambda r: p.augment_runs.finish(r["id"]))


def _start(p, pid, vid, **kw):
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, kw.pop("params", None), **kw)
    return p.augment_runs.run(r["id"])


# ---------------------------------------------------------------- the plan for this PC
def test_plan_spends_the_budget_on_epochs_and_detects_cpu(platform, monkeypatch):
    p = platform
    monkeypatch.setattr(tplan, "hardware", lambda: {"logical_cores": 16, "physical_cores": 10, "ram_total_gb": 15.6,
                                                    "ram_available_gb": 5.0, "cuda": False, "torch": "2.7.1+cpu"})
    pl = tplan.plan(p.cfg, p.training, p.models, 290, 47, 750, budget_min=180)
    pp = pl["params"]
    assert pp["device"] == "cpu" and pp["threads"] == 6 and pp["workers"] == 0 and pp["cache"] is False
    assert pp["batch"] == 8                                       # 8 + 2 GB reserve fits 5 GB free
    per_epoch = tplan.FALLBACK_S_PER_IMG * (290 + 47)
    assert pp["epochs"] == int(180 * 60 // per_epoch) and pl["augment_target"] == 0   # epochs first, no copies
    assert pp["patience"] == max(20, round(0.3 * pp["epochs"]))
    assert pl["eta_min"][0] <= 180 * 1.05 and any("no GPU" in x for x in pl["reasons"])
    big = tplan.plan(p.cfg, p.training, p.models, 60, 15, 750, budget_min=180)
    assert big["params"]["epochs"] == 100 and big["augment_target"] == 0                # no copies unless chosen
    own = tplan.plan(p.cfg, p.training, p.models, 290, 47, 750, overrides={"epochs": 12, "batch": 2})
    assert own["params"]["epochs"] == 12 and own["params"]["batch"] == 2 and set(own["overrides"]) == {"epochs", "batch"}
    monkeypatch.setattr(tplan, "hardware", lambda: {"logical_cores": 16, "physical_cores": 10, "ram_total_gb": 32.0,
                                                    "ram_available_gb": 20.0, "cuda": True, "torch": "2.x+cu"})
    assert tplan.plan(p.cfg, p.training, p.models, 290, 47, 750)["params"]["device"] == "cuda:0"


def test_the_adapter_records_what_ultralytics_actually_used(tmp_path):
    from vision_platform.adapters.ultralytics_yolo import UltralyticsDetect
    calls, got = {}, {}

    class Args:
        epochs, imgsz, batch, patience, workers, cache, optimizer = 3, 320, 4, 2, 0, False, "auto"
        mosaic, close_mosaic, fliplr, flipud, degrees, translate, scale, hsv_h, hsv_s, hsv_v = (1.0, 10, 0.5, 0.0, 0.0,
                                                                                               0.1, 0.5, 0.015, 0.7, 0.4)

    class Trainer:
        args, device, start_epoch, best_fitness, best_epoch, stop = Args(), "cpu", 0, 0.5, 1, False
        train_loader = type("L", (), {"dataset": [1, 2, 3]})()
        metrics = {"metrics/mAP50(B)": 0.5}
        epoch = 0

    class FakeYOLO:
        def __init__(self):
            self.cb = {}

        def add_callback(self, k, f):
            self.cb[k] = f

        def train(self, **kw):
            calls.update(kw)
            t = Trainer()
            self.cb["on_train_start"](t)
            for e in range(3):
                t.epoch = e
                self.cb["on_fit_epoch_end"](t)
    progress = []
    job = {"params": {"epochs": 3, "imgsz": 320, "batch": 4, "patience": 2, "threads": 2, "device": "cpu",
                      "workers": 0, "cache": False}}
    import torch
    before = torch.get_num_threads()
    try:
        UltralyticsDetect()._run(job, tmp_path, {"progress": lambda **k: progress.append(k), "log": lambda m: None,
                                                 "cancelled": lambda: False, "actual": got.update}, FakeYOLO(), "data.yaml")
    finally:
        torch.set_num_threads(before)
    assert got["torch_threads"] == 2                      # the job's value is applied AFTER Ultralytics' own setup
    assert calls["device"] == "cpu" and calls["patience"] == 2 and calls["workers"] == 0
    assert got["device"] == "cpu" and got["torch_threads"] >= 1 and got["train_images"] == 3
    last = [x for x in progress if x.get("epoch")][-1]
    assert last["epoch"] == 3 and "eta_s" in last and "epoch_s" in last


# ---------------------------------------------------------------- qualified -> approved + deployed + verified
def test_a_qualified_model_is_approved_deployed_and_verified(wf):
    p, (pid, vid, cls), fake, tmp = wf
    r = _start(p, pid, vid)
    assert r["stages"]["train"]["status"] == "running" and r["plan"]["params"]["device"] == "cpu"
    job = p.training.get_job(r["job_id"])
    assert job["params"]["epochs"] == r["plan"]["params"]["epochs"] and job["plan"]["reasons"]   # shown = used
    m = _complete(p, r, tmp)
    r = _go(p, r["id"])
    assert r["status"] == "done", r.get("outcome")
    st = r["stages"]
    assert st["evaluate"]["status"] == st["test"]["status"] == "done" and r["qualification"]["qualified"]
    assert p.evaluation.get(st["test"]["evaluation_id"])["scope"]["splits"] == ["test"]
    assert p.models.get_model(m["id"])["status"] == "approved"
    assert p.models.get_model(m["id"])["qualification"]["qualified"]
    assert st["deploy"]["status"] == "done" and st["deploy"]["verified"]["ok"]
    assert st["deploy"]["verified"]["inference"]["detections"] is not None
    a = p.catalog.get_variant(pid, vid)[1]["inspection_assignment"]
    assert a["model_id"] == m["id"]
    dec = [d["action"] for d in p.models.get_model(m["id"])["decisions"]]
    assert dec[:2] == ["approve", "deploy"] and "automatic" in p.models.get_model(m["id"])["decisions"][0]["reason"]


def test_not_qualified_is_never_deployed_and_the_previous_model_stays(wf):
    p, (pid, vid, cls), fake, tmp = wf
    r1 = _start(p, pid, vid)
    good = _complete(p, r1, tmp, "good")
    assert _go(p, r1["id"])["status"] == "done"
    for k in range(2):                                          # a NEW recording session -> a new training is due
        _add(p, tmp, pid, vid, f"new_{k}.png", cls, group="new session")
    fake.drop = cls[1]                                          # the new model never finds this class
    r2 = _start(p, pid, vid)
    assert r2["stages"]["train"]["status"] == "running", r2["stages"]
    _complete(p, r2, tmp, "weak", curve=CONVERGED)
    n_jobs = len(p.training.list_jobs())
    r2 = _go(p, r2["id"])
    assert r2["status"] == "not_qualified" and not r2["qualification"]["qualified"]
    assert cls[1] in r2["qualification"]["failing_classes"]
    assert r2["stages"]["deploy"]["status"] == "skipped" and "previous deployment stays" in r2["stages"]["deploy"]["message"]
    assert p.catalog.get_variant(pid, vid)[1]["inspection_assignment"]["model_id"] == good["id"]
    assert r2["diagnosis"]["retry"] is None and "annotations" in r2["diagnosis"]["recommendation"]
    assert len(p.training.list_jobs()) == n_jobs                                       # no retry storm
    assert p.models.get_model(r2["model_id"])["status"] == "candidate"


def test_one_bounded_retry_only_when_training_was_still_improving(wf):
    p, (pid, vid, cls), fake, tmp = wf
    fake.drop = cls[0]
    r = _start(p, pid, vid)
    first = _complete(p, r, tmp, "first", curve=RISING)
    r = _go(p, r["id"])
    assert r["status"] == "running" and len(r["attempts"]) == 2
    assert "still improving" in r["attempts"][1]["reason"]
    job2 = p.training.get_job(r["job_id"])
    assert job2["base"]["type"] == "continue" and job2["base"]["model_id"] == first["id"]
    assert job2["params"]["epochs"] >= 20
    _complete(p, r, tmp, "second", curve=RISING)
    n = len(p.training.list_jobs())
    r = _go(p, r["id"])
    assert r["status"] == "not_qualified" and len(p.training.list_jobs()) == n          # budget (2) used: stop
    assert "retry budget" in r["outcome"]


def test_unchanged_data_is_not_retrained_and_a_qualified_model_is_reused(wf):
    p, (pid, vid, cls), fake, tmp = wf
    fake.drop = cls[2]
    r1 = _start(p, pid, vid)
    _complete(p, r1, tmp, "weak", curve=CONVERGED)
    assert _go(p, r1["id"])["status"] == "not_qualified"
    n = len(p.training.list_jobs())
    r2 = _start(p, pid, vid)                                   # same images, labels, splits and settings
    assert r2["status"] == "unchanged" and "not trained" in r2["outcome"] and len(p.training.list_jobs()) == n
    r3 = _start(p, pid, vid, force=True)                       # the operator insists: allowed, recorded
    assert r3["stages"]["train"]["status"] == "running" and r3["force"]
    fake.drop = None
    good = _complete(p, r3, tmp, "good")
    assert _go(p, r3["id"])["status"] == "done"
    n = len(p.training.list_jobs())
    r4 = _start(p, pid, vid)
    assert r4["status"] in ("reused", "done") and r4["model_id"] == good["id"] and len(p.training.list_jobs()) == n


# ---------------------------------------------------------------- deployment safety
def test_a_model_that_fails_verification_never_replaces_the_working_one(wf, monkeypatch):
    p, (pid, vid, cls), fake, tmp = wf
    r1 = _start(p, pid, vid)
    good = _complete(p, r1, tmp, "good")
    assert _go(p, r1["id"])["status"] == "done"
    # post-deployment check fails (e.g. the engine resolves another model) -> rolled back to the working model
    p.augment_runs._previous_same_data = lambda r, key: None    # a new training on purpose
    r2 = _start(p, pid, vid)
    new = _complete(p, r2, tmp, "new")
    real = p.inspection.task_status
    monkeypatch.setattr(p.inspection, "task_status", lambda a, b, sel=None: {**real(a, b, sel), "model": {"id": "other"}}
                        if sel is None else real(a, b, sel))
    r2 = _go(p, r2["id"])
    assert r2["status"] == "failed" and r2["stages"]["deploy"]["rolled_back_to"] == good["id"]
    assert p.catalog.get_variant(pid, vid)[1]["inspection_assignment"]["model_id"] == good["id"]
    monkeypatch.setattr(p.inspection, "task_status", real)
    # a model that does not load is stopped BEFORE anything is switched
    r3 = _start(p, pid, vid)
    bad = _complete(p, r3, tmp, "bad")

    class Broken(FakeCache):
        def get(self, mid):
            if mid == bad["id"]:
                raise RuntimeError("corrupt weights")
            return fake
    p.inspection.models = Broken(fake)
    r3 = _go(p, r3["id"])
    assert r3["status"] == "qualified" and "pre-deployment verification" in r3["stages"]["deploy"]["message"]
    assert "NOT deployed" in r3["outcome"]
    assert p.catalog.get_variant(pid, vid)[1]["inspection_assignment"]["model_id"] == good["id"]
    assert p.models.get_model(bad["id"])["status"] == "candidate"


def test_policy_off_or_live_inspection_running(wf):
    p, (pid, vid, cls), fake, tmp = wf
    p.qualification.set_policy(pid, vid, {"auto_deploy": False}, "this product is deployed by hand")
    r = _start(p, pid, vid)
    m = _complete(p, r, tmp)
    r = _go(p, r["id"])
    assert r["status"] == "done" and r["stages"]["deploy"]["status"] == "skipped"
    assert p.models.get_model(m["id"])["status"] == "approved"                         # auto_approve still on
    assert not (p.catalog.get_variant(pid, vid)[1].get("inspection_assignment") or {}).get("model_id")
    p.qualification.set_policy(pid, vid, {"auto_deploy": True}, "automatic again")
    p.augment_runs._previous_same_data = lambda r, key: None
    r = _start(p, pid, vid)
    m2 = _complete(p, r, tmp, "m2")
    p.training.live_inspection_active = lambda: True
    r = _go(p, r["id"])
    assert r["status"] == "running" and r["stages"]["deploy"]["status"] == "waiting"
    p.training.live_inspection_active = lambda: False
    r = _go(p, r["id"])
    assert r["status"] == "done" and p.catalog.get_variant(pid, vid)[1]["inspection_assignment"]["model_id"] == m2["id"]
    with pytest.raises(ValueError, match="never tolerated"):
        p.qualification.set_policy(pid, vid, {"max_false_pass": 1}, "no")


def test_no_duplicate_runs_and_the_finishing_step_starts_once(wf):
    p, (pid, vid, cls), fake, tmp = wf
    r = _start(p, pid, vid)
    with pytest.raises(AugmentError, match="already running"):
        p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__})
    _complete(p, r, tmp)
    started = []
    p.augment_runs.advance(r["id"], lambda x: started.append(x["id"]))
    p.augment_runs.advance(r["id"], lambda x: started.append(x["id"]))                 # the driver ticks again
    assert started == [r["id"]]


def test_an_interrupted_job_resumes_from_its_checkpoint(wf, monkeypatch):
    p, (pid, vid, cls), fake, tmp = wf
    from vision_platform.services.training import TrainingError
    r = _start(p, pid, vid)
    j = p.training.get_job(r["job_id"])
    from vision_platform.storage import write_json
    j.update(status="interrupted")
    write_json(p.training.job_dir(j["id"]) / "job.json", j)
    p.training._procs.pop(j["id"], None)
    with pytest.raises(TrainingError, match="no checkpoint"):
        p.training.resume(j["id"])
    w = p.training.job_dir(j["id"]) / "run" / "train" / "weights"
    w.mkdir(parents=True)
    (w / "last.pt").write_bytes(b"ckpt")
    j2 = p.training.resume(j["id"])
    assert j2["status"] == "running" and j2["resume_from"].endswith("last.pt") and j2["id"] == j["id"]


def test_policy_api_and_plan_api(wf):
    p, (pid, vid, cls), fake, tmp = wf
    from vision_platform.web import create_app
    c = create_app(p).test_client()
    c.environ_base["HTTP_X_VP_REQUEST"] = "1"
    pl = c.get(f"/api/augment/{pid}/{vid}/plan?budget_min=60").get_json()["data"]
    assert pl["params"]["device"] == "cpu" and pl["budget_min"] == 60 and pl["qualification"]["auto_deploy"] is True
    res = c.put(f"/api/qualification/{pid}/{vid}", json={"policy": {"max_attempts": 1}, "reason": "one attempt"})
    assert res.status_code == 200 and res.get_json()["data"]["max_attempts"] == 1
    assert c.put(f"/api/qualification/{pid}/{vid}", json={"policy": {"max_attempts": 1}}).status_code == 400


def test_a_run_stopped_far_too_early_by_patience_gets_one_continued_training(wf):
    p, (pid, vid, cls), fake, tmp = wf
    fake.drop = cls[0]
    r = _start(p, pid, vid, params={"patience": 5})              # e.g. an operator's too-short patience
    _complete(p, r, tmp, "early", curve=[0.3, 0.5, 0.6, 0.62, 0.6, 0.61, 0.6, 0.6, 0.59, 0.6])   # stopped at 10
    r = _go(p, r["id"])
    assert r["status"] == "running" and len(r["attempts"]) == 2 and "early stopping ended training" in r["attempts"][1]["reason"]
    j = p.training.get_job(r["job_id"])
    assert j["base"]["type"] == "continue" and j["params"]["patience"] >= 20 and j["params"]["epochs"] >= 20


def test_plan_reserves_memory_caps_batch_and_stops_when_nothing_fits(wf, monkeypatch):
    from vision_platform.services import training_plan
    p = wf[0]
    def plan_with(free):
        monkeypatch.setattr(training_plan, "hardware", lambda: {"logical_cores": 16, "physical_cores": 10,
                                                                "ram_total_gb": 15.6, "ram_available_gb": free,
                                                                "cuda": False, "torch": "2.7.1+cpu"})
        return training_plan.plan(p.cfg, p.training, p.models, 236, 51, 750, overrides={}, budget_min=180)
    assert plan_with(32.0)["params"]["batch"] == 8                      # capped: 16 was not faster, only fuller RAM
    assert plan_with(5.0)["params"]["batch"] == 8                       # 2.52 GB + 2 GB reserve fits
    assert plan_with(4.0)["params"]["batch"] == 4                       # 8 would leave < 2 GB
    low = plan_with(2.5)
    assert low["blockers"] and "not enough free memory" in low["blockers"][0]
    assert plan_with(32.0)["augment_target"] == 0                       # no offline variants unless chosen
