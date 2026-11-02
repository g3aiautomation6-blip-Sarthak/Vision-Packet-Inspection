"""Model Check (evaluation) is informational; Model Registry approval is the user's click; candidate models can be
tested live without touching production.

  * precision_recall_balance_v1 is unchanged; the saved report, the API, the summary and the registry agree;
  * approval is immediate - it never depends on a Model Check result (GOOD / NEEDS ATTENTION / INSUFFICIENT DATA)
    and never deploys;
  * configuration / data errors and metric problems have distinct Model Check results;
  * a CANDIDATE TEST is explicit, labelled, recorded apart from production records, compatibility-checked, and
    leaves deployment / approval / the variant's assignment unchanged; nothing of it survives a restart.

Run:  python -m pytest tests/test_approval_alignment.py -q
"""
import json

import pytest

from test_evaluation_gates import BOTH, Model, _model, _run, _setup
from test_services import FakeCache
from test_web_api import H, j, post, web  # noqa: F401  (fixture)
from vision_platform import acceptance_rules as AR
from vision_platform.services.models import ModelError

PROFILE = "precision_recall_balance_v1"


def _fail_model(p, tmp_path, sha, ev, name="m"):
    """Misses PK_B on 10 of 40 evaluation images: PK_B precision 100 % vs recall 75 % -> FAIL (25 points)."""
    miss = set(ev[:10])
    p.evaluation.models = FakeCache(Model(p, lambda mm, ps: [x for x in ps if not (mm["id"] in miss and
                                                                                  x["class_name"] == "PK_B")]))
    return _model(p, tmp_path, sha, name)


def _approve(p, m, ev):
    return p.models.approve(m["id"], "reason", ev)


# ---------------------------------------------------------------- 1. rule unchanged
def test_rule_and_config_unchanged():
    assert AR.PROFILE == PROFILE and AR.MAX_DIFFERENCE_PP == 10.0
    assert AR.balance(0.40, 0.35)[0] == "pass" and AR.balance(0.60, 0.50)[0] == "pass"
    assert AR.balance(0.5001, 0.40)[0] == "fail" and AR.balance(None, 0.5)[0] == "not_evaluated"


# ---------------------------------------------------------------- 2. one saved result everywhere
def test_report_api_summary_and_registry_agree(web, tmp_path):
    app, c, p = web
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    m = _fail_model(p, tmp_path, sha, ev)
    rep = _run(p, m, v)
    a = rep["acceptance"]
    assert a["status"] == "FAIL" and a["acceptance_profile"] == PROFILE and a["rules_version"] == 3
    reg = p.models.get_model(m["id"])["evaluations"][-1]
    assert (reg["id"], reg["status"], reg["passed"], reg["acceptance_profile"]) == (rep["id"], "FAIL", False, PROFILE)
    assert p.models.get_model(m["id"])["status"] == "candidate"           # a Model Check never changes the status
    api = j(c.get(f"/api/models/{m['id']}"))["data"]["evaluation_reports"][0]
    assert (api["stored_status"], api["acceptance_profile"], api["passed"]) == ("FAIL", PROFILE, False)
    full = j(c.get(f"/api/evaluations/{rep['id']}"))["data"]
    # the Model Check result is what the page, the API and the registry show (P-R gap > 10 points -> NEEDS ATTENTION)
    assert full["simple"]["status"] == "WARNING" and full["simple"]["check"] == "NEEDS ATTENTION"
    assert full["operator"]["headline"].startswith("NEEDS ATTENTION")
    assert "informational" in full["operator"]["approval"]
    el = p.policy.eligibility(m["id"])
    assert api["simple_status"] == "WARNING" and el["state"] == "CANDIDATE" and el["eligible"]
    assert el["evidence"]["check"] == "NEEDS ATTENTION"
    audit = [json.loads(x) for x in (p.ws.root / "audit" / "audit_log.jsonl").read_text(encoding="utf-8").splitlines()]
    run = [x for x in audit if x["action"] == "evaluation.run" and x["entity"] == rep["id"]][0]
    assert run["status"] == "FAIL" and run["profile"] == PROFILE


# ---------------------------------------------------------------- 3. approval is immediate
def test_approve_is_immediate_whatever_the_model_check_says(web, tmp_path):
    app, c, p = web
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    p.evaluation.models = FakeCache(Model(p))
    never = _model(p, tmp_path, sha, "never")                           # no Model Check at all
    r = post(c, f"/api/models/{never['id']}/approve", {})
    assert r.status_code == 200 and j(r)["data"]["status"] == "approved"
    assert j(r)["data"]["decisions"][-1]["model_check_id"] is None
    m = _fail_model(p, tmp_path, sha, ev)
    rep = _run(p, m, v)                                                 # NEEDS ATTENTION
    r = post(c, f"/api/models/{m['id']}/approve", {})
    d = j(r)["data"]["decisions"][-1]
    assert r.status_code == 200 and d["model_check_id"] == rep["id"] and d["model_check_status"] == "WARNING"
    p.evaluation.models = FakeCache(Model(p))
    foreign = _model(p, tmp_path, sha, "foreign", classes=("OTHER_1", "OTHER_2"))
    assert _run(p, foreign, v)["simple"]["check"] == "INSUFFICIENT DATA"
    assert _approve(p, foreign, None)["status"] == "approved"           # the check never blocks approval
    assert p.models.deployed_ids() == {} and not p.policy.deployed_to(m["id"])   # approval never deploys
    with pytest.raises(ModelError, match="only candidates"):
        _approve(p, m, None)                                            # already approved


# ---------------------------------------------------------------- 4. distinct Model Check results
def test_configuration_error_and_metric_problems_are_distinct(platform, tmp_path):
    from vision_platform.services.eval_summary import summarize
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    p.evaluation.models = FakeCache(Model(p))
    foreign = _model(p, tmp_path, sha, "foreign", classes=("OTHER_1", "OTHER_2"))
    inv = _run(p, foreign, v)
    assert inv["acceptance"]["status"] == "NOT_EVALUATED" and summarize(p, inv)["headline"].startswith("INSUFFICIENT DATA")
    failing = _fail_model(p, tmp_path, sha, ev, "f")
    fr = _run(p, failing, v)
    assert summarize(p, fr)["headline"].startswith("NEEDS ATTENTION")


# ---------------------------------------------------------------- 5. history unchanged
def test_historical_reports_unchanged_by_approval(platform, tmp_path):
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    m = _fail_model(p, tmp_path, sha, ev)
    rep = _run(p, m, v)
    f = p.evaluation.dir / f"{rep['id']}.json"
    raw = f.read_bytes()
    _approve(p, m, rep)
    assert f.read_bytes() == raw


# ---------------------------------------------------------------- 6/7/8. candidate test
def _ready_product(p, tmp_path):
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, recipe=True)
    p.evaluation.models = FakeCache(Model(p))
    m = _model(p, tmp_path, sha)
    return pid, vid, m


def test_candidate_test_is_explicit_labelled_compatible_and_recorded_apart(web, tmp_path):
    app, c, p = web
    pid, vid, m = _ready_product(p, tmp_path)
    reg_before = json.dumps(p.models.registry(), sort_keys=True)
    sel = {"source": "candidate_test", "model_id": m["id"], "revision": 1}
    st = p.inspection.task_status(pid, vid, sel)
    assert st["candidate_test"] and st["live_ready"], st["live_blockers"]
    # without an ACTIVE packet list a candidate test uses the newest SUBMITTED one (labelled), never a draft
    auto = p.inspection.task_status(pid, vid, {k: v for k, v in sel.items() if k != "revision"})
    assert auto["live_ready"] and auto["revision"]["revision"] == 1 and any("not ACTIVE" in x for x in auto["demonstration_reasons"])
    assert not p.inspection.task_status(pid, vid, {"source": "production"})["live_ready"]   # production unchanged
    assert st["demonstration_reasons"][0].startswith("CANDIDATE TEST")
    # the production resolution is untouched: still no deployed model / no assignment
    assert not p.inspection.resolve(pid, vid)["ready"]
    # an incompatible product is refused (compatibility is never bypassed)
    other = p.catalog.add_product("Other")
    opid, ovid = other["id"], other["variants"][0]["id"]
    xpt = p.catalog.create_product_packet_type(opid, "ZZ")
    p.catalog.create_revision(opid, ovid, [{"packet_type_id": xpt["id"]}])
    p.catalog.submit(opid, ovid, 1)
    sto = p.inspection.task_status(opid, ovid, {**sel, "revision": 1})
    assert not sto["live_ready"] and any("not compatible" in b for b in sto["live_blockers"])
    tg = {t["product_id"]: t for t in j(c.get(f"/api/models/{m['id']}/test-targets"))["data"]}
    assert tg[pid]["compatible"] and not tg[opid]["compatible"]
    r = j(c.get(f"/api/inspection/candidate-test?product_id={opid}&variant_id={ovid}&model_id={m['id']}&revision=1"))
    assert not r["data"]["ready"]
    # a rejected model cannot be tested; a candidate test can never be the resolved (auto) configuration
    rej = _model(p, tmp_path, [], "rejected-one")
    p.models.reject(rej["id"], "bad")
    assert any("REJECTED" in b for b in p.inspection.task_status(pid, vid, {**sel, "model_id": rej["id"]})["live_blockers"])
    r = post(c, "/api/live/open", {"product_id": pid, "variant_id": vid, "mode": "candidate_test",
                                   "model_id": m["id"], "configuration": "auto"})
    assert r.status_code == 400
    # records: a candidate cycle goes to its own file, never into the production record file
    v = {"result": "PASS", "reasons": [], "expected": {"PK_A": 1}, "detected": {"PK_A": 1}, "missing": {},
         "duplicates": {}, "unexpected": {}}
    p.inspection.append_record("live", st, v, "camera", 12.0)
    prod = list((p.ws.root / "records").glob("*/inspection_records*.csv"))
    cand = list((p.ws.root / "records" / "candidate_tests").rglob("candidate_test_records.csv"))
    assert not prod and len(cand) == 1 and "CANDIDATE TEST" in cand[0].read_text(encoding="utf-8-sig")
    assert json.dumps(p.models.registry(), sort_keys=True) == reg_before                 # nothing deployed / changed
    assert p.catalog.get_variant(pid, vid)[1].get("inspection_assignment") is None
    assert p.models.get_model(m["id"])["status"] == "candidate"


def test_candidate_trace_logs_frames_errors_and_stops(platform, tmp_path):
    from types import SimpleNamespace

    from vision_platform.services.inspection import CandidateTrace
    st = {"product": {"id": "p"}, "variant": {"id": "v"}, "model": {"id": "m", "version": 8, "md5": "x", "status": "candidate"},
          "revision": {"revision": 1, "status": "pending_verification"}}
    calls = {"n": 0}

    def process(frame, t):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("boom")
        return [SimpleNamespace(class_name="P1", conf=0.8, state="RAW", box=(1, 2, 3, 4))]
    pipe = SimpleNamespace(process=process, cycle=SimpleNamespace(state="IDLE"), last_frame_stats={"total_ms": 40.0})
    tr = CandidateTrace(tmp_path, st, every_s=0)
    tr.wrap(pipe)
    out = pipe.process(None, 0.0)
    assert out[0].class_name == "P1"                                     # predictions unchanged by the trace
    pipe.process(None, 0.1)
    with pytest.raises(RuntimeError):
        pipe.process(None, 0.2)
    tr.cycle({"result": "UNCERTAIN", "reasons": ["UNCERTAIN: P2"], "uncertain": {"P2": 1}})
    tr.close()
    rows = [json.loads(x) for x in tr.path.read_text(encoding="utf-8").splitlines()]
    ev = [r["event"] for r in rows]
    assert ev[0] == "start" and ev.count("frame") == 2 and "error" in ev and "cycle" in ev and ev[-1] == "stop"
    assert rows[0]["model_id"] == "m" and rows[0]["product_id"] == "p" and all("at" in r for r in rows)
    assert rows[1]["detections"][0] == {"class_name": "P1", "conf": 0.8, "state": "RAW", "track_id": None,
                                        "verification": None, "box": [1.0, 2.0, 3.0, 4.0]}
    assert rows[-1]["errors"] == 1


def test_nothing_of_a_candidate_test_survives_a_restart(platform, tmp_path):
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    p = platform
    pid, vid, m = _ready_product(p, tmp_path)
    p.inspection.task_status(pid, vid, {"source": "candidate_test", "model_id": m["id"], "revision": 1})
    p2 = Platform(load_config(workspace=str(p.ws.root)))
    assert p2.inspection.live is None and p2.models.deployed_ids() == {}
    assert p2.catalog.get_variant(pid, vid)[1].get("inspection_assignment") is None
    assert not p2.inspection.resolve(pid, vid)["ready"]                 # production still needs approval + deploy


# ---------------------------------------------------------------- 9. YOLO-only vs verification stay apart
def test_yolo_only_and_verification_reports_are_distinguishable(platform, tmp_path):
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    p.evaluation.models = FakeCache(Model(p))
    m = _model(p, tmp_path, sha)
    rep = _run(p, m, v)
    assert rep["pipeline"] == "YOLO only" and "verification" not in rep
    entry = p.models.get_model(m["id"])["evaluations"][-1]
    assert entry["pipeline"] == "YOLO only"


def test_ui_candidate_test_entry_and_labels():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "vision_platform/web/static/js"
    ins, mod = (root / "inspection.js").read_text(encoding="utf-8"), (root / "models.js").read_text(encoding="utf-8")
    assert 'mode: "candidate_test"' in ins and "CANDIDATE TEST" in ins and "TEST: " in ins
    assert 'configuration: "auto"' in ins                                 # the operator path is unchanged
    assert "Test live (candidate)" in mod and "/test-targets" in mod and "Rule" in mod
