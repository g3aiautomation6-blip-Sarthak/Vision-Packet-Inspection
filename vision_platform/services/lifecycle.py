"""Model lifecycle: ONE evaluation contract and ONE registry policy, used by the evaluation service, the API, the UI
and the Model Registry (the browser only displays what is computed here).

Evaluation manifest (new reports, report["manifest"])
    product / variant, model id + artifact checksum + type + class-map version, dataset version + its class map, split(s),
    acceptance profile + rules version, operating confidence, IoU, matching strategy, image size, preprocessing,
    optional specialist / product classifier (id, checksum, class map, fusion), run id, precise timestamp, sequence.
    The manifest fingerprint identifies "the same evidence": a different model file, dataset version, profile,
    threshold or pipeline is a different fingerprint. Reports are never overwritten - a re-run is a new report.

Report ordering
    run["finished_at"] (microseconds) and run["seq"] (nanosecond counter of the writing process) order new reports
    exactly. Reports written before this contract only have a 1-second timestamp: an equal timestamp is AMBIGUOUS and
    treated conservatively (the decision cannot rest on either).

Lifecycle states (one per model, derived - never stored separately)
    TRAINING, TRAINING_FAILED, CANDIDATE (no evaluation yet), EVALUATION_INVALID, EVALUATION_INSUFFICIENT,
    EVALUATION_FAILED, EVALUATION_PASSED, APPROVED, DEPLOYED, REJECTED

Failure kinds (every gate and every blocker carries one)
    model_failure, invalid_evaluation, insufficient_evidence, compatibility_error, software_or_runtime, policy
"""
import hashlib
import json
import time
from datetime import datetime

TRAINING, TRAINING_FAILED, CANDIDATE = "TRAINING", "TRAINING_FAILED", "CANDIDATE"
EVAL_INVALID, EVAL_INSUFFICIENT = "EVALUATION_INVALID", "EVALUATION_INSUFFICIENT"
EVAL_FAILED, EVAL_PASSED = "EVALUATION_FAILED", "EVALUATION_PASSED"
EVAL_WARNING = "EVALUATION_WARNING"
APPROVED, DEPLOYED, REJECTED = "APPROVED", "DEPLOYED", "REJECTED"

STATE_TEXT = {
    TRAINING: "Training in progress", TRAINING_FAILED: "Training failed", CANDIDATE: "Candidate created - not evaluated",
    EVAL_INVALID: "Evaluation FAIL - could not run or invalid", EVAL_INSUFFICIENT: "Evaluation incomplete / insufficient evidence",
    EVAL_FAILED: "Evaluation valid - acceptance failed", EVAL_PASSED: "Model Check GOOD",
    EVAL_WARNING: "Model Check NEEDS ATTENTION",
    APPROVED: "Approved", DEPLOYED: "Deployed", REJECTED: "Rejected"}

KIND_BY_CATEGORY = {"model": "model_failure", "data": "insufficient_evidence", "configuration": "compatibility_error",
                    "technical": "software_or_runtime"}
KIND_TEXT = {"model_failure": "genuine model failure", "invalid_evaluation": "invalid evaluation",
             "insufficient_evidence": "insufficient evidence", "compatibility_error": "compatibility / configuration error",
             "software_or_runtime": "software or runtime error", "policy": "registry policy"}


def failure_kind(gate):
    """Failure kind of a gate from its category (a NOT_EVALUATED configuration gate is an invalid evaluation)."""
    if gate.get("status") == "not_evaluated" and gate.get("category") in ("configuration", "data"):
        return "invalid_evaluation" if gate.get("category") == "configuration" else "insufficient_evidence"
    return KIND_BY_CATEGORY.get(gate.get("category"), "invalid_evaluation")


# ==================================================================== manifest + ordering
_last_ns = [0]


def run_stamp():
    """{finished_at (microseconds), seq (strictly increasing within the process, nanoseconds)}."""
    ns = max(time.time_ns(), _last_ns[0] + 1)
    _last_ns[0] = ns
    return {"finished_at": datetime.fromtimestamp(ns / 1e9).isoformat(timespec="microseconds"), "seq": ns}


def class_map_version(classes):
    """Short content hash of an ordered class list - the identity of a class map."""
    return hashlib.sha1(json.dumps(list(classes or []), ensure_ascii=False).encode(), usedforsecurity=False).hexdigest()[:12]


def build_manifest(rep, model, cfg, datasets=None, catalog=None):
    """The immutable description of what an evaluation measured (see module doc)."""
    scope = rep.get("scope") or {}
    acc = rep.get("acceptance") or {}
    params = rep.get("params") or {}
    ds_scope = (rep.get("versions") or {}).get("dataset_scope") or {}
    dv, dmap = scope.get("version") if scope.get("type") == "dataset_version" else None, None
    if dv is not None and datasets is not None:
        try:
            dmap = datasets.get_version(dv).get("class_map")
        except Exception:
            dmap = None
    ver = rep.get("verification") or {}
    spec = None
    if rep.get("specialist_id"):
        spec = {"id": rep["specialist_id"], "md5": rep.get("specialist_md5"), "kind": "product classifier" if ver else
                "identity specialist", "class_map": (ver.get("classifier") or {}).get("classes") if ver else None,
                "aliases": rep.get("specialist_aliases") or {},
                "fusion": ver.get("fusion") if ver else None, "routing": ver.get("routing") if ver else None,
                "verification_config_version": ver.get("config_version") if ver else None,
                "candidate_configuration": bool(ver.get("candidate")) if ver else False}
    inf = params.get("inference") or cfg.get("inference") or {}
    m = {"product_id": ds_scope.get("product_id") or scope.get("product_id"),
         "variant_id": ds_scope.get("variant_id") or scope.get("variant_id"),
         "model": {"id": model["id"], "md5": model.get("md5"), "adapter": model.get("adapter"),
                   "task_type": model.get("task_type"), "version": model.get("version"),
                   "classes": list(model.get("classes") or []),
                   "class_map_version": class_map_version(model.get("classes"))},
         "dataset": {"version": dv, "class_map": dmap, "class_map_version": class_map_version(
             [dmap[k] for k in sorted(dmap, key=int)] if isinstance(dmap, dict) else None),
                     "splits": scope.get("splits") or (["val", "test"] if dv is not None else None),
                     "split_revision": ds_scope.get("split_revision"), "scope": scope.get("type"),
                     "recipe_revision": scope.get("revision")},
         "profile": {"acceptance_profile": acc.get("acceptance_profile"), "rules_version": acc.get("rules_version"),
                     "max_difference_pp": (acc.get("detection_acceptance") or {}).get("max_difference_pp")},
         "operating_point": {"conf": params.get("conf"), "iou": params.get("iou"),
                             "matching": "greedy by confidence, same class, IoU >= threshold, one prediction per box",
                             "map": "COCO 101-point interpolated AP, IoU 0.50 and 0.50:0.95",
                             "imgsz": inf.get("imgsz"), "nms_iou": inf.get("nms_iou"),
                             "agnostic_nms": inf.get("agnostic_nms"), "min_conf": inf.get("min_conf"),
                             "preprocessing": model.get("preprocessing") or None},
         "pipeline": rep.get("pipeline"), "specialist": spec,
         "run": {"id": rep.get("id"), **(rep.get("run") or {})}}
    core = {k: m[k] for k in ("product_id", "variant_id", "dataset", "profile", "operating_point", "pipeline")}
    core["model"] = {k: m["model"][k] for k in ("id", "md5", "class_map_version")}
    core["specialist"] = spec and {k: spec.get(k) for k in ("id", "md5", "fusion", "routing", "verification_config_version")}
    m["fingerprint"] = hashlib.sha1(json.dumps(core, sort_keys=True, default=str).encode(), usedforsecurity=False).hexdigest()[:16]
    return m


def order_key(rep):
    """Sort key of a report: precise run stamp when present, else the 1-second legacy timestamp."""
    run = rep.get("run") or {}
    return (run.get("finished_at") or rep.get("finished_at") or "", run.get("seq") or 0, rep.get("id") or "")


def same_instant(a, b):
    """Two reports whose order cannot be decided (legacy 1-second timestamps, no sequence)."""
    ra, rb = a.get("run") or {}, b.get("run") or {}
    if ra.get("seq") and rb.get("seq"):
        return ra["seq"] == rb["seq"]
    return (ra.get("finished_at") or a.get("finished_at", ""))[:19] == (rb.get("finished_at") or b.get("finished_at", ""))[:19]


# ==================================================================== evaluation types A-D
def evaluation_types(rep):
    """Which kinds of evaluation a report actually measured - an unmeasured kind is NOT EVALUATED, never inferred."""
    s = rep.get("summary") or {}
    cyc = s.get("cycle_metrics") or {}
    ver = rep.get("verification") or {}
    p2 = rep.get("specialist_analysis") or {}
    det = bool(rep.get("per_class_detector")) and rep.get("task_type", "detection") == "detection"
    spec_used = bool(rep.get("specialist_id"))
    crop = (ver.get("classifier_crop_metrics") or {}).get("crops") or sum(
        sum(v.values()) for v in (p2.get("specialist_on_gt_box") or {}).values()) if (ver or p2) else 0
    return {
        "A_detector": {"status": "measured" if det else "NOT EVALUATED",
                       "what": "object-level detection on annotated images (detector alone)"},
        "B_classifier": {"status": "measured" if spec_used and crop else "NOT EVALUATED",
                         "what": "the specialist / classifier alone on ground-truth crops", "crops": crop or 0},
        "C_combined": {"status": "measured" if spec_used else "not applicable - detector-only pipeline",
                       "what": "the configured detector + specialist + fusion vs detector-only on the same images"},
        "D_cycle": {"status": "measured" if cyc.get("available") or s.get("verdict_cases") else "NOT EVALUATED",
                    "what": "labelled inspection cycles (missing / duplicate / placement / final verdict)",
                    "note": None if cyc.get("available") or s.get("verdict_cases") else
                    "no valid labelled inspection cycles in the evaluated data"}}


# ==================================================================== registry policy
class RegistryPolicy:
    """The ONE place that decides whether a model may be approved / deployed. Used by ModelRegistry.approve, the
    API and the UI (the UI shows `eligibility()`'s result and reasons; a request can never supply evidence)."""

    def __init__(self, cfg, models, evaluation, datasets, catalog, training=None, verification=None):
        self.cfg, self.models, self.evaluation = cfg, models, evaluation
        self.datasets, self.catalog, self.training, self.verification = datasets, catalog, training, verification

    def required_profile(self, task):
        return self.cfg["acceptance"].get("detection_rule") if task == "detection" else None

    def _blk(self, kind, gate, detail, next_step, cls=None, metric=None, threshold=None, evidence=None):
        return {"kind": kind, "kind_text": KIND_TEXT[kind], "gate": gate, "class": cls, "metric": metric,
                "threshold": threshold, "detail": detail, "next_step": next_step, "evidence": evidence}

    def simple_for(self, m, rep):
        """The simple PASS / WARNING / FAIL result of report `rep` for model `m` (services/simple_eval.py), with the
        model's training curves when its training job folder still exists."""
        from .diagnostics import best_epoch_record, read_curves, training_diagnosis
        from .simple_eval import simple_result
        signals = None
        jid = (m.get("origin") or {}).get("training_job_id")
        if jid and self.training is not None:
            d = self.training.job_dir(jid)
            f = next(iter(sorted(d.glob("run/**/results.csv"))), None) if d.exists() else None
            curves = read_curves(f) if f else []
            if curves:
                best = best_epoch_record(m).get("epoch")
                signals = training_diagnosis(curves, self.cfg, best)["signals"]
        tv = best_epoch_record(m).get("mAP50")
        if "integrity_flags" not in rep:
            try:
                from .eval_integrity import integrity_flags
                rep = {**rep, "integrity_flags": integrity_flags(rep, m, self.models, self.datasets, self.cfg)}
            except Exception:
                pass
        return simple_result(rep, self.cfg, signals, tv, m.get("md5"))

    def applicable(self, m, reports):
        """Dataset-version evaluations of model m on the production pipeline (a comparison run with a CANDIDATE
        identity-verification configuration is not the model's own evaluation), newest first."""
        out = [r for r in reports if r.get("model_id") == m["id"] and (r.get("scope") or {}).get("type") ==
               "dataset_version" and not (r.get("verification") or {}).get("candidate")]
        return sorted(out, key=order_key, reverse=True)

    def eligibility(self, model_id, reports=None, jobs=None):
        """{state, eligible, evidence, simple, ...} for a model. Approval is the user's click: every CANDIDATE can be
        approved. The latest Model Check (evaluation) is shown for information only - it never blocks approval,
        deployment or live inspection."""
        m = self.models.get_model(model_id)
        reports = self.evaluation.list_evaluations(model_id=model_id) if reports is None else reports
        dep = model_id in self.models.deployed_ids().values() or bool(self.deployed_to(model_id))
        ap = self.applicable(m, reports)
        ev = ap[0] if ap else None
        simple = self.simple_for(m, ev) if ev else None
        blockers = []
        if m["status"] == "rejected":
            state = REJECTED
        elif dep and m["status"] == "approved":
            state = DEPLOYED
        elif m["status"] == "approved":
            state = APPROVED
        else:
            state = CANDIDATE
        jobs = jobs if jobs is not None else (self.training.list_jobs() if self.training else [])
        mj = [j for j in jobs if j.get("result_model_id") == model_id]
        bound = None
        for d in reversed(m.get("decisions") or []):
            if d.get("action") == "approve":
                bound = {k: d.get(k) for k in ("model_md5", "model_check_id", "model_check_status", "at", "by")}
                break
        if state in (APPROVED, DEPLOYED) and bound and bound.get("model_md5") and bound["model_md5"] != m.get("md5"):
            blockers.append(self._blk("invalid_evaluation", "approval binding", "the model file changed after "
                                      "approval - the approval no longer covers it", "approve again"))
        eligible = state == CANDIDATE
        return {"model_id": model_id, "state": state, "state_text": STATE_TEXT[state], "eligible": eligible,
                "approve_reason": "approvable" if eligible else STATE_TEXT[state],
                "evidence": ev and {"id": ev["id"], "status": simple["status"], "check": simple.get("check"),
                                    "finished_at": (ev.get("run") or {}).get("finished_at") or ev.get("finished_at"),
                                    "splits": (ev.get("scope") or {}).get("splits"),
                                    "dataset_version": (ev.get("scope") or {}).get("version"),
                                    "pipeline": ev.get("pipeline")},
                "simple": simple, "requires_acknowledgement": False, "warnings": (simple or {}).get("warnings") or [],
                "blockers": blockers, "bound": bound, "deployed_to": self.deployed_to(model_id),
                "training_jobs": [{k: j.get(k) for k in ("id", "status", "error")} for j in mj]}

    def deployed_to(self, model_id):
        """Product variants whose deployment is this model."""
        if self.catalog is None:
            return []
        return [{"product_id": p["id"], "variant_id": v["id"], "label": self.catalog.variant_label(p["id"], v["id"])}
                for p, v in self.catalog.variants()
                if ((v.get("inspection_assignment") or {}).get("model_id")) == model_id]

    def state_of_job(self, job):
        return TRAINING if job.get("status") in ("queued", "running") else \
            TRAINING_FAILED if job.get("status") in ("failed", "interrupted") else None
