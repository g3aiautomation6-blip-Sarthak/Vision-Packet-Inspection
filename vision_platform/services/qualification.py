"""Model qualification: may a trained candidate be used for live inspection of its product?

Separate states (never conflated):  training completed -> evaluated (validation, then the untouched TEST split) ->
QUALIFIED (this module) -> approved -> deployed -> deployment verified (model + class map loaded by the product's engine).

Qualification is judged on the product's untouched TEST split, on the pipeline live inspection runs (detector + the
product's identity verification / specialist when configured), with each class's OWN thresholds from the product's
requirement profile (risk-based: e.g. a class bound to a look-alike specialist is "high"):
  test evidence        every class of the product evaluated with >= its minimum instances (none hidden or excluded)
  integrity            no integrity error (a class the model cannot output / never detects / was not evaluated, a start
                       model of other classes, start weights that saw the validation images)
  precision / recall   every class >= its minimum precision and recall (a missed packet = a wrong PASS risk)
  wrong PASS           no false PASS among the inspection cases when the test split has any (else reported as not measured)
  not worse            not worse than the product's deployed model on the SAME test images (when that model never saw them)
Thresholds are never lowered here; a product's profile changes only through its requirement set (Products & Recipes).
Policy (platform_config.yaml `qualification`, overridable per product): auto_approve, auto_deploy, max_attempts.
"""
from pathlib import Path

from ..storage import current_user, now_iso, read_json, write_json

DEFAULTS = {"auto_approve": True, "auto_deploy": True, "max_attempts": 2, "require_not_worse_than_deployed": True,
            "comparison_tolerance": 0.02, "max_false_pass": 0}


class QualificationService:
    def __init__(self, ws, cfg, evaluation, models, datasets, catalog):
        self.ws, self.cfg, self.evaluation, self.models, self.datasets, self.catalog = ws, cfg, evaluation, models, \
            datasets, catalog
        self.dir = ws.root / "qualification"
        self.dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- policy (platform default + product override)
    def policy(self, pid, vid):
        base = {**DEFAULTS, **(self.cfg.get("qualification") or {})}
        own = read_json(self.dir / f"{pid}__{vid}.json", {}) or {}
        return {**base, **{k: v for k, v in own.items() if k in DEFAULTS}, "source": "product" if own else "platform",
                "updated_by": own.get("updated_by"), "updated_at": own.get("updated_at")}

    def set_policy(self, pid, vid, values, reason):
        if not str(reason or "").strip():
            raise ValueError("a reason is required")
        self.catalog.get_variant(pid, vid)
        cur = read_json(self.dir / f"{pid}__{vid}.json", {}) or {}
        for k, v in (values or {}).items():
            if k not in DEFAULTS:
                raise ValueError(f"unknown policy setting {k}")
            if k in ("auto_approve", "auto_deploy", "require_not_worse_than_deployed"):
                v = bool(v)
            elif k == "max_attempts":
                v = int(v)
                if not 1 <= v <= 5:
                    raise ValueError("attempts must be between 1 and 5")
            elif k == "comparison_tolerance":
                v = float(v)
                if not 0 <= v <= 0.1:
                    raise ValueError("comparison tolerance must be between 0 and 0.1")
            elif k == "max_false_pass":
                v = int(v)
                if v != 0:
                    raise ValueError("a wrong PASS is never tolerated (max_false_pass is 0)")
            cur[k] = v
        cur.update(updated_by=current_user(), updated_at=now_iso(), reason=str(reason).strip())
        write_json(self.dir / f"{pid}__{vid}.json", cur)
        self.ws.audit("qualification.policy", f"{pid}/{vid}", **{k: cur[k] for k in cur if k in DEFAULTS},
                      reason=cur["reason"])
        return self.policy(pid, vid)

    # ---------------------------------------------------------------- the decision
    def qualify(self, model, test_rep, pid, vid, deployed_rep=None, val_rep=None):
        """{qualified, checks: [{check, ok, mandatory, detail}], failing_classes, summary}. Pure: nothing changes."""
        pol = self.policy(pid, vid)
        req = self.evaluation._req()
        classes = list(self.datasets.variant_classes(pid, vid) or model.get("classes") or [])
        per = test_rep.get("per_class") or {}
        checks, failing = [], {}

        def add(check, ok, detail, mandatory=True, value=None, threshold=None):
            checks.append({"check": check, "ok": bool(ok), "mandatory": mandatory, "detail": detail,
                           "value": value, "threshold": threshold})
        sc = test_rep.get("scope") or {}
        add("untouched test split", sc.get("type") == "dataset_version" and sc.get("splits") == ["test"],
            f"evaluated on {sc.get('label', '?')}")
        indep = (test_rep.get("dataset_integrity") or {}).get("independence")
        add("test independence", indep != "violated", f"test independence: {indep or 'unknown'}"
            + (" - the same recordings are in train and test" if indep == "violated" else ""))
        errs = [f for f in (test_rep.get("integrity_flags") or []) if f["level"] == "error"]
        add("integrity", not errs, "; ".join(f["message"] for f in errs) or "no integrity error")
        for c in classes:
            a = req.for_class(c, "detection")["acceptance"]
            r = per.get(c) or {}
            gt, prec, rec = r.get("gt", 0), r.get("precision"), r.get("recall")
            reasons = []
            if gt < int(a["min_eval_instances"]):
                reasons.append(f"{gt} test instance(s) < {a['min_eval_instances']}")
            if gt and (rec is None or rec < float(a["min_recall"])):
                reasons.append(f"recall {_pct(rec)} < {_pct(a['min_recall'])}")
            if gt and (prec is None or prec < float(a["min_precision"])):
                reasons.append(f"precision {_pct(prec)} < {_pct(a['min_precision'])}")
            if reasons:
                failing[c] = {"gt": gt, "precision": prec, "recall": rec, "reasons": reasons,
                              "min_precision": a["min_precision"], "min_recall": a["min_recall"],
                              "min_instances": a["min_eval_instances"]}
            add(f"class {c}", not reasons, "; ".join(reasons) or f"precision {_pct(prec)} / recall {_pct(rec)} on {gt}",
                value={"precision": prec, "recall": rec, "gt": gt},
                threshold={"precision": a["min_precision"], "recall": a["min_recall"], "instances": a["min_eval_instances"]})
        ins = test_rep.get("inspection") or {}
        fp = sum(int((ins.get(k) or {}).get("false_pass", 0)) for k in ("missing_packet", "duplicate_packet",
                                                                       "other_defect", "fail_outcome"))
        cases = int(ins.get("verdict_cases") or 0)
        add("wrong PASS", fp <= int(pol["max_false_pass"]),
            f"{fp} false PASS in {cases} inspection case(s)" if cases else "not measured (no inspection case in the "
            "test split)", mandatory=bool(cases))
        if pol["require_not_worse_than_deployed"] and deployed_rep is not None:
            tol = float(pol["comparison_tolerance"])
            cm, dm = (test_rep.get("map") or {}).get("map50"), (deployed_rep.get("map") or {}).get("map50")
            crec = min([(per.get(c) or {}).get("recall") or 0 for c in classes] or [0])
            drec = min([((deployed_rep.get("per_class") or {}).get(c) or {}).get("recall") or 0 for c in classes] or [0])
            ok = (cm is None or dm is None or cm >= dm - tol) and crec >= drec - tol
            add("not worse than deployed", ok, f"mAP50 {_f(cm)} vs deployed {_f(dm)}; weakest class recall "
                f"{_pct(crec)} vs {_pct(drec)} (same test images, tolerance {tol:g})")
        elif pol["require_not_worse_than_deployed"]:
            add("not worse than deployed", True, "no comparable deployed model for this product (none, or it was "
                "trained on these test images)", mandatory=False)
        qualified = all(c["ok"] for c in checks if c["mandatory"])
        return {"qualified": qualified, "checks": checks, "failing_classes": failing, "policy": pol,
                "test_evaluation_id": test_rep.get("id"), "validation_evaluation_id": (val_rep or {}).get("id"),
                "model_id": model["id"], "decided_at": now_iso(),
                "summary": "QUALIFIED - every mandatory check passed on the untouched test split" if qualified else
                "NOT QUALIFIED - " + "; ".join(f"{c['check']}: {c['detail']}" for c in checks
                                               if c["mandatory"] and not c["ok"])[:600]}

    # ---------------------------------------------------------------- diagnosis + the bounded retry rule
    def diagnose(self, q, model, job=None):
        """{cause, retry: {params...} or None, retry_reason, recommendation}. A retry is proposed ONLY for a concrete,
        evidence-based correction (training stopped while validation was still improving); data problems are reported
        with the smallest corrective action - never retrained."""
        fails = q["failing_classes"]
        bad = [c for c in q["checks"] if c["mandatory"] and not c["ok"]]
        names = [c["check"] for c in bad]
        if "integrity" in names and any(k in bad[names.index("integrity")]["detail"] for k in
                                        ("other classes", "start weights' lineage")):
            return {"cause": "configuration", "retry": None, "recommendation": "start from the offline start weights "
                    "(the start model was trained for other classes or had seen the validation images)"}
        if "test independence" in names:
            return {"cause": "data", "retry": None, "recommendation": "re-split so that no recording is in both train "
                    "and test (Datasets -> Split), then train once"}
        few = {c: f for c, f in fails.items() if f["gt"] < f["min_instances"]}
        if few:
            return {"cause": "data", "retry": None, "recommendation": "the test split has too few instances of "
                    + ", ".join(f"{c} ({f['gt']}/{f['min_instances']})" for c, f in few.items())
                    + " - capture and annotate more images of these packets in NEW sessions; no retraining can fix this"}
        curves = _curves(job)
        if curves and fails:
            fit = [x["fitness"] for x in curves]
            n = len(fit)
            best_i = max(range(n), key=lambda i: fit[i])
            planned = int(((job or {}).get("params") or {}).get("epochs") or n)
            min_ep = int((self.cfg.get("training_plan") or {}).get("min_epochs", 30))
            if n < min(planned, min_ep):                            # early stopping ended it far too soon
                more = max(min_ep, planned) - n
                pat = max(20, round(0.3 * (n + more)))
                return {"cause": "stopped_too_early", "retry": {"epochs": more, "patience": pat,
                                                                "continue_from_candidate": True},
                        "retry_reason": f"early stopping ended training after {n} of {planned} epochs (patience "
                                        f"{((job or {}).get('params') or {}).get('patience')}): continue the candidate "
                                        f"for {more} more epochs with patience {pat}",
                        "recommendation": "continue training with a realistic patience (one bounded retry)"}
            late = best_i >= n - max(3, n // 5)                    # best checkpoint in the last fifth
            rising = n >= 6 and fit[-1] > fit[n - max(3, n // 5) - 1] * 1.01
            if late and (rising or n >= planned):
                more = int(min(150, max(20, round(planned * 0.5))))
                return {"cause": "undertrained", "retry": {"epochs": more, "continue_from_candidate": True},
                        "retry_reason": f"validation fitness was still improving at the end (best epoch {best_i + 1} of "
                                        f"{n}): continue training the candidate for {more} more epochs",
                        "recommendation": "continue training (one bounded retry)"}
        weak = ", ".join(f"{c} ({'; '.join(f['reasons'])})" for c, f in fails.items())
        return {"cause": "data" if fails else "other", "retry": None,
                "recommendation": (f"the model has converged but {weak}: review these classes' annotations (look-alike "
                                   "packets labelled consistently?) and add training images from new sessions with "
                                   "varied position / lighting - retraining on the same data would not change this")
                if fails else "; ".join(c["detail"] for c in bad)[:400]}


def _curves(job):
    """[{epoch, fitness}] from the job's results.csv (Ultralytics fitness = 0.1 mAP50 + 0.9 mAP50-95)."""
    import csv
    if not job:
        return []
    src = job.get("data_yaml") or job.get("data_dir")
    if not src:
        return []
    d = Path(src).parent.parent / "run"                     # <job folder>/run/train/results.csv
    f = next(iter(sorted(d.glob("**/results.csv"))), None) if d.exists() else None
    if f is None:
        return []
    out = []
    with open(f, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r = {k.strip(): v for k, v in r.items()}
            try:
                out.append({"epoch": int(float(r["epoch"])),
                            "fitness": 0.1 * float(r.get("metrics/mAP50(B)") or 0) + 0.9 * float(r.get("metrics/mAP50-95(B)") or 0)})
            except (KeyError, ValueError):
                continue
    return out


def _pct(x):
    return "—" if x is None else f"{float(x) * 100:.1f} %"


def _f(x):
    return "—" if x is None else f"{float(x):.3f}"
