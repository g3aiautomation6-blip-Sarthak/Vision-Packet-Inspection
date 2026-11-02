"""Saved, reproducible reports (workspace/reports/<kind>_<timestamp>.json + .md).

  evidence   data-only audit per recipe: held-out boxes per class (risk-based minimums), held-out complete / missing /
             duplicate cases (images + recorded cycles), split integrity, near-duplicate leakage, what to collect.
  p2p3       P2/P3 comparison from a dataset-version evaluation: detector-only vs full pipeline, the three confusion
             matrices, error origins, recorded cycles, against the POC2 baseline figures recorded in try-packet.

CLI:  python -m vision_platform.reports evidence [--model MODEL_ID]
      python -m vision_platform.reports p2p3 --eval EVAL_ID
"""
import argparse
import json
from datetime import datetime

from .services.catalog import SUPERSEDED
from .services.rules import evaluate_counts
from .storage import now_iso, read_json, write_json


def _save(platform, kind, data, md):
    d = platform.ws / "reports"
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{kind}_{datetime.now():%Y%m%d_%H%M%S}"
    write_json(d / f"{stem}.json", data)
    (d / f"{stem}.md").write_text(md, encoding="utf-8")
    platform.ws.audit(f"report.{kind}", stem)
    return d / f"{stem}.md"


def list_reports(platform):
    d = platform.ws / "reports"
    return sorted(d.glob("*.md"), reverse=True) if d.exists() else []


# ==================================================================== evidence
ACTIONS = {"pass": "record / photograph >= 1 complete case (every object of the recipe present) held out from training",
           "missing": "record / photograph a case with one object deliberately left out (fault test)",
           "duplicate": "record / photograph a case with one object placed twice (fault test)",
           "fail": "photograph >= 1 case whose correct label has the outcome FAIL"}
TEXT = {"pass": "complete case (PASS path)", "missing": "missing-object case", "duplicate": "duplicate-object case",
        "fail": "FAIL-outcome case"}


def evidence_report(platform, model_id=None):
    """Per recipe (any task type): what the HELD-OUT data (never seen by the model) proves against the requirement
    profiles - per class instances and independent sessions, required scenarios, recorded cycles."""
    p = platform
    model = p.models.get_model(model_id) if model_id else (p.models.deployed_model() or
                                                           (p.models.list_models() or [None])[0])
    if model is None:
        raise ValueError("no model registered - the held-out set is defined relative to a model")
    task_m = model.get("task_type", "detection")
    req = p.requirements
    names = set(p.catalog.class_names())
    if task_m == "detection":
        all_items = [(m, p.datasets.get_annotation(m["id"])) for m in p.datasets.list_images()]
        all_items = [(m, a) for m, a in all_items if a and not p.datasets.annotation_issues(m, a, names)]
    else:
        all_items = [(m, p.datasets.get_label(m["id"])) for m in p.datasets.list_images()]
        all_items = [(m, a) for m, a in all_items if a and a["label"] in names]
    held, excluded, trained, known = p.evaluation.heldout(model["id"], all_items)
    integrity = []                                   # per product variant (its own dataset only)
    recipes = []
    for prod, var in p.catalog.variants():
        revs = [r for r in p.catalog.list_revisions(prod["id"], var["id"]) if r["status"] != SUPERSEDED]
        if not revs:
            continue
        rev = next((r for r in revs if r["status"] == "active"), revs[-1])
        task = rev.get("task_type") or "detection"
        if task != task_m:
            continue
        need_sc = req.for_task(task)["evidence"].get("required_scenarios", [])
        classes = p.catalog.required_classes(rev)
        try:
            rd = p.datasets.readiness(p.datasets.variant_classes(prod["id"], var["id"]) or classes,
                                      *p.workflow.readiness_context(task_m), task_type=task_m,
                                      scope=(prod["id"], var["id"]))
            integrity += [{**c, "message": f"{prod['name']} / {var['name']}: {c['message']}"} for c in rd["checks"]
                          if c["check"] in ("split integrity", "near duplicates", "recording groups", "capture sessions")]
        except Exception as e:                       # a variant without usable data: reported, never a crash
            integrity.append({"level": "warning", "check": "split integrity",
                              "message": f"{prod['name']} / {var['name']}: not checked ({e})"})
        inst = {c: 0 for c in classes}
        sess = {c: set() for c in classes}
        cases = {k: 0 for k in ("pass", "missing", "duplicate", "fail")}
        n_img = 0
        for m, a in held:
            if (m.get("product_id"), m.get("variant_id")) != (prod["id"], var["id"]):
                continue
            n_img += 1
            if task == "detection":
                gc = {}
                for bx in a["boxes"]:
                    gc[bx["class_name"]] = gc.get(bx["class_name"], 0) + 1
                v = evaluate_counts(p.catalog.expected_counts(rev), gc, rev["rules"]["fail_on_unexpected"],
                                    optional=rev["rules"].get("optional"))
                cases["pass"] += v["result"] == "PASS"
                cases["missing"] += bool(v["missing"])
                cases["duplicate"] += bool(v["duplicates"])
            else:
                gc = {a["label"]: 1}
                cases["pass" if p.catalog.outcomes(rev).get(a["label"]) == "pass" else "fail"] += 1
            for c, n in gc.items():
                if c in inst:
                    inst[c] += n
                    sess[c].add(p.datasets.session_of(m))
        vids = []
        if task == "detection":
            expected = p.catalog.expected_counts(rev)
            for vid in p.datasets.list_videos(prod["id"], var["id"]):
                n_tr = p.datasets.video_training_frames(vid, trained) if known else None
                truth = evaluate_counts(expected, vid["true_counts"], rev["rules"]["fail_on_unexpected"],
                                        optional=rev["rules"].get("optional"))
                role = "held_out" if n_tr == 0 else ("training" if n_tr else "unknown")
                vids.append({"name": vid["original_name"], "role": role, "training_frames": n_tr,
                             "truth": truth["result"]})
                if role == "held_out":
                    cases["pass"] += truth["result"] == "PASS"
                    cases["missing"] += bool(truth["missing"])
                    cases["duplicate"] += bool(truth["duplicates"])
        items, todo = [], []
        unit = "boxes" if task == "detection" else "images"
        for c in classes:
            q = req.for_class(c, task)
            need, need_s = q["evidence"]["min_heldout_instances"], q["evidence"].get("min_heldout_sessions", 1)
            n, ns = inst[c], len(sess[c])
            items.append({"item": f"{c} held-out {unit}", "have": n, "need": need, "ok": n >= need,
                          "risk": q["profile"]})
            items.append({"item": f"{c} independent held-out sessions", "have": ns, "need": need_s,
                          "ok": ns >= need_s, "risk": q["profile"]})
            if n < need or ns < need_s:
                todo.append(f"collect + annotate held-out images showing {c} (need {max(0, need - n)} more {unit}, "
                            f"{max(0, need_s - ns)} more independent session(s); not frames of training recordings)")
        for key in need_sc:
            ok = cases.get(key, 0) >= 1
            items.append({"item": f"held-out {TEXT.get(key, key)}", "have": cases.get(key, 0), "need": 1, "ok": ok,
                          "risk": "scenario"})
            if not ok:
                todo.append(ACTIONS.get(key, f"collect a held-out {key} case"))
        recipes.append({"product": prod["name"], "variant": var["name"], "revision": rev["revision"],
                        "task_type": task, "status": rev["status"], "heldout_images": n_img, "items": items,
                        "videos": vids, "sufficient": all(i["ok"] for i in items), "collect": todo})
    data = {"generated_at": now_iso(), "model_id": model["id"], "model_version": model["version"],
            "task_type": task_m, "training_set_known": known, "excluded_as_seen_by_model": excluded,
            "integrity": integrity, "criteria": req.summary(), "recipes": recipes,
            "note": "data-only audit: no model is run. Sufficient evidence is required, not a result."}
    md = [f"# Evidence report — {data['generated_at']}", "",
          f"Held-out = not seen by model v{model['version']} ({model['id']}, {task_m}): excluded {excluded}.", "",
          "## Split integrity / leakage", ""]
    md += [f"- **{c['level'].upper()}** {c['check']}: {c['message']}" for c in integrity]
    for r in recipes:
        md += ["", f"## {r['product']} / {r['variant']} r{r['revision']} ({r['status']}, {r['task_type']}) — "
                   f"**{'SUFFICIENT' if r['sufficient'] else 'INSUFFICIENT EVIDENCE'}**", "",
               f"Held-out images tagged with this variant: {r['heldout_images']}", "",
               "| Evidence | Have | Need | |", "|---|---:|---:|---|"]
        md += [f"| {i['item']} ({i['risk']}) | {i['have']} | {i['need']} | {'OK' if i['ok'] else 'MISSING'} |"
               for i in r["items"]]
        md += ["", "Recorded cycles: " + (", ".join(f"{v['name']} ({v['role']}, truth {v['truth']})"
                                                     for v in r["videos"]) or "none")]
        if r["collect"]:
            md += ["", "**To collect:**"] + [f"- {t}" for t in r["collect"]]
    data["path"] = str(_save(p, "evidence", data, "\n".join(md) + "\n"))
    return data


# ==================================================================== identity specialist
def p2p3_report(platform, eval_id):
    """Specialist report of a detection evaluation: detector-only vs full pipeline for the classes the identity
    specialist acts on, the three confusions over its labels, error origins, conclusion. (Name kept for the POC2
    P2/P3 specialist; works for any specialist.)"""
    e = platform.evaluation.get(eval_id)
    pp = e.get("p2p3") or {}
    labels = pp.get("labels") or []
    spec = platform.specialists.get(e["specialist_id"]) if e.get("specialist_id") else None
    rows = []
    for c in sorted(e["per_class"]):
        if c in (e.get("requirements") or {}) and "bound to an identity specialist" in \
                " ".join(e["requirements"][c].get("reasons", [])) or c in (e.get("specialist_aliases") or {}):
            d, q = e["per_class_detector"].get(c, {}), e["per_class"].get(c, {})
            rows.append({"class": c, "gt": q.get("gt", 0), "detector_precision": d.get("precision"),
                         "detector_recall": d.get("recall"), "pipeline_precision": q.get("precision"),
                         "pipeline_recall": q.get("recall")})
    origins = pp.get("error_origins", {})
    spec_or_fusion = sum(n for k, n in origins.items() if k.startswith(("specialist wrong", "fusion", "crop")))
    if not pp.get("boxes"):
        conclusion = "No ground truth of specialist-checked classes in this evaluation - nothing can be concluded."
        changes = []
    elif spec_or_fusion == 0:
        conclusion = ("No remaining final error of the specialist-checked classes originates from the specialist, its "
                      "crops or the fusion. Remaining errors come from the detector (missed boxes, classes outside "
                      "the specialist's labels, below-threshold detections) or the recipe gate. Changing specialist "
                      "thresholds, preprocessing or fusion weights is NOT supported by this evidence; the specialist "
                      "is kept unchanged.")
        changes = []
    else:
        conclusion = (f"{spec_or_fusion} final error(s) originate from the specialist / crop / fusion stage - "
                      "investigate those cases before any parameter change; evaluate any changed specialist as a "
                      "separate candidate.")
        changes = ["candidate investigation required"]
    baseline = None
    if spec and (spec.get("adapter") or "poc2_p2p3") == "poc2_p2p3":
        from .bootstrap import poc2_specialist_baseline
        baseline = poc2_specialist_baseline(platform)
    data = {"generated_at": now_iso(), "evaluation_id": eval_id, "scope": e["scope"]["label"],
            "model": {"id": e["model_id"], "version": e["model_version"], "md5": e["model_md5"]},
            "specialist": {"id": e.get("specialist_id"), "md5": e.get("specialist_md5"), "status": e.get("specialist_status"),
                           "adapter": spec and (spec.get("adapter") or "poc2_p2p3"), "labels": labels},
            "per_class": rows, "confusion": {k: pp.get(k) for k in ("yolo", "specialist_on_gt_box", "final")},
            "error_origins": origins, "specialist_ms_per_image": pp.get("specialist_ms_per_image"),
            "videos": [{k: v.get(k) for k in ("name", "role", "truth", "predicted", "reasons")} for v in e["videos"]],
            "baseline": baseline, "conclusion": conclusion, "evidence_supported_changes": changes,
            "acceptance": e["acceptance"], "detector_only_acceptance": e["detector_acceptance"]}

    def mat(m, cols):
        out = ["| ground truth | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
        return out + [f"| {g} | " + " | ".join(str((m or {}).get(g, {}).get(c, 0)) for c in cols) + " |"
                      for g in labels]
    md = [f"# Identity specialist report — {data['generated_at']}", "", f"Evaluation `{eval_id}` · {data['scope']} · "
          f"model v{e['model_version']} · specialist md5 {e.get('specialist_md5')} · labels {', '.join(labels)}", "",
          "## Per class: detector-only vs full pipeline (detector + specialist + fusion)", "",
          "| class | GT | det P | det R | pipeline P | pipeline R |", "|---|---:|---:|---:|---:|---:|"]
    md += [f"| {r['class']} | {r['gt']} | {r['detector_precision']} | {r['detector_recall']} | "
           f"{r['pipeline_precision']} | {r['pipeline_recall']} |" for r in rows]
    md += ["", "## Confusion (ground-truth boxes of specialist-checked classes)", "", "**1. Detector**", ""]
    md += mat(pp.get("yolo"), labels + ["other", "missed"])
    md += ["", "**2. Specialist alone (on the ground-truth box)**", ""]
    md += mat(pp.get("specialist_on_gt_box"), labels + ["crop_failed"])
    md += ["", "**3. Final pipeline**", ""]
    md += mat(pp.get("final"), labels + ["other", "missed"])
    md += ["", "## Error origins (final errors)", ""] + [f"- {k}: {n}" for k, n in origins.items()]
    md += ["", "## Recorded cycles", ""] + [f"- {v['name']} ({v['role']}): truth {v.get('truth')}, pipeline "
                                             f"{v.get('predicted')} {v.get('reasons') or ''}" for v in e["videos"]]
    if baseline:
        md += ["", "## POC2 baseline (recorded in try-packet)", "", "```", json.dumps(baseline, indent=1), "```"]
    md += ["", "## Conclusion", "", conclusion, "", f"Pipeline acceptance: **{e['acceptance']['status']}** "
           f"{e['acceptance']['failures']}", "", f"Detector-only (diagnostic): {e['detector_acceptance']['failures']}"]
    data["path"] = str(_save(platform, "p2p3", data, "\n".join(md) + "\n"))
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["evidence", "p2p3"])
    ap.add_argument("--model")
    ap.add_argument("--eval")
    a = ap.parse_args()
    from .core import Platform
    p = Platform()
    r = evidence_report(p, a.model) if a.kind == "evidence" else p2p3_report(p, a.eval)
    print(r["path"])


if __name__ == "__main__":
    main()
