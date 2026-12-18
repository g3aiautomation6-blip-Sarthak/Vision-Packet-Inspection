"""Inspection with the DEPLOYED pipeline of the recipe's task type (approved model + identity specialist in use) and
the ACTIVE recipe revision. The task type (vision_platform.tasktypes) decides which modes exist:

  image  one still image / captured frame.
         detection:      detector -> identity specialist + fusion (vision_platform.specialists) -> counts ->
                         PASS / FAIL / UNCERTAIN; detections just below the recipe's confidence are UNCERTAIN.
         classification: top label -> recipe outcome (rules.evaluate_label); below min confidence = UNCERTAIN.
  live   camera or test video through the POC2 live engine (tracking, temporal identity, specialist, cycle engine)
         configured by the recipe (services.live_engine): any packet classes the model has, any quantities.
Blocking conditions (model lacks a recipe class, specialist unavailable for a P2/P3 recipe) never produce a PASS.

Records: records/<YYYY-MM-DD>/inspection_records.csv (one row per result, both modes). A failed write is reported
on the result (`record_error`) and shown to the operator - the result is never silently unrecorded. A row left
incomplete by a crash (no line ending) is closed before the next append, so later rows stay parseable.
"""
import csv
import io
import os
import threading
import time
from datetime import datetime
from pathlib import Path

from ..engine import engine_status
from ..pipeline_adapter import p2p3_classes, run_pipeline_on_image
from ..storage import now_iso
from .inference import draw_detections
from .cycle_state import image_verdict
from .rules import count_classes, evaluate_counts, evaluate_label, uncertain_counts  # noqa: F401

RECORD_COLUMNS = ["Timestamp", "Mode", "Product", "Variant", "Recipe Revision", "Model ID", "Model Version", "Model MD5",
                  "Specialist MD5", "Source", "Result", "Reasons", "Expected", "Detected", "Missing", "Duplicates",
                  "Unexpected", "Uncertain", "Min Confidence", "Inference (ms)", "Engine Cycle ID"]
_rec_lock = threading.Lock()


CANDIDATE_TEST = "candidate_test"           # explicit technical test of a candidate model (never production)
CANDIDATE_DIR = "candidate_tests"           # records/<this>/...: candidate test output, apart from production records


class InspectionUnavailable(RuntimeError):
    pass


def _label_banner(img, verdict):
    """Image with the classification verdict as a banner (no boxes for a whole-image label)."""
    import cv2
    out = img.copy()
    col = {"PASS": (40, 170, 40), "FAIL": (40, 40, 210)}.get(verdict["result"], (0, 150, 230))
    h = max(36, out.shape[0] // 14)
    cv2.rectangle(out, (0, 0), (out.shape[1], h), col, -1)
    txt = f"{verdict['result']}  {verdict.get('label') or '-'}  {verdict.get('label_conf', 0):.2f}"
    cv2.putText(out, txt, (12, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, h / 45, (255, 255, 255), max(1, h // 18),
                cv2.LINE_AA)
    return out


class RecordWriteError(RuntimeError):
    pass


def _fmt(d):
    return "; ".join(f"{k} x{v}" for k, v in d.items()) or "-"


class InspectionService:
    def __init__(self, ws, cfg, catalog, registry, model_cache, evaluation=None, specialists=None):
        self.ws, self.cfg, self.catalog, self.registry, self.models = ws, cfg, catalog, registry, model_cache
        self.evaluation, self.specialists = evaluation, specialists
        self.live = None                                   # the running LiveSession, if any
        self.records_dir = ws / "records"
        from .cycle_log import CycleResultLog
        self.cycle_log = CycleResultLog(self.records_dir)  # one row per finalized live cycle, exactly once

    # ================================================================ readiness of a task
    @staticmethod
    def selection(sel=None):
        """{engine, model_id, revision} - what executes the inspection (vision_platform.engines). Default = the
        production setup: the platform engine with the DEPLOYED model and the ACTIVE recipe."""
        from .. import engines
        sel = dict(sel or {})
        eng = sel.get("engine") or engines.PLATFORM
        if eng not in engines.ENGINES:
            raise InspectionUnavailable(f"unknown inspection engine {eng!r} (choose one of {', '.join(engines.ENGINES)})")
        rev = sel.get("revision")
        if sel.get("source") == CANDIDATE_TEST:
            if eng != engines.PLATFORM or not sel.get("model_id"):
                raise InspectionUnavailable("a candidate test needs an explicitly selected platform model")
        if sel.get("verification_calibration") and sel.get("source") != CANDIDATE_TEST:
            raise InspectionUnavailable("a candidate identity-verification configuration can only be used in a "
                                        "candidate test")
        return {"engine": eng, "model_id": sel.get("model_id") or None,
                "verification_calibration": sel.get("verification_calibration") or None,
                # candidate test only: save the frames the engine receives (diagnosis; never a dataset import)
                "diagnostic_frames": bool(sel.get("diagnostic_frames")) and sel.get("source") == CANDIDATE_TEST,
                "revision": int(rev) if rev not in (None, "", "active") else None,
                "source": sel.get("source") or ("override" if (eng != engines.PLATFORM or sel.get("model_id") or
                                                               rev not in (None, "", "active")) else "production")}

    # ================================================================ deployment checks (selected product only)
    CHECKS = (("artifact", "Model file"), ("task", "Task type"), ("recipe", "Recipe (packet list)"),
              ("classes", "Model classes"), ("inference", "Inference settings"),
              ("verification", "Identity verification"), ("engine", "Inspection engine"))

    def model_provenance(self, model, pid, vid):
        """Why `model` cannot be this product's model, from stable identities (never names / class counts): its class
        map is flagged (migration audit), or it was trained on a dataset version of ANOTHER product whose classes
        were not explicitly shared with this one. [] = no objection (imported models without lineage: compatibility
        is then judged by their class map against the recipe as before)."""
        out = []
        st = (model.get("class_map_status") or {}).get("status")
        if st in ("contaminated", "ambiguous"):
            out.append(f"its class map is {st.upper()} ({(model.get('class_map_status') or {}).get('reason', '')}) - "
                       "it cannot be approved or deployed until a person resolves it")
        ds = getattr(self, "datasets", None)
        n = ((model.get("lineage") or {}).get("dataset_version"))
        if ds is not None and n is not None:
            try:
                sc = ds.version_scope(ds.get_version(int(n))) or {}
            except Exception:
                sc = {}
            try:
                trained = list(ds.get_version(int(n))["classes"])     # the class map the weights really learned
            except Exception:
                trained = []
            if trained and list(model.get("classes") or []) != trained:
                out.append("its class names differ from the class map of the dataset it was trained on "
                           f"({', '.join(trained[:6])}) - the class ids would be read wrongly")
            if sc.get("product_id") and sc["product_id"] != pid:
                foreign = self.catalog.class_ownership(pid, trained or model.get("classes") or [])
                if foreign:
                    out.append(f"it was trained on a dataset of product {sc['product_id']} whose classes "
                               f"{', '.join(x['class'] for x in foreign[:6])} are not this product's packets")
        return out

    def deployment_checks(self, model_id, pid, vid):
        """Can `model_id` be deployed to THIS product variant? Only this variant's recipe and its own dependencies are
        checked - never other products' recipes. {ok, checks: [{check, label, ok, optional, messages}], warnings}."""
        from .. import engines
        from ..tracking_settings import SettingsError, validate
        m = self.registry.get_model(model_id)
        found = {k: [] for k, _ in self.CHECKS}
        wp = self.registry.weights_path(model_id)
        if not wp.exists():
            found["artifact"].append(f"model file missing: {wp.name}")
        else:
            try:
                self.models.get(model_id)
            except Exception as e:                                      # the file is there but does not load
                found["artifact"].append(f"model file does not load: {e}")
        inf = self.cfg.get("inference") or {}
        miss = [k for k in ("imgsz", "min_conf", "nms_iou") if inf.get(k) is None]
        if miss:
            found["inference"].append("inference configuration incomplete: " + ", ".join(miss))
        st = {"warnings": []}
        try:
            st = self.task_status(pid, vid, self.selection({"engine": engines.PLATFORM, "model_id": model_id,
                                                            "source": "assigned"}))
            try:
                validate((st["revision"] or {}).get("rules", {}).get("tracking"))
            except SettingsError as e:
                found["inference"].append(f"recipe tracking settings invalid: {e}")
            for b in st["blockers"]:
                key = ("recipe" if "no submitted recipe" in b or "recipe r" in b else
                       "classes" if "not compatible" in b and "model" in b else
                       "task" if "task" in b and "model" in b else
                       "artifact" if "weights" in b else
                       "verification" if "identity verification" in b or "verifi" in b else "engine")
                if b not in found[key]:
                    found[key].append(b)
        except Exception as e:                                          # e.g. unknown variant
            found["engine"].append(str(e))
        checks = [{"check": k, "label": lbl, "ok": not found[k], "optional": k == "verification",
                   "messages": found[k]} for k, lbl in self.CHECKS]
        return {"ok": all(c["ok"] for c in checks), "checks": checks, "warnings": list(st.get("warnings") or []),
                "model": {"id": m["id"], "name": m["name"], "version": m["version"], "status": m["status"]}}

    def deploy(self, model_id, pid, vid, reason=""):
        """Model Registry -> Deploy: make an APPROVED model the active model of ONE product variant (stored as the
        variant's deployment with its version, weights path, inference settings and identity verification). Live
        Inspection of that variant then loads it automatically. Validated first (classes / recipe) - an incompatible
        model is refused and nothing changes. Replaces the variant's previous deployment (kept in its history)."""
        from .. import engines
        m = self.registry.get_model(model_id)
        self.registry.check_deployable(m)
        reason = str(reason or "").strip() or f"deployed {m['name']} v{m['version']} from Model Registry"
        # revision None = follow the product's recipe (ACTIVE, else the newest submitted one) - never pinned
        sel = self.selection({"engine": engines.PLATFORM, "model_id": model_id, "source": "assigned"})
        chk = self.deployment_checks(model_id, pid, vid)           # this product only (live-only checks at start)
        if not chk["ok"]:
            raise InspectionUnavailable("cannot deploy to this product: " + "; ".join(
                f"{c['label']}: {m}" for c in chk["checks"] if not c["ok"] for m in c["messages"]))
        st = self.task_status(pid, vid, sel)
        rev = st["revision"]
        wp = self.registry.weights_path(model_id)
        try:
            weights = str(wp.relative_to(self.ws.root))
        except ValueError:
            weights = wp.name
        details = {"model_id": model_id, "model_name": m["name"], "model_version": m["version"], "md5": m.get("md5"),
                   "task_type": m.get("task_type", "detection"), "classes": list(m.get("classes") or []),
                   "weights": weights, "adapter": m.get("adapter"), "inference": self.cfg.get("inference"),
                   "verification": {k: (st["verification"] or {}).get(k) for k in ("mode", "version")},
                   "specialist_id": (st["specialist"] or {}).get("id"), "recipe_revision_at_deploy": rev["revision"]}
        prev = (self.catalog.get_variant(pid, vid)[1].get("inspection_assignment") or {}).get("model_id")
        v = self.catalog.set_inspection_assignment(pid, vid, sel, reason, details=details)
        self.registry.record_deployment(model_id, pid, vid, prev, reason)
        return v

    # ================================================================ automatic configuration (operator)
    @staticmethod
    def config_fingerprint(st):
        """What a loaded inspection engine depends on: recipe packets + rules, placement, engine, model, specialist."""
        import hashlib
        import json
        rev, model, spec = st.get("revision") or {}, st.get("model") or {}, st.get("specialist") or {}
        ver = st.get("verification") or {}
        key = {"engine": st.get("engine"), "revision": rev.get("revision"), "packets": rev.get("packets"),
               "rules": rev.get("rules"), "placement": st.get("placement"), "class_map": st.get("class_map"),
               "model": [model.get("id"), model.get("md5")], "specialist": spec.get("md5"),
               "verification": [ver.get("version"), (ver.get("classifier") or {}).get("md5"), ver.get("calibration_id")]}
        return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()

    def trained_for(self, model, pid, vid):
        """True when the model was trained on a dataset version of this product variant (its own lineage)."""
        ds = getattr(self, "datasets", None)
        n = ((model or {}).get("lineage") or (model or {}).get("origin") or {}).get("dataset_version")
        if ds is None or n is None:
            return False
        try:
            sc = ds.version_scope(ds.get_version(int(n))) or {}
        except Exception:
            return False
        return (sc.get("product_id"), sc.get("variant_id")) == (pid, vid)

    def deployed_for(self, pid, vid, task="detection"):
        """The model DEPLOYED for this product variant: its deployment (the variant's assignment, Model Registry ->
        Deploy) or - for a deployment made before per-product deployment existed - the task's global deployed model,
        but only when that model was trained for THIS variant. Never another product's model."""
        _, v = self.catalog.get_variant(pid, vid)
        a = v.get("inspection_assignment")
        if a:
            return (self.registry.get_model(a["model_id"]) if a.get("model_id") else None), "assigned"
        dep = self.registry.deployed_model(task)
        if dep is not None and self.trained_for(dep, pid, vid):
            return dep, "production"
        return None, "none"

    def resolve(self, pid, vid):
        """What the OPERATOR's inspection of a variant runs - resolved from the product's deployment, never chosen by
        the operator:
          1. the variant's deployment (Model Registry -> Deploy, or an engine assignment such as the POC2 pipeline);
          2. a legacy global deployment of a model trained for this variant.
        No silent fallback: a deployment that no longer validates BLOCKS, and with no deployment for this product the
        inspection is blocked with "No deployed model available for this product" (never another product's model)."""
        p, v = self.catalog.get_variant(pid, vid)
        a = v.get("inspection_assignment")
        name = f"{p['name']} / {v['name']}"
        if a:
            sel = {"engine": a["engine"], "model_id": a.get("model_id"), "revision": a.get("revision"),
                   "source": "assigned"}
            problems = []
            if a.get("revision") is not None:
                try:
                    r = self.catalog.get_revision(pid, vid, a["revision"])
                    if r["status"] in ("draft", "superseded"):
                        problems.append(f"its recipe revision r{r['revision']} is now {r['status']}")
                except Exception:
                    problems.append(f"its recipe revision r{a['revision']} no longer exists")
            st = None if problems else self.task_status(pid, vid, sel)
            problems += (st["live_blockers"] if st else [])
            if problems:
                return {"ready": False, "source": "assigned", "selection": sel, "status": st, "problems": problems,
                        "message": f"The model / configuration deployed for {name} can no longer be used: "
                                   + "; ".join(problems[:3]) + ". Deploy a compatible model in Model Registry."}
            return {"ready": True, "source": "assigned", "selection": sel, "status": st, "problems": [],
                    "message": "Inspection configuration ready" + (" (demonstration - not production-verified)"
                                                                    if st["demonstration"] else "")}
        from ..tasktypes import task_of
        subm = [r for r in self.catalog.list_revisions(pid, vid) if r["status"] not in ("draft", "superseded")]
        dep, _ = self.deployed_for(pid, vid, task_of(self.catalog.active_revision(pid, vid) or (subm or [None])[-1]))
        if dep is None:
            return {"ready": False, "source": "none", "selection": self.selection({"source": "production"}),
                    "status": None, "problems": ["No deployed model available for this product"],
                    "message": f"No deployed model available for {name}. Approve a model trained for it and deploy "
                               "it in Model Registry → Deploy."}
        sel = {"source": "production", "model_id": dep["id"]}
        st = self.task_status(pid, vid, sel)
        if st["live_blockers"]:
            return {"ready": False, "source": "none", "selection": self.selection(sel), "status": st,
                    "problems": st["live_blockers"],
                    "message": f"The model deployed for {name} cannot be used: " + "; ".join(st["live_blockers"][:3])}
        return {"ready": True, "source": "production", "selection": self.selection(sel), "status": st, "problems": [],
                "message": "Inspection configuration ready" + (" (demonstration - not production-verified)"
                                                                if st["demonstration"] else "")}

    def assign_configuration(self, pid, vid, sel, reason):
        """Technical staff: validate a configuration for this variant, then store it as its assignment. Refused (with
        every reason) when it would not run: incompatible model / engine, unmapped class, draft or missing recipe."""
        from .. import engines
        if sel is None:
            return self.catalog.set_inspection_assignment(pid, vid, None, reason)
        sel = self.selection({**sel, "source": "assigned"})
        if sel["engine"] == engines.POC2 and sel["model_id"]:
            raise InspectionUnavailable("the POC2 engine uses its own detector - do not give a model id")
        if sel["revision"] is None:
            rev = self.catalog.active_revision(pid, vid)
            if rev is None:
                raise InspectionUnavailable("choose a recipe revision (this variant has no ACTIVE revision)")
            sel["revision"] = rev["revision"]
        st = self.task_status(pid, vid, sel)
        if st["live_blockers"]:
            raise InspectionUnavailable("this configuration cannot run: " + "; ".join(st["live_blockers"]))
        if sel["engine"] == engines.PLATFORM and (st["model"] or {}).get("status") != "approved":
            raise InspectionUnavailable(f"model {st['model']['name']} v{st['model']['version']} is "
                                        f"{st['model']['status'].upper()} - only an APPROVED platform model can be "
                                        "assigned for operators (candidates stay a technical option)")
        if st["revision"]["status"] == "superseded":
            raise InspectionUnavailable(f"recipe r{st['revision']['revision']} is superseded")
        return self.catalog.set_inspection_assignment(pid, vid, sel, reason)

    def task_status(self, pid, vid, sel=None):
        from .. import engines, tasktypes
        sel = self.selection(sel)
        p, v = self.catalog.get_variant(pid, vid)
        blockers, warnings, demo = [], [], []
        if sel["revision"] is not None:
            rev = self.catalog.get_revision(pid, vid, sel["revision"])
            if rev["status"] == "draft":
                blockers.append(f"recipe r{rev['revision']} is a DRAFT - submit it before inspecting with it")
            elif rev["status"] != "active":
                demo.append(f"recipe r{rev['revision']} is {rev['status'].replace('_', ' ')}, not ACTIVE")
        else:
            rev = self.catalog.active_revision(pid, vid)
            if rev is None and sel.get("source") in (CANDIDATE_TEST, "assigned", "production"):
                # a deployed model / candidate test runs on the newest SUBMITTED packet list when no revision is ACTIVE
                # (labelled in the result: recipe not verified); never a draft
                subm = [r for r in self.catalog.list_revisions(pid, vid) if r["status"] not in ("draft", "superseded")]
                if subm:
                    rev = subm[-1]
                    demo.append(f"recipe r{rev['revision']} is {rev['status'].replace('_', ' ')}, not ACTIVE")
        task = tasktypes.task_of(rev)
        tt = tasktypes.get(task)
        engine_info, cmap = None, {}
        if sel["engine"] == engines.POC2:
            demo.insert(0, "proven POC2 pipeline (demonstration engine, not a registry model)")
            spec = None
            if task != "detection":
                blockers.append("the POC2 engine inspects detection recipes only")
                model = None
            else:
                engine_info = engines.poc2_info(self.cfg)
                model = None
                if not engine_info["available"]:
                    blockers.append(engine_info["error"])
                else:
                    model = engines.poc2_record(self.cfg)
                    s = engine_info["specialist"]
                    spec = {"id": "poc2-specialist", "name": "POC2 P2/P3 MobileNetV3 ONNX (proven)", "md5": s["md5"]} \
                        if s["exists"] and s["enabled"] else None
        else:
            dep = self.deployed_for(pid, vid, task)[0]
            model = self.registry.get_model(sel["model_id"]) if sel["model_id"] else dep
            spec = self.specialists.deployed() if self.specialists and task == "detection" else None
            if model is not None and (dep is None or model["id"] != dep["id"]):
                demo.append(f"model {model['name']} v{model['version']} is {model['status'].upper()}, not deployed "
                            "for this product - results are not production results")
        if rev is None:
            blockers.append("this product has no submitted recipe (packet list) - submit its recipe in Products & "
                            "Recipes")
        candidate = sel.get("source") == CANDIDATE_TEST
        if candidate and model is not None:
            if model.get("status") == "rejected":
                blockers.append(f"model {model['name']} v{model['version']} is REJECTED - it cannot be tested")
            demo.insert(0, "CANDIDATE TEST - the results are test output only: never a production decision, recorded "
                           "separately from production records")
        if model is None and sel["engine"] == engines.PLATFORM:
            blockers.append("No deployed model available for this product - approve a model and deploy it to this "
                            "product in Model Registry")
        expected = self.catalog.expected_counts(rev) if rev else {}
        if rev:                                          # class identity = packet-type ownership, never a name
            for x in self.catalog.class_ownership(pid, [r["class_name"] for r in rev.get("packets", [])]):
                blockers.append(f"recipe r{rev['revision']} uses a packet this product does not own: {x['message']}")
        if model is not None and sel["engine"] == engines.PLATFORM:
            for why in self.model_provenance(model, pid, vid):
                blockers.append(f"the selected model is not compatible: {why}")
        if rev and model and sel["engine"] == engines.POC2:
            probs, cmap = engines.compatibility(self.cfg, self.catalog, rev, engines.POC2, model["classes"])
            blockers += [f"POC2 engine is not compatible with this recipe: {x}" for x in probs]
            fam = set()
            try:
                from ..pipeline_adapter import poc2_native_classes
                fam = poc2_native_classes(self.cfg)
            except Exception:
                pass
            if fam & set(cmap.values()) and spec is None:
                blockers.append("the recipe needs the POC2 P2/P3 specialist, which is missing or disabled in POC2's "
                                "config - P2/P3 identity would be unverified")
        elif rev and model:
            if not self.registry.weights_path(model["id"]).exists():
                blockers.append("the deployed model's weights file is missing - restore it from a backup")
            for why in self.registry.compatibility(model, self.catalog.required_classes(rev), task):
                blockers.append(f"the selected model is not compatible: {why} - retraining / replacement required")
            cmap = {c: c for c in expected}
            ver = rev.get("verification") or {}
            if ver.get("model_id") and ver["model_id"] != model["id"]:
                warnings.append(f"recipe r{rev['revision']} was verified with another model; re-verification with "
                                f"the deployed model is recommended")
        # ---- product-specific identity verification (services/verification.py): the product's own classifier
        # replaces the platform-wide specialist; configured but unusable = BLOCKED, never a silent fallback
        verification = {"mode": "YOLO only", "version": None}
        vsvc = getattr(self, "verification", None)
        if candidate and sel.get("verification_calibration") and vsvc is not None:
            # CANDIDATE TEST with a calibrated, not yet approved classifier of THIS product (never activated)
            try:
                prop = vsvc.proposal_from_calibration(sel["verification_calibration"])
                cal = vsvc.get_calibration(sel["verification_calibration"])
                body = {**vsvc.normalize(pid, vid, prop), "version": None}
                if (cal["product_id"], cal["variant_id"]) != (pid, vid):
                    raise ValueError("the calibration belongs to another product variant")
                if model is not None and cal["detection_model_id"] != model["id"]:
                    raise ValueError(f"the calibration was made for detection model {cal['detection_model_id']}, "
                                     f"not {model['id']}")
                vh, vi = vsvc.handle_for(pid, vid, body)
                if vi.get("error"):
                    raise ValueError(vi["error"])
                verification = {"mode": "YOLO + MobileNet verification (CANDIDATE classifier)", "version": None,
                                "candidate_body": body, "calibration_id": cal["id"], "groups": body["groups"],
                                "classifier": vi.get("classifier")}
                spec = self.specialists.get(body["classifier_id"])
                demo.append(f"identity verification: CANDIDATE classifier {spec['name']} ({spec['status']}) - "
                            "not approved, used only in this test")
            except Exception as e:
                blockers.append(f"candidate identity verification unusable: {e}")
        elif vsvc is not None and sel["engine"] == engines.PLATFORM and task == "detection":
            act = vsvc.active(pid, vid)
            if act:
                vh, vi = vsvc.handle_for(pid, vid)
                verification = {"mode": vi["mode"], "version": act["version"], "groups": act["groups"],
                                "classifier": vi.get("classifier"), "error": vi.get("error")}
                if vi.get("error"):
                    blockers.append(vi["error"])
                else:
                    spec = self.specialists.get(act["classifier_id"])
                if candidate and model is not None and act.get("detection_model_id") not in (None, model["id"]):
                    # the product's verification was calibrated for another detector: the candidate runs YOLO only
                    verification = {"mode": "YOLO only", "version": None,
                                    "note": f"identity verification v{act['version']} belongs to detection model "
                                            f"{act['detection_model_id']} - the candidate test runs YOLO only"}
                    spec = None
                    blockers[:] = [b for b in blockers if b != vi.get("error")]
                elif model is not None and act.get("detection_model_id") and act["detection_model_id"] != model["id"]:
                    # calibrated for ANOTHER detector: never used with this one (its fusion was tuned on the other
                    # detector's outputs). Required by the product -> blocked; otherwise detector-only, said plainly.
                    msg = (f"identity verification v{act['version']} was calibrated for detection model "
                           f"{act['detection_model_id']}, not {model['id']} - re-calibrate it with this model "
                           "(Products & Recipes -> Identity verification)")
                    blockers[:] = [b for b in blockers if b != vi.get("error")]
                    spec = None
                    if vsvc.required(pid, vid):
                        blockers.append(msg + "; it is set as REQUIRED for this product")
                    else:
                        verification = {"mode": "YOLO only", "version": None, "stale_version": act["version"],
                                        "note": msg + " - until then inspection runs detector-only (YOLO)"}
                        warnings.append(verification["note"])
        tr = getattr(self, "training", None)
        if tr is not None and tr.running_job() is not None:
            msg = ("a training job is running on this computer - live inspection competes for the CPU and may drop "
                   "frames (stop the training for representative results)")
            if ((self.cfg.get("resources") or {}).get("live_during_training") or "warn") == "block":
                blockers.append(msg)
            else:
                warnings.append(msg)
        placement = self.catalog.placement_rules(rev, self.cfg) if rev else {}
        hidden = sorted(c for c, r in placement.items() if r["mode"] == "hidden_after_placement")
        if hidden:
            warnings.append(f"{', '.join(hidden)}: hidden after placement - a single image cannot confirm the "
                            "placement (reported UNVERIFIABLE -> UNCERTAIN unless seen with placement confidence); "
                            "live mode tracks the placement over the cycle")
        if sel["engine"] == engines.PLATFORM and rev and set(expected) & self._p2p3() and spec is None and \
                verification["mode"] == "YOLO only":
            warnings.append("no identity specialist in use: results of the classes it should check will be UNCERTAIN")
        live_blockers = list(blockers)
        if "live" not in tt.modes:
            live_blockers.append(f"live mode is not available for {task} tasks (image mode only)")
        else:
            ok, msg = engine_status(self.cfg)
            if not ok:
                live_blockers.append(f"POC2 engine unavailable: {msg}")
        return {"product": p, "variant": v, "revision": rev, "model": model, "specialist": spec, "expected": expected,
                "verification": verification, "candidate_test": candidate,
                # what identifies the packets, for display: the product's classifier, else the platform-wide
                # specialist when it acts on this recipe's classes (e.g. POC2's P2/P3), else YOLO alone
                "pipeline": verification["mode"] if verification["mode"] != "YOLO only" else (
                    f"YOLO + identity specialist ({spec['name']})" if spec and set(expected) & self._p2p3()
                    else "YOLO only"),
                "placement": placement, "engine": sel["engine"], "selection": sel, "engine_info": engine_info,
                "class_map": cmap, "demonstration": bool(demo), "demonstration_reasons": demo,
                "task_type": task, "blockers": blockers, "warnings": warnings, "image_ready": not blockers,
                "live_blockers": live_blockers, "live_ready": not live_blockers}

    def _p2p3(self):
        """Classes the deployed identity specialist acts on (empty when none is deployed)."""
        if self.evaluation is None:
            return set()
        try:
            handle, rec = self.evaluation.specialist_handle("deployed")
            if handle is None:
                rec = self.specialists.deployed() if self.specialists else None
                return set(self.catalog.specialist_aliases()) if rec else set()
            al = self.catalog.specialist_aliases()
            names = set(self.catalog.class_names()) | set(al)
            if getattr(handle, "kind", "") == "poc2_p2p3":
                names |= set(p2p3_classes(self.cfg, al))
            return {c for c in names if handle.family_of(c, al) is not None}
        except Exception:
            return set(self.catalog.specialist_aliases())

    @staticmethod
    def slot_labels(revision):
        return {x["class_name"]: x["slot"] for x in revision["packets"]}

    # ================================================================ image mode
    def inspect_image(self, pid, vid, image_bgr, source="image", record=True, sel=None):
        from .. import engines
        st = self.task_status(pid, vid, sel)
        if not st["image_ready"]:
            raise InspectionUnavailable("; ".join(st["blockers"]))
        rev, model = st["revision"], st["model"]
        rules = rev["rules"]
        blockers = []
        if st.get("engine") == engines.POC2:
            # POC2's OWN Detector and P2/P3 specialist + fusion (packet_vision code); classes mapped by catalog data
            t0 = time.perf_counter()
            det = engines.poc2_detector(self.cfg)
            dets_e = [{"class_name": d.name, "conf": float(d.conf), "box": [float(x) for x in d.box]}
                      for d in det.detect(image_bgr)]
            handle = engines.poc2_specialist(self.cfg)
            cmap = st["class_map"]
            final_e, info = run_pipeline_on_image(self.cfg, image_bgr, dets_e, handle,
                                                  [cmap[c] for c in st["expected"]], {}, model)
            ms = (time.perf_counter() - t0) * 1000
            back = {e: c for c, e in cmap.items()}
            final = [{**f, "class_name": back.get(f["class_name"], f["class_name"]), "engine_class": f["class_name"]}
                     for f in final_e]
            dets = [{**d, "class_name": back.get(d["class_name"], d["class_name"]), "engine_class": d["class_name"]}
                    for d in dets_e]
            if st["specialist"] is None and set(cmap.values()) & set(handle.targets()):
                blockers.append("POC2 P2/P3 specialist unavailable")
            elif set(cmap.values()) & set(handle.targets()) and not handle.available:
                blockers.append(f"POC2 P2/P3 specialist unavailable ({handle.status})")
        else:
            loaded = self.models.get(model["id"])
            if st["task_type"] == "classification":
                return self._inspect_classification(st, loaded, image_bgr, source, record)
            t0 = time.perf_counter()
            dets = loaded.predict(image_bgr)
            ver = st.get("verification") or {}
            if ver.get("mode", "YOLO only") != "YOLO only":
                handle, vi = self.verification.handle_for(pid, vid, ver.get("candidate_body"))   # re-checked
                if vi.get("error"):
                    blockers.append(vi["error"])
                final, info = run_pipeline_on_image(self.cfg, image_bgr, dets, handle, list(st["expected"]), {},
                                                    model)
            else:
                handle, spec = (self.evaluation.specialist_handle("deployed") if self.evaluation else (None, None))
                final, info = run_pipeline_on_image(self.cfg, image_bgr, dets, handle, list(st["expected"]),
                                                    self.catalog.specialist_aliases(), model)
                if set(st["expected"]) & self._p2p3() and (handle is None or not handle.available):
                    blockers.append("P2/P3 specialist unavailable")
            ms = (time.perf_counter() - t0) * 1000
        if info["error"]:
            blockers.append(info["error"])
        verdict = image_verdict(st["expected"], final, rules, st.get("placement"),
                                float(self.cfg["live"]["uncertain_margin"]), self.slot_labels(rev), blockers)
        res = {**verdict, "detections": final, "detector_detections": dets, "trace": info["trace"],
               "specialist_applied": info["specialist_applied"], "inference_ms": round(ms, 1),
               "model_id": model["id"], "model_version": model["version"], "model_name": model["name"],
               "model_md5": model["md5"], "model_status": model.get("status"), "revision": rev["revision"],
               "revision_status": rev.get("status", "active"), "engine": st.get("engine", engines.PLATFORM),
               "demonstration": bool(st.get("demonstration")),
               "demonstration_reasons": st.get("demonstration_reasons", []), "class_map": st.get("class_map", {}),
               "specialist": st.get("specialist") and {k: st["specialist"].get(k) for k in ("id", "name", "md5")},
               "verification": st.get("verification"),
               "at": now_iso(), "source": source, "record_error": None,
               "annotated": draw_detections(image_bgr, final, st["expected"], rules["min_confidence"])}
        if record:
            try:
                self.append_record("image", st, verdict, source, ms)
            except RecordWriteError as e:
                res["record_error"] = str(e)
        return res

    def _inspect_classification(self, st, loaded, image_bgr, source, record):
        rev, model, rules = st["revision"], st["model"], st["revision"]["rules"]
        t0 = time.perf_counter()
        preds = loaded.predict(image_bgr)
        ms = (time.perf_counter() - t0) * 1000
        verdict = evaluate_label(self.catalog.outcomes(rev), preds, rules["min_confidence"], self.slot_labels(rev))
        res = {**verdict, "detections": [], "detector_detections": [], "predictions": preds[:5], "trace": [],
               "specialist_applied": 0, "inference_ms": round(ms, 1), "model_id": model["id"],
               "model_version": model["version"], "revision": rev["revision"], "at": now_iso(), "source": source,
               "record_error": None, "task_type": "classification", "annotated": _label_banner(image_bgr, verdict)}
        if record:
            try:
                self.append_record("image", st, verdict, source, ms)
            except RecordWriteError as e:
                res["record_error"] = str(e)
        return res

    # ================================================================ records
    def append_record(self, mode, st, verdict, source, inference_ms=None, engine_cycle_id=""):
        now = datetime.now()
        path = self.records_dir / now.strftime("%Y-%m-%d") / "inspection_records.csv"
        if st.get("candidate_test"):                         # test output: its own file, never production records
            path = self.records_dir / CANDIDATE_DIR / now.strftime("%Y-%m-%d") / "candidate_test_records.csv"
            mode = f"{mode} CANDIDATE TEST"
        rev, model, spec = st["revision"], st["model"], st.get("specialist")
        if st.get("demonstration") and not st.get("candidate_test"):
            mode = f"{mode} DEMO [{st.get('engine', 'platform')}]"
        src = (st.get("selection") or {}).get("source")
        if src == "override":                               # a technician's explicit selection (not the deployment)
            mode = f"{mode} [{src} configuration]"
        row = {"Timestamp": now.strftime("%Y-%m-%d %H:%M:%S"), "Mode": mode, "Product": st["product"]["name"],
               "Variant": st["variant"]["name"],
               "Recipe Revision": rev["revision"] if rev.get("status", "active") == "active"
               else f"{rev['revision']} ({rev['status']})",
               "Model ID": model["id"],
               "Model Version": model["version"], "Model MD5": model["md5"],
               "Specialist MD5": spec["md5"] if spec else "-", "Source": source,
               "Result": verdict["result"], "Reasons": " | ".join(verdict["reasons"]) or (
                   "All expected packets present" if "label" not in verdict else f"label {verdict['label']}"),
               "Expected": _fmt(verdict["expected"]), "Detected": _fmt(verdict["detected"]),
               "Missing": _fmt(verdict["missing"]), "Duplicates": _fmt(verdict["duplicates"]),
               "Unexpected": _fmt(verdict["unexpected"]), "Uncertain": _fmt(verdict.get("uncertain") or {}),
               "Min Confidence": rev["rules"]["min_confidence"],
               "Inference (ms)": "" if inference_ms is None else round(inference_ms, 1),
               "Engine Cycle ID": engine_cycle_id}
        buf = io.StringIO()
        csv.DictWriter(buf, fieldnames=RECORD_COLUMNS, lineterminator="\r\n").writerow(row)
        try:
            with _rec_lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                new = not path.exists() or path.stat().st_size == 0
                if not new:
                    with open(path, "rb") as fh:
                        fh.seek(-1, os.SEEK_END)
                        torn = fh.read(1) != b"\n"         # last row cut by a crash / power loss
                    with open(path, encoding="utf-8-sig", newline="") as fh:
                        header = next(csv.reader(fh), [])
                    if header != RECORD_COLUMNS:            # older schema: continue in a new file, never shift columns
                        path = path.with_name("inspection_records_v2.csv")
                        new = not path.exists() or path.stat().st_size == 0
                        torn = False
                with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
                    if new:
                        fh.write(",".join(RECORD_COLUMNS) + "\r\n")
                    elif torn:
                        fh.write("\r\n")
                    fh.write(buf.getvalue())
                    fh.flush()
                    os.fsync(fh.fileno())
        except OSError as e:
            raise RecordWriteError(f"inspection record NOT saved ({path}): {e}") from e
        return row

    def read_records(self, day=None, limit=200):
        day = day or datetime.now().strftime("%Y-%m-%d")
        rows = []
        for name in ("inspection_records.csv", "inspection_records_v2.csv"):
            path = self.records_dir / day / name
            if not path.exists():
                continue
            with _rec_lock, open(path, encoding="utf-8-sig", newline="") as fh:
                for r in csv.DictReader(fh):
                    if r.get("Timestamp") and r.get("Result") in ("PASS", "FAIL", "UNCERTAIN"):
                        rows.append(r)                       # a torn row (crash mid-write) is skipped, not fatal
        return sorted(rows, key=lambda r: r["Timestamp"])[::-1][:limit]

    # ================================================================ live mode
    def open_live(self, pid, vid, sel=None):
        """Build the POC2 live engine with the selected engine / model / recipe (default: deployed + active; slow)."""
        if self.live is not None:
            raise InspectionUnavailable("a live session is already open")
        st = self.task_status(pid, vid, sel)
        if not st["live_ready"]:
            raise InspectionUnavailable("; ".join(st["live_blockers"]))
        from ..inspection_engine.config import engine_for_variant
        if engine_for_variant(self.cfg, pid, vid, candidate=bool(st.get("candidate_test"))) == "v2":
            # inspection engine v2 for this variant (platform_config.yaml inspection_engine.variants)
            from ..inspection_engine.live_session import LiveSessionV2
            self.live = LiveSessionV2(self, st)
        else:
            self.live = LiveSession(self, st)
        return self.live

    def close_live(self):
        if self.live is not None:
            self.live.close()
            self.live = None


def _jsonable(x):
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return str(x)


class CandidateTrace:
    """Per-frame record of a CANDIDATE TEST session (records/candidate_tests/<day>/<session>.jsonl): time, product /
    variant, model id / version / md5, every detection (class, confidence, box, track state), the frame's timing and
    any processing error. Wraps the session's own pipeline instance (POC2 code unchanged); test output only."""

    FRAME_EVERY_S, MAX_SAVED_FRAMES = 1.0, 1200

    def __init__(self, root, st, every_s=0.5, save_frames=False):
        import json as _json
        self._json = _json
        now = datetime.now()
        self.id = "ct_" + now.strftime("%Y%m%d_%H%M%S")
        self.path = Path(root) / now.strftime("%Y-%m-%d") / f"{self.id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.every_s, self._last = float(every_s), 0.0
        self.frames, self.logged, self.errors = 0, 0, 0
        # diagnostic frames (opt-in): the exact frames the engine received, next to the trace - test output only,
        # for offline analysis (tools/diagnose_candidate.py); never imported into a dataset
        self.frame_dir = self.path.with_name(f"{self.id}_frames") if save_frames else None
        self.saved_frames, self._last_saved = 0, 0.0
        if self.frame_dir is not None:
            self.frame_dir.mkdir(parents=True, exist_ok=True)
        self.head = {"product_id": st["product"]["id"], "variant_id": st["variant"]["id"],
                     "model_id": st["model"]["id"], "model_version": st["model"]["version"],
                     "model_md5": st["model"].get("md5"), "model_status": st["model"].get("status"),
                     "revision": st["revision"]["revision"], "revision_status": st["revision"].get("status"),
                     "verification": st.get("pipeline") or (st.get("verification") or {}).get("mode", "YOLO only"),
                     "verification_calibration": (st.get("verification") or {}).get("calibration_id"),
                     "diagnostic_frames": str(self.frame_dir) if self.frame_dir is not None else None}
        self._fh = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self._write({"event": "start", **self.head})

    def _write(self, rec):
        with self._lock:
            if self._fh.closed:
                return
            self._fh.write(self._json.dumps({"at": datetime.now().isoformat(timespec="milliseconds"), **rec},
                                            default=str) + "\n")
            self._fh.flush()

    def wrap(self, pipe):
        orig = pipe.process

        def process(frame, t):
            self.frames += 1
            try:
                views = orig(frame, t)
            except Exception as e:
                self.errors += 1
                self._write({"event": "error", "error": repr(e)})
                raise
            now = time.monotonic()
            if now - self._last >= self.every_s:
                self._last = now
                self.logged += 1
                st = dict(getattr(pipe, "last_frame_stats", {}) or {})
                image = self._save_frame(frame, now)
                self._write({"event": "frame", "frame": self.frames, "cycle_state": getattr(pipe.cycle, "state", None),
                             "cycle_id": getattr(pipe.cycle, "cycle_id", None), "image": image,
                             "detections": [{"class_name": getattr(v, "class_name", None) or getattr(v, "name", None),
                                             "conf": round(float(getattr(v, "conf", 0.0)), 4),
                                             "state": str(getattr(v, "status", getattr(v, "state", ""))),
                                             "track_id": getattr(v, "track_id", None),
                                             "verification": _jsonable(getattr(v, "spec", None)),
                                             "box": [round(float(x), 1) for x in getattr(v, "box", ())]}
                                            for v in views or []],
                             "inference_ms": round(float(st.get("total_ms") or 0.0), 1),
                             "tracking_error": st.get("tracking_error")})
            return views
        pipe.process = process

    def _save_frame(self, frame, now):
        """JPEG of the frame as the engine received it (BGR array), throttled and capped; None when not saved."""
        if self.frame_dir is None or self.saved_frames >= self.MAX_SAVED_FRAMES or \
                now - self._last_saved < self.FRAME_EVERY_S or getattr(frame, "shape", None) is None:
            return None
        try:
            import cv2
            name = f"frame_{self.frames:06d}.jpg"
            if not cv2.imwrite(str(self.frame_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                return None
        except Exception:                                   # a failed save never disturbs the live inspection
            return None
        self.saved_frames += 1
        self._last_saved = now
        return name

    def cycle(self, verdict):
        self._write({"event": "cycle", "result": verdict.get("result"), "reasons": verdict.get("reasons"),
                     "detected": verdict.get("detected"), "uncertain": verdict.get("uncertain"),
                     "missing": verdict.get("missing"), "duplicates": verdict.get("duplicates")})

    def summary(self):
        return {"id": self.id, "frames": self.frames, "logged": self.logged, "errors": self.errors,
                "saved_frames": self.saved_frames, "frame_dir": str(self.frame_dir) if self.frame_dir else None,
                "model": f"{self.head['model_id']} v{self.head['model_version']}"}

    def close(self):
        self._write({"event": "stop", **self.summary()})
        with self._lock:
            self._fh.close()


def open_source(camera_index=None, video_path=None, width=1280, height=720):
    """Open a camera or a video file and read its first frame -> (capture, name, first frame, fps; 0 for cameras).
    Every failure raises InspectionUnavailable with an operator-readable reason (never an empty / black stream)."""
    import cv2
    if video_path:
        if not os.path.exists(str(video_path)) or os.path.getsize(str(video_path)) == 0:
            raise InspectionUnavailable(f"video file is empty or missing: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        name = os.path.basename(str(video_path))
    else:
        return _open_camera(int(camera_index or 0), width, height)
    if not cap.isOpened():
        cap.release()
        raise InspectionUnavailable(f"cannot open {name}")
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise InspectionUnavailable(f"{name} delivers no frames")
    return cap, name, frame, (cap.get(cv2.CAP_PROP_FPS) if video_path else 0)


BLACK_MEAN = 3.0          # mean grey level (0-255) below which a camera frame is black, not a picture


def _open_camera(idx, width, height, attempts=3, settle_s=2.0):
    """The station camera at the requested size (vision_platform/camera.py: DirectShow on Windows, V4L2 or the
    Raspberry Pi camera module on Linux). A camera that another program still holds (a browser tab that just released
    it, Teams, the Camera app) or a closed privacy shutter delivers only BLACK frames, slowly: that is retried (the
    other program needs a moment to let go) and then refused with the reason - never a blank stream."""
    from .. import camera
    name, backend = f"camera {idx}", camera.backend_for(idx)
    if backend in ("picamera2", "rpicam"):
        settle_s = max(settle_s, 3.0)                 # libcamera's auto exposure needs a moment after start
    for attempt in range(attempts):
        try:
            cap, backend = camera.open_capture(idx, width, height)
        except Exception as e:  # noqa: BLE001 - picamera2 / libcamera errors arrive as exceptions
            raise InspectionUnavailable(f"cannot open {name} ({backend}: {e}) - {camera.help_text(backend)}")
        if not cap.isOpened():
            cap.release()
            raise InspectionUnavailable(f"cannot open {name} ({backend}) - {camera.help_text(backend)}")
        name = f"camera {idx} ({backend})"
        end, got = time.monotonic() + settle_s, False  # the first frames may be dark while the exposure settles
        while time.monotonic() < end:
            ok, frame = cap.read()
            if ok and frame is not None:
                got = True
                if float(frame.mean()) > BLACK_MEAN:
                    return cap, name, frame, 0
        why = cap.last_error() if hasattr(cap, "last_error") else ""   # rpicam-vid's own message
        cap.release()
        if not got:
            raise InspectionUnavailable(f"{name} delivers no frames{f' ({why})' if why else ''} - "
                                        f"{camera.help_text(backend)}")
        time.sleep(1.0)                               # held by another program: give it time to release the camera
    raise InspectionUnavailable(f"{name} delivers only black frames - {camera.help_text(backend)}")


class FrameRecorder:
    """Frames of a live session as the engine receives them, throttled (every `every_s` seconds, at most
    `max_frames`), written as high-quality JPEG with their order, time and real resolution."""

    def __init__(self, root, condition, every_s, max_frames, note):
        import threading
        from ..storage import new_id
        self.id = new_id("rec")[-21:].replace("rec_", "")
        self.dir = Path(root) / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.condition, self.every_s, self.max_frames, self.note = condition, max(0.05, every_s), max_frames, note
        self.frames, self.t0, self.last, self.n_seen, self.active = [], None, None, 0, True
        self._lock = threading.Lock()

    def offer(self, frame):
        import time as _t
        now = _t.monotonic()
        with self._lock:
            self.n_seen += 1
            if not self.active or len(self.frames) >= self.max_frames:
                self.active = False
                return
            if self.last is not None and now - self.last < self.every_s:
                return
            self.last = now
            if self.t0 is None:
                self.t0 = now
            k = len(self.frames)
        try:
            import cv2
            img = frame.to_ndarray(format="bgr24")
            name = f"frame_{k:05d}.jpg"
            cv2.imwrite(str(self.dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with self._lock:
                self.frames.append({"file": name, "frame_index": self.n_seen, "t": round(now - self.t0, 3),
                                    "size": f"{img.shape[1]}x{img.shape[0]}"})
        except Exception:                                    # a failed save never disturbs the live video
            pass

    def state(self):
        with self._lock:
            return {"id": self.id, "condition": self.condition, "frames": len(self.frames), "max_frames": self.max_frames,
                    "active": self.active, "every_s": self.every_s,
                    "resolution": self.frames[-1]["size"] if self.frames else None}

    def stop(self):
        with self._lock:
            self.active = False
        return self.state()

    def discard(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)


def _platform_pipeline(service, st, require_start=True, first_cycle_number=1, placement=None):
    """THE platform live engine of a product (deployed model + its identity verification or the P2/P3 specialist,
    the recipe's tracking settings) - used by Live Inspection and by the recognition diagnostics, so both run the same
    code path. Returns (pipe, blockers, mode)."""
    from .live_engine import EngineBuildError, build_pipeline
    reg, model, spec = service.registry, st["model"], st.get("specialist")
    rules = st["revision"]["rules"]
    placement = placement if placement is not None else (st.get("placement") or
                                                         service.catalog.placement_rules(st["revision"], service.cfg))
    ver = st.get("verification") or {}
    if ver.get("mode", "YOLO only") != "YOLO only":
        # the product's identity classifier replaces the specialist step of the live engine
        vh, vi = service.verification.handle_for(st["product"]["id"], st["variant"]["id"], ver.get("candidate_body"))
        if vi.get("error"):
            raise EngineBuildError(vi["error"])
        pipe, blockers, mode = build_pipeline(
            service.cfg, model, reg.weights_path(model["id"]), service.models.get(model["id"]), st["expected"], rules,
            None, require_start=require_start, first_cycle_number=first_cycle_number, aliases={}, placement=placement)
        from ..pipeline_adapter import existence_gate
        vh.engine_hook(pipe, None, existence_gate(service.cfg))
        mode += (f" + identity verification v{ver['version']}" if ver.get("version") is not None else
                 " + identity verification (CANDIDATE classifier)")
        return pipe, blockers, mode
    return build_pipeline(
        service.cfg, model, reg.weights_path(model["id"]), service.models.get(model["id"]), st["expected"], rules,
        service.specialists.weights_path(spec["id"]) if spec else None, require_start=require_start,
        first_cycle_number=first_cycle_number, aliases=service.catalog.specialist_aliases(), placement=placement)


InspectionService.platform_pipeline = _platform_pipeline


class LiveSession:
    """POC2 LiveInspector (newest-frame AI worker, watchdog) around the recipe-configured POC2 pipeline, plus a frame
    source thread (camera or video). No Qt here: frames go to `on_frame`, errors to `last_error`."""

    def __init__(self, service, st):
        from packet_vision.inspection_log import InspectionLog
        from packet_vision.live import LiveInspector
        from .live_engine import EngineBuildError, build_pipeline
        self.service, self.st = service, st
        self.fingerprint = service.config_fingerprint(st)
        from .. import engines
        reg, model, spec = service.registry, st["model"], st.get("specialist")
        self.rules = st["revision"]["rules"]
        self.labels = InspectionService.slot_labels(st["revision"])
        self.candidate = bool(st.get("candidate_test"))
        self.log = InspectionLog(service.records_dir / CANDIDATE_DIR if self.candidate else service.records_dir,
                                 station="CT" if self.candidate else "PL")
        placement = st.get("placement") or service.catalog.placement_rules(st["revision"], service.cfg)
        if st.get("engine") == engines.POC2:
            # POC2's own Detector + specialist (its config weights) + its tracker / cycle, in POC2's class space
            cm = st["class_map"]
            self.to_engine, self.from_engine = dict(cm), {e: c for c, e in cm.items()}
            self.expected = {cm[c]: q for c, q in st["expected"].items()}
            self.labels = {cm[c]: s for c, s in self.labels.items()}
            if self.rules.get("optional"):                   # optional packets, in the engine's class names too
                self.rules = {**self.rules, "optional": {cm[c]: q for c, q in self.rules["optional"].items() if cm.get(c)}}
            info = st["engine_info"]
            self.pipe, self.blockers, self.mode = build_pipeline(
                service.cfg, model, info["detector"]["path"], None, self.expected, self.rules,
                info["specialist"]["path"] if spec else None, require_start=True,
                first_cycle_number=self.log.next_cycle_number(), aliases={},
                placement={cm[c]: r for c, r in placement.items()}, detector=engines.poc2_detector(service.cfg))
        else:
            self.to_engine = self.from_engine = None
            self.expected = st["expected"]
            self.pipe, self.blockers, self.mode = service.platform_pipeline(
                st, require_start=True, first_cycle_number=self.log.next_cycle_number(), placement=placement)
        self.review = None                                   # the last finished cycle's frozen evidence + review
        self._best = {"cycle": None, "frame": None, "boxes": {}}
        self._keep_review_frame()
        self.pipe.result_listeners.append(self.log.append)
        self.pipe.result_listeners.append(self._on_result)
        self.trace = CandidateTrace(service.records_dir / CANDIDATE_DIR, st,
                                    save_frames=bool((st.get("selection") or {}).get("diagnostic_frames"))) \
            if self.candidate else None
        if self.trace is not None:
            self.trace.wrap(self.pipe)
        self.insp = LiveInspector(self.pipe)
        self.insp.log = self.log
        self.on_frame = None
        self.on_source_end = None
        self._src_thread, self._stop = None, False
        self.source_name = None
        self.last_result = None
        self.last_error = None
        self.frames_read = 0
        import uuid
        self.session_id = uuid.uuid4().hex[:10]
        self.previous_cycle = None                           # the last FINALIZED + persisted cycle (stays visible)
        self.totals = service.cycle_log.totals(candidate=self.candidate)

    def _verdict(self):
        from .. import engines
        from .live_engine import recipe_verdict
        v = recipe_verdict(self.pipe, self.expected, self.rules, self.labels, self.service.cfg["live"], self.blockers)
        return engines.map_verdict(v, self.from_engine) if self.from_engine else v

    def _keep_review_frame(self):
        """The frame of the current cycle in which most tracks were visible, with their boxes (for an annotation the
        operator may explicitly save after reviewing). Reset with every new cycle."""
        from packet_vision.cycle import COLLECTING
        orig, pipe, best = self.pipe.process, self.pipe, self._best

        def process(frame, t):
            views = orig(frame, t)
            if pipe.cycle.state == COLLECTING:
                if best["cycle"] != pipe.cycle.cycle_id:
                    best.update(cycle=pipe.cycle.cycle_id, frame=None, boxes={})
                vis = {o.id: [round(float(v), 1) for v in o.box] for o in pipe.tracker.objects.values()
                       if o.last_seen == t}
                if vis and len(vis) >= len(best["boxes"]):
                    best.update(frame=frame.copy(), boxes=vis)
            return views
        self.pipe.process = process

    def _review_classes(self):
        exp = dict(self.expected)
        exp.update(self.rules.get("optional") or {})
        return list(exp)

    def _freeze_review(self, v, rec):
        from .detection_review import change_list, track_rows
        state = getattr(self.pipe, "platform_cycle", None)
        if state is None or state.cycle_id != self.pipe.cycle.cycle_id:
            self.review = None
            return
        best = self._best if self._best["cycle"] == self.pipe.cycle.cycle_id else {"frame": None, "boxes": {}}
        self.review = {"frozen": state.freeze(self.pipe.tracker.covisible_frames),
                       "rows": track_rows(self.pipe, state, self.from_engine),
                       "changes": change_list(self.pipe, state, self.from_engine),
                       "model_result": v, "cycle": self.log.cycle_label(rec), "decisions": None, "reviewed": None,
                       "frame": best["frame"], "frame_boxes": dict(best["boxes"]), "saved_image": None}

    def review_state(self):
        r = self.review
        if r is None:
            return None
        return {k: r[k] for k in ("rows", "changes", "model_result", "cycle", "decisions", "reviewed", "saved_image")} |             {"classes": [(self.from_engine or {}).get(c, c) for c in self._review_classes()],
             "frame_available": r["frame"] is not None}

    def apply_review(self, decisions):
        """The operator's decisions on the finished cycle -> reviewed result (a person's decision, stored with the
        inspection records; the model's own result stays unchanged)."""
        from .. import engines
        from .cycle_state import reviewed_verdict
        from .detection_review import entry, save_review
        if self.review is None:
            raise InspectionUnavailable("no finished cycle to review - finish the inspection first")
        dec = {}
        for tid, d in (decisions or {}).items():
            d = dict(d or {})
            if d.get("action") == "correct" and self.to_engine:
                d["class"] = self.to_engine.get(d.get("class"), d.get("class"))
            dec[str(tid)] = d
        try:
            v = reviewed_verdict(self.review["frozen"], dec, self._review_classes(), self.rules["fail_on_unexpected"],
                                 self.labels, list(self.blockers), optional=self.rules.get("optional"))
        except ValueError as e:
            raise InspectionUnavailable(str(e))
        if self.from_engine:
            v = engines.map_verdict(v, self.from_engine)
        v["decided_by"] = "operator review"
        self.review.update(decisions=decisions, reviewed=v)
        save_review(self.service.records_dir / CANDIDATE_DIR if self.candidate else self.service.records_dir,
                    entry(self.st, self.review["model_result"], v, decisions, self.review["rows"],
                          self.review["changes"], self.review["cycle"]))
        return self.review_state()

    def save_review_annotation(self):
        """Explicit operator action: the review frame + the reviewed boxes become a NEW dataset image of this
        product (annotation source: live review). Never done automatically; the model's weights are not touched."""
        from .detection_review import annotation_boxes
        r = self.review
        if r is None or r["reviewed"] is None:
            raise InspectionUnavailable("review the cycle first")
        if r["frame"] is None:
            raise InspectionUnavailable("no frame of this cycle is available")
        boxes = annotation_boxes(r["rows"], r["decisions"], r["frame_boxes"])
        ds = self.service.datasets
        image_id = ds.add_frame(r["frame"], {"product_id": self.st["product"]["id"],
                                             "variant_id": self.st["variant"]["id"], "note": f"live review {r['cycle']}"})
        if ds.get_annotation(image_id) is None:
            ds.save_annotation(image_id, boxes, negative=not boxes)
        r["saved_image"] = image_id
        return {"image_id": image_id, "boxes": len(boxes)}

    def _on_result(self, rec):
        v = self._verdict()
        self._freeze_review(v, rec)
        v["record_error"] = None
        if self.trace is not None:
            self.trace.cycle(v)
        try:
            self.service.append_record("live", self.st, v, self.source_name or "camera", rec.get("avg_inference_ms"),
                                       self.log.cycle_label(rec))
        except RecordWriteError as e:
            v["record_error"] = str(e)
            self.last_error = str(e)
        # the cycle result row (exactly once per cycle id) BEFORE the next cycle can start; corrections = the
        # engine's / verifier's identity changes of this cycle
        from .cycle_log import CycleResultLog, summary
        v["corrections"] = [f"track {c.get('track_id')}: {c.get('previous')} -> {c.get('corrected')} ({c.get('source')})"
                            for c in ((self.review or {}).get("changes") or [])]
        try:
            row = CycleResultLog.row(self.log.cycle_label(rec), v, {**self.st, "classifier": self.st.get("verification")},
                                     rec, self.source_name or "camera", self.session_id)
            row, written = self.service.cycle_log.append(row, candidate=self.candidate)
            if written:
                self.totals[row["Result"]] = self.totals.get(row["Result"], 0) + 1
            self.previous_cycle = summary(row)
        except OSError as e:
            v["record_error"] = f"cycle result NOT saved: {e}"
            self.last_error = v["record_error"]
        self.last_result = v

    def start_source(self, camera_index=None, video_path=None):
        self.stop_source()
        cap, self.source_name, frame, fps = open_source(camera_index, video_path)
        self._stop, self.last_error = False, None
        self._src_thread = threading.Thread(target=self._run, args=(cap, frame, fps, bool(video_path)), daemon=True,
                                            name="live-source")
        self._src_thread.start()

    def _run(self, cap, first, fps, is_video):
        frame, i, t0, misses = first, 0, time.monotonic(), 0
        try:
            while not self._stop:
                if frame is None:
                    ok, frame = cap.read()
                    if not ok:
                        if is_video:
                            if self.on_source_end:
                                self.on_source_end(f"{self.source_name}: end of video")
                            break
                        misses += 1                      # camera: tolerate a few dropped reads, then report
                        if misses >= 30:
                            self.last_error = f"{self.source_name} disconnected (no frames)"
                            if self.on_source_end:
                                self.on_source_end(self.last_error)
                            break
                        time.sleep(0.03)
                        frame = None
                        continue
                misses = 0
                self.frames_read += 1
                self.insp.submit(frame)
                if self.on_frame:
                    self.on_frame(self.insp.annotate(frame.copy()))
                frame, i = None, i + 1
                if fps and fps > 1:
                    wait = t0 + i / fps - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
        except Exception as e:                            # a source failure is shown, never a silent stop
            self.last_error = f"{self.source_name}: {e!r}"
            if self.on_source_end:
                self.on_source_end(self.last_error)
        finally:
            cap.release()

    def process_av_frame(self, frame, source_name="browser camera"):
        """WebRTC transport callback (web/rtc.py): a browser frame in -> the same frame annotated out, at once. The AI
        runs in POC2's LiveInspector worker on the NEWEST frame only, so the video never waits for inference."""
        self.source_name = source_name
        self.frames_read += 1
        self.frame_size = (int(getattr(frame, "width", 0) or 0), int(getattr(frame, "height", 0) or 0))
        rec = getattr(self, "recorder", None)
        if rec is not None:
            rec.offer(frame)
        return self.insp.process_av_frame(frame)

    # ---------------------------------------------------------------- recording what the model actually receives
    def start_recording(self, condition="hand-held", every_s=0.33, max_frames=300, note=""):
        """Save the frames exactly as they reach the engine (after the browser / WebRTC transport, before any overlay)
        - the material for a validation set of the REAL operating condition. Imported into the product's dataset as one
        recording group when stopped (unannotated: label every visible packet, mark those in the hand)."""
        if getattr(self, "recorder", None) is not None:
            raise InspectionUnavailable("a recording is already running")
        if condition not in ("hand-held", "placed", "mixed"):
            raise InspectionUnavailable("condition must be hand-held, placed or mixed")
        self.recorder = FrameRecorder(self.service.ws.root / "recordings", condition, float(every_s),
                                      int(max_frames), note)
        return self.recorder.state()

    def stop_recording(self, keep=True):
        rec, self.recorder = getattr(self, "recorder", None), None
        if rec is None:
            raise InspectionUnavailable("no recording is running")
        st = rec.stop()
        if not keep or not rec.frames:
            rec.discard()
            return {**st, "imported": 0, "kept": False}
        pid, vid = self.st["product"]["id"], self.st["variant"]["id"]
        paths = [str(rec.dir / f["file"]) for f in rec.frames]
        extras = {str(rec.dir / f["file"]): {"frame_index": f["frame_index"], "frame_t": f["t"],
                                             "presentation": rec.condition, "camera_resolution": f["size"],
                                             "recorded_with_model": self.st["model"]["id"]} for f in rec.frames}
        res = self.service.datasets.import_images(
            paths, {"product_id": pid, "variant_id": vid, "group": f"live-{rec.id}",
                    "note": f"live recording ({rec.condition}){': ' + rec.note if rec.note else ''}"},
            "auto", source="live recording", extras=extras)
        rec.discard()                                        # the frames now live in the dataset
        self.service.ws.audit("dataset.live_recording", f"live-{rec.id}", product=f"{pid}/{vid}",
                              frames=len(res["imported"]), condition=rec.condition)
        return {**st, "imported": len(res["imported"]), "duplicates": len(res["duplicates"]), "kept": True,
                "group": f"live-{rec.id}", "errors": res["errors"][:5]}

    def stop_source(self):
        self._stop = True
        if self._src_thread is not None:
            self._src_thread.join(timeout=3)
        self._src_thread = None

    @property
    def source_running(self):
        return self._src_thread is not None and self._src_thread.is_alive()

    def start_inspection(self):
        self.last_result = None
        return self.pipe.start_inspection(expected_cycle_id=self.pipe.cycle.cycle_id)

    def finish(self):
        snap = self.pipe.finish_inspection(expected_cycle_id=self.pipe.cycle.cycle_id)
        return self.last_result or snap

    def next_cycle(self):
        self.last_result = None
        return self.pipe.next_cycle(expected_cycle_id=self.pipe.cycle.cycle_id)

    def snapshot(self):
        from .live_engine import recipe_verdict
        s = self.pipe.snapshot()
        s["stats"] = self.insp.stats()
        s["platform"] = self.last_result or self._verdict()
        if self.from_engine and isinstance(s.get("packets"), list):
            s["packets"] = [{**x, "class_name": self.from_engine.get(x.get("class_name"), x.get("class_name"))}
                            if isinstance(x, dict) else x for x in s["packets"]]
        s["blockers"] = list(self.blockers)
        s["candidate_test"] = self.trace.summary() if self.trace is not None else None
        s["detector_mode"] = self.mode
        s["last_error"] = self.last_error
        state = getattr(self.pipe, "platform_cycle", None)          # current detections (track id, class, conf)
        if state is not None and state.cycle_id == self.pipe.cycle.cycle_id:
            from .detection_review import track_rows
            try:
                s["tracks"] = track_rows(self.pipe, state, self.from_engine)
            except Exception:                                       # the worker may be mid-frame: next poll
                s["tracks"] = None
        s["settings"] = getattr(self.pipe, "platform_settings", None)
        s["review"] = {"available": self.review is not None, "cycle": (self.review or {}).get("cycle"),
                       "reviewed": bool((self.review or {}).get("reviewed"))}
        s["previous_cycle"] = self.previous_cycle                  # persisted result of the last finalized cycle
        s["totals"] = dict(self.totals)
        return s

    def close(self):
        self.stop_source()
        self.insp.stop()
        if self.trace is not None:
            self.trace.close()
