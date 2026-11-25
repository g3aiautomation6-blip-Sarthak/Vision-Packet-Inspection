"""Model registry: versioned models, approval decisions and the production deployment pointer.

models/<model_id>/model.json         metadata, classes, origin (training job / import), metrics, decisions
models/<model_id>/weights.pt         the weights (copied in; never modified)
models/<model_id>/training_images.json  SHA-1 of the images the model was trained on (excluded from its evaluation)
models/registry.json                 {"deployed_model_id" (detection), "deployed_by_task": {task type: model id},
                                      "history": [deploy / rollback events with task_type],
                                      "specialist_id", "specialist_history": [...]}
models/specialists/<id>/model.onnx   P2/P3 specialist versions (POC2 MobileNetV3-Large ONNX = baseline, kept unchanged)

Rules enforced here (not only in the GUI):
  * a new model always starts as CANDIDATE - training success never deploys anything;
  * APPROVE is the user's click (no evaluation needed - Model Check is informational); REJECT needs a reason;
  * only APPROVED models can be deployed - per product variant (InspectionService.deploy, the variant's deployment);
    the deployed model stays until another approved model is deployed;
  * rollback = deploy a previously deployed approved model, after a class-compatibility check.
"""
import hashlib
import shutil
from pathlib import Path

from ..storage import current_user, new_id, now_iso, read_json, read_json_lenient, write_json

CANDIDATE, APPROVED, REJECTED, BASELINE = "candidate", "approved", "rejected", "baseline"


class ModelError(ValueError):
    pass


def read_model_classes(weights, adapter="ultralytics_detect"):
    """Class names stored in / next to the weights, read by the model's adapter."""
    from ..adapters import get_adapter
    return get_adapter(adapter).read_classes(weights)


def normalize(m):
    """Model records written before adapters / task types existed are Ultralytics detectors."""
    from ..adapters import adapter_id_of, get_adapter
    if m is None:
        return m
    m.setdefault("adapter", adapter_id_of(m))
    try:
        m.setdefault("task_type", get_adapter(m["adapter"]).task_type)
    except Exception:
        m.setdefault("task_type", "detection")
    return m


class ModelRegistry:
    def __init__(self, ws):
        self.ws = ws
        self.dir = ws / "models"
        self.dir.mkdir(parents=True, exist_ok=True)

    # ================================================================ queries
    def list_models(self):
        out = [read_json_lenient(d / "model.json") for d in self.dir.iterdir() if (d / "model.json").exists()]
        return sorted([normalize(m) for m in out if m], key=lambda m: m["version"], reverse=True)

    def get_model(self, model_id):
        m = read_json(self.dir / model_id / "model.json")
        if m is None:
            raise ModelError(f"unknown model {model_id}")
        return normalize(m)

    @staticmethod
    def adapter_id(model):
        from ..adapters import adapter_id_of
        return adapter_id_of(model)

    @staticmethod
    def compatibility(model, required_classes=(), task_type=None):
        """Why `model` cannot serve a recipe of `task_type` needing `required_classes` ([] = compatible). A model
        declares its capability (task type + class list + adapter); configuration cannot add a class to it."""
        from .. import tasktypes
        from ..adapters import AdapterError, get_adapter
        if model is None:
            return ["no model"]
        out = []
        m = normalize(dict(model))
        try:
            a = get_adapter(m["adapter"])
            ok, msg = a.available()
            if not ok:
                out.append(f"model adapter {a.id} unavailable: {msg}")
        except AdapterError as e:
            out.append(str(e))
        if task_type is not None and m["task_type"] != tasktypes.task_of({"task_type": task_type}):
            out.append(f"the model is a {m['task_type']} model; the recipe needs {task_type}")
        miss = [c for c in required_classes if c not in m.get("classes", [])]
        if miss:
            out.append("the model cannot output: " + ", ".join(miss))
        return out

    def weights_path(self, model_id):
        return self.dir / model_id / self.get_model(model_id)["weights"]

    def training_image_sha1(self, model_id):
        return set(read_json(self.dir / model_id / "training_images.json", []))

    def set_training_images(self, model_id, sha1s, reason):
        """Attach the training-image list of a model whose training data was unknown (never shrinks a known list)."""
        old = self.training_image_sha1(model_id)
        new = sorted(old | set(sha1s))
        write_json(self.dir / model_id / "training_images.json", new)
        self.ws.audit("model.training_images", model_id, added=len(new) - len(old), reason=reason)

    def registry(self):
        reg = read_json(self.dir / "registry.json", {})
        reg.setdefault("deployed_model_id", None)
        reg.setdefault("deployed_by_task", {})
        if reg["deployed_model_id"]:
            reg["deployed_by_task"]["detection"] = reg["deployed_model_id"]
        reg.setdefault("history", [])
        reg.setdefault("specialist_id", None)
        reg.setdefault("specialist_history", [])
        return reg

    def deployed_model(self, task_type="detection"):
        """The production model of one task type (one deployment pointer per task type)."""
        mid = self.registry()["deployed_by_task"].get(task_type or "detection")
        return self.get_model(mid) if mid else None

    def deployed_ids(self):
        return dict(self.registry()["deployed_by_task"])

    @staticmethod
    def missing_classes(model, required_classes):
        return [c for c in required_classes if c not in (model or {}).get("classes", [])]

    # ================================================================ register
    def register(self, weights_src, name, origin, classes=None, training_metrics=None, training_image_sha1=None,
                 notes="", adapter="ultralytics_detect", preprocessing=None, lineage=None, expected_architecture=None):
        """Copy weights (+ the adapter's sidecar files) in and register a CANDIDATE. classes=None reads them through
        the adapter. lineage: {"base_model_id", "dataset_version", ...} - recorded for traceability.
        expected_architecture (e.g. "yolo11s"): refuse a checkpoint whose network is another architecture."""
        from ..adapters import AdapterError, get_adapter
        src = Path(weights_src)
        if not src.exists():
            raise ModelError(f"weights not found: {src}")
        try:
            ad = get_adapter(adapter)
        except AdapterError as e:
            raise ModelError(str(e))
        if ad.suffixes and src.suffix.lower() not in ad.suffixes:
            raise ModelError(f"{ad.label}: expected a {'/'.join(ad.suffixes)} file, got {src.name}")
        for f in ad.sidecar_files(src):
            if not Path(f).exists():
                raise ModelError(f"{ad.label}: {Path(f).name} is required next to {src.name}")
        try:
            stored = None
            if classes is not None:
                try:
                    stored = read_model_classes(src, adapter)        # what the weights themselves output
                except Exception:
                    stored = None                                   # not readable here: the given list is used
            classes = list(classes) if classes is not None else read_model_classes(src, adapter)
            pre = preprocessing if preprocessing is not None else ad.preprocessing(src)
        except AdapterError as e:
            raise ModelError(str(e))
        if stored is not None and list(stored) != list(classes):
            raise ModelError(f"the weights output the classes {list(stored)} but the training data used {list(classes)} "
                             "- class ids would be read wrongly; not registered")
        if not classes:
            raise ModelError("the model has no class names")
        arch = None
        try:
            arch = (ad.checkpoint_info(src) or {}).get("architecture")
        except Exception as e:                                  # not readable as a checkpoint here
            if expected_architecture:
                raise ModelError(f"cannot verify that {src.name} is a {expected_architecture} network: {e}")
        if expected_architecture and arch != expected_architecture:
            raise ModelError(f"{src.name} is a {arch or 'unrecognised'} network, not {expected_architecture} - "
                             "checkpoints of different architectures are not interchangeable; not registered")
        version = max([m["version"] for m in self.list_models()] or [0]) + 1
        model_id = f"model_v{version:03d}_{new_id('m')[-6:]}"
        d = self.dir / model_id
        d.mkdir(parents=True)
        shutil.copy2(src, d / ad.weights_name)
        for f in ad.sidecar_files(src):
            shutil.copy2(f, d / Path(f).name)
        md5 = hashlib.md5((d / ad.weights_name).read_bytes(), usedforsecurity=False).hexdigest()
        m = {"id": model_id, "version": version, "name": name or f"Model v{version}", "adapter": ad.id,
             "task_type": ad.task_type, "framework": ad.id, "weights": ad.weights_name, "md5": md5,
             "classes": classes, "preprocessing": pre or {}, "lineage": lineage or {}, "status": CANDIDATE,
             "origin": origin, "training_metrics": training_metrics or {}, "evaluations": [],
             "created_at": now_iso(), "created_by": current_user(), "notes": notes, "decisions": []}
        if arch:
            m["architecture"] = arch
        write_json(d / "model.json", m)
        write_json(d / "training_images.json", sorted(training_image_sha1 or []))
        self.ws.audit("model.register", model_id, origin=origin.get("type"), classes=len(classes))
        return m

    def _save(self, m):
        write_json(self.dir / m["id"] / "model.json", m)

    def attach_evaluation(self, model_id, evaluation):
        m = self.get_model(model_id)
        m["evaluations"].append({"id": evaluation["id"], "at": evaluation["finished_at"],
                                 "scope": evaluation["scope"].get("label"), "scope_type": evaluation["scope"]["type"],
                                 "passed": evaluation["acceptance"]["passed"],
                                 "status": evaluation["acceptance"].get("status"),
                                 "rules_version": evaluation["acceptance"].get("rules_version"),
                                 "acceptance_profile": evaluation["acceptance"].get("acceptance_profile"),
                                 "splits": evaluation["scope"].get("splits"), "pipeline": evaluation.get("pipeline")})
        self._save(m)

    def set_output_mapping(self, model_id, mapping, reason, known_classes):
        """Declare which platform class each model OUTPUT is (a model trained under another class taxonomy): an explicit, reasoned,
        recorded decision - never automatic. Index-based like a class rename: the weights are not modified, the
        original names stay in `weights_classes`. Only candidates (an approved / deployed model's meaning must not
        change silently); a mapped output must name an existing class; outputs stay unique."""
        m = self.get_model(model_id)
        if m["status"] != CANDIDATE:
            raise ModelError(f"model is {m['status']}: the output mapping can only be changed on a candidate")
        if not str(reason or "").strip():
            raise ModelError("a reason is required (the evidence that the outputs are the same physical objects)")
        orig = list(m.get("weights_classes") or m["classes"])
        mapping = {str(k): (str(v).strip() if v else None) for k, v in (mapping or {}).items()}
        bad = [k for k in mapping if k not in orig]
        if bad:
            raise ModelError(f"not outputs of this model: {bad} (outputs: {orig})")
        unknown = [v for v in mapping.values() if v and v not in set(known_classes)]
        if unknown:
            raise ModelError(f"unknown platform class(es) {unknown} - create them first")
        new = [mapping.get(o) or o for o in orig]
        dup = sorted({c for c in new if new.count(c) > 1})
        if dup:
            raise ModelError(f"two outputs would map to the same class: {dup}")
        before = list(m["classes"])
        m["weights_classes"] = orig
        m["classes"] = new
        m.setdefault("class_mappings", []).append({
            "mapping": {o: n for o, n in zip(orig, new) if o != n}, "previous": before, "reason": str(reason).strip(),
            "by": current_user(), "at": now_iso()})
        self._save(m)
        self.ws.audit("model.output_mapping", model_id, reason=reason,
                      mapping={o: n for o, n in zip(orig, new) if o != n})
        return m

    # ================================================================ decisions
    def approve(self, model_id, reason="", evaluation=None):
        """Model Registry -> Approve: the candidate becomes APPROVED immediately. No evaluation is required (Model Check
        is informational); `evaluation` (optional) is only recorded as the latest check seen. Approval never deploys."""
        m = self.get_model(model_id)
        if m["status"] != CANDIDATE:
            raise ModelError(f"model is {m['status']}; only candidates can be approved")
        if m.get("experimental"):
            raise ModelError("an EXPERIMENTAL model (trained without an independent validation / test split) cannot be "
                             "approved - collect independent sessions and train a production run")
        cms = (m.get("class_map_status") or {}).get("status")
        if cms in ("contaminated", "ambiguous"):
            raise ModelError(f"its class map is {cms.upper()} ({(m.get('class_map_status') or {}).get('reason', '')}) - "
                             "a model with another product's classes is never approved")
        reason = str(reason or "").strip() or "approved in Model Registry"
        m["status"] = APPROVED
        m["decisions"].append({"action": "approve", "reason": reason, "model_md5": m.get("md5"),
                               "model_check_id": (evaluation or {}).get("id"),
                               "model_check_status": ((evaluation or {}).get("simple") or {}).get("status"),
                               "model_version": m["version"], "by": current_user(), "at": now_iso()})
        self._save(m)
        self.ws.audit("model.approve", model_id, reason=reason, model_check_id=(evaluation or {}).get("id"))
        return m

    @staticmethod
    def lifecycle(m, deployed=False):
        """ONE readable state from the stored facts (never a second, conflicting status field):
        DEPLOYED > APPROVED > QUALIFIED > EXPERIMENTAL > REJECTED > EVALUATION_COMPLETE > TRAINED."""
        if m.get("status") == REJECTED:
            return "REJECTED"
        if deployed:
            return "DEPLOYED"
        if m.get("status") == APPROVED:
            return "APPROVED"
        if (m.get("qualification") or {}).get("qualified"):
            return "QUALIFIED"
        if m.get("experimental"):
            return "EXPERIMENTAL"
        if m.get("evaluations"):
            return "EVALUATION_COMPLETE"
        return "TRAINED"

    def mark_experimental(self, model_id, reason):
        m = self.get_model(model_id)
        m["experimental"] = {"reason": str(reason), "at": now_iso()}
        self._save(m)
        self.ws.audit("model.experimental", model_id, reason=reason)
        return m

    def attach_qualification(self, model_id, q):
        """The latest qualification decision of the model (services/qualification.py) - recorded, never a status."""
        m = self.get_model(model_id)
        m["qualification"] = {k: q.get(k) for k in ("qualified", "summary", "test_evaluation_id",
                                                     "validation_evaluation_id", "decided_at")} | {
            "failing_classes": sorted((q.get("failing_classes") or {}).keys())}
        self._save(m)
        self.ws.audit("model.qualification", model_id, qualified=bool(q.get("qualified")),
                      evaluation_id=q.get("test_evaluation_id"))
        return m

    def reject(self, model_id, reason):
        m = self.get_model(model_id)
        if model_id in self.registry()["deployed_by_task"].values():
            raise ModelError("the deployed model cannot be rejected - deploy or roll back to another model first")
        if m["status"] == REJECTED:
            raise ModelError("model is already rejected")
        if not str(reason).strip():
            raise ModelError("a rejection reason is required")
        m["status"] = REJECTED
        m["decisions"].append({"action": "reject", "reason": reason, "model_version": m["version"],
                               "by": current_user(), "at": now_iso()})
        self._save(m)
        self.ws.audit("model.reject", model_id, reason=reason)
        return m

    @staticmethod
    def check_deployable(m):
        """Only APPROVED models whose file is still the approved file can be deployed."""
        if m["status"] != APPROVED:
            raise ModelError(f"model is {m['status']}; only approved models can be deployed - approve it first")
        ap = next((d for d in reversed(m.get("decisions") or []) if d.get("action") == "approve"), None)
        if ap and ap.get("model_md5") and ap["model_md5"] != m.get("md5"):
            raise ModelError("the model file changed after approval - the approval does not cover it; approve again")

    def record_deployment(self, model_id, pid, vid, previous_model_id, reason):
        """History of per-product deployments (the active one is the variant's deployment in the catalog)."""
        reg = self.registry()
        reg.setdefault("product_deployments", []).append(
            {"model_id": model_id, "product_id": pid, "variant_id": vid, "previous_model_id": previous_model_id,
             "action": "deploy", "reason": reason, "by": current_user(), "at": now_iso()})
        write_json(self.dir / "registry.json", reg)
        m = self.get_model(model_id)
        m["decisions"].append({"action": "deploy", "reason": reason, "product_id": pid, "variant_id": vid,
                               "model_version": m["version"], "by": current_user(), "at": now_iso()})
        self._save(m)
        self.ws.audit("model.deploy", model_id, reason=reason, product=f"{pid}/{vid}", previous=previous_model_id)

    def deploy(self, model_id, reason, required_classes=(), rollback=False, required_task=None):
        m = self.get_model(model_id)
        self.check_deployable(m)
        if not str(reason).strip():
            raise ModelError("a reason is required")
        reg = self.registry()
        task = m["task_type"]
        current = reg["deployed_by_task"].get(task)
        if current == model_id:
            raise ModelError("this model is already deployed")
        if rollback and not any(h["model_id"] == model_id for h in reg["history"]):
            raise ModelError("rollback target was never deployed before")
        missing = self.missing_classes(m, required_classes)
        if missing:
            raise ModelError("incompatible: the model cannot detect classes used by active recipes: "
                             + ", ".join(missing))
        if required_task is not None and m["task_type"] != required_task:
            raise ModelError(f"incompatible: active recipes need a {required_task} model, this is a "
                             f"{m['task_type']} model")
        reg["history"].append({"model_id": model_id, "previous_model_id": current, "task_type": task,
                               "action": "rollback" if rollback else "deploy", "reason": reason,
                               "by": current_user(), "at": now_iso()})
        reg["deployed_by_task"][task] = model_id
        if task == "detection":
            reg["deployed_model_id"] = model_id
        write_json(self.dir / "registry.json", reg)
        m["decisions"].append({"action": "rollback" if rollback else "deploy", "reason": reason,
                               "model_version": m["version"], "by": current_user(), "at": now_iso()})
        self._save(m)
        self.ws.audit("model.rollback" if rollback else "model.deploy", model_id, reason=reason,
                      previous=reg["history"][-1]["previous_model_id"])
        return m

    def rollback_targets(self, required_classes=(), task_type="detection"):
        """Approved models of one task type that were deployed before, are not deployed now, with compatibility."""
        reg = self.registry()
        cur = reg["deployed_by_task"].get(task_type)
        seen = []
        for h in reversed(reg["history"]):
            if (h.get("task_type") or "detection") == task_type and h["model_id"] != cur and h["model_id"] not in seen:
                seen.append(h["model_id"])
        out = []
        for mid in seen:
            try:
                m = self.get_model(mid)
            except ModelError:
                continue
            if m["status"] == APPROVED:
                out.append({"model": m, "missing_classes": self.missing_classes(m, required_classes)})
        return out


class SpecialistRegistry:
    """Versions of the identity specialist (an optional crop classifier, vision_platform.specialists). Each record
    names its adapter: "poc2_p2p3" (the POC2 P2/P3 MobileNet ONNX, registered UNCHANGED as the baseline) or any
    classification model adapter (e.g. onnx_classifier with config.json). A candidate is evaluated through the full
    pipeline and needs approval before it is used."""

    def __init__(self, ws, models):
        self.ws, self.models = ws, models
        self.dir = ws / "models" / "specialists"
        self.dir.mkdir(parents=True, exist_ok=True)

    def list(self):
        out = [read_json_lenient(d / "spec.json") for d in self.dir.iterdir() if (d / "spec.json").exists()]
        return sorted([x for x in out if x], key=lambda x: x["created_at"])

    def get(self, sid):
        x = read_json(self.dir / sid / "spec.json")
        if x is None:
            raise ModelError(f"unknown specialist {sid}")
        return x

    def weights_path(self, sid):
        x = read_json_lenient(self.dir / sid / "spec.json") or {}
        return self.dir / sid / (x.get("weights") or "model.onnx")

    def deployed(self):
        sid = self.models.registry()["specialist_id"]
        return self.get(sid) if sid else None

    def register(self, onnx_path, name, origin, status=CANDIDATE, validate=None, adapter="poc2_p2p3", fusion=None,
                 extra=None):
        """validate: callable(path) -> (ok, message) - loads the file with the adapter's loader (POC2's own
        P2P3Specialist for the baseline). adapter: "poc2_p2p3" or a classification model adapter id."""
        src = Path(onnx_path)
        if not src.exists():
            raise ModelError(f"specialist file not found: {src}")
        labels, weights_name = [], "model.onnx"
        if adapter != "poc2_p2p3":
            from ..adapters import AdapterError, get_adapter
            try:
                ad = get_adapter(adapter)
                if ad.task_type != "classification":
                    raise ModelError(f"a specialist must be a classification model; {ad.id} is {ad.task_type}")
                labels = ad.read_classes(src)
            except AdapterError as e:
                raise ModelError(str(e))
            weights_name = ad.weights_name
        md5 = hashlib.md5(src.read_bytes(), usedforsecurity=False).hexdigest()
        for x in self.list():                    # same file through the same adapter = the same specialist
            if x["md5"] == md5 and (x.get("adapter") or "poc2_p2p3") == adapter and \
                    all(x.get(k) == (extra or {}).get(k) for k in ("product_id", "variant_id")):
                return x
        if validate is not None:
            ok, msg = validate(src)
            if not ok:
                raise ModelError(f"specialist rejected at load: {msg}")
        sid = new_id("spec")
        d = self.dir / sid
        d.mkdir(parents=True)
        shutil.copy2(src, d / weights_name)
        for side in ("config.json", "metrics.json", "training_log.json"):
            if (src.parent / side).exists():
                shutil.copy2(src.parent / side, d / side)
        x = {"id": sid, "name": name, "md5": md5, "status": status, "origin": origin, "created_at": now_iso(),
             "created_by": current_user(), "evaluations": [], "decisions": [], "adapter": adapter,
             "weights": weights_name, "classes": labels, "fusion": fusion or {"w_det": 1.0, "w_spec": 1.0},
             **(extra or {})}
        write_json(d / "spec.json", x)
        self.ws.audit("specialist.register", sid, md5=md5, status=status)
        return x

    def _set_pointer(self, sid, action, reason):
        reg = self.models.registry()
        reg["specialist_history"].append({"specialist_id": sid, "previous": reg["specialist_id"], "action": action,
                                          "reason": reason, "by": current_user(), "at": now_iso()})
        reg["specialist_id"] = sid
        write_json(self.models.dir / "registry.json", reg)
        x = self.get(sid)
        x["decisions"].append({"action": action, "reason": reason, "by": current_user(), "at": now_iso()})
        write_json(self.dir / sid / "spec.json", x)
        self.ws.audit(f"specialist.{action}", sid, reason=reason)

    def adopt_baseline(self, sid, reason):
        """The specialist POC2 already runs in production becomes the platform's initial pointer (no new claim)."""
        if self.get(sid)["status"] != BASELINE:
            raise ModelError("only the POC2 baseline specialist can be adopted without approval")
        if self.models.registry()["specialist_id"] is None:
            self._set_pointer(sid, "adopt", reason)

    def approve(self, sid, reason, evaluation):
        x = self.get(sid)
        if x.get("purpose") == "product_verifier":
            raise ModelError("a product verification classifier is approved in its product's verification workflow")
        if x["status"] != CANDIDATE:
            raise ModelError(f"specialist is {x['status']}; only candidates can be approved")
        if not str(reason).strip():
            raise ModelError("a reason is required")
        if evaluation is None or evaluation.get("specialist_id") != sid or not evaluation["acceptance"]["passed"]:
            raise ModelError("approval needs a PASSING full-pipeline evaluation run with this specialist")
        x["status"] = APPROVED
        x["decisions"].append({"action": "approve", "reason": reason, "evaluation_id": evaluation["id"],
                               "by": current_user(), "at": now_iso()})
        write_json(self.dir / sid / "spec.json", x)
        self.ws.audit("specialist.approve", sid, reason=reason, evaluation_id=evaluation["id"])

    def reject(self, sid, reason):
        x = self.get(sid)
        if self.models.registry()["specialist_id"] == sid:
            raise ModelError("the specialist in use cannot be rejected")
        if not str(reason).strip():
            raise ModelError("a reason is required")
        x["status"] = REJECTED
        x["decisions"].append({"action": "reject", "reason": reason, "by": current_user(), "at": now_iso()})
        write_json(self.dir / sid / "spec.json", x)
        self.ws.audit("specialist.reject", sid, reason=reason)

    def deploy(self, sid, reason, rollback=False):
        x = self.get(sid)
        if x.get("purpose") == "product_verifier":
            raise ModelError("a product verification classifier is activated per product (Products & Recipes -> "
                             "Identity verification), never as the platform-wide specialist")
        if x["status"] not in (APPROVED, BASELINE):
            raise ModelError(f"specialist is {x['status']}; only approved (or the POC2 baseline) can be used")
        if not str(reason).strip():
            raise ModelError("a reason is required")
        if self.models.registry()["specialist_id"] == sid:
            raise ModelError("this specialist is already in use")
        self._set_pointer(sid, "rollback" if rollback else "deploy", reason)
