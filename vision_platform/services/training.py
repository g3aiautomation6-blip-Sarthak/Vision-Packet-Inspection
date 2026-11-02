"""Training jobs: CPU training of a CANDIDATE detector from a frozen, readiness-passing dataset version.

Each job runs `python -m vision_platform.jobs.train_worker <job_dir>` as a SEPARATE PROCESS:
  * Windows BELOW_NORMAL priority + a capped CPU thread count, so live inspection keeps its CPU share;
  * the GUI never blocks; progress comes from progress.json / train.log written by the worker;
  * one job at a time, and no new job while live inspection is running;
  * cancel = cooperative stop flag (checked between batches) and, if the process does not exit, a hard kill;
  * the result is registered as a CANDIDATE model only - it is never deployed automatically.

training_jobs/<job_id>/job.json, progress.json, train.log, cancel.flag, data/ (exported YOLO dataset), run/
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..config import PLATFORM_ROOT
from ..storage import current_user, new_id, now_iso, read_json, write_json

QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED, INTERRUPTED = (
    "queued", "running", "completed", "failed", "cancelled", "interrupted")
FINAL = (COMPLETED, FAILED, CANCELLED, INTERRUPTED)


class TrainingError(ValueError):
    pass


def _pid_alive(pid):
    try:
        import psutil
        return psutil.pid_exists(int(pid)) and psutil.Process(int(pid)).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


class TrainingService:
    def __init__(self, ws, cfg, datasets, registry):
        self.ws, self.cfg, self.datasets, self.registry = ws, cfg, datasets, registry
        self.dir = ws / "training_jobs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._procs = {}                                    # job id -> Popen (this session)
        self.live_inspection_active = lambda: False         # set by the inspection service
        self.augment = None                                 # AugmentService (set by the platform)

    # ================================================================ availability
    @staticmethod
    def availability():
        missing = [m for m in ("ultralytics", "torch") if importlib.util.find_spec(m) is None]
        if missing:
            return False, "training unavailable: missing Python package(s) " + ", ".join(missing)
        return True, "CPU training available (Ultralytics YOLO)"

    def default_threads(self):
        n = int(self.cfg["training"].get("cpu_threads") or 0)
        return n if n > 0 else max(1, (os.cpu_count() or 2) // 2)

    @staticmethod
    def default_adapter(task_type):
        """The first installed, trainable adapter of a task type (vision_platform.adapters)."""
        from ..adapters import ADAPTERS
        for a in ADAPTERS.values():
            if a.task_type == task_type and a.trainable and a.available()[0]:
                return a.id
        return None

    def base_options(self, adapter_id="ultralytics_detect", classes=None):
        """[(label, base spec)] offered by the adapter. Deployed models are marked.
        classes (the ordered class list of the product being trained): only models trained for exactly these
        classes can be fine-tuned, and the offline start weights come FIRST (the default) - a model of another
        product would have its output layer rebuilt and carry another product's training into this one."""
        from ..adapters import get_adapter
        deployed = set(self.registry.deployed_ids().values())
        models, weights = [], []
        for label, spec in get_adapter(adapter_id).base_options(self.cfg, self.registry):
            if spec.get("type") == "model":
                if classes is not None and self.base_compatibility(spec, classes):
                    continue                                  # another product / class map: never offered
                if spec["model_id"] in deployed:
                    label += " (deployed)"
                models.append((label, spec))
            else:
                weights.append((label, spec))
        return weights + models if classes is not None else models + weights

    def unavailable_start_weights(self):
        """Configured start weights that cannot be offered (missing file, unreadable, not the named network)."""
        from ..architectures import start_weights
        return [{"architecture": x["architecture"], "label": x["label"], "message": x["message"]}
                for x in start_weights(self.cfg) if not x["ok"]]

    def base_architecture(self, base):
        """The detector architecture a training from `base` produces ('yolov8n', 'yolo11n', ...; None = not an
        Ultralytics detector). Always derived here - from the start-weights file's network or the base model's - never
        taken from the request."""
        from ..adapters.ultralytics_yolo import InferenceError
        from ..architectures import ArchitectureIndex, inspect_file
        base = base or {}
        if base.get("type") in ("model", "continue"):
            return ArchitectureIndex(self.registry).of(self.registry.get_model(base["model_id"]))
        if base.get("type") == "weights" and base.get("path"):
            try:
                return inspect_file(base["path"])["architecture"]
            except InferenceError:
                return None
        return None

    def _base_record(self, base):
        """What the start weights were: for a registered model its classes, product scope and lineage."""
        if (base or {}).get("type") not in ("model", "continue"):
            return {"type": (base or {}).get("type"), "file": Path((base or {}).get("path", "")).name}
        m = self.registry.get_model(base["model_id"])
        return {"type": "model", "model_id": m["id"], "version": m["version"], "md5": m.get("md5"),
                "classes": list(m.get("classes") or []), "lineage": m.get("lineage") or {}}

    @staticmethod
    def _export_check(data_yaml, classes):
        """The exported files themselves: data.yaml names in the frozen order, every label id in range, and the
        instances per class per split. Raises before training on a mismatch (a model must never learn shifted ids)."""
        import yaml
        root = Path(data_yaml).parent
        names = (yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8")) or {}).get("names") or {}
        names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
        if names != list(classes):
            raise TrainingError(f"exported class names {names} differ from the dataset's class map {list(classes)}")
        out = {"names": names, "instances": {}, "bad_ids": 0, "label_files": {}}
        for sp in ("train", "val"):
            cnt, files = {c: 0 for c in classes}, 0
            for f in (root / "labels" / sp).glob("*.txt"):
                files += 1
                for ln in f.read_text(encoding="utf-8").splitlines():
                    parts = ln.split()
                    if not parts:
                        continue
                    i = int(float(parts[0]))
                    if 0 <= i < len(classes):
                        cnt[classes[i]] += 1
                    else:
                        out["bad_ids"] += 1
            out["instances"][sp], out["label_files"][sp] = cnt, files
        if out["bad_ids"]:
            raise TrainingError(f"{out['bad_ids']} exported label(s) use a class id outside 0..{len(classes) - 1}")
        out["absent_in_train"] = [c for c, k in out["instances"]["train"].items() if not k]
        return out

    def base_compatibility(self, base, classes=None, version=None):
        """Why a registered model cannot be the start weights of this training ([] = it can).
        * its ordered output classes must equal the dataset's class map (same product / same class ids);
        * it - or any model it was fine-tuned from - must not have been trained on this version's validation or
          test images: validation picks the best epoch and the test is the independent evidence."""
        if (base or {}).get("type") != "model":
            return []
        m = self.registry.get_model(base["model_id"])
        name, out = f"{m['name']} v{m['version']}", []
        have, want = list(m.get("classes") or []), list(classes or [])
        missing = [c for c in want if c not in have]
        if classes is not None and missing:
            out.append(f"{name} was trained for other classes ({', '.join(have[:8])}{' …' if len(have) > 8 else ''}) "
                       f"and has never learned {', '.join(missing[:8])}{' …' if len(missing) > 8 else ''} of this "
                       "dataset - fine-tuning it would rebuild its output layer and carry another product's training "
                       "into this model; start from the offline start weights or a model trained for these classes")
        if version is not None:
            seen = self.registry.training_image_sha1(m["id"])
            n = {s: sum(1 for it in version["images"] if it["split"] == s and it["sha1"] in seen) for s in ("val", "test")}
            if n["val"] or n["test"]:
                out.append(f"{name} (or a model it was fine-tuned from) was already trained on {n['val']} validation "
                           f"and {n['test']} test image(s) of this dataset version - validation (best-epoch choice) "
                           "and the test would no longer be independent; start from the offline start weights")
        return out

    # ================================================================ jobs
    def list_jobs(self):
        out = []
        for d in self.dir.iterdir():
            if (d / "job.json").exists():
                try:
                    out.append(self.refresh(d.name))
                except (ValueError, OSError):           # corrupted job file: reported by the health check
                    continue
        return sorted(out, key=lambda j: j["created_at"], reverse=True)

    def job_dir(self, job_id):
        return self.dir / job_id

    def get_job(self, job_id):
        j = read_json(self.dir / job_id / "job.json")
        if j is None:
            raise TrainingError(f"unknown job {job_id}")
        return j

    def progress(self, job_id):
        return read_json(self.dir / job_id / "progress.json", {})

    def read_log(self, job_id, tail=300):
        p = self.dir / job_id / "train.log"
        if not p.exists():
            return ""
        with open(p, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 200_000))
            text = fh.read().decode("utf-8", "replace")
        import re
        text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)               # ANSI colour / cursor codes
        lines = [ln.split("\r")[-1] for ln in text.split("\n")]          # progress bars redraw with \r: keep final state
        return "\n".join([ln for ln in lines if ln.strip()][-tail:])

    def running_job(self):
        return next((j for j in self.list_jobs() if j["status"] in (QUEUED, RUNNING)), None)

    def refresh(self, job_id):
        """Reconcile job.json with the real process state (crash / GUI restart)."""
        j = self.get_job(job_id)
        if j["status"] not in (QUEUED, RUNNING):
            return j
        proc = self._procs.get(job_id)
        if proc is not None:
            code = proc.poll()
            if code is None:
                return j
            time.sleep(0.2)
            j = self.get_job(job_id)                         # the worker writes its own final status
            if j["status"] in (QUEUED, RUNNING):
                cancelled = (self.dir / job_id / "cancel.flag").exists()
                from .resources import classify_failure
                err = None if cancelled else f"training process exited with code {code}"
                j.update(status=CANCELLED if cancelled else FAILED, finished_at=now_iso(), error=err,
                         termination={"kind": "cancelled" if cancelled else classify_failure(err), "exit_code": code})
                write_json(self.dir / job_id / "job.json", j)
            self._procs.pop(job_id, None)
            return j
        if not j.get("pid") or not _pid_alive(j["pid"]):
            j.update(status=INTERRUPTED, finished_at=now_iso(),
                     error="the training process is no longer running (application closed or process killed)",
                     termination={"kind": "interrupted", "exit_code": None})
            write_json(self.dir / job_id / "job.json", j)
        return j

    def preflight(self, dataset_version, base, adapter_id=None, params=None):
        """Every check before a job may start: [{check, ok, level blocker|warning|ok, message}]. Only blockers stop
        a job (ok False); warnings are guidance (e.g. below RECOMMENDED dataset targets, little capture diversity).
        Nothing is started and nothing is left on disk."""
        import shutil as _sh
        out = []

        def add(check, ok, msg):
            out.append({"check": check, "ok": bool(ok), "level": "ok" if ok else "blocker", "message": msg})

        def warn(check, msg):
            out.append({"check": check, "ok": True, "level": "warning", "message": msg})
        ok, msg = self.availability()
        add("training software", ok, msg)
        add("live inspection", not self.live_inspection_active(),
            "live inspection is running - stop it first" if self.live_inspection_active() else "not running")
        job = self.running_job()
        add("other jobs", job is None, f"job {job['name']} is running" if job else "no training job running")
        from ..adapters import AdapterError, get_adapter
        v, ad = None, None
        try:
            v = self.datasets.get_version(dataset_version)
            vs = self.datasets.version_scope(v)
            add("dataset scope", vs["source"] != "mixed",
                f"dataset v{v['version']} belongs to {vs['label']}" if vs["source"] != "mixed" else
                f"dataset v{v['version']} mixes several product variants - create a version for one product variant")
            if vs.get("product_id"):
                foreign = self.datasets.catalog.class_ownership(vs["product_id"], v["classes"])
                add("class ownership", not foreign, "every class of the frozen class map is a packet of "
                    f"{vs['label']}" if not foreign else "the frozen class map contains packets this product does not "
                    "own - " + "; ".join(x["message"] for x in foreign[:6]) + " - training would mix product class maps")
            add("dataset readiness", v["trainable"], f"dataset v{v['version']} " + (
                "passed the readiness checks" if v["trainable"] else "did NOT pass the readiness checks: "
                + "; ".join(c["message"] for c in v["readiness"]["checks"] if c["level"] == "blocker")[:400]))
        except Exception as e:
            add("dataset readiness", False, str(e))
        task = (v or {}).get("task_type") or "detection"
        adapter_id = adapter_id or self.default_adapter(task)
        try:
            ad = get_adapter(adapter_id or "")
            a_ok, a_msg = ad.available()
            good = ad.trainable and a_ok and ad.task_type == task
            add("model architecture", good, f"{ad.label}: " + (
                "trainable here" if good else (f"serves {ad.task_type}, the dataset version is {task}"
                                               if ad.task_type != task else a_msg if not a_ok else
                                               "cannot be trained on this platform")))
        except AdapterError as e:
            add("model architecture", False, f"no trainable architecture for {task}: {e}")
        base_path = None
        try:
            if (base or {}).get("type") == "continue":
                # the bounded retry of an Augment & Train run: continue training ITS OWN candidate of THIS version
                m = self.registry.get_model(base["model_id"])
                own = v is not None and int((m.get("lineage") or {}).get("dataset_version") or -1) == int(v["version"])                     and m["status"] == "candidate" and list(m.get("classes") or []) == list(v["classes"])
                add("start weights", own, f"continue {m['name']} v{m['version']}" + (
                    "" if own else " - only a candidate trained on this same dataset version can be continued"))
                base_path = self.registry.weights_path(m["id"])
            elif (base or {}).get("type") == "model":
                m = self.registry.get_model(base["model_id"])
                same = ad is None or self.registry.adapter_id(m) == ad.id
                add("start weights", m["status"] == "approved" and same,
                    f"{m['name']} v{m['version']} is {m['status']}" + (
                        "" if m["status"] == "approved" else " - only approved models can be a base") + (
                        "" if same else f" and a {self.registry.adapter_id(m)} model, not {ad.id}"))
                if v is not None:
                    probs = self.base_compatibility(base, v["classes"], v)
                    add("start weights compatibility", not probs, "; ".join(probs) if probs else
                        f"{m['name']} v{m['version']}: knows every class of this dataset, never trained on this "
                        "version's validation / test images")
                    if not probs and list(m.get("classes") or []) != list(v["classes"]):
                        warn("start weights compatibility", f"{m['name']} v{m['version']} has a different class list "
                             f"({len(m.get('classes') or [])} classes): its output layer is rebuilt for this dataset's "
                             f"{len(v['classes'])} classes in their frozen order (transfer learning, not a continuation)")
                base_path = self.registry.weights_path(m["id"])
            else:
                base_path = Path((base or {}).get("path", ""))
                allowed = [(Path(spec["path"]), spec.get("type")) for _, spec in
                           (self.base_options(ad.id) if ad else []) if spec.get("type") != "model"]
                good = (base_path, (base or {}).get("type")) in allowed
                add("start weights", good, "offline start weights" if good
                    else "start weights must be one of the options offered for this architecture")
            add("start weights file", base_path.exists(), str(base_path.name) if base_path.exists() else
                f"weights file missing: {base_path}")
            if ad is not None and ad.id == "ultralytics_detect" and base_path.exists():
                from ..architectures import pretty
                arch = self.base_architecture(base)
                add("detector model", True, f"{pretty(arch)} - the candidate is trained as a {pretty(arch)} network"
                    if arch else "architecture not recognised - trained as the start weights' own network")
        except Exception as e:
            add("start weights", False, str(e))
        free_gb = _sh.disk_usage(self.dir).free / 2 ** 30
        need = float(self.cfg["training"].get("min_free_gb", 2.0))
        add("disk space", free_gb >= need, f"{free_gb:.1f} GB free (minimum {need:g} GB)")
        if v is not None:
            self._preflight_dataset(v, ad, base, add, warn)
        from . import resources
        t = self.cfg["training"]
        task = (v.get("task_type") if v else None) or "detection"
        rp = resources.preflight(self.cfg, "classifier_training" if task == "classification" else "detector_training",
                                 {"batch": (params or {}).get("batch") or t["batch"],       # the job's REAL batch
                                  "imgsz": (params or {}).get("imgsz") or t["imgsz"]})
        for c in rp["checks"]:
            if c["level"] == "blocker":
                add(c["check"], False, c["message"] + (f" (reduced configuration: batch {rp['reduced']['batch']})"
                                                       if rp["reduced"] else ""))
            elif c["level"] == "warning":
                warn(c["check"], c["message"])
            else:
                add(c["check"], True, c["message"])
        return out, base_path

    def _preflight_dataset(self, v, ad, base, add, warn):
        """Split validity, class mapping (export round-trip), model / class compatibility, dataset-size and capture-
        diversity guidance of a frozen version."""
        import tempfile
        counts = v.get("split_counts") or {}
        add("split validity", counts.get("train", 0) > 0 and counts.get("val", 0) > 0,
            f"train {counts.get('train', 0)} / val {counts.get('val', 0)} / test {counts.get('test', 0)} images")
        if not counts.get("test"):
            warn("split validity", "no test images: there will be no independent test evidence in this version")
        rep = v.get("readiness") or {}
        for c in rep.get("checks", []):
            if c["check"] in ("split integrity", "near duplicates", "recording groups") and c["level"] != "ok":
                (add if c["level"] == "blocker" else warn)(f"dataset: {c['check']}", *(
                    (False, c["message"]) if c["level"] == "blocker" else (c["message"],)))
        # class mapping: export the version as the trainer will see it and read it back
        if ad is not None:
            tmp = Path(tempfile.mkdtemp(prefix="preflight_", dir=str(self.ws.root / "tmp")
                                        if (self.ws.root / "tmp").exists() else None))
            try:
                problems = self._export_round_trip(v, ad, tmp)
                add("class mapping / export", not problems, "exported labels read back: class ids, names, image-"
                    "label pairing and coordinates consistent" if not problems else "; ".join(problems[:5]))
            except Exception as e:
                add("class mapping / export", False, f"export failed: {type(e).__name__}: {e}")
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        if (base or {}).get("type") == "model":
            try:
                bm = self.registry.get_model(base["model_id"])
                if list(bm["classes"]) != list(v["classes"]):
                    warn("model / class compatibility", f"the base model's classes ({len(bm['classes'])}) differ from "
                         f"the version's ({len(v['classes'])}): its output layer is re-initialised for the new class "
                         "list - expect a longer training")
            except Exception:
                pass
        rows = rep.get("class_table") or []
        none = [r for r in rows if r.get("train", 0) == 0]
        if none:
            warn("class without training data", ", ".join(r["class"] for r in none[:8]) + ": 0 training instances - "
                 "the model cannot learn these classes; they will not be detected")
        tgt = [r for r in rows if r.get("short_of_minimum") and r.get("train", 0) > 0]
        if tgt:
            warn("dataset size", "below the instance TARGET: " + "; ".join(
                f"{r['class']} " + ", ".join(f"{sp} {r[sp]}/{r['need_' + sp]}" for sp in r["short_of_minimum"])
                for r in tgt[:6]) + " - training is allowed with the available data")
        ps = rep.get("production_status") or {}
        if ps.get("status") == "INSUFFICIENT_EVIDENCE":
            warn("evaluation evidence", ps["message"])
        low = [r for r in rows if r.get("short_of_recommended")]
        if low:
            warn("dataset size", "below the RECOMMENDED target: " + "; ".join(
                f"{r['class']} " + ", ".join(f"{sp} {r[sp]}/{r['recommended'][sp]}" for sp in r["short_of_recommended"])
                for r in low[:6]) + " - training is allowed, but expect weaker generalisation")
        thin = [r for r in rows if r.get("sessions_train", 99) < 3]
        if thin:
            warn("capture diversity", "few independent capture sessions in train: " + ", ".join(
                f"{r['class']} {r['sessions_train']}" for r in thin[:8]) + " - a model trained on few arrangements "
                "memorises positions / backgrounds")

    def _export_round_trip(self, v, ad, out):
        """Export with the trainer's format, then verify every exported label against the frozen version."""
        problems = []
        classes = list(v["classes"])
        if ad.dataset_format == "yolo-detect":
            data_yaml, n = self.datasets.export_yolo(v["version"], out, classes, splits=("train", "val"))
            import yaml
            y = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
            names = [y["names"][k] for k in sorted(y["names"])]
            if names != classes:
                problems.append(f"data.yaml class order {names} differs from the version {classes}")
            for sp in ("train", "val"):
                imgs = {p.stem for p in (out / "images" / sp).glob("*")}
                lbls = {p.stem for p in (out / "labels" / sp).glob("*.txt")}
                if imgs != lbls:
                    problems.append(f"{sp}: {len(imgs ^ lbls)} image(s) without a label file or vice versa")
                for f in (out / "labels" / sp).glob("*.txt"):
                    for line in f.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        parts = line.split()
                        try:
                            k, xs = int(parts[0]), [float(x) for x in parts[1:5]]
                        except (ValueError, IndexError):
                            problems.append(f"{f.name}: malformed line {line!r}")
                            continue
                        if not 0 <= k < len(classes):
                            problems.append(f"{f.name}: class id {k} outside 0..{len(classes) - 1}")
                        if len(parts) != 5 or any(x < 0 or x > 1 for x in xs) or xs[2] <= 0 or xs[3] <= 0:
                            problems.append(f"{f.name}: coordinates not normalised / degenerate: {line}")
            n_boxes = sum(len(self.datasets.version_annotation(it)["boxes"]) for it in v["images"]
                          if it["split"] in ("train", "val"))
            n_lines = sum(1 for sp in ("train", "val") for f in (out / "labels" / sp).glob("*.txt")
                          for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip())
            if n_lines != n_boxes:
                problems.append(f"{n_boxes} annotated boxes but {n_lines} exported label lines (classes outside the "
                                "version's class list are dropped)")
        elif ad.dataset_format == "imagefolder":
            folder, n = self.datasets.export_imagefolder(v["version"], out, classes, splits=("train", "val"))
            for sp in ("train", "val"):
                got = sorted(p.name for p in (Path(folder) / sp).iterdir() if p.is_dir())
                if got != sorted(classes):
                    problems.append(f"{sp}: class folders {got} differ from the version's classes")
            exp = sum(1 for it in v["images"] if it["split"] in ("train", "val"))
            if sum(n.values()) != exp:
                problems.append(f"{exp} labelled images but {sum(n.values())} exported")
        return problems

    def suggest_params(self, version_no, adapter_id=None):
        """Starting-point training parameters for the selected architecture and dataset. Suggestions only: no
        parameter set is a promise that the candidate will pass evaluation."""
        v = self.datasets.get_version(version_no)
        task = v.get("task_type") or "detection"
        adapter_id = adapter_id or self.default_adapter(task)
        n_train = (v.get("split_counts") or {}).get("train", 0)
        try:
            import psutil
            ram = psutil.virtual_memory().available / 2 ** 30
        except Exception:
            ram = 4.0
        t = self.cfg["training"]
        if task == "classification":
            s = {"imgsz": 224 if n_train >= 1000 else 160, "batch": 32 if ram >= 4 else 16,
                 "epochs": 50 if n_train < 2000 else 30, "patience": 10}
        else:
            s = {"imgsz": int(t["imgsz"]), "batch": 8 if ram >= 6 else 4,
                 "epochs": 100 if n_train < 500 else 60, "patience": 20 if n_train < 500 else 15}
        s["threads"] = self.default_threads()
        why = [f"{n_train} training images, {ram:.1f} GB RAM free, {os.cpu_count()} CPU cores",
               "small datasets: more epochs with early stopping (patience) instead of a fixed short run",
               "image size: keep the size the model will be used at (inference uses the same size)"]
        return {"adapter": adapter_id, "task_type": task, "params": s, "why": why,
                "disclaimer": "starting point only - no epoch count, batch size or image count guarantees that the "
                              "candidate passes the evaluation gates"}

    def training_images_for(self, version, base):
        """SHA-1 of every image the new model will have seen: the version's train split + (lineage) everything its
        base model was trained on - a fine-tuned model's base training images can never be held-out evidence."""
        sha = {it["sha1"] for it in version["images"] if it["split"] == "train"}
        if (base or {}).get("type") in ("model", "continue"):
            sha |= self.registry.training_image_sha1(base["model_id"])
        return sorted(sha)

    def start(self, dataset_version, base, epochs=None, imgsz=None, batch=None, patience=None, threads=None,
              name=None, adapter_id=None, augmentation=None, device=None, plan=None):
        """augmentation: an augmentation set (services/augment.py) of THIS version - its variants are added to the
        exported TRAIN folder only; validation stays the version's untouched originals."""
        from ..adapters import get_adapter
        busy = self.running_job()
        if busy is not None:                               # CPU training: one job at a time, whoever asks
            raise TrainingError(f"another training job is running ({busy['id']}) - wait for it or cancel it")
        t0 = self.cfg["training"]
        checks, base_path = self.preflight(dataset_version, base, adapter_id,
                                           {"batch": int(batch or t0["batch"]), "imgsz": int(imgsz or t0["imgsz"])})
        bad = [c for c in checks if not c["ok"]]
        if bad:
            raise TrainingError("; ".join(f"{c['check']}: {c['message']}" for c in bad))
        v = self.datasets.get_version(dataset_version)
        t = self.cfg["training"]
        params = {"epochs": int(epochs or t["epochs"]), "imgsz": int(imgsz or t["imgsz"]),
                  "batch": int(batch or t["batch"]), "patience": int(patience if patience is not None else t["patience"]),
                  "threads": int(threads or self.default_threads()), "device": device or "cpu", "workers": 0,
                  "cache": False}
        if params["epochs"] < 1 or params["batch"] < 1 or params["imgsz"] < 64 or params["threads"] < 1:
            raise TrainingError("invalid training parameters")
        job_id = new_id("train")
        d = self.dir / job_id
        d.mkdir(parents=True)
        ad = get_adapter(adapter_id or self.default_adapter(v.get("task_type") or "detection"))
        data_yaml = data_dir = None
        aug = None
        if augmentation and ad.dataset_format != "yolo-detect":
            raise TrainingError("augmentation sets are available for object-detection training")
        if augmentation:
            man = self.augment.get_set(augmentation)
            if int(man["dataset_version"]) != int(dataset_version):
                raise TrainingError("the augmentation set belongs to another dataset version")
        if ad.dataset_format == "yolo-detect":
            data_yaml, n = self.datasets.export_yolo(dataset_version, d / "data", v["classes"], splits=("train", "val"))
            if augmentation:
                ex = self.augment.export_into(augmentation, d / "data", v["classes"])
                rep = self.augment.get_set(augmentation).get("validation") or {}
                aug = {"set_id": augmentation, "multiplier": man["settings"]["multiplier"],
                       "target_variants": man["settings"].get("target_variants"),
                       "preset": man["settings"]["preset"], "seed": man["settings"]["seed"],
                       "original_train": n.get("train", 0), "augmented_train": ex["copied"],
                       "skipped_invalid": ex["skipped_invalid"], "val": n.get("val", 0),
                       "validation": rep.get("summary"), "duplicates_dropped": rep.get("duplicates_dropped"),
                       "requested": man.get("requested"), "generated": man.get("generated"),
                       "generated_full": man.get("generated_full", man.get("generated")),
                       "generated_crops": man.get("generated_crops", 0), "rejected": man.get("rejected")}
                n = {**n, "train_augmented": ex["copied"]}
        elif ad.dataset_format == "imagefolder":
            data_dir, n = self.datasets.export_imagefolder(dataset_version, d / "data", v["classes"],
                                                           splits=("train", "val"))
        else:
            raise TrainingError(f"{ad.label}: dataset format {ad.dataset_format!r} has no exporter")
        export_check = self._export_check(data_yaml, v["classes"]) if data_yaml else None
        write_json(d / "training_images.json", self.training_images_for(v, base))
        ref = self.datasets.version_ref(v)
        j = {"id": job_id, "status": QUEUED, "name": name or f"Candidate from {ref['label']}",
             "dataset_version_ref": ref,
             "created_at": now_iso(), "created_by": current_user(), "dataset_version": int(dataset_version),
             "task_type": v.get("task_type") or "detection", "adapter": ad.id,
             "classes": list(v["classes"]), "class_map": {str(i): c for i, c in enumerate(v["classes"])},
             "dataset_scope": self.datasets.version_scope(v), "split_revision": v.get("split_revision"),
             "export_check": export_check, "base_record": self._base_record(base),
             "dataset_splits": v.get("split_counts"),
             "architecture": self.base_architecture(base) if ad.id == "ultralytics_detect" else None,
             "base": {**base, "weights": str(base_path)}, "params": params,
             "data_yaml": str(data_yaml) if data_yaml else None, "data_dir": str(data_dir) if data_dir else None,
             "exported": n, "augmentation": aug, "workspace": str(self.ws.root), "pid": None, "plan": plan,
             "started_at": None, "finished_at": None, "result_model_id": None, "error": None}
        from . import resources
        j["resources_at_start"] = {**resources.snapshot(), "estimate_gb": resources.estimate_gb(
            self.cfg, "classifier_training" if j["task_type"] == "classification" else "detector_training", params)}
        write_json(d / "job.json", j)
        self._spawn(d, j, params)
        self.ws.audit("training.start", job_id, dataset_version=dataset_version, base=base, params=params,
                      adapter=ad.id, architecture=j["architecture"], scope=j["dataset_scope"].get("label"))
        return self.get_job(job_id)

    def _spawn(self, d, j, params):
        """Start the worker process of job folder `d` (separate, low priority, its own thread limits)."""
        t = self.cfg["training"]
        env = dict(os.environ)
        th = str(params["threads"])
        env.update(OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, OPENBLAS_NUM_THREADS=th, POC_PLATFORM_WORKSPACE=str(self.ws.root),
                   PYTHONIOENCODING="utf-8", YOLO_OFFLINE="1", PYTHONUNBUFFERED="1")
        flags = 0
        if os.name == "nt":
            flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if t.get("low_priority", True):
                flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        log = open(d / "train.log", "ab")
        proc = subprocess.Popen([sys.executable, "-m", "vision_platform.jobs.train_worker", str(d)],
                                cwd=str(PLATFORM_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=flags)
        log.close()
        self._procs[j["id"]] = proc
        j.update(status=RUNNING, pid=proc.pid, started_at=j.get("started_at") or now_iso())
        write_json(d / "job.json", j)
        return j

    def resume(self, job_id):
        """Continue an INTERRUPTED job (application closed / process killed) from its last checkpoint - same job, same
        data export, same lineage; nothing is retrained from scratch. Refused when no checkpoint exists."""
        j = self.refresh(job_id)
        if j["status"] != INTERRUPTED:
            raise TrainingError(f"only an interrupted job can be resumed (this one is {j['status']})")
        if self.running_job() is not None:
            raise TrainingError("another training job is running")
        last = self.dir / job_id / "run" / "train" / "weights" / "last.pt"
        if not last.exists():
            raise TrainingError("no checkpoint was saved before the interruption - start a new run")
        (self.dir / job_id / "cancel.flag").unlink(missing_ok=True)
        j.update(resume_from=str(last), error=None, finished_at=None, termination=None,
                 resumes=(j.get("resumes") or []) + [{"at": now_iso(), "from": last.name}])
        write_json(self.dir / job_id / "job.json", j)
        self.ws.audit("training.resume", job_id)
        return self._spawn(self.dir / job_id, j, j["params"])

    def start_verifier(self, crop_ds, rows, params, name, experimental=None):
        """Train a product-specific identity classifier (adapter torchvision_mobilenet) on a crop dataset - same job
        machinery (separate low-priority process, progress, cancel); registered as a CANDIDATE classifier of that
        product variant only. `rows`: train + val crops (the caller never passes test crops)."""
        from ..adapters import get_adapter
        if any(r["split"] not in ("train", "val") for r in rows):
            raise TrainingError("test crops must never be used for training")
        if self.running_job() is not None:
            raise TrainingError("another training job is running")
        if self.live_inspection_active():
            raise TrainingError("live inspection is running - stop it before training")
        ad = get_adapter("torchvision_mobilenet")
        ok, msg = ad.available()
        if not ok:
            raise TrainingError(msg)
        job_id = new_id("train")
        d = self.dir / job_id
        d.mkdir(parents=True)
        write_json(d / "manifest.json", rows)
        p = {**params, "threads": int(params.get("threads") or self.default_threads())}
        j = {"id": job_id, "kind": "verifier", "status": QUEUED, "name": name, "created_at": now_iso(),
             "created_by": current_user(), "dataset_version": crop_ds["source"]["dataset_version"],
             "crop_dataset_id": crop_ds["id"], "product_id": crop_ds["product_id"], "variant_id": crop_ds["variant_id"],
             "task_type": "classification", "adapter": ad.id,
             "classes": list(crop_ds["classes"]) + ([crop_ds["reject_label"]] if crop_ds.get("reject_label") else []),
             "reject_label": crop_ds.get("reject_label"), "experimental": experimental,
             "class_map": crop_ds["class_map"], "dataset_scope": {"label": crop_ds["label"]},
             "base": {"weights": f"torchvision {p['arch']} ImageNet (offline cache)", "type": "imagenet"},
             "params": p, "manifest": str(d / "manifest.json"),
             "exported": {"train": sum(r["split"] == "train" for r in rows), "val": sum(r["split"] == "val" for r in rows)},
             "workspace": str(self.ws.root), "pid": None, "started_at": None, "finished_at": None,
             "result_model_id": None, "error": None}
        write_json(d / "job.json", j)
        write_json(d / "training_images.json", [])
        env = dict(os.environ)
        th = str(p["threads"])
        env.update(OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, OPENBLAS_NUM_THREADS=th, POC_PLATFORM_WORKSPACE=str(self.ws.root),
                   PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = 0
        if os.name == "nt":
            flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if self.cfg["training"].get("low_priority", True):
                flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        log = open(d / "train.log", "ab")
        proc = subprocess.Popen([sys.executable, "-m", "vision_platform.jobs.train_worker", str(d)],
                                cwd=str(PLATFORM_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=flags)
        log.close()
        self._procs[job_id] = proc
        j.update(status=RUNNING, pid=proc.pid, started_at=now_iso())
        write_json(d / "job.json", j)
        self.ws.audit("training.start", job_id, kind="verifier", crop_dataset=crop_ds["id"], params=p,
                      scope=crop_ds["label"])
        return j

    def pause(self, job_id, reason="paused by the operator", wait_s=60.0):
        """Stop a running job so it can CONTINUE later from its last epoch checkpoint (resume()): the same job, data
        export and lineage. Refused without a checkpoint (nothing would be kept). The job becomes INTERRUPTED with
        termination kind "paused" - the Augment & Train run marks itself paused and never auto-resumes it."""
        j = self.refresh(job_id)
        if j["status"] != RUNNING:
            raise TrainingError(f"only a running job can be paused (this one is {j['status']})")
        if not (self.dir / job_id / "run" / "train" / "weights" / "last.pt").exists():
            raise TrainingError("no epoch has finished yet - nothing could be kept; wait for the first epoch or cancel")
        self.cancel(job_id, wait_s=wait_s)                    # cooperative stop between batches (the worker may
        j = self.get_job(job_id)                              # record "cancelled": corrected below)
        j.update(status=INTERRUPTED, error=f"paused: {reason} - resume to continue from the last epoch checkpoint",
                 termination={"kind": "paused", "reason": reason, "by": current_user()}, paused_at=now_iso())
        write_json(self.dir / job_id / "job.json", j)
        (self.dir / job_id / "cancel.flag").unlink(missing_ok=True)
        self.ws.audit("training.pause", job_id, reason=reason)
        return j

    def cancel(self, job_id, wait_s=20.0):
        j = self.refresh(job_id)
        if j["status"] not in (QUEUED, RUNNING):
            raise TrainingError(f"job is {j['status']}")
        (self.dir / job_id / "cancel.flag").write_text(now_iso(), encoding="utf-8")
        self.ws.audit("training.cancel", job_id)
        proc = self._procs.get(job_id)
        end = time.time() + wait_s
        while time.time() < end:                              # cooperative stop between batches
            if proc is not None and proc.poll() is not None:
                break
            if proc is None and not _pid_alive(j["pid"]):
                break
            time.sleep(0.25)
        else:
            try:
                if proc is not None:
                    proc.kill()
                else:
                    import psutil
                    psutil.Process(int(j["pid"])).kill()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
        j = self.get_job(job_id)
        if j["status"] in (QUEUED, RUNNING):
            j.update(status=CANCELLED, finished_at=now_iso())
            write_json(self.dir / job_id / "job.json", j)
        self._procs.pop(job_id, None)
        return j
