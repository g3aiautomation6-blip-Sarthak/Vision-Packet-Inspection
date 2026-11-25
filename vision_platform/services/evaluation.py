"""Evaluation of the ACTUAL deployed inspection pipeline, with acceptance criteria and evidence requirements.

The task type of the scope (vision_platform.tasktypes) selects the evaluation:
  detection       per image two outputs are scored against the ground-truth boxes:
                    detector   the model alone                                  -> diagnostics
                    pipeline   model + the deployed identity specialist, if any -> ACCEPTANCE (what really runs)
                               (vision_platform.specialists: POC2 P2/P3 baseline or any classification adapter)
  classification  the image's top label vs its ground-truth label; recipe outcome (pass / fail) agreement
Thresholds (operating point, per-class precision / recall, evidence minimums, required scenarios) come from the
requirement profiles (vision_platform.requirements) per task type and class risk - not from product code.
Per video (one recorded packing cycle with its true packet list): the full live engine (tracking, temporal identity,
cycle) is run offline and its PASS / FAIL is compared with the truth.

Specialist analysis ("p2p3" in reports, generic over the specialist's labels): for every ground-truth box of a class
the specialist acts on -> confusion of (1) the detector, (2) the specialist alone on the ground-truth box, (3) the
final pipeline, plus the ORIGIN of every final error (detector miss, detector class outside the specialist's
labels, specialist not invoked, specialist wrong, crop, fusion, class mapping).

Held-out rules (no leakage): excluded are images the model was trained on (SHA-1), images from the same recording
(group) as any training image, and images near-identical (dHash) to a training image. Videos with labelled frames in
the model's training set are reported as TRAINING (optimistic) and never count as evidence.

Scopes: dataset_version (model approval), recipe (recipe verification: also needs EVIDENCE - every recipe class with
enough held-out boxes, and held-out complete / missing / duplicate cases), appearance (new appearance vs model).
Detection acceptance (rules_version 3): every required class is judged by ONE versioned rule,
vision_platform/acceptance_rules.py precision_recall_balance_v1 - |precision % - recall %| <= 10 points PASS, > 10 FAIL,
precision or recall not computable -> NOT EVALUATED for that class (reported as insufficient evidence). There is no
fixed precision / recall / mAP minimum for detection any more; the report stores the profile, the raw precision and
recall, the difference and the per-class result (acceptance["detection_acceptance"]). Reports computed under
rules_version 2 (minimum precision / recall 0.90 with intervals) are kept and shown as stored.
Outcome of every evaluation (acceptance["status"], rules_version 2 / 3):
  PASS                   every MANDATORY gate passes, data / mapping valid, required evidence present
  PASS_WITH_WARNINGS     mandatory gates pass; a RECOMMENDED target, statistical confidence or a non-critical evidence
                         item is not met - may proceed to more testing, never approved automatically
  FAIL                   a mandatory metric is CONCLUSIVELY below its threshold (95 % interval entirely below it), a
                         false PASS verdict, or the model cannot output a required class
  INSUFFICIENT_EVIDENCE  no mandatory failure, but too few held-out samples to decide (or required evidence missing)
  NOT_EVALUATED          the evaluation could not run: technical error, class-mapping / configuration mismatch, or no
                         held-out data - never a model-performance verdict
Every gate records the observed value, sample count, interval, threshold, threshold SOURCE, mandatory / recommended,
category (model | data | configuration | technical) and a next step. Older reports (VALIDATED / FAILED / BLOCKED) are
kept unchanged and shown as computed under rules_version 1 (outcome_of() maps them for display).

Two layers for detection: A = detector (per-class P / R at the operating point, mAP50, mAP50-95, confusion, misses,
false detections, confidence distribution); B = the inspection DECISION through the recipe rules (complete accepted,
missing / duplicate caught, misclassified images, false PASS, false FAIL, UNCERTAIN).
"""
from .. import acceptance_rules as AR
import time

from .. import tasktypes
from ..pipeline_adapter import run_pipeline_on_image
from ..specialists import load_handle
from ..storage import current_user, new_id, now_iso, read_json, write_json
from .catalog import ACTIVE, DRAFT
from .inference import read_image
from .live_engine import run_video_cycle
from .rules import FAIL, PASS, count_classes, evaluate_counts, rule_scenarios, uncertain_counts

VALIDATED, FAILED, BLOCKED = "VALIDATED", "FAILED", "BLOCKED"            # rules_version 1 (stored reports)
PASS_, PASS_W, FAIL_, INSUFF, NOT_EVAL = "PASS", "PASS_WITH_WARNINGS", "FAIL", "INSUFFICIENT_EVIDENCE", "NOT_EVALUATED"
OUTCOMES = (PASS_, PASS_W, FAIL_, INSUFF, NOT_EVAL)
PASSING = (PASS_, PASS_W)
RULES_VERSION = 3          # 3: detection classes judged by acceptance_rules (precision_recall_balance_v1)
_LEGACY = {VALIDATED: PASS_, FAILED: FAIL_, BLOCKED: INSUFF}


def outcome_of(acceptance):
    """Outcome of a stored acceptance block (maps rules_version 1 statuses for display; never re-judges)."""
    st = (acceptance or {}).get("status")
    if st in OUTCOMES:
        return st
    if st in _LEGACY:
        return _LEGACY[st]
    return PASS_ if (acceptance or {}).get("passed") else FAIL_


_Z = {0.8: 1.2816, 0.9: 1.6449, 0.95: 1.96, 0.99: 2.5758}


def wilson(k, n, level=0.95):
    """Wilson score interval of a rate k / n (None without samples)."""
    if not n:
        return None
    z = _Z.get(round(float(level), 2), 1.96)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


MAP_IOUS = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def map_accumulate(store, gt_boxes, preds):
    """Per class: number of ground-truth boxes and every prediction's (confidence, TP flag per IoU threshold), matched
    greedily by confidence to unmatched boxes of the same class (COCO / Ultralytics convention)."""
    by = {}
    for b in gt_boxes:
        by.setdefault(b["class_name"], ([], []))[0].append([b["x1"], b["y1"], b["x2"], b["y2"]])
    for p in preds:
        by.setdefault(p["class_name"], ([], []))[1].append(p)
    for c, (gs, ps) in by.items():
        st = store.setdefault(c, {"n_gt": 0, "preds": []})
        st["n_gt"] += len(gs)
        ps = sorted(ps, key=lambda p: -p["conf"])
        ious = [[iou(p["box"], g) for g in gs] for p in ps]
        flags = [[False] * len(MAP_IOUS) for _ in ps]
        for ti, t in enumerate(MAP_IOUS):
            used = set()
            for pi in range(len(ps)):
                best, bj = -1.0, None
                for gj, v in enumerate(ious[pi]):
                    if gj not in used and v >= t and v > best:
                        best, bj = v, gj
                if bj is not None:
                    used.add(bj)
                    flags[pi][ti] = True
        st["preds"] += [(float(p["conf"]), f) for p, f in zip(ps, flags)]


def average_precision(preds, n_gt, ti=0):
    """101-point interpolated AP (COCO) at IoU threshold index ti; None without ground truth."""
    import bisect
    if not n_gt:
        return None
    ps = sorted(preds, key=lambda x: -x[0])
    tp = fp = 0
    rec, prec = [], []
    for _, f in ps:
        tp += f[ti]
        fp += not f[ti]
        rec.append(tp / n_gt)
        prec.append(tp / (tp + fp))
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    total = 0.0
    for r in (i / 100 for i in range(101)):
        j = bisect.bisect_left(rec, r - 1e-12)
        total += prec[j] if j < len(prec) else 0.0
    return total / 101


def map_finish(store, classes=None):
    """{per_class: {c: {map50, map50_95, gt, predictions}}, map50, map50_95 (mean over classes with ground truth)}"""
    per = {}
    for c, st in store.items():
        if classes is not None and c not in classes:
            continue
        a50 = average_precision(st["preds"], st["n_gt"], 0)
        aps = [average_precision(st["preds"], st["n_gt"], i) for i in range(len(MAP_IOUS))]
        per[c] = {"gt": st["n_gt"], "predictions": len(st["preds"]),
                  "map50": None if a50 is None else round(a50, 4),
                  "map50_95": None if aps[0] is None else round(sum(aps) / len(aps), 4)}
    have = [v for v in per.values() if v["gt"]]
    return {"per_class": per,
            "map50": round(sum(v["map50"] for v in have) / len(have), 4) if have else None,
            "map50_95": round(sum(v["map50_95"] for v in have) / len(have), 4) if have else None,
            "ious": MAP_IOUS}


CONF_BINS = [0.0, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0001]


def conf_accumulate(store, outcomes):
    """Confidence distribution per class of correct detections, wrong-class detections and false detections."""
    for o in outcomes:
        if o.get("conf") is None:
            continue
        kind = {"correct": "correct", "wrong_class": "wrong_class", "false_positive": "false_positive"}.get(o["outcome"])
        if kind is None:
            continue
        c = o["pred"]
        h = store.setdefault(c, {k: [0] * (len(CONF_BINS) - 1) for k in ("correct", "wrong_class", "false_positive")})
        for i in range(len(CONF_BINS) - 1):
            if CONF_BINS[i] <= o["conf"] < CONF_BINS[i + 1]:
                h[kind][i] += 1
                break


class EvaluationError(ValueError):
    pass


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match_image(gt_boxes, preds, iou_thr):
    """Per-class TP / FP / FN of one image (greedy, confidence-ordered, same class)."""
    out = {}
    classes = {b["class_name"] for b in gt_boxes} | {p["class_name"] for p in preds}
    for c in classes:
        g = [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in gt_boxes if b["class_name"] == c]
        ps = sorted([p for p in preds if p["class_name"] == c], key=lambda p: -p["conf"])
        used, tp = set(), 0
        for p in ps:
            best, bi = 0.0, None
            for i, gb in enumerate(g):
                if i not in used:
                    v = iou(p["box"], gb)
                    if v > best:
                        best, bi = v, i
            if bi is not None and best >= iou_thr:
                used.add(bi)
                tp += 1
        out[c] = {"tp": tp, "fp": len(ps) - tp, "fn": len(g) - tp}
    return out


def _accumulate(per_class, gt_boxes, preds, thr):
    for c, r in match_image(gt_boxes, preds, thr).items():
        pc = per_class.setdefault(c, {"gt": 0, "tp": 0, "fp": 0, "fn": 0})
        pc["tp"] += r["tp"]
        pc["fp"] += r["fp"]
        pc["fn"] += r["fn"]
        pc["gt"] += r["tp"] + r["fn"]


def _finish_per_class(per_class, model_classes):
    for c, pc in per_class.items():
        pc["precision"] = round(pc["tp"] / (pc["tp"] + pc["fp"]), 4) if pc["tp"] + pc["fp"] else None
        pc["recall"] = round(pc["tp"] / pc["gt"], 4) if pc["gt"] else None
        pc["supported"] = c in model_classes
    return per_class


BACKGROUND = "(none)"
LOOSE_IOU = 0.3                     # diagnostic only: localisation-tolerant matching (box-convention differences)


def diagnose_image(gt_boxes, preds, iou_thr):
    """Class-AGNOSTIC matching of ground truth and predictions of one image, for diagnosis: every GT box gets the
    prediction that overlaps it (IoU >= iou_thr; a same-class one is preferred, then the highest IoU), so a packet
    found with the WRONG class shows up as a confusion instead of a miss + a false positive.
    Returns [{"gt": class|BACKGROUND, "pred": class|BACKGROUND, "conf", "iou", "gt_box", "pred_box", "outcome"}];
    outcome: correct | wrong_class | missed | false_positive."""
    used, out = set(), []
    for g in sorted(gt_boxes, key=lambda b: b["class_name"]):
        gb = [g["x1"], g["y1"], g["x2"], g["y2"]]
        cand = [(iou(gb, p["box"]), j) for j, p in enumerate(preds) if j not in used]
        cand = [(o, j) for o, j in cand if o >= iou_thr]
        same = [(o, j) for o, j in cand if preds[j]["class_name"] == g["class_name"]]
        pick = max(same) if same else (max(cand) if cand else None)
        if pick is None:
            out.append({"gt": g["class_name"], "pred": BACKGROUND, "conf": None, "iou": None, "gt_box": gb,
                        "pred_box": None, "outcome": "missed"})
            continue
        o, j = pick
        used.add(j)
        p = preds[j]
        out.append({"gt": g["class_name"], "pred": p["class_name"], "conf": round(float(p["conf"]), 4),
                    "iou": round(o, 3), "gt_box": gb, "pred_box": [round(float(v), 1) for v in p["box"]],
                    "outcome": "correct" if p["class_name"] == g["class_name"] else "wrong_class"})
    for j, p in enumerate(preds):
        if j not in used:
            out.append({"gt": BACKGROUND, "pred": p["class_name"], "conf": round(float(p["conf"]), 4), "iou": None,
                        "gt_box": None, "pred_box": [round(float(v), 1) for v in p["box"]], "outcome": "false_positive"})
    return out


def _bucket(bd, cls):
    return bd.setdefault(cls, {"correct": 0, "not_detected": 0, "localisation": 0, "below_threshold": 0,
                               "below_threshold_confs": [], "wrong_class": {}, "fp_background": 0,
                               "fp_localisation_or_duplicate": 0, "fp_confused_from": {}, "examples": {}})


def _example(b, kind, image_id):
    ex = b["examples"].setdefault(kind, [])
    if image_id not in ex and len(ex) < 12:
        ex.append(image_id)


def error_breakdown(bd, outcomes, raw_detections, iou_thr, image_id):
    """WHY each error happened (evidence for the diagnosis): a missed object that the model did see below the
    operating confidence (threshold), saw with a poorly placed box (localisation) or did not see at all; a wrong
    class (confusion); a false positive on background or on / next to a real object (localisation / duplicate)."""
    for o in outcomes:
        if o["outcome"] == "correct":
            _bucket(bd, o["gt"])["correct"] += 1
        elif o["outcome"] == "missed":
            b = _bucket(bd, o["gt"])
            if o.get("gt_box") is None:                        # classification: no box -> top label below conf
                b["below_threshold"] += 1
                _example(b, "below_threshold", image_id)
                continue
            cands = [(iou(o["gt_box"], d["box"]), d) for d in raw_detections]
            best = max(cands, key=lambda x: x[0]) if cands else (0.0, None)
            if best[0] >= iou_thr:
                b["below_threshold"] += 1
                b["below_threshold_confs"].append(round(float(best[1]["conf"]), 3))
                _example(b, "below_threshold", image_id)
            elif best[0] >= 0.1:
                b["localisation"] += 1
                _example(b, "localisation", image_id)
            else:
                b["not_detected"] += 1
                _example(b, "not_detected", image_id)
        elif o["outcome"] == "wrong_class":
            b = _bucket(bd, o["gt"])
            b["wrong_class"][o["pred"]] = b["wrong_class"].get(o["pred"], 0) + 1
            _example(b, f"wrong_class:{o['pred']}", image_id)
            p = _bucket(bd, o["pred"])
            p["fp_confused_from"][o["gt"]] = p["fp_confused_from"].get(o["gt"], 0) + 1
        elif o["outcome"] == "false_positive":
            b = _bucket(bd, o["pred"])
            near = [x for x in outcomes if x.get("gt_box") and o.get("pred_box") and iou(x["gt_box"], o["pred_box"]) >= 0.1]
            if near:
                b["fp_localisation_or_duplicate"] += 1
                _example(b, "fp_localisation_or_duplicate", image_id)
            else:
                b["fp_background"] += 1
                _example(b, "fp_background", image_id)


def _add_confusion(cm, outcomes):
    for o in outcomes:
        row = cm.setdefault(o["gt"], {})
        row[o["pred"]] = row.get(o["pred"], 0) + 1


def _empty_confusion(labels, extra):
    cols = list(labels) + list(extra)
    return {g: {c: 0 for c in cols} for g in labels}


class EvaluationService:
    def __init__(self, ws, cfg, catalog, datasets, registry, model_cache, specialists=None):
        self.ws, self.cfg, self.catalog, self.datasets = ws, cfg, catalog, datasets
        self.registry, self.models, self.specialists = registry, model_cache, specialists
        self.dir = ws / "evaluations"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._handles = {}

    # ================================================================ storage
    def list_evaluations(self, model_id=None, scope_type=None):
        out = []
        for f in self.dir.glob("*.json"):
            try:
                e = read_json(f)
            except Exception:                                   # a corrupted report must not hide the others
                continue
            if e and (model_id is None or e["model_id"] == model_id) and \
                    (scope_type is None or e["scope"]["type"] == scope_type):
                out.append(e)
        return sorted(out, key=lambda e: e["finished_at"], reverse=True)

    def get(self, eval_id):
        e = read_json(self.dir / f"{eval_id}.json")
        if e is None:
            raise EvaluationError(f"unknown evaluation {eval_id}")
        return e

    # ================================================================ specialist
    def specialist_handle(self, specialist_id="deployed"):
        """(handle or None, specialist record or None). "deployed" = the specialist currently in use."""
        if specialist_id is None or self.specialists is None:
            return None, None
        rec = self.specialists.deployed() if specialist_id == "deployed" else self.specialists.get(specialist_id)
        if rec is None:
            return None, None
        if rec["id"] not in self._handles:
            self._handles[rec["id"]] = load_handle(self.cfg, rec, self.specialists.weights_path(rec["id"]))
        return self._handles[rec["id"]], rec

    def _req(self):
        req = getattr(self, "requirements", None)
        if req is None:
            from ..requirements import Requirements
            req = Requirements(self.cfg, self.catalog)
        return req

    def scope_task(self, scope):
        """Task type of an evaluation scope (dataset version / recipe revision; appearance scopes are detection)."""
        t = scope.get("type")
        if t == "dataset_version":
            return tasktypes.task_of(self.datasets.get_version(scope["version"]))
        if t == "recipe":
            return tasktypes.task_of(self.catalog.get_revision(scope["product_id"], scope["variant_id"],
                                                              scope["revision"]))
        return tasktypes.DEFAULT_TASK

    def check_weights(self, model):
        """The weights on disk must be the registered ones (a cached in-memory copy is not evidence)."""
        import hashlib
        wp = self.registry.weights_path(model["id"])
        if not wp.exists():
            raise EvaluationError(f"model weights missing on disk: {wp} - restore them from a backup")
        if hashlib.md5(wp.read_bytes(), usedforsecurity=False).hexdigest() != model["md5"]:
            raise EvaluationError(f"model weights changed on disk (md5 mismatch): {wp} - restore them from a backup")

    # ================================================================ scope + held-out
    def _variant_revision(self, pid, vid):
        revs = [r for r in self.catalog.list_revisions(pid, vid) if r["status"] != DRAFT]
        act = [r for r in revs if r["status"] == ACTIVE]
        return (act or revs or [None])[-1]

    def resolve_scope(self, scope):
        """-> (label, [(meta, annotation)], focus classes, recipe revision or None, [videos], excluded)"""
        t = scope.get("type")
        excluded = {"unannotated": 0, "invalid_annotation": 0}
        items, focus, recipe, videos = [], None, None, []
        if t == "dataset_version":
            v = self.datasets.get_version(scope["version"])
            splits = scope.get("splits") or ["val", "test"]
            for it in v["images"]:
                if it["split"] in splits:
                    items.append((self.datasets.get_meta(it["id"]), self.datasets.version_annotation(it)))
            focus = list(v["classes"])
            vs = self.datasets.version_scope(v)
            videos = self.datasets.list_videos(vs["product_id"], vs["variant_id"]) if vs["product_id"] else \
                self.datasets.list_videos()
            label = f"Dataset {self.datasets.version_ref(v)['label']} ({'+'.join(splits)})"
        elif t == "recipe":
            recipe = self.catalog.get_revision(scope["product_id"], scope["variant_id"], scope["revision"])
            p, var = self.catalog.get_variant(scope["product_id"], scope["variant_id"])
            for m in self.datasets.scope_images((p["id"], var["id"])):          # the variant's dataset only
                items.append((m, self.datasets.get_annotation(m["id"])))
            focus = list(self.catalog.expected_counts(recipe))
            videos = self.datasets.list_videos(p["id"], var["id"])
            label = f"Recipe {p['name']} / {var['name']} r{recipe['revision']}"
        elif t == "appearance":
            pt = self.catalog.get_packet_type(scope["packet_type_id"])
            for m in self.datasets.list_images(appearance=(pt["id"], int(scope["rev"]))):
                items.append((m, self.datasets.get_annotation(m["id"])))
            focus = [pt["class_name"]]
            label = f"Appearance {pt['code']} {pt['name']} r{scope['rev']}"
        else:
            raise EvaluationError(f"unknown scope type {t!r}")
        names = set(self.catalog.class_names())
        kept = []
        for m, a in items:
            if not a:
                excluded["unannotated"] += 1
            elif self.datasets.annotation_issues(m, a, names):
                excluded["invalid_annotation"] += 1
            else:
                kept.append((m, a))
        return label, kept, focus, recipe, videos, excluded

    def heldout(self, model_id, items, same_session=False):
        """Remove everything the model has seen: trained images, their recordings (groups) and near-duplicates.
        same_session=True (ONLY the validation of an EXPERIMENTAL version whose validation shares sessions with
        training): exact training images are still removed; same-session / near-identical frames are KEPT and
        counted - the report is flagged as not independent."""
        trained = self.registry.training_image_sha1(model_id)
        excluded = {"used_for_training": 0, "same_recording_as_training": 0, "near_duplicate_of_training": 0}
        if not trained:
            return items, excluded, trained, False
        if same_session:
            out = [(m, a) for m, a in items if m["sha1"] not in trained]
            excluded["used_for_training"] = len(items) - len(out)
            near = {x[0] for x in self.datasets.near_duplicates([m for m, _ in out], train_sha1=trained)}
            excluded["near_duplicate_of_training"] = len(near)
            out = [(m, a) for m, a in out if m["id"] not in near]
            excluded["same_session_kept_not_independent"] = len(out)
            return out, excluded, trained, True
        groups = {m.get("group") for m in self.datasets.list_images() if m["sha1"] in trained and m.get("group")}
        out = []
        for m, a in items:
            if m["sha1"] in trained:
                excluded["used_for_training"] += 1
            elif m.get("group") and m["group"] in groups:
                excluded["same_recording_as_training"] += 1
            else:
                out.append((m, a))
        near = {x[0] for x in self.datasets.near_duplicates([m for m, _ in out], train_sha1=trained)}
        excluded["near_duplicate_of_training"] = len(near)
        return [(m, a) for m, a in out if m["id"] not in near], excluded, trained, True

    # ================================================================ run
    def run(self, model_id, scope, progress=None, cancel=None, specialist_id="deployed", include_videos=True,
            verification=None):
        """Evaluate; a technical / configuration problem is RECORDED as NOT_EVALUATED (never as a model failure).
        Wrong requests (unknown scope, model of another task type) and cancellation raise EvaluationError."""
        model = self.registry.get_model(model_id)
        task = self.scope_task(scope)
        if model["task_type"] != task:
            raise EvaluationError(f"the model is a {model['task_type']} model; this scope is a {task} task")
        try:
            self.check_weights(model)
        except EvaluationError as e:
            return self._not_evaluated(model, scope, task, "technical", str(e),
                                       "restore the registered weights from a backup (Settings -> Backups), then "
                                       "re-run the evaluation")
        focus = self._scope_classes(scope, task)
        if focus and not set(focus) & set(model["classes"]):
            return self._not_evaluated(
                model, scope, task, "configuration",
                f"none of the evaluated classes ({', '.join(focus[:8])}) is an output of this model (its outputs: "
                f"{', '.join(model['classes'][:12])}) - the class names do not map, so the model's quality could not "
                "be measured",
                "if the model knows the same physical objects under other names, declare its output-class mapping "
                "(Models -> model -> Class mapping, with a reason); otherwise evaluate it on data of its own classes")
        if scope.get("type") == "dataset_version":
            vs = self.datasets.version_scope(self.datasets.get_version(scope["version"]))
            if vs["source"] in ("mixed",):
                return self._not_evaluated(
                    model, scope, task, "configuration",
                    f"dataset v{scope['version']} holds images of several product variants - its ground truth has no "
                    "single class configuration",
                    "evaluate on a version of one product variant (Datasets -> Readiness & versions, product selected)")
        miss = [c for c in (focus or []) if c not in model["classes"]]
        if miss and task == "detection":
            return self._not_evaluated(
                model, scope, task, "configuration",
                f"the model cannot output {', '.join(miss[:8])} - these classes of the evaluated product would all "
                "count as misses, which measures the class map, not the model",
                "evaluate the model on a product variant whose classes it outputs, or declare its output-class "
                "mapping (Models -> model -> Class mapping) when the same objects have other names")
        try:
            if task == "classification":
                return self._run_classification(model, scope, progress, cancel)
            return self._run_detection(model, scope, progress, cancel, specialist_id, include_videos, verification)
        except EvaluationError:
            raise
        except Exception as e:                       # inference / adapter failure: not a performance verdict
            return self._not_evaluated(model, scope, task, "technical", f"{type(e).__name__}: {e}",
                                       "check that the model's adapter is available (Settings -> capabilities) and "
                                       "its weights load; then re-run")

    def _scope_classes(self, scope, task):
        t = scope.get("type")
        if t == "dataset_version":
            return list(self.datasets.get_version(scope["version"])["classes"])
        if t == "recipe":
            rev = self.catalog.get_revision(scope["product_id"], scope["variant_id"], scope["revision"])
            return list(self.catalog.expected_counts(rev)) if task == "detection" else \
                list(self.catalog.required_classes(rev))
        if t == "appearance":
            return [self.catalog.get_packet_type(scope["packet_type_id"])["class_name"]]
        return []

    def _not_evaluated(self, model, scope, task, category, reason, next_step):
        """Record an evaluation that could not produce metrics (kept in the model's history, never passing)."""
        try:
            label = self.resolve_scope(scope)[0]
        except Exception:
            label = str(scope.get("type"))
        gates = [{"gate": "evaluation run", "class": None, "observed": None, "threshold": None, "comparison": None,
                  "n": 0, "interval": None, "status": "not_evaluated", "level": "mandatory", "category": category,
                  "source": "evaluation rules", "detail": reason, "next_step": next_step}]
        acceptance = {"passed": False, "status": NOT_EVAL, "outcome": NOT_EVAL, "rules_version": RULES_VERSION,
                      "failures": [], "missing_evidence": [], "warnings": [], "gates": gates, "reason": reason,
                      "category": category, "next_step": next_step,
                      "summary": f"{NOT_EVAL} ({category}): {reason}"}
        rid = new_id("eval")
        zero_v = {"TP_PASS": 0, "TN_FAIL": 0, "FALSE_PASS": 0, "FALSE_FAIL": 0, "UNCERTAIN": 0}
        rep = {"id": rid, "model_id": model["id"], "model_version": model["version"], "model_md5": model.get("md5"),
               "specialist_id": None, "specialist_md5": None, "specialist_status": "not run", "pipeline": "not run",
               "task_type": task, "scope": {**scope, "label": label}, "started_by": current_user(),
               "finished_at": now_iso(), "rules_version": RULES_VERSION, "requirements": {}, "params": {},
               "inputs": {"images": [], "videos": []}, "excluded": {}, "notes": [reason], "per_class": {},
               "per_class_detector": {}, "summary": {"images": 0, "videos_held_out": 0, "videos_training": 0,
                                                     "count_agreement": None, "verdicts": zero_v, "verdict_cases": 0,
                                                     "verdict_accuracy": None, "cases": {}, "detector_false_pass": 0,
                                                     "seconds": 0},
               "p2p3": None, "specialist_analysis": None, "videos": [], "failures": [], "confusion": {},
               "confusion_detector": {}, "per_image": [], "error_breakdown": {}, "per_variant": {}, "per_scenario": {},
               "versions": {"model": {"id": model["id"], "version": model["version"], "md5": model.get("md5")}},
               "specialist_aliases": {}, "data_quality": [{"level": "blocker", "message": reason}],
               "evidence": {"sufficient": None, "items": []}, "acceptance": acceptance,
               "detector_acceptance": acceptance, "rule_checks": [], "layer_a": None, "inspection": None}
        self._finalize(rep, model)
        write_json(self.dir / f"{rid}.json", rep)
        self.registry.attach_evaluation(model["id"], rep)
        self.ws.audit("evaluation.run", rid, model_id=model["id"], scope=label, passed=False, status=NOT_EVAL,
                      category=category)
        return rep

    def _finalize(self, rep, model):
        """The evaluation contract (services/lifecycle.py): precise run stamp, immutable manifest, which evaluation
        kinds were measured, and a failure kind on every gate. Applied to every report before it is written."""
        from .lifecycle import build_manifest, evaluation_types, failure_kind, run_stamp
        rep["run"] = {"id": rep["id"], **run_stamp()}
        for blk in (rep.get("acceptance") or {}, rep.get("detector_acceptance") or {}):
            for g in blk.get("gates") or []:
                g.setdefault("failure_kind", failure_kind(g))
        rep["evaluation_types"] = evaluation_types(rep)
        from .simple_eval import simple_result
        sc = rep.get("scope") or {}
        if sc.get("type") == "dataset_version":
            try:
                from .integrity import version_integrity
                key = (sc["version"], self.datasets.state_fingerprint())
                cache = self.__dict__.setdefault("_integrity", {})
                if key not in cache:
                    cache[key] = version_integrity(self.datasets, self.catalog, self.cfg, sc["version"])
                it = cache[key]
                rep["dataset_integrity"] = {k: it[k] for k in ("version", "independence", "leakage", "blockers",
                                                               "warnings", "note")}
            except Exception as e:                  # the audit must never break an evaluation; recorded instead
                rep["dataset_integrity"] = {"independence": "unknown", "error": f"{type(e).__name__}: {e}"}
        try:
            from .eval_integrity import integrity_flags
            rep["integrity_flags"] = integrity_flags(rep, model, self.registry, self.datasets, self.cfg)
        except Exception as e:                      # recorded, never breaks an evaluation
            rep["integrity_flags"] = [{"code": "check_error", "level": "warning", "class": None,
                                       "message": f"integrity checks could not run: {type(e).__name__}: {e}"}]
        rep["simple"] = simple_result(rep, self.cfg, model_md5=model.get("md5"))
        rep["manifest"] = build_manifest(rep, model, self.cfg, self.datasets, self.catalog)
        if rep.get("dataset_integrity"):
            rep["manifest"]["dataset"]["independence"] = rep["dataset_integrity"].get("independence")
        return rep

    def _scope_variant(self, scope):
        """(product_id, variant_id) of a single-variant scope, else None."""
        if scope.get("type") == "recipe":
            return scope["product_id"], scope["variant_id"]
        if scope.get("type") == "dataset_version":
            vs = self.datasets.version_scope(self.datasets.get_version(scope["version"]))
            if vs.get("product_id") and vs.get("variant_id"):
                return vs["product_id"], vs["variant_id"]
        return None

    def _run_detection(self, model, scope, progress, cancel, specialist_id, include_videos, verification=None):
        """verification: None = the evaluated product's ACTIVE identity-verification configuration (if any);
        "off" = YOLO only; {proposal} = a candidate configuration of that product (comparison before activation)."""
        model_id = model["id"]
        req = self._req()
        acc = {**self.cfg["acceptance"], **req.for_task("detection")["acceptance"]}
        ev_cfg = self.cfg["evidence"]
        label, items, focus, recipe, videos, excluded = self.resolve_scope(scope)
        notes = []
        from .eval_integrity import class_counts
        annotated_before = class_counts(items)
        same = False
        if scope.get("type") == "dataset_version":
            sm = (self.datasets.get_version(int(scope["version"])).get("split_manifest") or {})
            splits = scope.get("splits") or []
            same = bool(sm.get("experimental")) and (
                (sm.get("experimental_validation") == "same_session" and splits == ["val"]) or
                (sm.get("experimental_test") == "same_session" and splits == ["test"]))
        items, ex2, trained, known = self.heldout(model_id, items, same_session=same)
        excluded.update(ex2)
        if same:
            notes.append(f"EXPERIMENTAL same-session {'test' if (scope.get('splits') or []) == ['test'] else 'validation'}"
                         ": these images are later frames of the same capture sessions as the training images "
                         "(near-duplicates of training frames removed) - the numbers show performance on unseen frames "
                         "of KNOWN sessions, NOT on new sessions; never independent test evidence")
        class_coverage = {"classes": list(focus or []), "annotated": annotated_before, "usable": class_counts(items),
                          "what": "annotated instances per class in the scope, and those left after removing images "
                                  "the model (or its fine-tuning lineage) was trained on"}
        if not known:
            notes.append("the model's training images are unknown (imported model): results may be optimistic")
        origin_version = (model.get("origin") or {}).get("dataset_version")
        if origin_version is not None and scope.get("type") == "dataset_version" and \
                int(scope["version"]) == int(origin_version):
            notes.append("val images of this version were used for checkpoint selection; test images are the "
                         "independent evidence")
        # ---- product-specific identity verification (services/verification.py): replaces the platform-wide
        # specialist for its product; never falls back silently when configured but unusable
        vinfo, vsvc = None, getattr(self, "verification", None)
        pv = self._scope_variant(scope)
        if vsvc is not None and pv and verification != "off":
            body = None
            if isinstance(verification, dict):
                body = {**vsvc.normalize(pv[0], pv[1], {**verification, "enabled": True}), "version": None}
            vh, vinfo = vsvc.handle_for(pv[0], pv[1], body)
            if vinfo.get("error"):
                return self._not_evaluated(model, scope, "detection", "configuration", vinfo["error"],
                                           "fix the product's identity verification (Products & Recipes -> Identity "
                                           "verification): select a compatible classifier of this product, or "
                                           "disable verification")
            if vh is None:
                vinfo = None
            else:
                vinfo["candidate"] = body is not None
                vinfo["config"] = body or vsvc.active(*pv)
        handle, spec_rec = self.specialist_handle(specialist_id) if vinfo is None else (None, None)
        if vinfo is not None:
            handle, spec_rec = vh, self.specialists.get(vinfo["classifier_id"])
            notes.append(f"identity verification: {vinfo['mode']} - classifier {spec_rec['name']} "
                         f"({'candidate configuration' if vinfo['candidate'] else 'active configuration v' + str(vinfo['version'])})")
        if handle is not None and not handle.available:
            notes.append(f"identity specialist NOT available: {handle.status} - pipeline = detector only")
        aliases = self.catalog.specialist_aliases() if vinfo is None else {}
        # specialist label ("family") of every class the specialist acts on: its native classes + declared bindings
        spec_on = handle is not None and handle.available
        labels = list(handle.labels) if spec_on else []
        fam = {}
        if spec_on:
            for c in set(model["classes"]) | set(self.catalog.class_names()) | set(aliases):
                f = handle.family_of(c, aliases)
                if f is not None:
                    fam[c] = f
        # the specialist is part of THIS evaluation only when the evaluated product's own classes are declared for it
        # (native POC2 classes or explicit bindings); otherwise it is not loaded into the path and not reported
        scope_cls = set(focus or [])
        fam = {c: f for c, f in fam.items() if c in scope_cls}
        aliases = {k: v for k, v in aliases.items() if k in scope_cls}
        if vinfo is not None and spec_on:
            labels = [c for c in labels if c in fam]
        if spec_on and not fam:
            spec_on, handle, spec_rec, labels = False, None, None, []
            notes.append("identity specialist not used: none of this product's classes is declared for it")
        if aliases and spec_on:
            notes.append("specialist class mapping: " + ", ".join(f"{k} = {v}" for k, v in sorted(aliases.items())))
        loaded = self.models.get(model_id)
        min_conf = self.cfg["inference"]["min_conf"]
        margin = float(self.cfg["live"]["uncertain_margin"])
        t0 = time.time()
        per_det, per_pipe, per_det_loose, box_ratio = {}, {}, {}, {}
        verdicts = {"TP_PASS": 0, "TN_FAIL": 0, "FALSE_PASS": 0, "FALSE_FAIL": 0, "UNCERTAIN": 0, "BLOCKED": 0}
        det_false_pass = 0
        count_ok, failures, cases = 0, [], {"pass": 0, "missing": 0, "duplicate": 0}
        img_records = []
        lift = {"decisions": 0, "class_changed": 0, "lifted": 0, "would_cross_operating_point": 0, "examples": [],
                "existence_score": (self.cfg.get("fusion") or {}).get("existence_score", "detector")}
        spec_cache = {}

        def spec_classes(rev):
            """Recipe classes the selected specialist acts on (blocked when it is unavailable) - as image mode."""
            if handle is None or rev is None:
                return set()
            k = (rev["product_id"], rev["variant_id"], rev["revision"])
            if k not in spec_cache:
                spec_cache[k] = {c for c in self.catalog.expected_counts(rev) if handle.family_of(c, aliases)}
            return spec_cache[k]
        conf_yolo = _empty_confusion(labels, ["other", "missed"])
        conf_spec = _empty_confusion(labels, ["crop_failed"])
        conf_final = _empty_confusion(labels, ["other", "missed"])
        sessions = {}                                     # class -> held-out capture units with ground truth
        breakdown, per_variant, per_scenario = {}, {}, {}
        origins = {}
        confusion, confusion_det, per_image = {}, {}, []
        loose = sum(1 for m, _ in items if not m.get("group"))
        if loose:
            notes.append(f"{loose} evaluated image(s) have no recording group: their independence from the training "
                         "images cannot be verified (bursts of the same arrangement may be on both sides)")
        spec_ms, spec_calls = [], 0
        lat = {"yolo": [], "verification": [], "end_to_end": []}
        vstats = {"detections": 0, "routed": 0, "VERIFIED": 0, "CORRECTED": 0, "KEPT": 0, "UNCERTAIN": 0, "REJECTED": 0,
                  "crop_invalid": 0, "identity_uncertain_flagged": 0}
        rev_cache = {}
        map_conf = float(self.cfg["acceptance"].get("map_conf", 0.001))
        map_store, conf_hist = {}, {}
        miscls = {"images": 0, "verdicts": 0, "verdict_correct": 0, "false_pass": 0, "false_fail": 0, "uncertain": 0}
        n_total = len(items) + (len(videos) if include_videos else 0)
        for i, (m, a) in enumerate(items):
            if cancel and cancel():
                raise EvaluationError("evaluation cancelled")
            img = read_image(self.datasets.root / "images" / m["file"])
            # one inference at the mAP floor; the pipeline / operating point use the same detections above their
            # own floor (Ultralytics filters by confidence before NMS, so the kept set is identical)
            op_floor = min(acc["conf"], min_conf)
            t_y = time.perf_counter()
            det_lo = loaded.predict(img, conf=min(map_conf, op_floor))
            lat["yolo"].append((time.perf_counter() - t_y) * 1000)
            det_all = [p for p in det_lo if p["conf"] >= op_floor]
            map_accumulate(map_store, a["boxes"], det_lo)
            rev = recipe
            if rev is None and m.get("product_id") and m.get("variant_id"):
                key = (m["product_id"], m["variant_id"])
                if key not in rev_cache:
                    try:
                        rev_cache[key] = self._variant_revision(*key)
                    except Exception:
                        rev_cache[key] = None
                rev = rev_cache[key]
            required = list(self.catalog.expected_counts(rev)) if rev else []
            ts = time.perf_counter()
            pipe_all, info = run_pipeline_on_image(self.cfg, img, det_all, handle, required, aliases, model)
            v_ms = (time.perf_counter() - ts) * 1000
            lat["verification"].append(v_ms)
            lat["end_to_end"].append(lat["yolo"][-1] + v_ms)
            if info["specialist_applied"]:
                spec_ms.append(v_ms)
                spec_calls += info["specialist_applied"]
            if vinfo is not None:
                for p_, t_ in zip(pipe_all, info["trace"]):
                    if p_["conf"] < acc["conf"] and t_["yolo_conf"] < acc["conf"]:
                        continue
                    vstats["detections"] += 1
                    st_ = t_.get("verification")
                    if st_ and st_ != "NOT_ROUTED":
                        vstats["routed"] += 1
                        vstats[st_] += 1
                        vstats["crop_invalid"] += st_ == "UNCERTAIN" and "crop invalid" in (t_.get("verify_reason") or "")
                        vstats["identity_uncertain_flagged"] += bool(p_.get("identity_uncertain"))
            det = [p for p in det_all if p["conf"] >= acc["conf"]]
            pipe = [p for p in pipe_all if p["conf"] >= acc["conf"]]
            _accumulate(per_det, a["boxes"], det, acc["iou"])
            _accumulate(per_det_loose, a["boxes"], det, LOOSE_IOU)
            sess_m = self.datasets.session_of(m)
            for g in a["boxes"]:                          # box convention: detector box area / annotated box area
                gb = [g["x1"], g["y1"], g["x2"], g["y2"]]
                cand = [(iou(gb, d["box"]), d) for d in det_all if d["class_name"] == g["class_name"]]
                cand = [x for x in cand if x[0] >= LOOSE_IOU]
                if cand:
                    db = max(cand, key=lambda x: x[0])[1]["box"]
                    ga = max(1e-6, (gb[2] - gb[0]) * (gb[3] - gb[1]))
                    box_ratio.setdefault(g["class_name"], {}).setdefault(sess_m, []).append(
                        (db[2] - db[0]) * (db[3] - db[1]) / ga)
            _accumulate(per_pipe, a["boxes"], pipe, acc["iou"])
            dg_pipe, dg_det = diagnose_image(a["boxes"], pipe, acc["iou"]), diagnose_image(a["boxes"], det, acc["iou"])
            error_breakdown(breakdown, dg_pipe, pipe_all, acc["iou"], m["id"])
            _add_confusion(confusion, dg_pipe)
            _add_confusion(confusion_det, dg_det)
            conf_accumulate(conf_hist, diagnose_image(a["boxes"], det_all, acc["iou"]))
            wrong_here = any(o["outcome"] == "wrong_class" for o in dg_pipe)
            tr_by_box = {tuple(round(float(v), 1) for v in p["box"]): t for p, t in zip(pipe_all, info["trace"])}
            for o in dg_pipe:
                t = tr_by_box.get(tuple(o["pred_box"])) if o["pred_box"] else None
                if t:
                    o["yolo_class"], o["spec_p3"] = t["yolo_class"], t["spec_p3"]
                    o["spec_label"] = t.get("spec_label")
                    if t.get("verification"):
                        o["verification"] = t["verification"]
            for b in a["boxes"]:
                sessions.setdefault(b["class_name"], set()).add(self.datasets.session_of(m))
            per_image.append({"image_id": m["id"], "name": m["original_name"], "split": m["split"],
                              "group": m.get("group"), "session": self.datasets.session_of(m), "outcomes": dg_pipe,
                              "detector_outcomes": [{k: o[k] for k in ("gt", "pred", "conf", "outcome")} for o in dg_det],
                              "correct": sum(o["outcome"] == "correct" for o in dg_pipe),
                              "errors": sum(o["outcome"] != "correct" for o in dg_pipe)})
            # ---- specialist analysis on every ground-truth box of a class the specialist acts on: YOLO, the
            # specialist alone, and the FINAL pipeline output (matched on the final detections themselves)
            for g in a["boxes"]:
                if g["class_name"] not in fam:
                    continue
                gf = fam[g["class_name"]]
                gb = [g["x1"], g["y1"], g["x2"], g["y2"]]
                gt_lab, _ = handle.classify_box(img, gb)
                conf_spec[gf]["crop_failed" if gt_lab is None else gt_lab] += 1
                cy = [(iou(d["box"], gb), j) for j, d in enumerate(det_all) if d["conf"] >= acc["conf"]]
                cf = [(iou(d["box"], gb), j) for j, d in enumerate(pipe_all) if d["conf"] >= acc["conf"]]
                by_, bf = (max(cy) if cy else (0.0, None)), (max(cf) if cf else (0.0, None))
                jy = by_[1] if by_[0] >= acc["iou"] else None
                jf = bf[1] if bf[0] >= acc["iou"] else None
                conf_yolo[gf]["missed" if jy is None else fam.get(det_all[jy]["class_name"], "other")] += 1
                conf_final[gf]["missed" if jf is None else fam.get(pipe_all[jf]["class_name"], "other")] += 1
                origin = None
                if jf is None:
                    low = [d for d in det_all if iou(d["box"], gb) >= acc["iou"]]
                    origin = (f"detector found it only below the operating confidence {acc['conf']} (threshold)"
                              if low else "detector missed the object (localisation)")
                else:
                    tr, fc = info["trace"][jf], pipe_all[jf]["class_name"]
                    yc = tr["yolo_class"]
                    if fc != g["class_name"]:
                        if yc not in fam:
                            origin = (f"detector class outside the specialist's labels ({'/'.join(labels)}) - "
                                      "specialist never invoked")
                        elif tr.get("spec_label") is None:
                            origin = "specialist not invoked (detector class not valid for the recipe)"
                        elif fam.get(fc) != gf:
                            if tr["spec_label"] != gf:
                                origin = ("crop selection (specialist correct on the ground-truth box, wrong on the "
                                          "detector's box)" if gt_lab == gf else "specialist wrong")
                            else:
                                origin = "fusion (detector evidence outweighed a correct specialist)"
                        else:
                            origin = "class mapping (label right, mapped platform class wrong)"
                if origin:
                    origins[origin] = origins.get(origin, 0) + 1
            for p, t in zip(pipe_all, info["trace"]):
                if t.get("spec_label") is not None:
                    lift["decisions"] += 1
                    lift["class_changed"] += t["final_class"] != t["yolo_class"]
                if t.get("lifted"):
                    lift["lifted"] += 1
                    crossed = t["existence_conf"] < acc["conf"] <= (t["identity_conf"] or 0)
                    lift["would_cross_operating_point"] += crossed
                    if crossed and len(lift["examples"]) < 20:
                        lift["examples"].append({"image_id": m["id"], "class": p["class_name"],
                                                 "existence_conf": t["existence_conf"],
                                                 "identity_conf": t["identity_conf"]})
            # ---- image-level counts (Layer A); the inspection decision is judged per CASE after the loop
            gt_counts = count_classes([{"class_name": b["class_name"], "conf": 1.0} for b in a["boxes"]])
            pred_counts = count_classes(pipe)
            classes_here = (set(gt_counts) | set(pred_counts)) & set(focus or (set(gt_counts) | set(pred_counts)))
            mism = [c for c in sorted(classes_here) if gt_counts.get(c, 0) != pred_counts.get(c, 0)]
            issues = [f"{'missed' if pred_counts.get(c, 0) < gt_counts.get(c, 0) else 'extra'} {c} (ground truth "
                      f"{gt_counts.get(c, 0)}, predicted {pred_counts.get(c, 0)})" for c in mism]
            count_ok += not mism
            vk = f"{m.get('product_id') or '-'}/{m.get('variant_id') or '-'}"
            pvr = per_variant.setdefault(vk, {"images": 0, "counts_correct": 0, "verdicts": 0, "verdicts_correct": 0,
                                              "false_pass": 0, "uncertain": 0, "blocked": 0,
                                              "revision": rev and rev["revision"]})
            pvr["images"] += 1
            pvr["counts_correct"] += not mism
            blk = []
            if rev is not None:
                if spec_classes(rev) and not spec_on and handle is not None:
                    blk.append(f"identity specialist unavailable ({getattr(handle, 'status', '?')})")
                if info["error"]:
                    blk.append(info["error"])
            img_records.append({"m": m, "rev": rev, "gt_counts": gt_counts, "final": pipe_all, "det_all": det_all,
                                "blockers": blk, "wrong": wrong_here, "issues": issues, "pred_counts": pred_counts})
            if progress:
                progress(i + 1, n_total)
        # ---- inspection CASES: labelled images, unambiguous full-arrangement images, image cycles; partial images
        # (a subset of the recipe without a label) are detector evidence only, never a cycle verdict
        cases_list, coverage = self._inspection_cases(img_records, margin)
        image_level, il_rows = self._image_level(img_records, margin)
        for cs in cases_list:
            gtv, pv_full = cs["gt"]["result"], cs["pred"]
            pv = pv_full["result"]
            key = "BLOCKED" if (pv_full["blocked"] and pv == "UNCERTAIN") else None
            if key is None:
                key = "UNCERTAIN" if pv == "UNCERTAIN" else {(PASS, PASS): "TP_PASS", (FAIL, FAIL): "TN_FAIL",
                                                             (FAIL, PASS): "FALSE_PASS",
                                                             (PASS, FAIL): "FALSE_FAIL"}[(gtv, pv)]
            verdicts[key] += 1
            det_false_pass += gtv == FAIL and cs["det_result"] == PASS
            gt_full = cs["gt"]
            cases["pass"] += gtv == PASS
            cases["missing"] += bool(gt_full["missing"])
            cases["duplicate"] += bool(gt_full["duplicates"])
            pvr = per_variant[cs["variant"]]
            pvr["verdicts"] += 1
            pvr["verdicts_correct"] += gtv == pv
            pvr["false_pass"] += gtv == FAIL and pv == PASS
            pvr["uncertain"] += key == "UNCERTAIN"
            pvr["blocked"] += key == "BLOCKED"
            if cs["wrong"]:
                miscls["verdicts"] += 1
                miscls["verdict_correct"] += gtv == pv
                miscls["false_pass"] += gtv == FAIL and pv == PASS
                miscls["false_fail"] += gtv == PASS and pv == FAIL
                miscls["uncertain"] += pv == "UNCERTAIN"
            kinds = (["pass"] if gtv == PASS else []) + (["missing"] if gt_full["missing"] else []) + \
                (["duplicate"] if gt_full["duplicates"] else [])
            # a defective arrangement FAILED for the RIGHT reason: the pipeline names exactly the true missing /
            # duplicated packets (an empty detector also "fails" every missing case - that proves nothing)
            right = gtv == pv and (gtv == PASS or (pv_full["missing"] == gt_full["missing"] and
                                                   pv_full["duplicates"] == gt_full["duplicates"]))
            for k in kinds or ["other_fail"]:
                sc = per_scenario.setdefault(k, {"cases": 0, "correct": 0, "false_pass": 0, "uncertain": 0,
                                                 "right_reason": 0, "blocked": 0})
                sc["cases"] += 1
                sc["correct"] += gtv == pv
                sc["right_reason"] += right
                sc["false_pass"] += gtv == FAIL and pv == PASS
                sc["uncertain"] += key == "UNCERTAIN"
                sc["blocked"] += key == "BLOCKED"
            if gtv != pv:
                row = next((f for f in failures if f.get("case") == cs["id"]), None)
                txt = (f"{'FALSE PASS' if pv == PASS else key if key in ('UNCERTAIN', 'BLOCKED') else 'FALSE FAIL'} "
                       f"(ground truth {gtv}, predicted {pv}: {'; '.join(pv_full['reasons']) or 'all present'})")
                failures.append({"case": cs["id"], "image_id": cs["image_ids"][0], "image_ids": cs["image_ids"],
                                 "name": cs["name"], "split": cs["split"], "kind": cs["kind"],
                                 "product_id": cs["product_id"], "variant_id": cs["variant_id"],
                                 "gt_counts": cs["gt_counts"], "pred_counts": pv_full.get("counts", {}),
                                 "gt_verdict": gtv, "pred_verdict": pv, "issues": [txt],
                                 "predictions": cs["predictions"], "detector_predictions": cs["detector_predictions"]})
        case_imgs = {i for cs in cases_list for i in cs["image_ids"]}
        for r in img_records:
            il = il_rows.get(r["m"]["id"])
            disagree = il is not None and il["gt"] != il["pred"]
            if (r["issues"] or disagree) and r["m"]["id"] not in case_imgs:
                issues = list(r["issues"])
                if disagree:
                    issues.insert(0, f"IMAGE-LEVEL rule check (diagnostic, not an inspection-cycle verdict): ground "
                                     f"truth {il['gt']}, predicted {il['pred']}: {'; '.join(il['reasons']) or 'all present'}")
                failures.append({"image_id": r["m"]["id"], "name": r["m"]["original_name"], "split": r["m"]["split"],
                                 "kind": "image", "product_id": r["m"].get("product_id"),
                                 "variant_id": r["m"].get("variant_id"), "gt_counts": r["gt_counts"],
                                 "pred_counts": r["pred_counts"],
                                 "gt_verdict": il and il["gt"], "pred_verdict": il and il["pred"],
                                 "image_level": True, "issues": issues, "predictions": r["final"],
                                 "detector_predictions": r["det_all"]})
        # ---- videos: complete packing cycles through the live engine
        video_results = []
        if include_videos:
            for k, v in enumerate(videos):
                if cancel and cancel():
                    raise EvaluationError("evaluation cancelled")
                video_results.append(self._run_video(model, v, recipe, handle, spec_rec, trained, known, aliases))
                if progress:
                    progress(len(items) + k + 1, n_total)
        held_videos = [r for r in video_results if r["role"] == "held_out" and r.get("predicted")]
        for r in held_videos:
            key = {(PASS, PASS): "TP_PASS", (FAIL, FAIL): "TN_FAIL", (FAIL, PASS): "FALSE_PASS",
                   (PASS, FAIL): "FALSE_FAIL"}.get((r["truth"], r["predicted"]), "UNCERTAIN")
            verdicts[key] += 1
            cases["pass"] += r["truth"] == PASS
            cases["missing"] += bool(r["truth_missing"])
            cases["duplicate"] += bool(r["truth_duplicates"])
            k = "pass" if r["truth"] == PASS else "missing" if r["truth_missing"] else \
                "duplicate" if r["truth_duplicates"] else "other_fail"
            sc = per_scenario.setdefault(k, {"cases": 0, "correct": 0, "false_pass": 0, "uncertain": 0,
                                             "right_reason": 0, "blocked": 0})
            sc["cases"] += 1
            sc["correct"] += r["truth"] == r["predicted"]
            sc["false_pass"] += r["truth"] == FAIL and r["predicted"] == PASS
            sc["uncertain"] += key == "UNCERTAIN"
        coverage["videos"] = len(held_videos)
        _finish_per_class(per_det, model["classes"])
        _finish_per_class(per_pipe, model["classes"])
        n_verdicts = sum(verdicts.values())
        n_judged = n_verdicts - verdicts["BLOCKED"]           # a blocked inspection is not a model verdict
        summary = {"images": len(items), "videos_held_out": len(held_videos),
                   "videos_training": sum(1 for r in video_results if r["role"] != "held_out"),
                   "count_agreement": round(count_ok / len(items), 4) if items else None,
                   "verdicts": verdicts, "verdict_cases": n_verdicts, "verdicts_judged": n_judged,
                   "verdict_accuracy": round((verdicts["TP_PASS"] + verdicts["TN_FAIL"]) / n_judged, 4)
                   if n_judged else None, "cases": cases, "detector_false_pass": det_false_pass,
                   "inspection_cases": coverage, "image_level": image_level,
                   "cycle_metrics": {
                       "available": n_verdicts > 0,
                       "single_image_cases": coverage["image_cases"], "image_cycles": coverage["image_cycles"],
                       "recorded_cycles": len(held_videos),
                       "reason": None if n_verdicts else (
                           f"no valid inspection case: {coverage['partial_images']} partial image(s), "
                           f"{coverage.get('hidden_undetermined', 0)} image(s) whose hidden-after-placement packet is "
                           f"undetermined, {len(coverage['label_conflicts'])} label conflict(s), no labelled "
                           "complete / missing / duplicate image, no inspection cycle and no held-out recorded cycle")},
                   "seconds": round(time.time() - t0, 1)}
        p2p3 = {"labels": labels, "yolo": conf_yolo, "specialist_on_gt_box": conf_spec, "final": conf_final,
                "error_origins": dict(sorted(origins.items(), key=lambda kv: -kv[1])),
                "specialist_calls": spec_calls,
                "specialist_ms_per_image": round(sum(spec_ms) / len(spec_ms), 2) if spec_ms else None,
                "boxes": sum(sum(r.values()) for r in conf_final.values()),
                "fusion": lift,
                "what": "yolo = the detector's class (conf >= operating point); specialist_on_gt_box = the specialist "
                        "alone; final = the pipeline's final detections (selected by their own existence score); "
                        "fusion = identity decisions and confidence lifted by fusion (lifted identity never decides "
                        "existence unless fusion.existence_score = fused)"}
        evidence = self.evidence(focus, per_pipe, cases, recipe, scope, sessions, "detection")
        quality = self._quality(model, focus, per_pipe, items, excluded, recipe, summary, scope, evidence, video_results)
        mapres = map_finish(map_store, set(focus) if focus else None)
        from .diagnostics import (box_convention, f1_table, negative_image_report, threshold_recommendation,
                                  threshold_sweep, unit_weighted_recall)
        dcfg = self.cfg.get("diagnostics") or {}
        diag = {"f1_detector": f1_table(per_det), "f1_pipeline": f1_table(per_pipe),
                "threshold_sweep": threshold_sweep(map_store, focus or sorted(map_store),
                                                   dcfg.get("threshold_sweep", [0.1, 0.25, 0.4, 0.55, 0.7]),
                                                   float(acc["conf"]),
                                                   float(acc.get("max_precision_recall_difference_pp", 10.0)))}
        diag["threshold_recommendation"] = threshold_recommendation(diag["threshold_sweep"], scope.get("splits"))
        diag["unit_weighted_recall"] = unit_weighted_recall(per_image)
        diag["negative_images"] = negative_image_report(per_image)
        diag["box_convention"] = box_convention(box_ratio)
        diag["localisation_tolerant"] = {"iou": LOOSE_IOU, "per_class": f1_table(per_det_loose),
                                         "note": f"detector matched at IoU >= {LOOSE_IOU} instead of {acc['iou']}: a large "
                                                 "gain points to box-drawing differences (annotation convention), not "
                                                 "to missed packets"}
        layer_a = {"what": "detector alone (Layer A); acceptance is judged on the deployed pipeline",
                   "images": len(items), "per_class": per_det, "map": mapres, "confusion": confusion_det,
                   "gt_per_class": {c: v["gt"] for c, v in per_det.items()},
                   "operating_point": {"conf": acc["conf"], "iou": acc["iou"], "map_conf": map_conf,
                                       "nms_iou": self.cfg["inference"]["nms_iou"],
                                       "agnostic_nms": self.cfg["inference"]["agnostic_nms"],
                                       "imgsz": self.cfg["inference"]["imgsz"]},
                   "confidence_distribution": {"bins": [round(b, 2) for b in CONF_BINS[:-1]] + [1.0],
                                               "per_class": conf_hist},
                   "error_breakdown": breakdown}
        inspection = self._inspection(per_scenario, summary, miscls, coverage)
        inspection["image_level"] = image_level
        ctx = self._context_warnings(notes, quality, model, scope, summary)
        acceptance = self._acceptance(model, focus, per_pipe, {**summary, "_inspection": inspection}, evidence,
                                      "detection",
                                      maps=mapres["per_class"], warnings=ctx, scope=scope)
        det_acceptance = self._acceptance(model, focus, per_det, {**summary, "verdict_cases": 0}, None, "detection",
                                          maps=mapres["per_class"], scope=scope)
        rid = new_id("eval")
        rep = {"id": rid, "model_id": model_id, "model_version": model["version"], "model_md5": model["md5"],
               "specialist_id": spec_rec["id"] if spec_rec else None,
               "specialist_md5": spec_rec["md5"] if spec_rec else None,
               "specialist_status": handle.status if handle else "not used",
               "pipeline": (("YOLO + P2/P3 specialist (POC2 fusion)" if getattr(handle, "kind", "") == "poc2_p2p3"
                             else f"detector + identity specialist ({spec_rec.get('adapter')})")
                            if spec_on else "YOLO only"), "task_type": "detection",
               "scope": {**scope, "label": label}, "started_by": current_user(), "finished_at": now_iso(),
               "requirements": {c: {k: v for k, v in req.for_class(c, "detection").items() if k != "class"}
                                for c in (focus or sorted(per_pipe))},
               "params": {"iou": acc["iou"], "conf": acc["conf"], "criteria": dict(acc), "evidence": dict(ev_cfg),
                          "live": dict(self.cfg["live"]), "inference": dict(self.cfg["inference"])},
               "inputs": {"images": [{"id": m["id"], "sha1": m["sha1"], "annotation_revision": a["revision"]}
                                     for m, a in items],
                          "videos": [{"id": v["id"], "sha256": v["sha256"]} for v in videos] if include_videos else []},
               "excluded": excluded, "notes": notes, "per_class": per_pipe, "per_class_detector": per_det,
               "summary": summary, "p2p3": p2p3, "specialist_analysis": p2p3, "videos": video_results,
               "failures": failures,
               "confusion": confusion, "confusion_detector": confusion_det, "per_image": per_image,
               "error_breakdown": breakdown, "per_variant": per_variant, "per_scenario": per_scenario,
               "versions": self._versions(model, scope, spec_rec if spec_on else None, recipe, per_variant,
                                          focus or sorted(per_pipe), "detection"),
               "specialist_aliases": aliases,
               "data_quality": quality, "evidence": evidence, "acceptance": acceptance,
               "detector_acceptance": det_acceptance, "rules_version": RULES_VERSION, "layer_a": layer_a,
               "inspection": inspection, "map": mapres, "diagnostics": diag,
               "rule_checks": rule_scenarios(self.catalog.expected_counts(recipe), recipe["rules"]["fail_on_unexpected"])
               if recipe else []}
        rep["class_coverage"] = class_coverage
        if vinfo is not None:
            rep["pipeline"] = "YOLO + MobileNet identity verification (product)"
            rep["verification"] = self._verification_section(vinfo, spec_rec, vstats, lat, conf_spec, labels, rep,
                                                             vsvc, pv)
        self._finalize(rep, model)
        write_json(self.dir / f"{rid}.json", rep)
        self.registry.attach_evaluation(model_id, rep)
        self.ws.audit("evaluation.run", rid, model_id=model_id, scope=label, passed=acceptance["passed"],
                      status=acceptance["status"], rules_version=acceptance.get("rules_version"),
                      profile=acceptance.get("acceptance_profile"), pipeline=rep["pipeline"])
        return rep

    @staticmethod
    def _lat(xs):
        if not xs:
            return None
        s = sorted(xs)
        return {"median": round(s[len(s) // 2], 1), "p95": round(s[min(len(s) - 1, int(0.95 * len(s)))], 1),
                "n": len(s)}

    def _verification_section(self, vinfo, rec, vstats, lat, conf_spec, labels, rep, vsvc, pv):
        """Identity-verification part of a report: configuration, decisions, latency, classifier metrics on the
        ground-truth crops (kept apart from detection metrics) and the YOLO-only vs fused comparison."""
        from .verification import compare
        cm = {g: {p: int(conf_spec[g].get(p, 0)) for p in labels + ["crop_failed"]} for g in labels}
        per = {}
        for c in labels:
            tp, n_t, n_p = cm[c][c], sum(cm[c].values()), sum(cm[g][c] for g in labels)
            per[c] = {"n": n_t, "precision": tp / n_p if n_p else None, "recall": tp / n_t if n_t else None}
        n_all = sum(sum(r.values()) for r in cm.values())
        cfgv = vinfo.get("config") or {}
        cds = None
        try:
            cds = vsvc.get_crop_dataset(rec.get("crop_dataset_id")) if rec.get("crop_dataset_id") else None
        except Exception:
            cds = None
        sec = {"mode": vinfo["mode"], "candidate": vinfo["candidate"], "config_version": vinfo.get("version"),
               "groups": cfgv.get("groups") or vinfo.get("groups"), "routing": cfgv.get("routing"),
               "fusion": cfgv.get("fusion"), "uncertain_policy": cfgv.get("uncertain_policy"),
               "calibration_id": cfgv.get("calibration_id"),
               "classifier": {k: rec.get(k) for k in ("id", "name", "md5", "status", "classes", "product_id",
                                                     "variant_id", "crop_dataset_id")},
               "decisions": vstats,
               "latency_ms": {k: self._lat(v) for k, v in lat.items()},
               "classifier_crop_metrics": {
                   "what": "the classifier alone on the GROUND-TRUTH boxes of the evaluated images (crop metric - "
                           "not a detection metric)", "crops": n_all,
                   "accuracy": (sum(cm[c][c] for c in labels) / n_all) if n_all else None,
                   "per_class": per, "confusion": cm},
               "independence": cds and cds["independence"]}
        sec["comparison"] = compare({**rep, "verification": sec})
        return sec

    def _run_video(self, model, v, recipe, handle, spec_rec, trained, known, aliases=None):
        rev = recipe or (self._variant_revision(v["product_id"], v["variant_id"]) if v.get("product_id") else None)
        r = {"video_id": v["id"], "name": v["original_name"], "product_id": v.get("product_id"),
             "variant_id": v.get("variant_id")}
        n_train = self.datasets.video_training_frames(v, trained) if known else None
        r["role"] = "held_out" if n_train == 0 else ("training" if n_train else "unknown")
        r["training_frames"] = n_train
        if rev is None:
            r.update(predicted=None, error="no recipe revision for this video's variant")
            return r
        expected = self.catalog.expected_counts(rev)
        truth = evaluate_counts(expected, v["true_counts"], rev["rules"]["fail_on_unexpected"],
                                optional=rev["rules"].get("optional"))
        r.update(revision=rev["revision"], truth=truth["result"], truth_reasons=truth["reasons"],
                 truth_missing=truth["missing"], truth_duplicates=truth["duplicates"])
        try:
            res = run_video_cycle(self.cfg, model, self.registry.weights_path(model["id"]),
                                  self.models.get(model["id"]), self.datasets.video_path(v["id"]), expected,
                                  rev["rules"], {x["class_name"]: x["slot"] for x in rev["packets"]},
                                  specialist_weights=self.specialists.weights_path(spec_rec["id"]) if spec_rec else None,
                                  stride=int(self.cfg["evidence"]["video_ai_stride"]), aliases=aliases,
                                  placement=self.catalog.placement_rules(rev, self.cfg))
            r.update(predicted=res["result"], reasons=res["reasons"], engine_result=res["engine_result"],
                     ai_frames=res["ai_frames"], mean_ai_ms=res["mean_ai_ms"], specialist=res["specialist"],
                     identity_corrections=res["identity_corrections"], correct=res["result"] == truth["result"],
                     packet_states=res.get("packet_states"))
        except Exception as e:
            r.update(predicted=None, error=str(e))
        return r

    def specialist_class_check(self, class_name, progress=None, cancel=None):
        """Evidence for a specialist binding: the DEPLOYED (unchanged) specialist alone on every annotated box of
        `class_name` -> how often it outputs each of its labels. Read-only; nothing is changed."""
        handle, rec = self.specialist_handle("deployed")
        if handle is None or not handle.available:
            raise EvaluationError("no identity specialist is in use - register / deploy one first")
        boxes = []
        for m in self.datasets.list_images():
            a = self.datasets.get_annotation(m["id"])
            for b in (a or {}).get("boxes", []):
                if b["class_name"] == class_name:
                    boxes.append((m, b))
        if not boxes:
            raise EvaluationError(f"no annotated {class_name} boxes to check")
        labels = list(handle.labels)
        out = {**{k: 0 for k in labels}, "crop_failed": 0}
        probs, per_split = {k: [] for k in labels}, {}
        cache = {}
        for i, (m, b) in enumerate(boxes):
            if cancel and cancel():
                raise EvaluationError("cancelled")
            if m["id"] not in cache:
                cache.clear()
                cache[m["id"]] = read_image(self.datasets.root / "images" / m["file"])
            lab, pr = handle.classify_box(cache[m["id"]], [b["x1"], b["y1"], b["x2"], b["y2"]])
            k = "crop_failed" if lab is None else lab
            out[k] += 1
            sp = per_split.setdefault(m["split"], {**{x: 0 for x in labels}, "crop_failed": 0})
            sp[k] += 1
            for x in labels:
                if x in pr:
                    probs[x].append(pr[x])
            if progress:
                progress(i + 1, len(boxes))
        n = len(boxes)
        major = max(labels, key=lambda x: out[x])
        mean = {x: round(sum(v) / len(v), 4) for x, v in probs.items() if v}
        return {"class_name": class_name, "boxes": n, "specialist_id": rec["id"], "specialist_md5": rec["md5"],
                "labels": labels, "targets": handle.targets(), "votes": out, "per_split": per_split,
                "mean_prob": mean, "majority": major, "agreement": round(out[major] / n, 4)}

    def _versions(self, model, scope, spec_rec, recipe, per_variant, classes, task):
        """Exactly what was evaluated: model (+ lineage), dataset version, specialist, recipe revision(s) and the
        requirement profiles / sets that decided the gates."""
        req = self._req()
        sc = {"product_id": scope.get("product_id"), "variant_id": scope.get("variant_id")} \
            if scope.get("type") == "recipe" else None
        sets = {}
        for c in classes or []:
            for s in req.for_class(c, task, sc)["sources"]:
                sets[s["id"]] = s["label"]
        return {"model": {"id": model["id"], "version": model["version"], "md5": model["md5"],
                          "adapter": model.get("adapter"), "task_type": model.get("task_type"),
                          "lineage": model.get("lineage") or {}, "dataset_version": (model.get("origin") or {}).get(
                              "dataset_version")},
                "dataset_version": scope.get("version") if scope.get("type") == "dataset_version" else None,
                "dataset_scope": self._dataset_scope(scope),
                "specialist": spec_rec and {"id": spec_rec["id"], "md5": spec_rec["md5"],
                                            "adapter": spec_rec.get("adapter") or "poc2_p2p3"},
                "recipe": recipe and {"product_id": recipe["product_id"], "variant_id": recipe["variant_id"],
                                      "revision": recipe["revision"]},
                "recipe_revisions_by_variant": {k: v.get("revision") for k, v in (per_variant or {}).items()},
                "requirement_sets": sets}

    def _dataset_scope(self, scope):
        """Product variant + split revision of the evaluated data (recorded with every result)."""
        try:
            if scope.get("type") == "dataset_version":
                v = self.datasets.get_version(scope["version"])
                return {**self.datasets.version_scope(v), "split_revision": v.get("split_revision"),
                        "splits": scope.get("splits") or ["val", "test"]}
            if scope.get("type") == "recipe":
                s = (scope["product_id"], scope["variant_id"])
                srev = self.datasets.latest_split_revision(s)
                return {"product_id": s[0], "variant_id": s[1], "label": self.catalog.variant_label(*s),
                        "source": "recipe", "split_revision": srev and srev["revision"]}
        except Exception:
            return None
        return None

    # ================================================================ classification
    def _run_classification(self, model, scope, progress=None, cancel=None):
        """Image classification: top label vs ground-truth label; per-class precision / recall; recipe outcome
        agreement (pass / fail / UNCERTAIN below the recipe's minimum confidence - never a silent PASS)."""
        req = self._req()
        acc = {**self.cfg["acceptance"], **req.for_task("classification")["acceptance"]}
        t = scope.get("type")
        notes, excluded = [], {"unlabelled": 0, "invalid_label": 0}
        names = set(self.catalog.class_names())
        items, recipe = [], None
        if t == "dataset_version":
            v = self.datasets.get_version(scope["version"])
            splits = scope.get("splits") or ["val", "test"]
            for it in v["images"]:
                if it["split"] in splits:
                    items.append((self.datasets.get_meta(it["id"]), self.datasets.version_label(it)))
            focus = list(v["classes"])
            label = f"Dataset {self.datasets.version_ref(v)['label']} ({'+'.join(splits)})"
        elif t == "recipe":
            recipe = self.catalog.get_revision(scope["product_id"], scope["variant_id"], scope["revision"])
            p, var = self.catalog.get_variant(scope["product_id"], scope["variant_id"])
            for m in self.datasets.list_images(product_id=p["id"], variant_id=var["id"]):
                items.append((m, self.datasets.get_label(m["id"])))
            focus = self.catalog.required_classes(recipe)
            label = f"Recipe {p['name']} / {var['name']} r{recipe['revision']}"
        else:
            raise EvaluationError(f"scope {t!r} is not available for classification")
        kept = []
        for m, lab in items:
            if not lab:
                excluded["unlabelled"] += 1
            elif lab["label"] not in names:
                excluded["invalid_label"] += 1
            else:
                kept.append((m, lab))
        items, ex2, trained, known = self.heldout(model["id"], kept)
        excluded.update(ex2)
        if not known:
            notes.append("the model's training images are unknown (imported model): results may be optimistic")
        loose = sum(1 for m, _ in items if not m.get("group"))
        if loose:
            notes.append(f"{loose} evaluated image(s) have no recording group: their independence from the training "
                         "images cannot be verified")
        loaded = self.models.get(model["id"])
        t0 = time.time()
        per = {}
        confusion, per_image, sessions = {}, [], {}
        verdicts = {"TP_PASS": 0, "TN_FAIL": 0, "FALSE_PASS": 0, "FALSE_FAIL": 0, "UNCERTAIN": 0}
        cases = {"pass": 0, "fail": 0}
        outcomes = self.catalog.outcomes(recipe) if recipe else {}
        rev_cache, failures = {}, []
        breakdown, per_variant, per_scenario = {}, {}, {}
        for i, (m, lab) in enumerate(items):
            if cancel and cancel():
                raise EvaluationError("evaluation cancelled")
            img = read_image(self.datasets.root / "images" / m["file"])
            preds = loaded.predict(img)
            top = preds[0] if preds else {"class_name": None, "conf": 0.0}
            gt = lab["label"]
            sessions.setdefault(gt, set()).add(self.datasets.session_of(m))
            pc = per.setdefault(gt, {"gt": 0, "tp": 0, "fp": 0, "fn": 0})
            pc["gt"] += 1
            pred = top["class_name"] if top["conf"] >= acc["conf"] else None
            if pred == gt:
                pc["tp"] += 1
                outcome = "correct"
            else:
                pc["fn"] += 1
                if pred is not None:
                    per.setdefault(pred, {"gt": 0, "tp": 0, "fp": 0, "fn": 0})["fp"] += 1
                outcome = "wrong_class" if pred is not None else "missed"
            row = confusion.setdefault(gt, {})
            key = pred if pred is not None else BACKGROUND
            row[key] = row.get(key, 0) + 1
            rev = recipe
            if rev is None and m.get("product_id") and m.get("variant_id"):
                k = (m["product_id"], m["variant_id"])
                if k not in rev_cache:
                    try:
                        r0 = self._variant_revision(*k)
                        rev_cache[k] = r0 if r0 and tasktypes.task_of(r0) == "classification" else None
                    except Exception:
                        rev_cache[k] = None
                rev = rev_cache[k]
            gtv = pv = None
            if rev is not None:
                oc = self.catalog.outcomes(rev)
                gtv = PASS if oc.get(gt) == "pass" else FAIL
                cases["pass" if gtv == PASS else "fail"] += 1
                mc = float(rev["rules"]["min_confidence"])
                if top["class_name"] is None or top["conf"] < mc:
                    pv = "UNCERTAIN"
                else:
                    pv = PASS if oc.get(top["class_name"]) == "pass" else FAIL
                if pv == "UNCERTAIN":
                    verdicts["UNCERTAIN"] += 1
                else:
                    verdicts[{(PASS, PASS): "TP_PASS", (FAIL, FAIL): "TN_FAIL", (FAIL, PASS): "FALSE_PASS",
                              (PASS, FAIL): "FALSE_FAIL"}[(gtv, pv)]] += 1
            error_breakdown(breakdown, [{"gt": gt, "pred": top["class_name"], "outcome": outcome, "gt_box": None,
                                         "pred_box": None}], [], acc.get("iou") or 0.5, m["id"])
            vk = f"{m.get('product_id') or '-'}/{m.get('variant_id') or '-'}"
            pvr = per_variant.setdefault(vk, {"images": 0, "counts_correct": 0, "verdicts": 0, "verdicts_correct": 0,
                                              "false_pass": 0, "uncertain": 0, "revision": rev and rev["revision"]})
            pvr["images"] += 1
            pvr["counts_correct"] += outcome == "correct"
            if gtv is not None:
                pvr["verdicts"] += 1
                pvr["verdicts_correct"] += gtv == pv
                pvr["false_pass"] += gtv == FAIL and pv == PASS
                pvr["uncertain"] += pv == "UNCERTAIN"
                sc = per_scenario.setdefault("pass" if gtv == PASS else "fail",
                                             {"cases": 0, "correct": 0, "false_pass": 0, "uncertain": 0})
                sc["cases"] += 1
                sc["correct"] += gtv == pv
                sc["false_pass"] += gtv == FAIL and pv == PASS
                sc["uncertain"] += pv == "UNCERTAIN"
            per_image.append({"image_id": m["id"], "name": m["original_name"], "split": m["split"],
                              "group": m.get("group"), "correct": int(outcome == "correct"),
                              "errors": int(outcome != "correct"),
                              "outcomes": [{"gt": gt, "pred": top["class_name"], "conf": round(top["conf"], 4),
                                            "outcome": outcome, "gt_box": None, "pred_box": None}],
                              "top3": [{"class_name": p["class_name"], "conf": round(p["conf"], 4)} for p in preds[:3]],
                              "gt_verdict": gtv, "pred_verdict": pv})
            if outcome != "correct" or (gtv and pv != gtv):
                failures.append({"image_id": m["id"], "name": m["original_name"], "split": m["split"],
                                 "gt_verdict": gtv, "pred_verdict": pv,
                                 "issues": [f"ground truth {gt}, predicted {top['class_name']} ({top['conf']:.2f})"]})
            if progress:
                progress(i + 1, len(items))
        _finish_per_class(per, model["classes"])
        n_v = sum(verdicts.values())
        summary = {"images": len(items), "videos_held_out": 0, "videos_training": 0,
                   "count_agreement": round(sum(x["correct"] for x in per_image) / len(items), 4) if items else None,
                   "verdicts": verdicts, "verdict_cases": n_v,
                   "verdict_accuracy": round((verdicts["TP_PASS"] + verdicts["TN_FAIL"]) / n_v, 4) if n_v else None,
                   "cases": cases, "detector_false_pass": 0, "seconds": round(time.time() - t0, 1)}
        evidence = self.evidence(focus, per, cases, recipe, scope, sessions, "classification")
        quality = self._quality(model, focus, per, items, excluded, recipe, summary, scope, evidence, [])
        ctx = self._context_warnings(notes, quality, model, scope, summary)
        acceptance = self._acceptance(model, focus, per, summary, evidence, "classification", warnings=ctx,
                                      scope=scope)
        rid = new_id("eval")
        rep = {"id": rid, "model_id": model["id"], "model_version": model["version"], "model_md5": model["md5"],
               "task_type": "classification", "specialist_id": None, "specialist_md5": None,
               "specialist_status": "not applicable (classification)",
               "pipeline": f"classifier ({model.get('adapter')})",
               "scope": {**scope, "label": label}, "started_by": current_user(), "finished_at": now_iso(),
               "requirements": {c: {k: v for k, v in req.for_class(c, "classification").items() if k != "class"}
                                for c in focus},
               "params": {"iou": None, "conf": acc["conf"], "criteria": dict(acc), "evidence": dict(self.cfg["evidence"]),
                          "live": dict(self.cfg["live"]), "inference": dict(self.cfg["inference"])},
               "inputs": {"images": [{"id": m["id"], "sha1": m["sha1"], "label_revision": lab["revision"]}
                                     for m, lab in items], "videos": []},
               "excluded": excluded, "notes": notes, "per_class": per, "per_class_detector": per,
               "summary": summary, "p2p3": None, "specialist_analysis": None, "videos": [], "failures": failures,
               "confusion": confusion, "confusion_detector": confusion, "per_image": per_image,
               "error_breakdown": breakdown, "per_variant": per_variant, "per_scenario": per_scenario,
               "versions": self._versions(model, scope, None, recipe, per_variant, focus, "classification"),
               "specialist_aliases": {}, "data_quality": quality, "evidence": evidence, "acceptance": acceptance,
               "detector_acceptance": acceptance, "rule_checks": [], "rules_version": RULES_VERSION,
               "inspection": self._inspection(per_scenario, summary, None), "layer_a": None,
               "outcomes": outcomes}
        self._finalize(rep, model)
        write_json(self.dir / f"{rid}.json", rep)
        self.registry.attach_evaluation(model["id"], rep)
        self.ws.audit("evaluation.run", rid, model_id=model["id"], scope=label, passed=acceptance["passed"],
                      status=acceptance["status"])
        return rep

    # ================================================================ evidence / quality / acceptance
    def high_risk_classes(self, task_type=None):
        """Classes whose resolved requirement profile is stricter than the task type's default profile (packet-type
        risk, specialist binding, config class_profiles, legacy high_risk_classes)."""
        req = self._req()
        default = req.for_task(task_type)["profile"]
        rank = req.profile_names()
        names = set(self.catalog.class_names()) | set(self.cfg["evidence"].get("high_risk_classes") or [])
        return {c for c in names if rank.index(req.profile_of(c, task_type)[0]) > rank.index(default)}

    SCENARIO_TEXT = {"pass": "complete case (PASS path)", "missing": "missing-object case",
                     "duplicate": "duplicate-object case", "fail": "FAIL-outcome case"}

    def evidence(self, focus, per_class, cases, recipe, scope, sessions=None, task_type="detection"):
        """What the held-out data proves for a RECIPE: per class the profile's held-out instance and independent-
        session minimums, plus the task type's required scenarios. Other scopes: per-class evidence only."""
        items, ok = [], True
        if scope.get("type") != "recipe":
            return {"sufficient": None, "items": []}
        req = self._req()
        unit = "boxes" if task_type == "detection" else "images"
        for c in focus or []:
            q = req.for_class(c, task_type)
            need = q["evidence"]["min_heldout_instances"]
            n = per_class.get(c, {}).get("gt", 0)
            good = n >= need
            ok &= good
            risk = f"{q['profile']} ({'; '.join(q['reasons'])})"
            items.append({"item": f"{c} held-out {unit}", "have": n, "need": need, "ok": good, "risk": risk})
            if sessions is not None:
                ns, need_s = len(sessions.get(c, ())), q["evidence"].get("min_heldout_sessions", 1)
                good = ns >= need_s
                ok &= good
                items.append({"item": f"{c} independent held-out capture sessions", "have": ns, "need": need_s,
                              "ok": good, "risk": risk})
        for key in req.for_task(task_type)["evidence"].get("required_scenarios", []):
            good = cases.get(key, 0) >= 1
            ok &= good
            items.append({"item": f"held-out {self.SCENARIO_TEXT.get(key, key + ' case')}", "have": cases.get(key, 0),
                          "need": 1, "ok": good, "risk": "scenario"})
        return {"sufficient": ok, "items": items}

    def _quality(self, model, focus, per_class, items, excluded, recipe, summary, scope, evidence, videos):
        q = []
        if not items and not summary["videos_held_out"]:
            q.append({"level": "blocker", "message": "no usable held-out images or videos in this scope"})
        for k, n in excluded.items():
            if n:
                q.append({"level": "info", "message": f"{n} image(s) excluded: {k.replace('_', ' ')}"})
        for c in sorted(per_class):
            if not per_class[c]["supported"] and per_class[c]["gt"]:
                q.append({"level": "blocker", "message": f"{c}: the model has no such class - retraining required"})
        for it in (evidence or {}).get("items", []):
            if not it["ok"]:
                q.append({"level": "blocker", "message": f"missing evidence: {it['item']} {it['have']}/{it['need']}"})
        for r in videos:
            if r.get("error"):
                q.append({"level": "warning", "message": f"video {r['name']}: {r['error']}"})
            elif r["role"] != "held_out":
                q.append({"level": "info", "message": f"video {r['name']} is {r['role'].upper()} data for this model "
                          f"({r.get('training_frames')} labelled frames trained) - reported, not counted as evidence"})
        if summary["verdict_cases"] and summary["cases"]["pass"] == 0:
            q.append({"level": "warning", "message": "no held-out complete case: the PASS path is untested"})
        return q

    # ---------------------------------------------------------------- Layer B: the inspection decision
    def _inspection_cases(self, img_records, margin):
        """Inspection CASES from evaluated images -> ([case], coverage). Ground truth = the recipe rules on the
        annotated boxes (never invented). A case is
          * an image CYCLE: images sharing meta.inspection_cycle (one physical cycle; per class the maximum count over
            its images, so a packet seen before it was hidden counts once),
          * an image labelled meta.scenario = complete / missing / duplicate (checked against its annotations),
          * an unlabelled image in which every recipe packet is annotated (a full arrangement, unambiguous).
        meta.scenario = partial, or an unlabelled image showing only part of the recipe, is NOT an inspection case."""
        from .cycle_state import image_counts
        groups, out = {}, []
        cov = {"image_cases": 0, "image_cycles": 0, "partial_images": 0, "no_recipe": 0, "hidden_undetermined": 0,
               "label_conflicts": []}

        def kind_of(gt):
            return ("complete" if gt["result"] == PASS else "duplicate" if gt["duplicates"] else
                    "missing" if gt["missing"] else "other_defect")
        for r in img_records:
            m, rev = r["m"], r["rev"]
            if rev is None:
                cov["no_recipe"] += 1
                continue
            cyc = m.get("inspection_cycle")
            if cyc:
                groups.setdefault((rev["product_id"], rev["variant_id"], rev["revision"], str(cyc)), []).append(r)
                continue
            exp, ru = self.catalog.expected_counts(rev), rev["rules"]
            label = m.get("scenario")
            if label == "undetermined":
                cov["hidden_undetermined"] += 1
                continue
            gt = self._ground_truth(rev, exp, ru, r["gt_counts"], {label} if label else set())
            if label == "partial" or (not label and gt["missing"]):
                cov["partial_images"] += 1
                continue
            if gt["result"] == "UNCERTAIN":                  # a hidden-after-placement packet, nobody stated it
                cov["hidden_undetermined"] += 1
                continue
            k = kind_of(gt)
            if label and label != k and not (label == "missing" and gt["missing"]) and \
                    not (label == "duplicate" and gt["duplicates"]):
                cov["label_conflicts"].append({"image_id": m["id"], "name": m["original_name"], "label": label,
                                               "annotations_say": k})
                continue
            out.append(self._case([r], rev, exp, ru, r["gt_counts"], margin, k, m["original_name"], gt=gt))
            cov["image_cases"] += 1
        for (pid, vid, _, cyc), rs in groups.items():
            rev = rs[0]["rev"]
            exp, ru = self.catalog.expected_counts(rev), rev["rules"]
            gtc = {}
            for r in rs:
                for c, n in r["gt_counts"].items():
                    gtc[c] = max(gtc.get(c, 0), n)
            labels = {r["m"].get("scenario") for r in rs if r["m"].get("scenario")}
            gt = self._ground_truth(rev, exp, ru, gtc, labels - {"undetermined"})
            if "undetermined" in labels or gt["result"] == "UNCERTAIN":
                cov["hidden_undetermined"] += 1
                continue
            k = kind_of(gt)
            if labels and not any(lb == k or (lb == "missing" and gt["missing"]) or
                                  (lb == "duplicate" and gt["duplicates"]) for lb in labels):
                cov["label_conflicts"].append({"cycle": cyc, "label": sorted(labels), "annotations_say": k})
                continue
            out.append(self._case(rs, rev, exp, ru, gtc, margin, k, f"cycle {cyc} ({len(rs)} images)", gt=gt))
            cov["image_cycles"] += 1
        return out, cov

    def _ground_truth(self, rev, exp, ru, gt_counts, labels):
        """Ground-truth verdict of a case from its annotations - and, for packets HIDDEN AFTER PLACEMENT, from a
        person's explicit label: such a packet can be invisible in a correct final arrangement, so its absence in the
        annotations proves nothing. "complete" / "duplicate" state that it was placed; "missing" states that the
        missing packet is the hidden one when every visible packet is annotated; without a label it is UNDETERMINED
        (result UNCERTAIN) - never an invented FAIL or PASS."""
        placement = self.catalog.placement_rules(rev, self.cfg)
        gtc, unv = dict(gt_counts), {}
        hidden = [c for c in exp if (placement.get(c) or {}).get("mode") == "hidden_after_placement"]
        visible_short = any(gtc.get(c, 0) < q for c, q in exp.items() if c not in hidden)
        for c in hidden:
            if gtc.get(c, 0) >= exp[c]:
                continue
            if labels & {"complete", "duplicate"}:
                gtc[c] = exp[c]                                  # a person states it was placed
            elif "missing" in labels and not visible_short:
                pass                                             # ... states that the hidden one is missing
            else:
                unv[c] = exp[c] - gtc.get(c, 0)
        g = evaluate_counts(exp, gtc, ru["fail_on_unexpected"], unverifiable=unv, optional=ru.get("optional"))
        g["counts"] = gtc
        return g

    def _image_level(self, img_records, margin):
        """IMAGE-LEVEL rule check: the recipe rules applied to EVERY evaluated image that has a recipe - partial images
        included - ground truth from its annotations vs the pipeline. A diagnostic of the counting / rules on single
        images: it is NOT inspection-cycle evidence (a partial image is not a cycle) and never decides a cycle gate.
        Returns (stats, {image_id: {gt, pred, reasons}})."""
        st = {"images": 0, "gt_pass": 0, "gt_fail": 0, "gt_undetermined": 0, "agree": 0, "false_pass": 0,
              "false_fail": 0, "uncertain": 0, "blocked": 0, "right_reason": 0, "false_pass_images": [],
              "what": "recipe rules on single images (partial images included): a diagnostic of counting on one "
                      "image - NOT evidence about complete inspection cycles"}
        rows = {}
        for r in img_records:
            rev = r["rev"]
            if rev is None:
                continue
            st["images"] += 1
            exp, ru = self.catalog.expected_counts(rev), rev["rules"]
            label = r["m"].get("scenario")
            g0 = self._ground_truth(rev, exp, ru, r["gt_counts"], {label} if label else set())
            if label == "undetermined":
                g0 = {**g0, "result": "UNCERTAIN"}               # a person: this image cannot be decided
            cs = self._case([r], rev, exp, ru, r["gt_counts"], margin, None, r["m"]["original_name"], gt=g0)
            gt, pv = cs["gt"], cs["pred"]
            gtv, p = gt["result"], pv["result"]
            if gtv == "UNCERTAIN":                               # hidden packet, no statement: not judgeable
                st["gt_undetermined"] += 1
                rows[r["m"]["id"]] = {"gt": "UNDETERMINED", "pred": p, "reasons": pv["reasons"]}
                continue
            blocked = bool(pv["blocked"]) and p == "UNCERTAIN"
            st["gt_pass" if gtv == PASS else "gt_fail"] += 1
            st["agree"] += gtv == p
            st["blocked"] += blocked
            st["uncertain"] += p == "UNCERTAIN" and not blocked
            st["false_fail"] += gtv == PASS and p == FAIL
            if gtv == FAIL and p == PASS:
                st["false_pass"] += 1
                if len(st["false_pass_images"]) < 50:
                    st["false_pass_images"].append({"image_id": r["m"]["id"], "name": r["m"]["original_name"]})
            st["right_reason"] += gtv == p and (gtv == PASS or (pv["missing"] == gt["missing"] and
                                                                pv["duplicates"] == gt["duplicates"]))
            rows[r["m"]["id"]] = {"gt": gtv, "pred": p, "reasons": pv["reasons"]}
        judged = st["images"] - st["blocked"] - st["gt_undetermined"]
        st["judged"] = judged
        st["agreement"] = round(st["agree"] / judged, 4) if judged else None
        return st, rows

    def _case(self, rs, rev, exp, ru, gt_counts, margin, kind, name, gt=None):
        """One inspection case (one image or one image cycle) -> predicted verdict with the platform rules."""
        from .cycle_state import image_counts
        placement = self.catalog.placement_rules(rev, self.cfg)
        counts, unc, blk, dcounts = {}, {}, [], {}
        for r in rs:
            c1, u1, _ = image_counts(r["final"], exp, ru["min_confidence"], placement, margin)
            for c, n in c1.items():
                counts[c] = max(counts.get(c, 0), n)
            for c, n in u1.items():
                unc[c] = max(unc.get(c, 0), n)
            for c, n in count_classes(r["det_all"], ru["min_confidence"]).items():
                dcounts[c] = max(dcounts.get(c, 0), n)
            blk += [b for b in r["blockers"] if b not in blk]
        unver = {c: q - counts.get(c, 0) for c, q in exp.items()
                 if (placement.get(c) or {}).get("mode") == "hidden_after_placement" and counts.get(c, 0) < q}
        pred = evaluate_counts(exp, counts, ru["fail_on_unexpected"], None, unc, blk, unverifiable=unver,
                               optional=ru.get("optional"))
        pred["counts"] = counts
        m0 = rs[0]["m"]
        return {"id": "|".join(r["m"]["id"] for r in rs), "image_ids": [r["m"]["id"] for r in rs], "name": name,
                "kind": "image_cycle" if len(rs) > 1 or m0.get("inspection_cycle") else "image", "scenario": kind,
                "split": m0["split"], "product_id": m0.get("product_id"), "variant_id": m0.get("variant_id"),
                "variant": f"{m0.get('product_id') or '-'}/{m0.get('variant_id') or '-'}",
                "gt": gt or evaluate_counts(exp, gt_counts, ru["fail_on_unexpected"], optional=ru.get("optional")),
                "gt_counts": (gt or {}).get("counts", gt_counts), "pred": pred,
                "det_result": evaluate_counts(exp, dcounts, ru["fail_on_unexpected"],
                                              optional=ru.get("optional"))["result"],
                "wrong": any(r["wrong"] for r in rs),
                "predictions": [p for r in rs for p in r["final"]][:60],
                "detector_predictions": [p for r in rs for p in r["det_all"]][:60]}

    @staticmethod
    def _inspection(per_scenario, summary, miscls, coverage=None):
        """Decision metrics through the recipe rules (ground-truth verdict vs pipeline verdict per held-out image /
        video). Each case kind: n, correct, false PASS, false FAIL, UNCERTAIN."""
        def row(sc, defect):
            sc = sc or {"cases": 0, "correct": 0, "false_pass": 0, "uncertain": 0}
            wrong = sc["cases"] - sc["correct"] - sc["uncertain"] - sc.get("blocked", 0)
            out = {"cases": sc["cases"], "correct": sc["correct"], "uncertain": sc["uncertain"],
                   "blocked": sc.get("blocked", 0),
                   "false_pass": sc["false_pass"] if defect else 0, "false_fail": 0 if defect else wrong,
                   "evidence": "insufficient (no case)" if not sc["cases"] else "available"}
            if defect and "right_reason" in sc:
                out["right_reason"] = sc["right_reason"]          # FAIL naming exactly the true missing / duplicates
            return out
        v = summary.get("verdicts") or {}
        out = {"verdict_cases": summary.get("verdict_cases", 0),
               "complete_accepted": row(per_scenario.get("pass"), False),
               "missing_packet": row(per_scenario.get("missing"), True),
               "duplicate_packet": row(per_scenario.get("duplicate"), True),
               "other_defect": row(per_scenario.get("other_fail"), True),
               "fail_outcome": row(per_scenario.get("fail"), True),
               "false_pass": v.get("FALSE_PASS", 0), "false_fail": v.get("FALSE_FAIL", 0),
               "uncertain": v.get("UNCERTAIN", 0), "blocked": v.get("BLOCKED", 0),
               "verdict_accuracy": summary.get("verdict_accuracy"), "coverage": coverage or {},
               "note": "ground truth verdict = the recipe rules applied to the annotated boxes; predicted verdict = the "
                       "same rules applied to the deployed pipeline's detections. A high detector mAP does not imply "
                       "correct decisions - this layer is judged separately."}
        if miscls is not None:
            out["misclassified_images"] = miscls
        defects = [out[k] for k in ("missing_packet", "duplicate_packet", "other_defect") if "right_reason" in out[k]]
        n_def = sum(r["cases"] for r in defects)
        out["defect_cases"] = n_def
        out["defects_identified_correctly"] = sum(r["right_reason"] for r in defects) if defects else None
        if out["verdict_cases"] and not out["complete_accepted"]["cases"]:
            out["note"] += (" NO held-out complete arrangement: false FAIL cannot be measured, and a FAIL verdict on a "
                            "defective case is also produced by a detector that sees nothing - use 'defects identified "
                            "correctly' (the exact missing / duplicated packets) as the informative number.")
        if summary.get("image_level", {}).get("images"):
            il = summary["image_level"]
            out["note"] += (f" Image-level rule check (diagnostic, all {il['images']} image(s) with a recipe, partial "
                            f"included): {il['agree']} agree with their annotations, {il['false_pass']} false PASS, "
                            f"{il['false_fail']} false FAIL, {il['uncertain']} UNCERTAIN, {il['blocked']} BLOCKED.")
        if coverage and coverage.get("partial_images"):
            out["note"] += (f" {coverage['partial_images']} partial image(s) (a subset of the recipe, no scenario "
                            "label) are detector evidence only - they are not inspection cycles.")
        if not out["verdict_cases"]:
            out["note"] += (" No inspection case: label images (scenario complete / missing / duplicate), group the "
                            "images of one physical cycle (inspection_cycle) or evaluate recorded cycles.")
        return out

    def _context_warnings(self, notes, quality, model, scope, summary):
        """Non-critical evidence limitations -> PASS_WITH_WARNINGS (never a FAIL)."""
        out = []

        def w(gate, detail, category, step):
            out.append({"gate": gate, "class": None, "detail": detail, "category": category, "next_step": step})
        for n in notes:
            if "training images are unknown" in n:
                w("training lineage", n, "data", "import the model with its training-image list, or evaluate it only "
                  "on newly captured data")
            elif "checkpoint selection" in n:
                w("independent test evidence", n + " - val metrics are slightly optimistic", "data",
                  "for the approval decision, evaluate on the TEST split only (Evaluation -> Splits: test)")
            elif "no recording group" in n:
                w("independence of held-out images", n, "data", "Datasets -> Split: group by capture time")
        for q in quality:
            if q["level"] == "warning":
                w("evidence coverage", q["message"], "data", "add held-out cases of the untested path (e.g. a complete "
                  "arrangement) from new capture sessions")
        return out

    # ---------------------------------------------------------------- acceptance (gates -> outcome)
    def _acceptance(self, model, focus, per_class, summary, evidence, task_type="detection", maps=None, warnings=None,
                    scope=None):
        req = self._req()
        sc = ({"product_id": scope.get("product_id"), "variant_id": scope.get("variant_id")}
              if scope and scope.get("type") == "recipe" else None)
        tsk = req.for_task(task_type, sc)
        acc = {**self.cfg["acceptance"], **tsk["acceptance"]}
        level = float(self.cfg["acceptance"].get("confidence_level", 0.95))
        conclusive = bool(self.cfg["acceptance"].get("fail_requires_conclusive_evidence", True))
        unit = "boxes" if task_type == "detection" else "images"
        task_src = "platform_config.yaml acceptance (task type " + task_type + ")" + \
            (" + requirement sets of this product" if sc else "")
        gates = []

        def gate(**g):
            g.setdefault("level", "mandatory")
            g.setdefault("interval", None)
            g.setdefault("comparison", ">=")
            gates.append(g)
            return g

        def rate(base, name, k, n, thr, src, lvl, step_fail, cat="model"):
            obs = round(k / n, 4) if n else None
            ci = wilson(k, n, level) if n else None
            if obs is None:
                return
            if lvl == "recommended":
                st = "pass" if obs >= thr else "warning"
            elif obs >= thr:
                st = "pass"
            elif not conclusive or (ci and ci[1] < thr):
                st = "fail"
            else:
                st = "inconclusive"
            pct = f"{int(level * 100)} %"
            detail = (f"{base.get('class') or 'all'}: {name} {obs:.3f} ({k}/{n}) "
                      f"{'>=' if obs >= thr else '<'} {thr}; {pct} interval {ci[0]:.2f}-{ci[1]:.2f}")
            if st == "inconclusive":
                detail += f" includes {thr}: too few samples to call it a failure"
            gate(**base, gate=name, observed=obs, threshold=thr, n=n, k=k, interval=ci, status=st, level=lvl,
                 category=cat if st in ("fail", "pass") else "data" if st == "inconclusive" else cat, source=src,
                 detail=detail,
                 next_step=step_fail if st == "fail" else
                 ("add held-out examples of this class from new capture sessions to decide" if st == "inconclusive"
                  else "improve towards the recommended target (more varied training data); not blocking"
                  if st == "warning" else ""))
            if st == "pass" and lvl == "mandatory" and ci and ci[0] < thr:
                gate(**base, gate=f"{name} - statistical confidence", observed=obs, threshold=thr, n=n, k=k,
                     interval=ci, status="warning", level="recommended", category="data", source="evaluation rules "
                     f"(confidence_level {level})",
                     detail=f"{base.get('class') or 'all'}: {name} {obs:.3f} meets {thr}, but on {n} samples the "
                            f"{pct} interval {ci[0]:.2f}-{ci[1]:.2f} reaches below {thr}",
                     next_step="more held-out data would confirm the result; not blocking")

        if not summary["images"] and not summary.get("videos_held_out"):
            gate(gate="held-out data", **{"class": None}, observed=0, threshold=1, n=0, status="not_evaluated",
                 category="data", source="evaluation rules",
                 detail="no held-out evaluation data: every image of the scope was excluded (training images, same "
                        "recording as training, near-duplicates, invalid labels) or the scope is empty",
                 next_step="capture and annotate new images in sessions the model never saw, or choose a scope with "
                           "held-out images")
        classes = list(focus or [c for c in per_class if per_class[c]["gt"]])
        balance_res = []
        max_pp = float(acc.get("max_precision_recall_difference_pp", AR.MAX_DIFFERENCE_PP))
        task_step = {"recall": "the model misses this class: add varied training examples (new sessions, positions, "
                               "lighting) and retrain; check the error breakdown for misses below the threshold",
                     "precision": "the model reports this class where it is not (or confuses classes): check the "
                                  "confusion pairs, add examples of the confused classes and retrain"}
        for c in classes:
            pc = per_class.get(c) or {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None}
            q = req.for_class(c, task_type, sc)
            ca, src = q["acceptance"], q.get("acceptance_sources") or {}
            base = {"class": c, "profile": q["profile"]}
            if c not in model["classes"]:
                gate(**base, gate="class supported", observed="not a model output", threshold="model output",
                     comparison="==", n=pc["gt"], status="fail", category="model", source="model registry (classes)",
                     detail=f"{c}: not detectable by this model (it has no such output)",
                     next_step="retrain with annotated examples of this class, or declare the output-class mapping if "
                               "the model knows it under another name (Models -> Class mapping)")
                continue
            if task_type == "detection":
                # detection acceptance = the versioned precision-recall balance rule (vision_platform.acceptance_rules)
                # - no fixed precision / recall / mAP minimum is a gate any more
                r = AR.class_result(c, pc["gt"], pc["tp"], pc["fp"], max_pp)
                balance_res.append(r)
                st_ = {"pass": "pass", "fail": "fail", "not_evaluated": "insufficient"}[r["status"]]
                gate(**base, gate="precision-recall balance", observed=r["difference_pp"], threshold=max_pp,
                     comparison="<=", n=pc["gt"], status=st_, category="data" if pc["gt"] <= 0 else "model",
                     source=AR.PROFILE, detail=f"{c}: {r['reason']}", balance=r,
                     next_step="" if st_ == "pass" else
                     ("collect held-out images of this class / check why the model never reports it"
                      if st_ == "insufficient" else
                      "the model reports this class where it is not (false detections): add examples of the confused "
                      "objects and retrain" if r["precision"] < r["recall"] else
                      "the model misses this class: add varied training examples and retrain"))
                if 0 < pc["gt"] < ca["min_eval_instances"]:
                    # EVIDENCE for approval (unchanged): too few held-out instances to approve on - it does not
                    # change the class's precision-recall balance result above
                    gate(**base, gate="evaluation instances", observed=pc["gt"], threshold=ca["min_eval_instances"],
                         n=pc["gt"], status="insufficient", category="data",
                         source=src.get("min_eval_instances", "profile"),
                         detail=f"{c}: insufficient evidence ({pc['gt']} held-out {unit}, need "
                                f"{ca['min_eval_instances']}) for approval",
                         next_step="add held-out images of this class from capture sessions NOT used for training "
                                   "(val / test), then re-evaluate")
                continue
            n, need = pc["gt"], ca["min_eval_instances"]
            if n < need:
                gate(**base, gate="evaluation instances", observed=n, threshold=need, n=n, status="insufficient",
                     category="data", source=src.get("min_eval_instances", "profile"),
                     detail=f"{c}: insufficient evidence ({n} held-out {unit}, need {need}) - not judged",
                     next_step="add held-out images of this class from capture sessions NOT used for training "
                               "(val / test), then re-evaluate")
                continue
            rate(base, "recall", pc["tp"], n, ca["min_recall"], src.get("min_recall"), "mandatory", task_step["recall"])
            npred = pc["tp"] + pc["fp"]
            if npred:
                rate(base, "precision", pc["tp"], npred, ca["min_precision"], src.get("min_precision"), "mandatory",
                     task_step["precision"])
            for key, name in (("recommended_recall", "recall"), ("recommended_precision", "precision")):
                mand = next((g for g in gates if g.get("class") == c and g["gate"] == name), None)
                if ca.get(key) is not None and mand is not None and mand["status"] == "pass":
                    k_, n_ = (pc["tp"], n) if name == "recall" else (pc["tp"], npred)
                    if n_:
                        rate(base, f"{name} (recommended)", k_, n_, ca[key], src.get(key), "recommended", "")
            mp = (maps or {}).get(c)
            if mp:
                for key, metric, lvl in (("min_map50", "map50", "mandatory"), ("min_map50_95", "map50_95", "mandatory"),
                                         ("recommended_map50", "map50", "recommended"),
                                         ("recommended_map50_95", "map50_95", "recommended")):
                    thr = ca.get(key)
                    if thr is None or mp.get(metric) is None:
                        continue
                    ok = mp[metric] >= thr
                    gate(**base, gate=metric, observed=mp[metric], threshold=thr, n=mp["gt"],
                         status="pass" if ok else ("fail" if lvl == "mandatory" else "warning"), level=lvl,
                         category="model", source=src.get(key),
                         detail=f"{c}: {metric} {mp[metric]:.3f} {'>=' if ok else '<'} {thr} on {mp['gt']} {unit}",
                         next_step="" if ok else "improve the detector (more varied data, longer training)")
        v = summary.get("verdicts") or {}
        if summary.get("verdict_cases"):
            fp = v.get("FALSE_PASS", 0)
            gate(**{"class": None}, gate="false PASS verdicts", observed=fp, threshold=acc["max_false_pass"],
                 comparison="<=", n=summary["verdict_cases"], status="pass" if fp <= acc["max_false_pass"] else "fail",
                 category="model", source=task_src,
                 detail=f"{fp} false PASS verdict(s) (max {acc['max_false_pass']}) in {summary['verdict_cases']} cases",
                 next_step="" if fp <= acc["max_false_pass"] else "open the failed images: a defective arrangement was "
                           "accepted - usually a missed or duplicated packet the detector did not see / double-counted")
            k = v.get("TP_PASS", 0) + v.get("TN_FAIL", 0)
            judged = summary.get("verdicts_judged", summary["verdict_cases"])   # BLOCKED cases are not verdicts
            if judged:
                rate({"class": None}, "recipe verdict accuracy", k, judged, acc["min_verdict_accuracy"],
                     task_src, "mandatory", "the inspection decision is wrong too often: see Layer B (false FAIL / "
                     "UNCERTAIN) and the per-image failures")
            if v.get("BLOCKED"):
                allb = v["BLOCKED"] == summary["verdict_cases"]
                gate(**{"class": None}, gate="blocked inspections", observed=v["BLOCKED"], threshold=0,
                     comparison="==", n=summary["verdict_cases"], status="not_evaluated" if allb else "warning",
                     level="mandatory" if allb else "recommended", category="technical",
                     source="image-mode blockers (specialist unavailable / specialist error)",
                     detail=f"{v['BLOCKED']} of {summary['verdict_cases']} inspection(s) BLOCKED - not a model "
                            "verdict, excluded from verdict accuracy",
                     next_step="make the identity specialist available (Models -> specialists), then re-run")
            insp = summary.get("_inspection") or {}
            nd, ok_d = insp.get("defect_cases") or 0, insp.get("defects_identified_correctly")
            if nd and ok_d is not None:
                rate({"class": None}, "defects identified correctly", ok_d, nd,
                     float(self.cfg["acceptance"].get("recommended_defect_identification", 0.9)), task_src,
                     "recommended", "")
            if v.get("UNCERTAIN"):
                gate(**{"class": None}, gate="UNCERTAIN verdicts", observed=v["UNCERTAIN"], threshold=0, comparison="==",
                     n=summary["verdict_cases"], status="warning", level="recommended", category="model",
                     source="recipe rules (min_confidence, live.uncertain_margin)",
                     detail=f"{v['UNCERTAIN']} case(s) UNCERTAIN: detection evidence too weak for a verdict",
                     next_step="more training data for the weak classes; UNCERTAIN is never a silent PASS")
        for it in (evidence or {}).get("items", []):
            if not it["ok"]:
                gate(**{"class": None}, gate="held-out evidence", observed=it["have"], threshold=it["need"],
                     n=it["have"], status="insufficient", category="data",
                     source=f"requirement profile evidence ({it['risk']})", detail=f"{it['item']} {it['have']}/{it['need']}",
                     next_step="collect held-out images / recorded cycles from capture sessions NOT used for training")
        for x in warnings or []:
            gate(**{**x, "class": x.get("class")}, observed=None, threshold=None, n=None, status="warning",
                 level="recommended", source="evaluation rules")
        insp = summary.get("_inspection") or {}
        il = summary.get("image_level") or {}
        if il.get("false_pass"):
            gate(**{"class": None}, gate="image-level false PASS (diagnostic)", observed=il["false_pass"], threshold=0,
                 comparison="==", n=il["images"], status="warning", level="recommended", category="model",
                 source="image-level rule check (not inspection-cycle evidence)",
                 detail=f"{il['false_pass']} single image(s) whose annotations FAIL the recipe were accepted by the "
                        "pipeline: " + ", ".join(x["name"] for x in il["false_pass_images"][:5]),
                 next_step="open the images (Failed scenarios): a false detection completed the recipe - check the "
                           "packet placement rules / recipe minimum confidence, and the annotations")
        cov = insp.get("coverage") or {}
        decidable = (summary.get("images", 0) - cov.get("no_recipe", 0)) > 0 or cov.get("videos", 0) > 0
        if task_type == "detection" and insp and decidable and (scope or {}).get("type") != "recipe":
            for key, label in (("complete_accepted", "complete arrangement"), ("missing_packet", "missing packet"),
                               ("duplicate_packet", "duplicate packet")):
                if not (insp.get(key) or {}).get("cases"):
                    gate(**{"class": None}, gate=f"inspection scenario: {label}", observed=0, threshold=1, n=0,
                         status="warning", level="recommended", category="data", source="evaluation rules",
                         detail=f"insufficient evidence: no {label} inspection case (images: "
                                f"{cov.get('image_cases', 0)} cases, {cov.get('image_cycles', 0)} cycles, "
                                f"{cov.get('partial_images', 0)} partial images excluded; videos: "
                                f"{cov.get('videos', 0)}) - the cycle-level decision for it is untested",
                         next_step="record / label complete, missing and duplicate inspection cycles (images grouped "
                                   "by inspection_cycle, or recorded cycles) - required before recipe verification")
        if not classes and not summary.get("verdict_cases") and summary["images"]:
            gate(gate="evaluated classes", **{"class": None}, observed=0, threshold=1, n=0, status="not_evaluated",
                 category="configuration", source="scope",
                 detail="the scope has no target classes and no recipe verdicts: nothing could be judged",
                 next_step="evaluate on a dataset version or recipe with target classes")
        st = [g["status"] for g in gates]
        outcome = (NOT_EVAL if "not_evaluated" in st else FAIL_ if "fail" in st else
                   INSUFF if ("insufficient" in st or "inconclusive" in st) else PASS_W if "warning" in st else PASS_)
        fails = []
        for g in gates:
            if g["status"] != "fail":
                continue
            if g["gate"] == "class supported" or g["gate"] == "false PASS verdicts" or g.get("balance"):
                fails.append(g["detail"])
            elif g["class"]:
                fails.append(f"{g['class']}: {g['gate']} {g['observed']:.3f} < {g['threshold']}")
            else:
                fails.append(f"{g['gate']} {g['observed']:.3f} < {g['threshold']}")
        missing = [g["detail"] for g in gates if g["status"] in ("insufficient", "inconclusive")]
        decisive = {NOT_EVAL: "not_evaluated", FAIL_: "fail", INSUFF: ("insufficient", "inconclusive"),
                    PASS_W: "warning"}.get(outcome)
        reasons = [g["detail"] for g in gates if decisive and g["status"] in
                   (decisive if isinstance(decisive, tuple) else (decisive,))]
        cm = summary.get("cycle_metrics") or {}
        cyc = (f"verdict accuracy {summary['verdict_accuracy']} on {summary.get('verdict_cases', 0)} inspection case(s)"
               if summary.get("verdict_cases") else "cycle-level metrics UNAVAILABLE (no valid inspection case)"
               if cm else f"verdict accuracy {summary['verdict_accuracy']}")
        txt = (f"{summary['images']} images, {summary.get('videos_held_out', 0)} held-out videos, count agreement "
               f"{summary['count_agreement']}, {cyc}")
        det = None
        if task_type == "detection":
            det = {"profile": AR.PROFILE, "max_difference_pp": max_pp, "classes": balance_res,
                   "status": AR.overall(balance_res)}
        return {"passed": outcome in PASSING, "status": outcome, "outcome": outcome, "rules_version": RULES_VERSION,
                "acceptance_profile": AR.PROFILE if task_type == "detection" else None, "detection_acceptance": det,
                "failures": fails, "missing_evidence": missing,
                "warnings": [g["detail"] for g in gates if g["status"] == "warning"],
                "gates": gates, "reason": "; ".join(reasons[:6]),
                "criteria": {**{k: acc[k] for k in ("iou", "conf", "min_verdict_accuracy", "max_false_pass") if k in acc},
                             **({"detection_rule": AR.PROFILE, "max_precision_recall_difference_pp": max_pp}
                                if task_type == "detection" else {})},
                "confidence_level": level, "fail_requires_conclusive_evidence": conclusive,
                "summary": f"{outcome}: {txt}"}
