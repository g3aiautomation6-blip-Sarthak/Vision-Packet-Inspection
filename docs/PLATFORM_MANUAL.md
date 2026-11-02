# Industrial Vision Platform: POC phase 1

A local **web application** (Flask backend + HTML/CSS/vanilla JavaScript UI) for managing **products, datasets and
inspection models** under a controlled lifecycle. It runs locally on one Windows PC, offline and on CPU only. The existing POC2 inspection engine
(`../try-packet/packet_vision`: YOLO, the P2/P3 MobileNet ONNX specialist, ByteTrack, temporal identity, cycle
engine) is reused through adapters. **No file in `try-packet/` is modified.**

```
python -m pip install -r ../try-packet/requirements.txt -r requirements.txt
python run_platform.py                 # web UI -> opens http://127.0.0.1:7880   (--port N, --no-browser)
python run_desktop.py                  # previous PySide6 desktop UI (fallback, same services / workspace)
```

The server binds to **127.0.0.1 only** (Werkzeug threaded server; single local station, never exposed to the network).
Every state-changing API call needs the header `X-VP-Request: 1` (cross-site pages cannot send it), requests with a
non-local Host are refused, uploads are staged with sanitised relative names and per-purpose file types, and no
endpoint takes a server file path. All assets are local (no CDN, no remote fonts).

### Web UI pages

| Page | What it does (all values come from the backend) |
|---|---|
| Dashboard | inspection tasks per variant, recipe validation status, readiness, models, training runs, recent results, attention list (incl. storage health), POC2 import |
| Live Inspection | still image, recorded cycle / test video, backend camera; MJPEG stream of the real engine; PASS / FAIL / UNCERTAIN; today's CSV records |
| Products & Recipes | products, variants, recipe revisions (draft → submit → verify → release), change impact, packet types, appearance revisions, classes |
| Datasets | thumbnail browser with filters / bulk actions, imports (images, folders, labelled YOLO folder, video frames, recorded cycles, camera capture), group + near-duplicate-safe split planner with revisions, readiness, evidence report, versions |
| Annotation | canvas: draw / select / move / resize / delete / relabel boxes, zoom, pan, undo / redo, keyboard shortcuts, unsaved-change guard; saves revisions |
| Training | pre-flight checks, start / monitor (progress, real per-epoch curves, log) / cancel; re-attaches after a browser refresh |
| Evaluation | run (cancellable), history, compare two reports, full-pipeline vs detector-only, P2/P3 matrices, recorded cycles, evidence, failed scenarios drawn on the real image |
| Model Registry | search, lineage, approve / reject / deploy / rollback with reasons, P2/P3 specialist versions, deployment history |
| Logs & Reports | saved reports, inspection history + CSV export, training logs, audit trail, application log, health, backups (create / verify / restore into a new folder), CPU benchmark |
| Settings | validated operational settings; acceptance / evidence / readiness / live / inference criteria shown read-only |

Camera ownership: the **backend** owns every physical camera (the browser never opens one); the live session or a
dataset capture holds it exclusively and a second claimant gets a clear "camera in use" error.

On first start the workspace is empty. **Dashboard → Import POC2 baseline…** imports:
- the 12 packet types;
- the 3 POC2 products, with recipe r1 submitted for verification;
- the POC2 detector as a **candidate**;
- the POC2 P2/P3 specialist, unchanged, as the **baseline in use**;
- optionally, the 1,380-image annotated dataset with its existing labels, plus the 8 POC2 production videos as
  recorded evaluation cycles (the 0-byte `10kw_test02.mp4` is refused).

Nothing is approved or deployed automatically. The same import is available from the command line:
`python -m vision_platform.bootstrap --dataset`.

---

## Architecture

```
vision_platform/
  web/              Flask app factory, REST blueprints (api_system / api_catalog / api_data / api_models /
                    api_inspect), background task manager, live hub (camera owner + MJPEG), templates, static CSS / JS
  gui/              previous PySide6 desktop UI (fallback); both UIs talk only to core.Platform
  core.py           Platform: wires all services to one workspace
  pipeline_adapter.py  adapter to the REAL POC2 pipeline (specialist, fusion, class space, detector adapter)
  services/
    catalog.py      products, variants, packet types + appearance revisions, recipe revisions
    datasets.py     images, group-aware splits, perceptual-hash leakage check, annotations (+history), readiness,
                    frozen versions, recorded evaluation cycles (videos + true packet list), YOLO import/export
    models.py       detector registry (candidate / approved / rejected, deploy, rollback) + P2/P3 specialist registry
    training.py     CPU training jobs in a separate low-priority process
    evaluation.py   full-pipeline evaluation (detector-only diagnostics, P2/P3 analysis, recorded cycles, evidence)
    live_engine.py  recipe-driven live inspection on the unchanged POC2 InspectionPipeline
    inspection.py   image + live inspection, daily CSV records
    rules.py        PASS / FAIL / UNCERTAIN rules shared by every mode
    workflow.py     what each variant / revision still needs
  reports.py        evidence report, P2/P3 comparison report
  benchmark.py      target-PC benchmark + failure-path checks
  backup.py         health check, backup / verify / restore
  engine.py, storage.py, bootstrap.py, jobs/train_worker.py
```

### Product-agnostic design: extension points and configuration

No product, packet class, quantity or threshold is written in the platform core. Everything product-specific is
**catalog data** (products, variants, packet types, recipe revisions) or **governed configuration**
(`platform_config.yaml`). New products, classes, quantities, rules, task types and model families are added
through these extension points:

| Extension point | Module | Adds |
|---|---|---|
| Task types | `tasktypes.py` | `detection` (boxes, expected quantities, live + image), `classification` (one label per image, PASS/FAIL outcome per class, image mode). `segmentation` is declared but refused (no adapter). |
| Requirement profiles | `requirements.py` | Readiness, acceptance and evidence minimums per **task type** and **class risk**. A class gets the strictest profile from its packet-type risk, a specialist binding, `quality.class_profiles` or the legacy list. An invalid `quality` section stops start-up. |
| Model adapters | `adapters/` | `ultralytics_detect` (YOLO .pt), `ultralytics_classify` (YOLO-cls, trains offline from yolov8n-cls.yaml), `onnx_classifier` (any ONNX classifier + `config.json`). A new model family = one `ModelAdapter` subclass + `register_adapter()`. |
| Identity specialists | `specialists.py` | Optional crop classifier fused with the detector for bound classes. POC2's P2/P3 ONNX runs through POC2's own code (`poc2_p2p3`); any classification adapter runs through the generic N-label fusion (equal to POC2's for 2 labels). |
| Change impact | `services/impact.py` | Recommendation for a revision or proposal: retrain, collect data, fix annotations, specialist update, blocked pending evidence, or configuration only. |

### Choosing the detector model when training: YOLOv8n (current), YOLO11n, YOLO11s

The model is chosen when you **train**, not during inspection. On **Training → Augment & Train**, the **Model to
train** list says which network is trained:

- **YOLOv8n — current model** is the first entry and the default (`training.fallback_base_weights`).
- **YOLO11n — new option** and **YOLO11s — new option** start from the files in `training.start_weights`
  (`platform_config.yaml`). By default these are `../try-packet/models/base/yolo11n.pt` and `yolo11s.pt`. They are
  read offline and never downloaded.
- **Fine-tune <model>** continues an approved model of this product. Its architecture (shown in brackets) is kept.

How it works (`vision_platform/architectures.py`):

- **Checked files.** Each start-weights file is identified by its own network, never by its name. A missing file,
  or one that is not the network its entry names (e.g. a YOLO11n file under `yolo11s`), is shown as *unavailable*
  with the reason and is not offered.
- **Architecture recorded.** The server works out the architecture from the chosen file and records it on the run,
  the training job and the resulting candidate model (`architecture`). The run and model name include it, e.g.
  "Kw / Standard - YOLO11n - attempt 1".
- **Same data, different model.** A run on the same data with a different network is a new training, not
  "unchanged", so an earlier YOLOv8n model is never reused for a YOLO11 run.
- **Time estimate.** The training plan uses this PC's measured speed for that network. Before the first run of a
  network, it estimates from the YOLOv8n speed scaled by the network's compute and says so. YOLO11s takes about
  2.5× longer than YOLOv8n.
- **After training.** A trained YOLO11n / YOLO11s model is a normal candidate: evaluate, qualify, approve and deploy
  it like any other. Live Inspection then runs whatever model is deployed for the product; it has no model choice.

To compare the YOLOv8n, YOLO11n and YOLO11s models of a product on the same held-out images, with the same settings:
`python tools/compare_detectors.py --product kw --variant standard --imgsz 640 1024` (report in
`workspace/reports/detector_comparison_*`). Model architectures are cached by md5 in
`workspace/models/architectures.json`; model records are not rewritten.

Model records declare their capability (`adapter`, `task_type`, `classes`, `preprocessing`, `lineage`). There is one
deployment pointer **per task type**. Deployment, inspection and recipe release check task type and classes.
Configuration never adds a class to a model.

`platform_config.yaml` → `quality` (governed; read-only in the UI, shown on Settings → Platform capabilities):

```yaml
quality:
  profiles:                 # standard = the readiness / acceptance / evidence sections; only additions here
    standard: {readiness: {min_train_sessions: 2, min_eval_sessions: 1}, evidence: {min_heldout_sessions: 1}}
    high: {extends: standard, readiness: {min_eval_sessions: 2}, evidence: {min_heldout_sessions: 2}}
  profile_rank: [standard, high]
  task_types:
    detection: {profile: standard, evidence: {required_scenarios: [pass, missing, duplicate]}}
    classification: {profile: standard, acceptance: {conf: 0.5}, evidence: {required_scenarios: [pass, fail]}}
  class_profiles: {}        # {class: profile}
```

Profile keys: `readiness` (min_train/val/test_instances, min_train_sessions, min_eval_sessions), `acceptance`
(min_precision, min_recall, min_eval_instances), `evidence` (min_heldout_instances, min_heldout_sessions). Task-type
keys: `acceptance` (iou, conf, min_verdict_accuracy, max_false_pass), `evidence.required_scenarios`.

The POC2 specifics stay in the POC2 integration modules: `bootstrap.py` (importer, sets P2/P3 packet types to
risk `high` as catalog data), `pipeline_adapter.py`, `engine.py`, `live_engine.py` and `benchmark.py`.
`tests/test_generic_platform.py` scans the core and the UI for product identifiers.

### Annotating: label what is visible

**Saving.** Saving an annotation checks **structure only**: a known class, a box inside the image, a sensible size.
- The recipe lists the classes an image *may* show. Absent classes never need a box.
- An image with no box is saved as *reviewed, no objects*.
- Notes about tagged-but-absent packets are informational. Every save is a new revision.

**Deleting an image.** Use **Delete image** in the annotation toolbar. It first shows where the image is used:
frozen dataset versions, models trained on it, and evaluations.
- *Delete permanently* removes the image and all its records: metadata, annotation + revisions, label + revisions,
  thumbnail. It is refused for images in a frozen dataset version.
- *Remove from dataset* keeps every file. The image leaves the list, readiness and new versions, and can be restored.

**Classes.** Products → *Model classes* → *Where used* / *Rename* / *Delete*.
- *Rename* updates packet type, recipes, requirement sets, annotations and labels (as new revisions) and models
  (output names mapped by index; the weights are unchanged).
- *Delete* is refused while a current recipe uses the class. Existing boxes must be explicitly remapped or removed.

**Variants.** Variants are added, renamed and deleted from the product page. Deleting archives the variant's recipes
and keeps its images.

**Readiness, not saving, judges dataset quality.** `readiness.tags_require_boxes` (default `false`) makes a tagged
packet without a box a warning, not a blocker. Genuine defects still block training: invalid boxes, class mapping,
no validation split, no training data at all, and anything configured as mandatory.

### Dataset requirements, readiness, preflight, diagnosis and retraining

**Requirement sets** are catalog data, edited per product / variant / task type in Products → *Dataset & evaluation
requirements*. Each change needs a reason and keeps its history.

| Field | Meaning |
|---|---|
| `minimum` {train, val, test} per class | **Target**: a readiness and preflight warning. It blocks training only when `minimum_mandatory` is set. |
| `recommended` {train, val, test} per class | **Guidance**: a readiness and preflight warning. It blocks only when `recommended_mandatory` is set. |
| `class_overrides`, `sessions` {min_train, min_eval} | Per-class targets and independent capture-session diversity. |
| `acceptance`, `evidence` | May only be **stricter** than the governed `platform_config.yaml`. Weaker values, or dropping a required scenario, are refused. |

A class gets the strictest of its requirement profile and every set that covers it. The current six-class 3.6 kW
experiment is configured as data: **minimum 140 / 30 / 30**, **recommended 490 / 105 / 105** train / val / test
instances per class, both as targets (not mandatory).

> **Counts are targets, not quality guarantees.** Meeting a count makes a dataset more representative. It never
> guarantees detection accuracy and never approves a model. Only the held-out evaluation gates (unchanged) decide
> approval, and nothing is deployed automatically.

**Two separate statuses.** Readiness reports:
- **Training eligibility**: *Ready to train*, *Ready with warnings* or *Blocked*, with the exact blocking reasons.
- **Production approval evidence**: whether the independent held-out data is enough for the acceptance gates to
  decide, per class. Independent means not from a training capture session and not a near-duplicate of a training
  image. Training completing never makes a model production-ready.

What blocks training by default:
- invalid labels
- class-name mapping defects
- no validation split (the trainer needs one; reusing training images would fake the evaluation)
- no training instance of any target class
- a retrain appearance with no training images
- strict tag completeness, when `readiness.tags_require_boxes` is on
- any minimum marked mandatory

Everything else is a warning with actual counts: below targets, few capture sessions, a class without training
data (it cannot be learned), an empty test split, and split leakage. Leakage is still detected and shown. Evaluation
excludes leaked images, so they are not counted as evidence. Optional switches, all `false` by default:
`readiness.enforce_minimums` (profile minimums block), `readiness.block_class_without_train_data` and
`readiness.block_split_leakage`.

**Readiness** counts instances from valid, complete labels only. It reports, per class and split, actual instances,
unique images and capture sessions against the target, the mandatory minimum (if any) and the recommendation. It
also reports sessions present in both train and val/test, and independent held-out evidence. It also checks:
- label validity, completeness and tag consistency
- class mapping (names that differ from a target class only by spelling)
- class balance
- split integrity, recording groups and near duplicates
- held-out scenarios
- provenance and model lineage

Every failing check has its affected records, the exact reason, a recommended action and a link. Repairs run
through the existing UI and every confirmed repair recalculates readiness:
- inline label repair or the annotation editor
- class **remap** (preview, then apply: new revisions, history kept)
- split re-plan and capture-session grouping

**Training preflight** separates **blockers** (no job) from **warnings** (guidance). It covers:
- dataset readiness and split validity
- an export round-trip that re-reads class ids, names, image-label pairing and coordinates
- architecture / task compatibility and base-model class compatibility
- disk, RAM and CPU
- recommended-target and capture-diversity warnings

It also suggests starting parameters for the architecture and dataset, explicitly as a starting point and not a
promise.

**Evaluation** records, besides per-class precision / recall and confusion:
- per class WHY each error happened: not detected / localisation / below the operating confidence / wrong class /
  false positive on background, duplicate or confusion
- results per product variant and per required scenario
- the exact versions evaluated (model + lineage, dataset version, specialist, recipe, requirement sets)

**Diagnosis** (evaluation report → Diagnosis) attributes every failed criterion to one category, from that
evidence:

| Category | Typical evidence |
|---|---|
| data | misses with few or uniform training sessions; background false positives |
| annotation | confident, consistent "wrong" classes; box-placement mismatches |
| model | look-alike confusion; misses despite broad training data |
| configuration | objects seen only below the threshold (a threshold change only as a separately evaluated experiment); a class the model never outputs |
| inference | training and inference image size differ |
| evidence | not enough held-out data, which is not a model defect |

It then gives the guided loop with links, in order:
1. Inspect the failures.
2. Correct annotations, or import new sessions.
3. Revalidate, and create a new version.
4. Train a candidate.
5. Compare it (Models → *Compare & lineage*) with the previous candidate and the deployed baseline on the same
   held-out scope.
6. Evaluate.
7. Approve or reject through the unchanged gates.

### How POC2 resolves P2/P3, and how the platform uses it

YOLO detects every packet. For detections that YOLO labels `P2_*` or `P3_*` with a class valid for the recipe,
POC2 does the following:
1. It crops the box with 10 % padding and letterboxes it to 160×160.
2. It runs the **MobileNetV3-Large ONNX specialist** (`models/p2_p3_specialist_v2/model.onnx`, md5 `699dae30…`) on
   the crop.
3. It **fuses** the specialist's result with YOLO in log-odds and maps the variant from the recipe.

All of this happens before tracking, in `InspectionPipeline._apply_specialist`. The platform calls **that same
method** for still images (`pipeline_adapter.run_pipeline_on_image`; regression-tested to give identical output) and
runs the unchanged POC2 pipeline for live mode and recorded cycles. Nothing about the specialist is re-implemented.

### Integration changes to POC2 (runtime only; no file edited)

| Change | Where | Why |
|---|---|---|
| New class names are **appended** to the engine's shared `CLASS_NAMES` list. The 12 frozen names keep their indices. | `pipeline_adapter.ensure_classes` | Lets models with new packet classes run through the engine (inside the platform process only). |
| `PlatformDetector` replaces POC2's `Detector` **only** for models whose classes differ from the 12 frozen ones. | `pipeline_adapter.py` | POC2's `Detector` refuses any other class list. Models with the 12 classes keep POC2's own `Detector`. |
| Live sessions build `InspectionLog` + `InspectionPipeline` + `LiveInspector` themselves, mirroring `build_station`. | `services/inspection.py` | To pass the recipe's classes, specialist file and detector. |

## Evaluation rules (v2)

Every evaluation ends in exactly one outcome, with the exact reason:

| Outcome | Meaning |
|---|---|
| **PASS** | Every mandatory gate passes on valid held-out data; required evidence is present. Approval is still a separate, manual decision. |
| **PASS WITH WARNINGS** | Mandatory gates pass, but a recommended target, the statistical confidence of a result, or a non-critical evidence item is not met. It may proceed to more testing; approval needs an explicit acknowledgement. |
| **FAIL** | A mandatory metric is *conclusively* below its threshold (its whole 95 % Wilson interval lies below), a false PASS verdict occurred, or the model cannot output a required class. |
| **INSUFFICIENT EVIDENCE** | Nothing is proven failed, but there are too few held-out samples to decide, or required evidence is missing. Not a verdict on model quality. |
| **NOT EVALUATED** | The evaluation could not measure the model: technical error (weights missing or changed, inference crash), class-mapping mismatch, or no held-out data. Recorded in the model's history; never a performance verdict. |

Each **gate** in a report records: the metric, class, observed value with `k/n`, the 95 % interval, the threshold,
the threshold's **source** (profile in `platform_config.yaml`, or a product's requirement set), mandatory or
recommended, the category (model / data / configuration / technical) and a next step.

* **Mandatory thresholds** (unchanged): per-class precision and recall ≥ 0.90 at conf 0.40 / IoU 0.50, at least
  5 held-out instances per class, recipe verdict accuracy ≥ 0.95, zero false PASS. Profiles (class risk) and product
  requirement sets can make them stricter, never weaker. Optional mandatory detector gates: `min_map50`,
  `min_map50_95`.
* **Recommended targets** (warnings only): precision and recall ≥ 0.95; ≥ 90 % of defective cases identified for
  the right reason. A product may set its own recommended targets in either direction.
* **Small samples:** `acceptance.fail_requires_conclusive_evidence` (default true). 0.80 recall on 5 boxes is
  INSUFFICIENT EVIDENCE, not FAIL; a 1.00 on 12 boxes passes, with a warning that the interval reaches below the
  threshold.
* **Layer A, the detector:** per-class P / R at the operating point, mAP50 and mAP50-95 (101-point, detections ≥ 0.001,
  the deployed inference settings), confusion, misses, false detections and the confidence distribution.
* **Layer B, the inspection decision:** the recipe rules applied to ground truth vs to the pipeline's detections.
  It reports complete arrangements accepted, missing / duplicate cases caught, images with a wrong packet
  classification, false PASS, false FAIL and UNCERTAIN. It also reports **defects identified correctly**, where the
  pipeline names exactly the true missing / duplicated packets. A detector that sees nothing also "fails" every
  missing case, so a FAIL for the wrong reason is not evidence.
* **Held-out scope:** a dataset-version evaluation can be limited to the **test** split. The trainer used val to pick
  the checkpoint, so val+test results carry a warning.
* Reports written before rules v2 (VALIDATED / FAILED / BLOCKED) are kept unchanged and shown as such. Re-run an
  evaluation to apply the current rules.

## Inspection cycles, existence vs identity, inspection cases

**Cycle placement** (Products → packet type → *Cycle placement*; a recipe packet may override it):
- `visible` packets stay in view until the next cycle. They are counted once their track is locked, and kept while
  briefly occluded.
- `hidden_after_placement` packets are placed inside the product, then leave the view. They are counted once the
  placement is confirmed: at least `min_frames` observations at detector confidence ≥ `min_conf` (defaults in
  `platform_config.yaml` `cycle`). After that they stay recorded for the cycle and are never counted twice.
  - A placement that was seen but not confirmed is **UNVERIFIABLE**, so the verdict is UNCERTAIN, never PASS.
  - A single still image cannot confirm such a placement.

The live verdict comes from the platform's `services/cycle_state.py` (`CycleState`). It is fed from POC2's tracker
after every frame and keyed by the engine's cycle id, so nothing carries into the next cycle:
- **Reset:** NEXT CYCLE or START; optionally `cycle.auto_next_after_finish_s` (an empty scene after FINISH).
- **Counting:** the largest set of placed tracks of a class that were seen together. A packet re-acquired as a new
  track counts once.
- **POC2 rules as platform mappings:** POC2's class-name rules are mapped per pipeline instance. Hidden packets join
  `p6.classes` through a config override; classes aliased to POC2's P2/P3 classes join its P2/P3 confirmation. POC2
  files are unchanged.

**Existence vs identity** (`fusion` in `platform_config.yaml`):
- The detector's confidence is the **existence** score.
- An identity specialist (P2/P3) decides only the class. Its fused confidence is kept as `identity_conf` and never
  makes a weak detection an object.
- Live: the fused confidence replaces the detection's confidence only when the detector's own confidence is
  ≥ `min_existence_for_identity_lift`.
- `existence_score: fused` restores POC2's behaviour. Models run by POC2's own 12-class detector keep POC2's
  behaviour unchanged.

**Inspection cases** (evaluation Layer B; Datasets → *Inspection case…*). PASS / FAIL decisions are judged only on:
- images labelled `scenario` = complete / missing / duplicate;
- unlabelled images in which every recipe packet is annotated;
- image **cycles** (images sharing `inspection_cycle`; per class the maximum over the cycle);
- held-out recorded cycles (live engine).

Partial images are not inspection cycles. They still count in the detector metrics (Layer A) and in the **image-level rule check**: the recipe rules on every image with a recipe, ground truth from its annotations. That check is reported separately (agreement, false PASS / FAIL) and never decides a cycle-level gate. Labels never replace annotations: a contradicting label is reported and
excluded. A scenario with no case is shown as insufficient evidence. Verdicts blocked by an unavailable or failing
specialist are counted as BLOCKED (technical), not as model failures, and are excluded from verdict accuracy.

## Inspection engines: proven POC2 pipeline and platform-trained models

The inspection page has an **Inspection engine** selector. An engine is always chosen explicitly; the platform
never falls back from one to the other.

| Engine | What runs | Status shown |
|---|---|---|
| **Proven POC2 Pipeline (demonstration)** | POC2's own code from `try-packet/packet_vision`: its `Detector` (YOLOv8n V2, `models/yolo_v2/best.pt`), its P2/P3 MobileNetV3 ONNX specialist and fusion (`models/p2_p3_specialist_v2/model.onnx`), its ByteTrack tracking, temporal confirmation and cycle engine. Paths come from POC2's `config.yaml` and are verified by md5. | Always **DEMONSTRATION**. Nothing is registered, approved or deployed. |
| **Platform-Trained Candidate** | A model from the platform registry: the deployed one by default, any other only when selected. Runs through the platform's inference and inspection logic. | Model status (candidate / approved / deployed) and its last evaluation. A non-deployed model is labelled DEMONSTRATION. |

**Class mapping is catalog data.** Each packet type can declare which engine class is the same physical packet
(`engine_classes`, Products → packet type → *Engine classes*). The following are compatibility errors, and the
inspection is refused rather than given a misleading PASS:
- a recipe packet with no mapping;
- a mapping to a class the engine does not have;
- two recipe packets mapped to one engine class.

**Products → Import POC2 products…** reads POC2's own product table (`packet_vision/products.py`), so the platform
never re-types it:
- an existing product keeps its packet types and gets the POC2 mappings by packet number;
- a missing product is created with a recipe **submitted for verification**, never ACTIVE;
- packets in POC2's hidden-packet rule (`p6.classes`) become *hidden after placement*.

The import is idempotent and records a reason.

**Evidence rules apply to both engines.** Platform verdicts count a packet on the detector's existence confidence. A
specialist's identity confidence alone never makes a packet present: in live mode such a track stays UNCERTAIN.
POC2's own detections, fusion, tracking and cycle result are unchanged; the real-data smoke test checks that its
engine result matches POC2 standalone on every readable recorded cycle.

### Setting up the three POC2 variants (technical staff, once)

1. Products & Recipes → **Technical view** → **Import POC2 products…** → enter a reason → **Import**. Both options
   are ticked by default:
   - *Also bring in the annotated images*;
   - *Also assign the proven POC2 pipeline*.
2. The report shows the products and their recipes. For each product it also shows new images, images already
   present (unchanged), refused images with reasons, boxes and train / val counts.
3. Each product's **Inspection setup** card shows *Configuration valid · Compatible model · Ready for inspection*.
   **Model Assignment → Assign…** changes the assignment later. It is validated before it is saved, and only that
   product variant changes.

### Product data import (`engines.import_poc2_dataset`)

**Source:** `try-packet/Packet _ Dataset/yolo_dataset_v2`. This is the annotated detector dataset POC2's production
detector was trained on: 1380 images with their label files, `data.yaml` (12 classes), `v2_manifest.csv` and
`split_manifest.json`. The source is only read, never written.

**How each image is imported:**
- The image goes to its product (manifest `product` → the catalog product with that code). The 131 background images
  are imported as reviewed negatives with no product.
- Each box keeps its coordinates exactly (back-conversion error < 2e-6). Its POC2 class is translated to the product's
  own packet class through the catalog mapping (`engine_classes.poc2`), and the original POC2 classes are recorded.
- The POC2 split and capture group are kept. The split source is recorded: group-aware, no test split, and val was
  used for POC2's checkpoint selection.

**Provenance** (`meta.provenance`) records the source file, label file, SHA-1, source type, video/frame and the
import reason. The import is also written to the audit log.

**Idempotency:** images are matched by SHA-1. An image already in the dataset is never changed, and its annotation is
never overwritten. If it is tagged with another product, it is reported as a conflict.

**Refusals:** missing files, invalid label lines, unmapped classes and inconsistent splits refuse the image, and each
refusal is listed in the report. Nothing is guessed.

**Running it:** the API is `POST /api/engines/poc2/import-data {reason, dry_run}`, a background task. Imported images
are normal dataset images: browsing, annotation, readiness, splitting, versions, training preflight and evaluation all
apply to them.

**Not imported:**
- `yolo_dataset` (v1, superseded by v2);
- `yolo_dataset_v2_candidate`;
- `hard_examples_v2`, already inside v2 as `source_type=hard_example`;
- the specialist crop sets `verifier_p2p3*`;
- `identity_reference`, `prelabel`, `_backups`.

**Product context:** one shared product/variant context (stable ids, `vp.context`) runs through the pages:
- Products, Datasets, Live Inspection and Evaluation (recipe scope) set and follow it;
- Annotation shows the open image's product and source;
- Models shows a *Fits ‹product›* column (compatibility with that product's packets);
- Training shows the product's data in the dataset.

Live Inspection has **no** engine, model or recipe choice. Its *Advanced details* panel is read-only diagnostics,
plus the still-image check and an explicit backend camera.

## Operator live inspection

Steps for the operator (Live Inspection page):

1. **Product**: choose the product. The line below it says *Inspection configuration ready*, or why it is blocked.
2. **Input**: *Live camera* (choose the camera when there are several) or *Test video* (a recorded video or a file).
3. **Start**. The status shows Connecting → Camera Ready → Inspecting, and the live picture shows the engine's boxes.
4. The result appears by itself as **PASS**, **FAIL** or **UNCERTAIN**, with a short reason. **Finish** ends the
   inspection early and judges what was seen.
5. **Next inspection** clears the result and starts the next cycle. **Stop** releases the camera.

**Configuration resolution.** The operator never chooses a model, recipe or detector. `InspectionService.resolve`
picks the configuration:

1. the variant's **assigned** inspection configuration, if it has one;
2. otherwise the **production default**, which is the deployed approved model with the ACTIVE recipe.

There is no silent fallback. An assignment that no longer validates **blocks** the inspection; it is never replaced
by the default. Rules for assignments:

- A platform model can be assigned only when APPROVED. Candidates remain a technical option: an explicit API
  selection, used for evaluation and scripts and never offered on the operator page. Such runs are recorded as
  `[override configuration]`.
- Every record names its engine, model, md5, recipe revision and configuration source, for example
  `live DEMO [poc2] [assigned configuration]`.

**Advanced details** (collapsed) holds read-only technical information and two tools:

- configuration source, engine, model, md5, recipe, specialist and class mapping;
- live statistics;
- the still-image check;
- an explicit backend (OpenCV) camera, used only when chosen.

**Live mode and CPU load:** live mode is real time. The AI takes the newest frame, so under CPU load it sees fewer
frames, and a short-lived event (for example a duplicate packet) can go unconfirmed. Advanced details shows the AI
frame rate. The recorded-cycle checks (every 3rd frame) are independent of load.

**Camera / video transport: WebRTC** (`vision_platform/web/rtc.py`, the POC2 station's aiortc pattern):

- **Camera:** browser `getUserMedia` → `RTCPeerConnection` → aiortc. `CameraTrack.recv` keeps the newest frame only
  and calls `LiveSession.process_av_frame`, which runs the POC2 `LiveInspector`. The AI worker takes the newest frame
  and the overlays come from its latest result, so the video never waits for inference. The annotated frame is
  returned on the same connection.
- **Test video:** the backend reads the file at its native frame rate (the path verified identical to POC2), and its
  annotated frames are sent to a receive-only peer.
- **Verdicts:** come from `/api/live/state` polling, separately from the video.
- **One camera session at a time.** A stale connection is replaced; a live one in another window is refused unless
  the operator takes it over.
- **Release:** the camera is released on Stop, page exit (keepalive close), connection failure, a disconnect lasting
  more than 8 s, a camera delivering no frames for 10 s, a product change, and when the session closes.
- **Watchdog:** a displayed-frame watchdog (as in POC2) shows *No signal* instead of a frozen picture.
- **Dependencies:** `aiortc==1.15.0` and `av==17.1.0`, already in `try-packet/requirements.txt`.
- **Offline:** no STUN or internet is needed (`iceServers: []`). aioice skips 127.0.0.1, so the PC needs one network
  adapter with an IP address.
- **URL:** browsers allow cameras only on `http://127.0.0.1` / `localhost`.

## Product / variant ownership

Every piece of data belongs to one product variant, and the rules are enforced in the services, not by page filters.
Storage is JSON files (no SQL), so referential integrity is checked on every write and refused with a reason.

```
Product
  -> Variant
       class configuration   = classes of its own recipe revisions + classes declared for it (class_config)
       dataset               = images it OWNS (meta product_id + variant_id) + images explicitly SHARED with it
         annotations         only classes of the variant's class configuration
         split revisions     datasets/main/splits/<product>__<variant>/split_NNNN.json
       dataset versions      scope + class_map + split_revision recorded; legacy versions: scope derived from images
       training jobs         dataset version, dataset_scope, class_map, split_revision, settings, artifacts
       evaluations           model + md5, dataset version, dataset_scope + split revision, gates
       inspection            resolved configuration (assignment or production default), recorded per result
```

**What the services refuse**
- An image owner that doesn't exist.
- Moving an image to a variant whose classes don't cover its boxes.
- Changing the owner of an image that is in a frozen version.
- Saving a box or label of a class outside the image's variant.
- Sharing an image whose boxes the target variant doesn't know.
- Readiness, split or version without a product variant, once two or more variants have data.
- A split plan containing another variant's image, checked again at apply time.
- Training a dataset version that mixes products.
- Evaluating a model whose class map doesn't cover the evaluated product's classes, or a version that mixes products.
  Both are recorded as NOT_EVALUATED with the reason.

**Sharing** is explicit and reasoned (`POST /api/datasets/images/share`). It is never inferred from file names or
class names. The POC2 background negatives (manifest product empty) are shared with each imported POC2 product by the
import, with the reason recorded. An identical file uploaded for a second product is reported as `owned_elsewhere`.

**Splitting** moves only the variant's own images; shared images keep their split. Recording groups and
near-duplicates are kept on one side, and the preview reports the leakage it would have (groups and near-identical
pairs across splits). Re-splitting creates a new split revision. Frozen versions keep their own snapshot.

**Status per variant** (`GET /api/products/<p>/variants/<v>/progress`, shown next to the product selector) is derived
from stored records:
- Needs data
- Annotation in progress
- Ready to split
- Ready to train
- Training completed
- Evaluation passed / failed / insufficient evidence
- Ready for inspection / Configuration unavailable

**Deletion** always runs as preview, then explicit confirmation, then deletion:
- Preview: `GET .../delete-preview`.
- Execute: `DELETE /api/products/<p>` or `DELETE /api/products/<p>/variants/<v>`, with a reason. Dependents (frozen
  versions with its images, models trained on them, an ACTIVE recipe) need `confirm_dependents`.
- What is removed: only what the variant or product exclusively owns. That means its images (file, metadata,
  annotation history, labels, thumbnails), recorded cycles, split revisions, readiness reports, recipes (archived),
  requirement sets, inspection assignment and class configuration. These files are **moved** to
  `workspace/deleted/<stamp>_<product>[_<variant>]/` with a `manifest.json`, and the moves are rolled back if any
  step fails.
- What is kept: images owned by other products (only the share ends), global classes and packet types, model weights,
  dataset versions, training jobs, evaluation reports, inspection records and the audit log.

## Configuration-driven inspection (no product-specific code)

**Packets come from the recipe.** The expected packets, their quantities and whether each is required all come from
the product variant's recipe rows. A row marked not required (`"required": false`) is an *optional* packet:
- it may be absent (never MISSING);
- more than its quantity is still a DUPLICATE.

The revision records its optional packets in `rules.optional`. One rule function (`services.rules.evaluate_counts`)
applies this in image, live, cycle and evaluation mode.

**Hidden after placement** is a per-packet-type setting (`placement`). The live engine's hidden-packet rule (whose
config key in the legacy engine is named `p6`) receives exactly the classes configured as hidden for the product,
via `live_engine.hidden_rule_overrides`. It gets none of the engine's own defaults, and an empty list when the
product has none.

**Literal scan.** `tests/test_cleanup_config.py` scans the generic services for packet or product literals. The
allow-list, each entry with its reason:
- the engine config key;
- the POC2 adapter reading POC2's own config;
- the P2/P3 output labels of the preserved ONNX specialist.

**Legacy importer.** `bootstrap.py` derives POC2's folder layout and packet names from POC2's own product table.

## Data cleanup by provenance (`services/purge.py`)

`GET /api/cleanup/inventory` lists candidates using only what was recorded about their origin:
- products created by the POC2 product import (description plus the audit entry at that import);
- images with `source: poc2_import`;
- packet types and classes the import created;
- empty products of unknown origin, marked **ambiguous**;
- import configuration on kept products.

The cleanup itself runs in two steps:
- `POST /api/cleanup/plan {groups}` previews what will be removed.
- `POST /api/cleanup/apply {plan_id, reason, confirm_dependents}` removes it. Products go through
  `services.deletion`, and files are moved to `workspace/deleted/`. A `cleanup_report_*.json` records the counts
  before and after, and the integrity check.

`GET /api/cleanup/integrity` must report no issues. It checks for:
- annotations without an image;
- missing image files;
- owners or shares pointing to missing variants;
- recipes using missing classes or packet types;
- assignments pointing to missing revisions;
- products without variants;
- split revisions of missing variants.

Frozen dataset versions that lost images are reported as history; their files are never rewritten.

## Review workflow: boxes, tags and inspection cases are separate

Datasets → Images has two independent filters.

**Review** is about object annotation:
- **Boxes need work** lists only real annotation defects: unannotated images, invalid boxes, a box with the wrong
  class, a negative with tags, and unknown tags.
- **Tags list a packet without a box** lists images whose packet tags name a packet that has no box. For each one:
  - if the packet is visible, open the image and add just that box (the other boxes stay; saving creates a new
    revision and keeps the history);
  - if it is not in the image, use **Make tags match boxes…**, which changes metadata only.

Packets configured *hidden after placement* are never listed as missing a box.

**Inspection case** is about the decision layer:
- Labels: complete, missing, duplicate, partial, undetermined; optional cycle grouping (Inspection case…).
- Labels never touch the boxes, and detector evaluation never needs them.
- For a hidden-after-placement packet, its absence is never read as "placed": only a `complete` / `duplicate` label
  or recorded-cycle evidence says it was placed.

Frozen dataset versions keep the annotation revision they were frozen with. A corrected box takes effect in the
next dataset version.

## Lifecycle rules (enforced in the services)

| Object | Rule |
|---|---|
| Recipe revision | DRAFT → PENDING VERIFICATION → VERIFIED → ACTIVE. Verification needs a **passing** recipe evaluation (PASS, or PASS WITH WARNINGS), meaning every mandatory gate is met *and* the held-out evidence is complete. Production keeps the ACTIVE revision until a replacement is released. |
| Evidence (risk-based) | Every recipe class needs held-out ground-truth boxes: at least 10, and at least 20 for classes with observed confusion (P2/P3). The recipe also needs at least one held-out complete case (PASS path), one missing-packet case and one duplicate-packet case, from images or recorded cycles. Anything missing makes the status **INSUFFICIENT EVIDENCE**, never success. |
| Held-out | Evaluations exclude images the model trained on (SHA-1), images from the same recording group as a training image, and near-duplicates (dHash ≤ 4). Recorded cycles whose frames were trained on are reported as *training* and are never counted as evidence. |
| Splits | The planner groups videos, time-gap bursts and explicit recording sessions before splitting. Import batches are stored as provenance but never act as sessions. File names and timestamps can conservatively group possible bursts; they do not prove that different bursts are independent. Production test readiness requires explicit session provenance for still photos; unverified evidence is surfaced for correction or recollection. |
| Detector model | Training registers a candidate. Approval needs a passing full-pipeline dataset-version evaluation plus a reason; a PASS WITH WARNINGS needs an explicit acknowledgement of its warnings (recorded). A model trained under another class taxonomy gets a recorded, reasoned **output-class mapping** (candidates only; weights unchanged). Only approved models deploy, and a model is deployed only if it supports every class used by active recipes. Rollback is available. |
| P2/P3 specialist | The POC2 ONNX is the BASELINE (copy kept; always recoverable). A new ONNX is a candidate until a full-pipeline evaluation **run with it** passes and it is approved. Use and roll back are recorded. |
| Inspection verdict | PASS, FAIL, or **UNCERTAIN (never PASS)**. UNCERTAIN means detections just below the recipe confidence, a tentative live track of a short packet, or an unavailable component such as the specialist for a P2/P3 recipe. |
| Decisions | Every approve, reject, deploy, rollback, verify, release and appearance decision records the Windows user, timestamp, version and reason. They are also written to `audit/audit_log.jsonl`. |

## Inspection modes (one rule set)

* **Image:** YOLO → specialist + fusion → recipe rules (any classes, any quantity).
* **Live / test video:** the POC2 engine with the recipe's classes and quantities. The count for a class is the
  largest set of its confirmed tracks that were pairwise seen together, clearly separated, for at least 5 AI
  frames. That is POC2's own duplicate evidence, generalised: for quantity 1 it is exactly POC2's DUPLICATE rule. A
  packet that leaves and returns is not double-counted.
* A recipe whose classes the deployed model cannot detect is **blocked**: configuration alone never creates model
  capability.

## Reports, benchmark, backup

```
python -m vision_platform.reports evidence            # per-recipe evidence gaps   -> workspace/reports/
python -m vision_platform.reports p2p3 --eval ID      # P2/P3 detector vs specialist vs pipeline
python -m vision_platform.benchmark --camera 0 --with-training   # on the target PC -> workspace/benchmarks/
python -m vision_platform.backup create --dest E:\backups
python -m vision_platform.backup verify E:\backups\backup_<ts>.zip
python -m vision_platform.backup restore E:\backups\backup_<ts>.zip C:\vision\workspace_restored
python -m vision_platform.backup health
```

**Restore procedure:**
1. Close the application.
2. Restore into a **new, empty** folder. The command verifies every SHA-256 and refuses to overwrite.
3. Run `health` on the restored folder (with `POC_PLATFORM_WORKSPACE` pointing at it).
4. Point `workspace:` in `platform_config.yaml` (or `POC_PLATFORM_WORKSPACE`) at the restored folder.

The old workspace is never overwritten. A backup contains catalog, recipe revisions, dataset images, annotations
and history, versions, videos, all detector and specialist versions, the deployment registry, evaluations, reports,
CSV records and the audit log. Thumbnails and training-job scratch data are excluded because they can be
regenerated. The Dashboard has a **Backup…** button and lists storage-health problems.

## Tests

```
python -m pytest -m "not slow"                  # 169 fast tests incl. tests/test_generic_platform.py (new products,
                                                #   classification task, scripted adapters - SIMULATED data) (~1.5 min)
python -m pytest tests/test_operator.py         # operator configuration resolution, assignment, WebRTC signalling
python -m pytest tests/test_product_data.py     # product data import: exact boxes, mapping, idempotency, workflows
python -m pytest tests/test_ownership.py        # variant ownership, scoped annotation / split / version, deletion
python -m pytest tests/test_cleanup_config.py   # configured hidden / optional packets, literal scan, cleanup
python -m pytest tests/test_dynamic_workflow.py  # requirement sets, targets, class remap, preflight, diagnosis,
                                                #   comparison + lineage on several SIMULATED products
python -m pytest tests/test_generic_real.py -m slow -s   # real artifacts: generic ONNX adapter = POC2 loader, 3.6 kW
                                                #   through the generic pipeline, real YOLO-cls CPU training (~1 min)
python -m pytest tests/test_web_e2e.py -s       # 8 real-data web workflows A-E in headless Edge (~8 min)
python -m pytest tests/test_e2e_real.py -s      # 13 real-data service tests (~10 min): POC2 model, specialist, videos
cd ..\try-packet && python tests\test_logic.py   # POC2's own suites (unchanged), see the final report
```

`test_web_e2e.py` drives the real UI in the installed Microsoft Edge (headless, via the DevTools protocol - no
Selenium / internet needed): annotation with real mouse drags, file uploads, training start / refresh / cancel,
approve / deploy / rollback, image and recorded-video inspection, corrupt-artifact recovery, backend-offline state.

`test_e2e_real.py` part 1 uses the **default** criteria and asserts the honest status. Part 2 (`test_m*`) uses an
explicitly labelled MECHANISM configuration with relaxed thresholds and no duplicate-case requirement, only to
exercise approve / deploy / release / live / training / rollback with real artifacts.

## Current status (measured; see workspace reports)

* **POC2 model, default criteria: FAILED.** Full pipeline on 297 held-out images plus 2 held-out recorded cycles:
  - P1_54_10KW recall 0.81;
  - P1_36KW precision 0.896;
  - P2_36_54KW precision 0.849;
  - P3_36_54KW recall 0.860.

  The specialist clearly helps: P3_36_54KW recall rises from 0.649 (detector only) to 0.860, P2_36_54KW precision
  from 0.714 to 0.849, and P3 read as P2 drops from 21 to 0. The remaining P2/P3 errors originate from YOLO (missed
  boxes, classes outside P2/P3) or from the product gate, **not** from the specialist or the fusion. So no specialist
  or fusion change is supported by the evidence.
* **Recipes:** all three are BLOCKED by missing evidence. No duplicate-packet case exists in any data. 10 kW has no
  held-out P6 box and no held-out complete case. 3.6 kW has 9 of the 10 required held-out P6 boxes.
* **POC2 regression:** all 8 recorded cycles match POC2's documented outcomes. 5.4kw_test03 (held out) still FAILs
  because YOLO reads P1 as P2. The specialist cannot fix confusion outside the P2/P3 pair.
* **Benchmark (i5-13400, CPU):** live 21.7 AI fps (18.7 fps while training); image p95 60 ms; FINISH 0.2 ms.
  The C930e webcam delivers only 16.6 fps at 640×480 with default settings. Physical-packet validation is **pending**.

## Required data collection (blocks validation)

1. Held-out **duplicate-packet** fault tests for every product (photos and/or recorded cycles).
2. **10 kW:** at least one held-out complete packing cycle (video), plus at least 10 held-out P6 boxes.
3. **3.6 kW:** at least 1 more held-out P6 box.
4. More P1 data (P1_54_10KW recall) and hard P2/P3_36_54KW examples, to train a candidate.
5. Production camera configured to the POC2 protocol (848×478, ~30 fps), and live validation with physical packets.
