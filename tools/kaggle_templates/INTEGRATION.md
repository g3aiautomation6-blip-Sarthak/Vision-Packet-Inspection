# Integrating the trained models into the live inspection platform

Nothing in this package deploys anything. A model reaches the station only through the platform's own
qualification and an operator's approval; the production model stays active until then (rollback = keep it).

## 1. Import (Kaggle `outputs.zip`)
| artefact | where | what the platform does |
|---|---|---|
| `detector/best.pt` + `training_images.json` + `platform_package.json` | Models → Import | registers a candidate detector; its training images are excluded from held-out evaluation; an EXPERIMENTAL package marks the model experimental |
| `classifier/model.onnx` + `config.json` + `platform_package.json` | `POST /api/specialists/import` with `product_id`, `variant_id` | registered as the product's identity-classifier candidate (never deployed by importing) |
| `evaluation/` | keep with the import | the Kaggle comparison; the platform repeats it on its own data |
| a YOLO11s / YOLO11n (`--model yolo11n.pt`) `detector/best.pt` + the two JSON files | Models → Import | registered as a candidate like any detector; its architecture is read from the network and recorded. To train YOLO11n / YOLO11s on this PC instead, choose it under Training → Augment & Train → **Model to train**; compare with `tools/compare_detectors.py --imgsz 640 1024` |

## 2. Platform checks before any approval (in this order)
1. Products & Recipes → Identity verification → **Calibrate** the classifier on the VALIDATION split (class thresholds
   at >= 95 % precision, margin 0.15 - the same rule as `config.json` → `reject`).
2. Model Check: candidate vs production on the same held-out images (per-class recall must not drop for the classes
   listed under `must_not_regress` in `qualification_criteria.yaml`).
3. `python tools/eval_identity.py` (detector-only vs detector + classifier on photos and the recorded videos).
4. `python tools/replay_cycles.py` on recorded station cycles: false OK must be 0, false NG within the criterion.
5. Live session at the station camera with the candidate in shadow mode (no result written as production).
Only when 1-5 pass and the test was independent may the candidate be approved; otherwise keep production and use the
evaluation's error list for the next data round.

## 3. How the live cycle uses the models (already implemented - `services/cycle_state.py`, `services/verification.py`)
* Every frame: the detector localises packets; each detection is cropped exactly as in training (box + `pad`,
  letterbox) and classified.
* Identity: VERIFIED / CORRECTED only when the classifier passes its class threshold and the top-1 / top-2 margin;
  otherwise UNCERTAIN. An experimental classifier never relabels. Over the last frames of a track, a second class
  with >= 30 % of the votes makes the identity ambiguous → the packet is not accepted.
* Placement: a packet counts once it was VERIFIED while visible in the hand and then disappeared into the box zone;
  the verified event is remembered (hidden_after_placement) - a placed packet that is no longer visible is never
  reported missing. Co-visible duplicates and repeated frames of one track are counted once.
* Each expected packet of the ACTIVE recipe is tracked independently (the kW recipe rev 1 expects P1..P6 once each;
  the platform reads this from the recipe, never assumes it).
* PASS only when every required packet is VERIFIED and placed and every cycle rule passes; UNCERTAIN, ambiguous,
  missing, duplicate, timeout or box-not-cleared give NG with reason codes in `cycle_results.csv`.
