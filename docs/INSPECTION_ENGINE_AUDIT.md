# Inspection engine audit and v2 implementation (3.6 kW P1–P6)

Date: 2026-10-31. Scope: the packet-inspection path of the existing dynamic platform (`POC_Platform`).
Status: **inspection engine v2 implemented, tested, wired into the platform, switched OFF by default**
(`platform_config.yaml inspection_engine.variants: {}`). 3.6 kW still runs the legacy engine with the approved
`model_v009_f9231d` until the new six-class model is registered, deployed and replay-validated.

## 1. Existing platform (audited)

| Area | Where | Notes |
|---|---|---|
| Frontend | `vision_platform/web/templates/*.html` + `web/static/js/*.js` (ES modules, no build step), `static/css` | Jinja shells; each page script loads its data from `/api`. No Node toolchain in the repo. |
| Backend | Flask app `vision_platform/web/__init__.py` (blueprints `api_*`), services in `vision_platform/services/`, `core.Platform` wires them | Single local station; `run_platform.py` / `run_web.py`. |
| Products / recipes | `services/catalog.py`, `workspace/catalog/products/*.json`, `catalog/recipes/<pid>/<vid>/rev_*.json` | Recipe = packets (class names, slots, quantities) + rules (`min_confidence`, `fail_on_unexpected`, `auto_finish_s`). |
| Camera | Browser camera over WebRTC (`web/rtc.py`), backend camera / video file (`services/inspection.open_source`), ownership in `web/live.py LiveHub` | Reused unchanged by v2. |
| Model loading | `services/models.py` registry, `services/inference.py ModelCache` (+ adapters) | Models loaded once per id; reused by v2. |
| Packet detection / classification | `pipeline_adapter.PlatformDetector`, POC2 engine `../try-packet/packet_vision` (detector, `p2p3_specialist`), `specialists.py`, `services/verification.py` (identity classifier) | Legacy. |
| Tracking / temporal confirmation | POC2 `packet_vision.pipeline` (ByteTrack) + platform `services/cycle_state.CycleState` (placement, hidden-after-placement, hand presentation) | Legacy, two layers. |
| Cycle / counting | POC2 `packet_vision.cycle` state machine **and** `cycle_state.CycleState` **and** `live_engine._attach_cycle_state` | Duplicated. |
| PASS / FAIL | `rules.evaluate_counts`, `rules.evaluate_label`, `cycle_state.image_verdict`, `cycle_state.cycle_verdict`, `cycle_state.reviewed_verdict`, `live_engine.recipe_verdict`, `engines.map_verdict` (POC2 class space) | 5+ implementations. |
| Database | **No SQL database / migrations**: file workspace (`storage.py` JSON, append-only audit, daily CSV) | v2 uses the same workspace (no second database). |
| Live UI | `templates/inspection.html` + `static/js/inspection.js`, state polled from `/api/live/state` every 500 ms | Real-time mechanism = polling (no WebSocket in the platform). |
| History / reports | `services/cycle_log.py` (daily cycle CSV), `packet_vision.inspection_log`, `/api/records*`, `reports.py` (evidence reports) | v2 adds its own cycle store + CSV/XLSX export. |
| Auth | None (local station; `storage.current_user()` = OS user); audit log `ws.audit` | v2 reset: optional supervisor PIN + mandatory reason + audit entry. |

## 2. Duplicate / obsolete logic and its real dependencies

Import tracing (not file names) shows the legacy cycle / verdict code is **not only live inspection**:

| Module | Used by (besides live) |
|---|---|
| `services/rules.py` | evaluation (model qualification), datasets readiness, impact, cycles service, reports, ~12 test files |
| `services/live_engine.py` | `services/evaluation.py` (recorded-cycle replay for model approval), `services/cycles.py`, benchmark, `tools/replay_cycles.py`, `tools/compare_detectors.py`, `tools/replay_video_pipelines.py`, ~11 test files |
| `services/cycle_state.py` | evaluation, catalog (placement rules), tools, ~13 test files |
| `pipeline_adapter.py`, `engines.py`, `packet_vision` | evaluation, bootstrap, models GUI, specialists, benchmark |

**Conclusion:** deleting them now would break model evaluation / approval and the production live inspection of
3.6 kW (which must not change before the new model is validated). Removal is therefore staged (section 5).

## 3. What v2 reuses

Product / recipe resolution (`InspectionService.task_status`), model registry + `ModelCache`, camera ownership +
WebRTC transport + backend sources (`LiveHub`, `rtc.py`, `open_source`), `/api/live/open|source|start|finish|next|
close|state`, page layout + design tokens, workspace storage, audit log, existing error-to-HTTP mapping.

## 4. Inspection engine v2 (new, `vision_platform/inspection_engine/`)

| Responsibility | Module | Key rule |
|---|---|---|
| CameraService | reused `LiveHub` / `rtc.py` / `open_source` | one camera owner |
| ModelLoader | `detection.ModelLoader` | variant's configured model, loaded once; NOT ready unless the model's class names contain every recipe identity (mapping by name, never by index) |
| DetectionService | `detection.DetectionService` | all packets per frame, no ROI, configurable floor |
| TrackingService | `tracking.py` | time-based occlusion, class-agnostic association, a confirmed track never absorbs another class; track id ≠ physical identity |
| PacketIdentityService | `identity.py` | confirmed only from accepted votes (min votes + share); conflicts recorded |
| RecognitionRouter | `router.py` | P1/P4/P5/P6 may vote in the hand; P2/P3 vote only stable above the inverter; P2/P3 classifier `disabled / advisory / authoritative` (config); OpenCV advisory only; no red ring ≠ P2 |
| TemporalConfirmation + TransferEventProcessor | `identity.py` + `transfer.py` | states DETECTED → … → STABLE_ABOVE_INVERTER → TRANSFER_CONFIRMED → COUNTED, UNKNOWN, REJECTED; stability from measured detector jitter; one event per physical packet (re-association after occlusion) |
| CycleManager | `cycle.py` | any order; count once; duplicates / unexpected / unknown kept; box states + next-cycle gate |
| ValidationEngine | `validation.py` | PASS only from confirmed transfers + recipe; reasons recorded |
| InspectionController | `engine.py` (+ `live_session.py` adapter) | start / stop / finish / auto-complete / box cleared / next / reset (authorized) / restart recovery |
| ReportService + store | `store.py` | workspace JSON + JSONL events; CSV / XLSX daily, range, product |
| API | `web/api_engine.py` + existing `/api/live/*` | 409 with the reason for every refused action |
| UI | `templates/inspection.html` card + `static/js/engine_v2.js` | six indicators, cycle / box state, warnings, real controls, exports, today's history |

Event contract: `inspection.started|stopped`, `cycle.started|updated|completed|pass|fail|reset`, `packet.detected|
identity_confirmed|transfer_confirmed|duplicate_detected|unexpected|unknown|unknown_resolved|rejected`, `box.present|
empty`, `inspection.ready_for_next_cycle`. Every event: `event_id`, `seq`, `cycle_id`, engine time, wall time.
Counts come only from the engine's cycle state; a re-delivered event id is ignored by the store (also after restart).

## 5. Staged removal plan (old packet-specific logic)

1. **Now** – v2 available per variant, legacy default. Nothing deleted (production 3.6 kW on legacy).
2. **New model ready** – register / approve / deploy it (existing workflow), calibrate (section 7), switch
   `3_6kw/standard` to v2, run a supervised live trial.
3. **Migrate evaluation** – replace `live_engine.run_video_cycle` in `services/evaluation.py`, `services/cycles.py`,
   `tools/replay_cycles.py` with `InspectionEngine` replays (tools/replay_engine_v2.py is the template).
4. **Delete when no variant uses legacy live** – `services/inspection.LiveSession`, `live_engine.build_pipeline /
   recipe_verdict / hidden_rule_overrides / _attach_cycle_state / max_covisible_set`, `cycle_state.CycleState /
   cycle_verdict / reviewed_verdict / identity_decision`, POC2 live path in `engines.py` + `pipeline_adapter`
   specialist aliasing, `packet_vision` live dependency, and their tests. Keep `rules.evaluate_counts` /
   `image_verdict` while still-image evaluation uses them.

## 6. Risks / limitations

* Camera-only placement: a packet held perfectly still in the hand above the box for `stable_s` would count as placed;
  a packet covered within `stable_s` of placement becomes UNKNOWN (cycle FAILS rather than guessing). Calibrate on
  real cycles; a placement region narrows the first risk.
* Box removal cannot be seen reliably (packets are hidden under the inverter) → operator confirmation fallback ON.
* Stability thresholds: the jitter measurement with the current `model_v009` on the new production video is invalid
  (it boxes foam / inverter regions as P5 / P2) – re-measure with the new model.
* No authentication in the platform; reset uses an optional PIN + reason + audit.
* JS was not executed by a browser test here (no Node in the repo); the page must be checked once on the station.

## 7. Model integration steps (when the Kaggle model is ready)

1. Unzip `3.6KW_MODEL_ARTIFACTS.zip`; verify `model_card.json` sha256 against `models/best.pt`.
2. Register `best.pt` through the platform's model import (Models page / API) for product 3.6 kW, **imgsz from
   model_card.json (960)**, classes P1_3.6kw … P6_3.6kw (0…5). Evaluate + approve with the existing workflow, deploy
   to `3_6kw/standard` (the old `model_v009` stays registered for rollback).
3. Measure still-packet jitter with the new model:
   `python tools/measure_box_jitter.py --weights <best.pt> --imgsz 960 --video ../kw_test_videos/test-1.mp4
   --interval 4.6 7.6 --interval 44.3 48.4 --out workspace/reports/box_jitter_new.json` → copy `overall.shift_frac_p95`
   / `size_frac_p95` into `inspection_engine.placement.measured_jitter`.
4. Replay both production videos: `python tools/replay_engine_v2.py --weights <best.pt> --imgsz 960 --video
   ../kw_test_videos/test-1.mp4 --required P1_3.6kw P2_3.6kw P3_3.6kw P4_3.6kw P5_3.6kw P6_3.6kw --out ...` (and
   test-2) → each complete cycle must PASS; adjust `stable_s` / `unresolved_after_s` only from these replays.
5. Set `inspection_engine.variants: {"3_6kw/standard": v2}`, restart the platform, run a supervised live trial.

Files to supply: `models/best.pt`, `model_card.json` (classes, imgsz, sha256), `reports/*` (validation / test
evaluation, results.csv). Optional later: a P2/P3 classifier checkpoint once it is independently validated.
