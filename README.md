# Vision Platform

Vision Platform is a local web application for packet-completeness inspection on a packing line. A camera watches an
operator place packets into a product box. The platform identifies each packet, counts it once, and reports PASS or
FAIL for the cycle. It also covers the work around inspection: datasets, annotation, training, model evaluation and
deployment, and cycle reports.

It runs on one Windows PC, offline, without a dedicated GPU.

> **Status: pilot, not yet validated for production.** Live inspection for the 3.6 kW product runs end to end and is
> correct on recorded reference videos, but real-camera cycles are not yet reliably correct. See
> [Status and known limitations](#status-and-known-limitations) before relying on a result.

## Contents

- [Features](#features)
- [How inspection works](#how-inspection-works)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the platform](#running-the-platform)
- [Typical workflow](#typical-workflow)
- [Configuration](#configuration)
- [Model files](#model-files)
- [Data and backups](#data-and-backups)
- [Testing](#testing)
- [Operations](#operations)
- [Security](#security)
- [Status and known limitations](#status-and-known-limitations)
- [Further documentation](#further-documentation)

## Features

| Area | Capabilities |
|---|---|
| **Live inspection** | Browser or backend camera, test videos, packets in any order, each counted once, automatic cycle close, box-removal gating before the next cycle |
| **Recognition** | YOLO detection, optional crop classifier for look-alike packets (auto-correction), temporal identity voting |
| **Products and recipes** | Products, variants, required packets and quantities, per-product model deployment |
| **Data** | Image, video and YOLO dataset import, browser-based annotation, readiness checks, frozen dataset versions |
| **Training** | CPU training on-site with automatic splitting and augmentation, or export of a package for external GPU training |
| **Model lifecycle** | Registry with candidate, approved and deployed states, evaluation reports, deployment history, rollback |
| **Traceability** | Per-cycle event logs, raw camera recording of each cycle, CSV and Excel exports |

## How inspection works

```
camera -> detector -> tracker -> placement + identity rules -> cycle manager -> validation -> PASS / FAIL
                                        ^
                  look-alike crop classifier (selected classes only)
```

1. **Detect and track.** Every analysed frame gives packet candidates, which are linked into tracks.
2. **Establish identity.** A track receives an identity only after enough agreeing frames. Classes configured as
   look-alikes get an identity only when placed, and a crop classifier can correct the detector's label.
3. **Confirm the transfer.** A packet counts when it lies still above the product, or when a packet with a confirmed
   identity disappears inside the box. The second case is recorded as an inferred placement.
4. **Validate the cycle.** PASS requires every required packet exactly once, with no duplicate, wrong or unresolved
   packet. Anything else is FAIL, with the reason recorded.
5. **Gate the next cycle.** A new cycle can start only after the finished box has been cleared.

## Architecture

```
Browser UI (HTML, CSS, vanilla JS)      polls /api/live/state, WebRTC video
        |
Flask REST API (vision_platform/web)    127.0.0.1 only
        |
Services (vision_platform/services)     catalog, datasets, training, evaluation, registry, inspection
        |
        +-- Inspection engine v2 (vision_platform/inspection_engine)
        |     detection -> tracking -> transfer + router + identity -> cycle -> validation -> store
        +-- Legacy live engine + POC2 pipeline (engine/poc2/packet_vision), for variants not yet migrated
        |
Model adapters (vision_platform/adapters)   OpenVINO > ONNX Runtime > PyTorch
        |
File workspace (workspace/)             JSON, CSV, images, weights; no database server
```

```
POC_Platform/
├── run_platform.py          Start the web application
├── platform_config.yaml     Main configuration
├── requirements.txt         Runtime dependencies
├── requirements-dev.txt     Test and optional desktop dependencies
├── vision_platform/
│   ├── inspection_engine/   Inspection engine v2
│   ├── services/            Business logic
│   ├── adapters/            Model framework adapters
│   ├── web/                 REST API, pages, static assets
│   └── gui/                 Legacy desktop UI
├── engine/poc2/             Bundled legacy engine and its model files
├── assets/base_weights/     Start weights for training
├── tools/                   Export, replay, calibration and data utilities
├── tests/                   Automated tests
├── docs/                    Manual and design documents
└── workspace/               Runtime data (only deployed models and the catalog are in Git)
```

## Requirements

| | Tested with |
|---|---|
| Operating system | Windows 11 Pro x64 |
| Python | 3.11 |
| Processor | Intel Core i5-13400 (10 cores) |
| GPU | Intel UHD Graphics 730 (optional; speeds up detection). No NVIDIA GPU required |
| Memory | 16 GB |
| Camera | USB webcam; 1280x720 used in live tests |
| Browser | Microsoft Edge or Google Chrome |

The platform has been tested only on this configuration.

## Installation

```powershell
cd POC_Platform
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

To run the tests, install `requirements-dev.txt` instead. Installation needs internet access; running does not.

The deployed models, base weights and product catalog are in Git; other weights and runtime data are not. On a new PC, restore those as described in
[Model files](#model-files) and [Data and backups](#data-and-backups).

## Running the platform

```powershell
python run_platform.py                 # opens http://127.0.0.1:7880
python run_platform.py --port 7900 --no-browser
```

Only one instance can run per port. Restart the server after changing Python code or `platform_config.yaml`.

## Typical workflow

1. **Products & Recipes:** create a product and variant, and set the required packets.
2. **Datasets and Annotation:** import images or videos and label every visible packet.
3. **Training:** train on-site, or export a package and register the resulting model.
4. **Model Check and Model Registry:** evaluate the candidate, approve it, and deploy it to the product.
5. **Live Inspection:** choose the product and the camera or a test video, then press Start.
6. **Each cycle:** place the packets. After the result, press **Box removed**, then **Next cycle**.
7. **Logs & Reports:** review results and export CSV or Excel.

## Configuration

Settings are in `platform_config.yaml`. The most important ones:

| Key | Purpose |
|---|---|
| `workspace` | Runtime data folder (override with the `POC_PLATFORM_WORKSPACE` environment variable) |
| `engine_root` | Bundled legacy engine |
| `inference.accelerated_runtimes` | Runtime preference for parity-checked exports |
| `inspection_engine.variants` | Engine per variant: `v2`, `v2_candidate` or `legacy` |
| `inspection_engine.release.automatic_pass` | `false` records a passing cycle as `TRIAL_PASS` instead of `PASS` |
| `inspection_engine.placement.*` | Stillness thresholds and hidden-placement rules |
| `inspection_engine.variant_settings.<product/variant>` | Identity voting, look-alike classes, classifier, auto-close delay |
| `inspection_engine.recording` | Raw per-cycle recording and how long it is kept |

Stillness thresholds depend on the model. Re-measure them for each new model with `tools/measure_box_jitter.py`.

## Model files

| Files | Location | Purpose |
|---|---|---|
| Registered models | `workspace/models/<model_id>/` | Weights, metadata and accelerated exports. Deployed models are in Git |
| Look-alike classifier | `workspace/inspection_engine/specialists/<product_variant>/` | Crop classifier checkpoint |
| Base weights | `assets/base_weights/` | Start weights for on-site training |
| Legacy engine weights | `engine/poc2/models/` | Used by the legacy pipeline |

### Accelerated detector runtime

Export a registered model for faster inference:

```powershell
python tools/export_onnx_runtime.py --model <model_id> --imgsz 544 960 --format openvino --device intel:gpu `
    --video <recording-1.mp4> --video <recording-2.mp4>
```

The tool compares the export with the original weights on real frames. The adapter uses the export only if that check
passed and the source checksum still matches; otherwise it falls back to the next runtime. The live page shows the
runtime in use. Measured on the reference PC for YOLO11s at 544x960: about 50 ms per frame with OpenVINO on the
integrated GPU, about 135 ms with PyTorch on an idle CPU.

## Data and backups

`workspace/` holds everything the platform produces. Only the deployed models and `catalog/` are in Git (listed in `.gitignore`):

| Folder | Contents |
|---|---|
| `datasets/` | Images, annotations, dataset versions |
| `models/` | Model registry |
| `inspection_engine/` | Cycle results, event logs, recordings |
| `records/` | Legacy inspection records |
| `training_jobs/`, `augmented/` | Training runs and generated images (large) |

Back up `workspace/` and `platform_config.yaml` together. At minimum keep `datasets/`, `models/` and
`inspection_engine/`. Cycle recordings are deleted automatically after `recording.keep_days`.

## Testing

```powershell
python -m pytest -m "not slow"         # fast suite
python -m pytest                       # everything, including real-model and browser tests
```

Real-data tests need the original POC2 datasets. Set `POC2_DATA_ROOT` to their folder; without it those tests are
skipped. Browser tests need Edge or Chrome installed.

To replay a recorded cycle through the engine at live timing:

```powershell
python tools/replay_engine_v2.py --model <model_id> --realtime `
    --video workspace/inspection_engine/recordings/<day>/<cycle_id>.mp4 `
    --required <class-1> <class-2> ... --out workspace/reports/replay.json
```

## Operations

**Roll back a model.** In Model Registry, deploy the previous approved model to the product. To change the engine, set
the variant in `inspection_engine.variants` and restart.

**Interrupted cycles.** A cycle in progress is restored after a restart, flagged as recovered, and closes as FAIL
because packets handled during the outage are unknown.

**Troubleshooting**

| Symptom | Check |
|---|---|
| Slow live inspection | The model pill should show `openvino intel:gpu`. Look at frames per second and inference time under Advanced details |
| A wrong cycle result | Replay the cycle's recording as shown under [Testing](#testing), then review the track and event evidence |
| **Next cycle** is disabled | Packets are still visible, or **Box removed** has not been pressed |
| Camera does not open | Close other programs using it, and open the page at `http://127.0.0.1` |
| "POC2 engine not found" | Check `engine_root`. Only legacy-engine variants need it |

## Security

- The server binds to `127.0.0.1`, for one local station. Do not expose it to a network: there are no user accounts.
- Requests with a non-local `Host` are refused, and state-changing API calls need the `X-VP-Request` header.
- Uploads are staged with sanitised names and per-purpose file types. No endpoint accepts a server file path.
- All UI assets are local, with no CDN or remote fonts.
- Set `inspection_engine.reset_pin_sha256` to require a supervisor PIN for cycle resets.

## Status and known limitations

- **Real-camera accuracy is not validated.** On 2026-11-02, 1 of 12 live test cycles for the 3.6 kW product passed,
  with duplicate and missing packets among the failures. The same system is correct on the two reference videos, but
  its rules were tuned on those same videos, so that is not independent evidence.
- **Automatic PASS is enabled for the 3.6 kW pilot** (`release.automatic_pass: true`), ahead of real-camera acceptance.
  Set it to `false` if results must not be treated as released.
- **The 3.6 kW recipe is still pending verification**, and its classifier did not meet its calibration target on the
  validation set. The product runs with the classifier in auto-correction mode.
- **Hidden placement is inferred.** A packet that disappears inside the box is counted without being seen in place.
- **The camera cannot distinguish a removed box from hidden packets**, so the operator confirms **Box removed**.
- **The legacy engine is still present** for variants not migrated to engine v2.
- **Single station:** one camera session at a time, with file-based storage.

## Further documentation

- [Platform manual](docs/PLATFORM_MANUAL.md): detailed lifecycle, evaluation, dataset and engine rules. Written before
  the repository cleanup, so some paths and UI names are out of date.
- [Inspection engine audit](docs/INSPECTION_ENGINE_AUDIT.md): the audit behind engine v2.

No license has been set for this project.
#   V i s i o n - P a c k e t - I n s p e c t i o n 
 
 
