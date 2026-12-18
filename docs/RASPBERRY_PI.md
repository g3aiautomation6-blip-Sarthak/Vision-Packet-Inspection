# Running the Vision Platform on a Raspberry Pi 5 (8 GB)

Tested target: Raspberry Pi 5, 64-bit Raspberry Pi OS (Bookworm or newer), Pi Camera Module (CSI ribbon) or a USB
webcam. CPU inference only (OpenVINO / ONNX Runtime on the ARM cores).

## 1. Get the code onto the Pi

```bash
git clone -b aryan <repository URL> vision && cd vision/POC_Platform
```

A clone already contains the deployed models and the products / recipes. Copy anything else you need, for example
recorded videos or datasets, into `POC_Platform/workspace/`.

## 2. Install (once)

```bash
bash tools/rpi/setup_rpi.sh
```

The script does four things:

1. Installs the camera tools (`rpicam-apps`, `python3-picamera2`).
2. Adds you to the `video` group.
3. Creates `.venv`.
4. Installs `requirements-rpi.txt` and tests camera 0.

After that, **log out and back in (or reboot)** once, so that the `video` group takes effect.

## 3. Start

```bash
bash tools/rpi/run_rpi.sh
```

Chromium opens `http://127.0.0.1:7880`. Go to Live Inspection, pick the product and press **Start**.

On the Pi, the station itself opens the camera (Live camera → "Station camera 0"). The browser is not asked for
camera permission. This is needed because the Pi camera module is invisible to the browser.

### Viewing from a laptop

The server only accepts requests from the Pi itself. To view it from a laptop, use an SSH tunnel:

```bash
ssh -L 7880:127.0.0.1:7880 <user>@<pi-address>
```

Then open `http://127.0.0.1:7880` on the laptop. The camera is still the Pi's camera.

## Camera settings (`platform_config.yaml` → `camera`)

| key | values | meaning |
|---|---|---|
| `default_index` | 0, 1, … | Which camera. On Linux the Pi camera modules come first, then USB cameras. |
| `backend` | `auto` · `picamera2` · `rpicam` · `v4l2` | `auto` uses a Pi camera module if one is connected (picamera2, or the `rpicam-vid` program if picamera2 cannot load), otherwise a USB camera. |
| `source` | `auto` · `station` · `browser` | Who opens the live camera. `auto` means the station on Linux and the browser on Windows. |

## Camera does not open — check list

Run the camera test first:

```bash
. .venv/bin/activate && python -m vision_platform.camera 0
```

It prints what the Pi sees and saves `camera_test.jpg`.

- **Pi camera module**
  - Power off before plugging in the ribbon cable. The contacts face the right way: on a Pi 5, use the narrow
    22-pin cable.
  - `rpicam-hello --list-cameras` must list the camera.
  - Only one program can use the camera at a time. Close any `rpicam-*` program and any second platform instance.
- **USB camera**
  - `v4l2-ctl --list-devices` must show it.
  - Your user must be in the `video` group: run `groups`, and if needed log in again after setup.
- **The camera works in the test but not in the page**
  - Press Stop, then Start again.
  - The error under the video names the camera backend and the reason.

## Performance notes

- The Pi 5 has 4 CPU cores and no GPU acceleration for these models. Expect a lower AI frame rate than on the PC.
  The live page shows it under Advanced details ("AI x fps").
- If it is too slow for the line, use a smaller input size or a lighter detector export.
- Training (Augment & Train) is meant for the PC or Kaggle, not the Pi.
