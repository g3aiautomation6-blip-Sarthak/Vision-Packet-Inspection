#!/usr/bin/env bash
# One-time setup of the Vision Platform on a Raspberry Pi 5 (64-bit Raspberry Pi OS).
#   cd POC_Platform && bash tools/rpi/setup_rpi.sh
# Then start it with:  bash tools/rpi/run_rpi.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"

if [ "$(uname -m)" != "aarch64" ]; then
  echo "!! This needs the 64-bit Raspberry Pi OS (uname -m = $(uname -m), expected aarch64)."; exit 1
fi

echo "== 1/4 system packages (camera tools, picamera2, OpenCV / video libraries)"
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev python3-pip rpicam-apps python3-picamera2 v4l-utils \
  libgl1 libglib2.0-0 ffmpeg

echo "== 2/4 camera access for $USER (group 'video')"
if ! id -nG "$USER" | grep -qw video; then
  sudo usermod -aG video "$USER"
  echo "   added $USER to 'video' - log out and in again (or reboot) before the first start"
fi

echo "== 3/4 Python environment (.venv, sees the system picamera2)"
python3 -m venv --system-site-packages .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install -r requirements-rpi.txt

echo "== 4/4 camera check"
python -m vision_platform.camera 0 || echo "   (no camera picture yet - see docs/RASPBERRY_PI.md, 'Camera does not open')"

echo
echo "Done. Start the platform:  bash tools/rpi/run_rpi.sh"
echo "Workspace: $ROOT/workspace"
