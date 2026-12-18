#!/usr/bin/env bash
# Start the Vision Platform on the Raspberry Pi and open it in Chromium on the Pi:  bash tools/rpi/run_rpi.sh
# Extra arguments go to run_platform.py (e.g. --port 7900, --no-browser).
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ ! -x .venv/bin/python ]; then
  echo "Not set up yet - run:  bash tools/rpi/setup_rpi.sh"; exit 1
fi
# shellcheck disable=SC1091
. .venv/bin/activate
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"        # Pi 5: 4 cores
exec python run_platform.py "$@"
