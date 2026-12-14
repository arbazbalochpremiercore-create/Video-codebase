#!/bin/bash
# Boot script for the HyperFlow H3 Flash RunPod serverless worker.
# Runs on the stock pytorch/pytorch CUDA image: installs deps ONCE onto the
# network volume, then every later cold start just reuses them.
set -uo pipefail
VOL=${VOLUME_PATH:-/runpod-volume}
ENV=$VOL/venv
APP=$VOL/app
RAW=${WORKER_SOURCE:-https://raw.githubusercontent.com/arbazbalochpremiercore-create/Video-codebase/main/runpod-worker}
mkdir -p "$APP" "$VOL/logs"
LOG="$VOL/logs/worker-$(date -u +%Y%m%dT%H%M%SZ)-${RUNPOD_POD_ID:-local}.log"
exec > >(tee -a "$LOG") 2>&1
echo "[boot] log file $LOG"

fetch() { python -c "import sys,urllib.request as u; u.urlretrieve(sys.argv[1], sys.argv[2])" "$1" "$2"; }
fetch "$RAW/requirements.txt" "$APP/requirements.txt" || { echo "[boot] cannot fetch worker files"; exit 1; }
fetch "$RAW/handler.py" "$APP/handler.py"

# Triton (used by the INT8 kernels) needs a C compiler at runtime.
if ! command -v gcc >/dev/null 2>&1; then
  echo "[boot] installing gcc"
  apt-get update -qq && apt-get install -y -qq --no-install-recommends build-essential >/dev/null
fi

HASH=$(sha256sum "$APP/requirements.txt" | cut -c1-16)
(
  set -e
  flock 9
  if [ ! -f "$ENV/.ok-$HASH" ]; then
    echo "[boot] installing python deps into $ENV (first start only)"
    [ -x "$ENV/bin/python" ] || python -m venv --system-site-packages "$ENV"
    "$ENV/bin/pip" install -q --upgrade pip
    "$ENV/bin/pip" install -q -r "$APP/requirements.txt"
    rm -f "$ENV"/.ok-* && touch "$ENV/.ok-$HASH"
  fi
) 9>"$VOL/.install.lock"

echo "[boot] starting handler"
"$ENV/bin/python" -u "$APP/handler.py"
rc=$?
echo "[boot] handler exited with code $rc"
df -h "$VOL" /tmp / 2>&1 | tail -4
exit $rc
