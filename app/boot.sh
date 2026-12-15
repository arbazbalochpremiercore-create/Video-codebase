#!/bin/bash
# App pod entrypoint: Flowstage studio (127.0.0.1:8788) behind relay.py (public :8787, also serves the /agent voice page).
set -e
RAW=${APP_SOURCE:?}
mkdir -p /opt/app/static/agent && cd /opt/app
for f in server.py relay.py static/index.html static/agent/index.html static/agent/recorder.min.js \
         static/agent/encoderWorker.min.js static/agent/decoderWorker.min.js static/agent/decoderWorker.min.wasm \
         static/agent/audio-output-processor.js static/agent/voices.json; do
  python -c "import sys,urllib.request as u; u.urlretrieve(sys.argv[1], sys.argv[2])" "$RAW/$f" "$f"
done
python -c "import aiohttp" 2>/dev/null || pip install -q --root-user-action=ignore aiohttp==3.11.18
HOST=127.0.0.1 PORT=8788 python -u server.py &
sleep 1
exec env PORT=8787 STUDIO_URL=http://127.0.0.1:8788 python -u relay.py
