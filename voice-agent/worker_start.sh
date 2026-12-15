#!/bin/bash
# RunPod load-balancing serverless worker for the voice agent (Kyutai Unmute: STT + TTS on the GPU, LLM via Ollama).
set -uo pipefail
SRC=${AGENT_SOURCE:?}                 # raw GitHub base of voice-agent/ (pinned commit)
MOSHI_URL=${MOSHI_URL:?}              # prebuilt moshi-server tarball (GitHub release)
UNMUTE_SHA=${UNMUTE_SHA:-e348e567c7020d40020412024f7aa03c38a3bc3e}
MOSHI_PY=4fae088e130f6b44d489aefc0ef1836745e921de
export PATH=/root/.local/bin:$PATH HF_HOME=/root/.cache/huggingface DEBIAN_FRONTEND=noninteractive
log(){ echo "[voice-agent $(date +%T)] $*"; }

command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.7.2/install.sh | sh
mkdir -p /opt/va /tmp/unmute_logs && cd /opt/va
[ -x bin/moshi-server ] || { log "fetching moshi-server"; curl -fsSL "$MOSHI_URL" | tar xz; }
for f in stt.toml tts.toml serve.py; do curl -fsSL "$SRC/$f" -o $f; done

log "TTS python env"
mkdir -p tts/static && cd tts
[ -f uv.lock ] || { curl -fsSL https://raw.githubusercontent.com/kyutai-labs/moshi/$MOSHI_PY/rust/moshi-server/pyproject.toml -o pyproject.toml
                    curl -fsSL https://raw.githubusercontent.com/kyutai-labs/moshi/$MOSHI_PY/rust/moshi-server/uv.lock -o uv.lock; }
uv sync --locked -q || { log "uv sync (tts) failed"; exit 1; }
source .venv/bin/activate
export LD_LIBRARY_PATH=$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))'):${LD_LIBRARY_PATH:-}
log "starting STT :8090 and TTS :8089"
/opt/va/bin/moshi-server worker --config /opt/va/stt.toml --port 8090 > /tmp/unmute_logs/stt.out 2>&1 &
/opt/va/bin/moshi-server worker --config /opt/va/tts.toml --port 8089 > /tmp/unmute_logs/tts.out 2>&1 &
( tail -F /tmp/unmute_logs/stt.out /tmp/unmute_logs/tts.out 2>/dev/null | grep --line-buffered -iE 'error|panic|listening|loaded|warn' ) &
deactivate; cd /opt/va

log "Unmute backend"
[ -d unmute ] || { curl -fsSL https://github.com/kyutai-labs/unmute/archive/$UNMUTE_SHA.tar.gz | tar xz && mv unmute-$UNMUTE_SHA unmute; }
cd unmute && uv sync --frozen --no-dev -q || { log "uv sync (unmute) failed"; exit 1; }
export KYUTAI_STT_URL=ws://127.0.0.1:8090 KYUTAI_TTS_URL=ws://127.0.0.1:8089
export KYUTAI_LLM_URL=${KYUTAI_LLM_URL:-https://ollama.com} KYUTAI_LLM_MODEL=${KYUTAI_LLM_MODEL:-deepseek-v4.1-flash}
log "serving on :${PORT:-80}"
exec uv run --frozen --no-dev python /opt/va/serve.py
