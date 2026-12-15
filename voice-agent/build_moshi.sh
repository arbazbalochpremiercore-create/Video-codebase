#!/bin/bash
# One-off build of Kyutai's moshi-server (STT + TTS for Unmute) with CUDA, on a CPU pod.
# Produces /srv/moshi-server-0.6.4-cuda-sm86.tgz and serves /srv on port 8000 so it can be fetched and published
# as a GitHub release. The serverless worker then downloads it instead of compiling for 10+ minutes on every cold start.
set -euxo pipefail
exec > >(tee /srv-build.log) 2>&1
export DEBIAN_FRONTEND=noninteractive
apt-get update && apt-get install -y --no-install-recommends curl ca-certificates build-essential libssl-dev pkg-config cmake git wget
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
export PATH="/root/.cargo/bin:/root/.local/bin:$PATH"
curl -LsSf https://astral.sh/uv/0.7.2/install.sh | sh
MOSHI=4fae088e130f6b44d489aefc0ef1836745e921de
mkdir -p /b /srv && cd /b
wget -q https://raw.githubusercontent.com/kyutai-labs/moshi/$MOSHI/rust/moshi-server/pyproject.toml
wget -q https://raw.githubusercontent.com/kyutai-labs/moshi/$MOSHI/rust/moshi-server/uv.lock
uv venv && source .venv/bin/activate
export LD_LIBRARY_PATH=$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export CXXFLAGS="-include cstdint" CUDA_COMPUTE_CAP=86 CARGO_BUILD_JOBS=$(nproc)
cargo install --locked --features cuda moshi-server@0.6.4 --root /b/out || cargo install --features cuda moshi-server@0.6.4 --root /b/out
ldd /b/out/bin/moshi-server | tee /srv/ldd.txt
python --version > /srv/python-version.txt
tar czf /srv/moshi-server-0.6.4-cuda-sm86.tgz -C /b/out bin
sha256sum /srv/moshi-server-0.6.4-cuda-sm86.tgz | tee /srv/sha256.txt
cp /srv-build.log /srv/build.log
echo BUILD_DONE > /srv/DONE
cd /srv && exec python -m http.server 8000
