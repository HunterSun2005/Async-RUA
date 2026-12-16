#!/usr/bin/env bash
# Launch Fast-RUA vLLM server tuned for Async-RUA v1.0:
# - Prefix Caching enabled (Section 1 static prefix -> ~100% KV hit)
# - Chunked Prefill enabled
# - Non-thinking mode (enable_thinking=false)
# - Does NOT touch or disturb any other repository or running services on the host.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to a Fast-RUA checkpoint (e.g. Fast-RUA-9B-SFT or Fast-RUA-27B-RL/Real)}"
export SERVED_NAME="${SERVED_NAME:-fast-rua-qwen27b}"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-18080}"
export ENABLE_THINKING="false"
export SPEC_METHOD="${SPEC_METHOD:-none}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
export MAX_IMAGES="${MAX_IMAGES:-6}"

EXTRA_FLAGS=(
  --enable-prefix-caching
  --enable-chunked-prefill
)
if [[ "${FP8_QUANT:-0}" == "1" ]]; then
  EXTRA_FLAGS+=(--quantization fp8_per_tensor --enforce-eager)
fi

exec bash "$REPO_ROOT/serving/serve_vllm.sh" "${EXTRA_FLAGS[@]}" "$@"
