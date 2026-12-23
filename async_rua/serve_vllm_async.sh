#!/usr/bin/env bash
# Launch Fast-RUA vLLM server tuned for Async-RUA v1.5:
# - Single-GPU safe default (`CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}`)
# - Hybrid Mamba/GDN prefix caching aligned (`--mamba-cache-mode align --block-size 128`)
#   without duplicating flags across `SPEC_METHOD=dflash|mtp|none`
# - Chunked Prefill + Automatic Prefix Caching enabled
# - Non-thinking mode (`enable_thinking=false`)
# - Optional FP8 quantization: `FP8_QUANT=0` (off, default), `fp8` (upstream),
#   or `fp8_per_tensor` (local patched vLLM)
# - CUDA Graphs enabled by default (`ENFORCE_EAGER=0`) with compact low-VRAM
#   capture sizes (`CUDAGRAPH_CAPTURE_SIZES=1,2,4,8`; `1,2,4,8,16` for dflash)
#   so 27B FP8 + SAM3 fit comfortably in 48 GB VRAM; set `ENFORCE_EAGER=1` to
#   force eager mode.
# - v1.5 Single-GPU DFlash2 + FP8: `SPEC_METHOD=dflash FP8_QUANT=fp8_per_tensor`
#   builds the full vLLM command here (instead of delegating to
#   `serving/serve_vllm.sh`, whose dflash branch hard-codes a large
#   `--compilation-config`), so every flag appears exactly once. `DRAFT_MODEL`
#   defaults to `$REPO_ROOT/work/models/Qwen3.8-27B-DFlash2` when that directory
#   exists, and the KV cache is pinned with
#   `KV_CACHE_BYTES=${KV_CACHE_BYTES:-5368709120}` (5 GiB, proven on a 48 GB
#   RTX 4090; set `KV_CACHE_BYTES=auto` to fall back to `--gpu-memory-utilization`).
# - `$(dirname "$PYTHON_BIN")` is prepended to `PATH` so FlashInfer JIT finds the
#   venv's `ninja`.
# - `DRY_RUN=1` prints the resolved `PATH` and command instead of launching.
# - Does NOT touch or disturb any other repository or running services on the host.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to a Fast-RUA checkpoint (e.g. Fast-RUA-9B-SFT or Fast-RUA-27B-RL/Real)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export SERVED_NAME="${SERVED_NAME:-fast-rua-qwen27b}"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-18080}"
export ENABLE_THINKING="false"
export SPEC_METHOD="${SPEC_METHOD:-none}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
export MAX_IMAGES="${MAX_IMAGES:-6}"
DRY_RUN="${DRY_RUN:-0}"

# Optional profiles set defaults only. The delegated none/mtp launcher reads
# the exported limits and uses NUM_SPECULATIVE_TOKENS for MTP.
case "${PROFILE:-}" in
  realtime)
    export MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
    export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
    SPEC_TOKENS="${SPEC_TOKENS:-${NUM_SPECULATIVE_TOKENS:-7}}"
    KV_CACHE_BYTES="${KV_CACHE_BYTES:-5368709120}"
    ;;
  throughput)
    export MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
    export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
    SPEC_TOKENS="${SPEC_TOKENS:-${NUM_SPECULATIVE_TOKENS:-3}}"
    KV_CACHE_BYTES="${KV_CACHE_BYTES:-6442450944}"
    ;;
  "") ;;
  *)
    echo "Error: unknown PROFILE='$PROFILE' (expected realtime or throughput)" >&2
    exit 1
    ;;
esac
if [[ -n "${PROFILE:-}" ]]; then
  export NUM_SPECULATIVE_TOKENS="$SPEC_TOKENS"
fi

# Resolve the interpreter and put its bin/ directory first on PATH (FlashInfer JIT needs `ninja`).
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ "$PYTHON_BIN" != */* ]]; then
  _PY_RESOLVED="$(command -v "$PYTHON_BIN" 2>/dev/null || true)"
  [[ -n "$_PY_RESOLVED" ]] && PYTHON_BIN="$_PY_RESOLVED"
fi
export PYTHON_BIN
_PY_DIR="$(dirname "$PYTHON_BIN")"
if [[ -d "$_PY_DIR" ]]; then
  case ":$PATH:" in
    ":$_PY_DIR:"*) ;;
    *) export PATH="$_PY_DIR:$PATH" ;;
  esac
fi

EXTRA_FLAGS=()
case "$SPEC_METHOD" in
  dflash)
    # Full command is assembled below (no delegation => no duplicate flags).
    ;;
  mtp)
    # serving/serve_vllm.sh already appends --enable-prefix-caching --enable-chunked-prefill
    # for SPEC_METHOD=mtp; add only the hybrid Mamba/GDN prefix-cache alignment flags.
    EXTRA_FLAGS+=(
      --mamba-cache-mode align
      --block-size 128
    )
    ;;
  none|"")
    # serving/serve_vllm.sh adds no extra caching flags for SPEC_METHOD=none.
    EXTRA_FLAGS+=(
      --mamba-cache-mode align
      --block-size 128
      --enable-prefix-caching
      --enable-chunked-prefill
    )
    ;;
  *)
    echo "Error: unknown SPEC_METHOD='$SPEC_METHOD' (expected: dflash | mtp | none)" >&2
    exit 1
    ;;
esac

FP8_QUANT="${FP8_QUANT:-0}"
case "$FP8_QUANT" in
  0|""|none|false|off)
    ;;
  fp8)
    EXTRA_FLAGS+=(--quantization fp8)
    ;;
  fp8_per_tensor|1)
    EXTRA_FLAGS+=(--quantization fp8_per_tensor)
    ;;
  *)
    echo "Error: unknown FP8_QUANT='$FP8_QUANT' (expected: 0 | fp8 | fp8_per_tensor)" >&2
    exit 1
    ;;
esac

ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
if [[ "$SPEC_METHOD" == "dflash" ]]; then
  CUDAGRAPH_CAPTURE_SIZES="${CUDAGRAPH_CAPTURE_SIZES:-1,2,4,8,16}"
else
  CUDAGRAPH_CAPTURE_SIZES="${CUDAGRAPH_CAPTURE_SIZES:-1,2,4,8}"
fi
case "$ENFORCE_EAGER" in
  1|true|yes|on)
    EXTRA_FLAGS+=(--enforce-eager)
    ;;
  0|""|false|no|off)
    _CG_SIZES="${CUDAGRAPH_CAPTURE_SIZES#[}"
    _CG_SIZES="${_CG_SIZES%]}"
    EXTRA_FLAGS+=(
      --compilation-config "{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"cudagraph_capture_sizes\":[${_CG_SIZES}]}"
    )
    ;;
  *)
    echo "Error: unknown ENFORCE_EAGER='$ENFORCE_EAGER' (expected: 0 | 1)" >&2
    exit 1
    ;;
esac

# Explicit KV-cache budget (bytes). dflash defaults to 5 GiB; other modes only when set.
if [[ "$SPEC_METHOD" == "dflash" ]]; then
  KV_CACHE_BYTES="${KV_CACHE_BYTES:-5368709120}"
else
  KV_CACHE_BYTES="${KV_CACHE_BYTES:-}"
fi
case "$KV_CACHE_BYTES" in
  ""|auto|0|none|off)
    ;;
  *[!0-9]*)
    echo "Error: KV_CACHE_BYTES='$KV_CACHE_BYTES' must be a byte count (e.g. 5368709120) or 'auto'" >&2
    exit 1
    ;;
  *)
    EXTRA_FLAGS+=(--kv-cache-memory-bytes "$KV_CACHE_BYTES")
    ;;
esac

_emit_or_exec() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "# PATH=$PATH"
    printf '%q ' "$@"
    echo
    exit 0
  fi
  exec "$@"
}

if [[ "$SPEC_METHOD" == "dflash" ]]; then
  DEFAULT_DRAFT="$REPO_ROOT/work/models/Qwen3.8-27B-DFlash2"
  if [[ -z "${DRAFT_MODEL:-}" && -d "$DEFAULT_DRAFT" ]]; then
    DRAFT_MODEL="$DEFAULT_DRAFT"
  fi
  DRAFT_MODEL="${DRAFT_MODEL:-}"
  if [[ -z "$DRAFT_MODEL" ]]; then
    echo "Error: SPEC_METHOD=dflash requires DRAFT_MODEL=/path/to/Qwen3.8-27B-DFlash2 (default $DEFAULT_DRAFT not found)." >&2
    exit 1
  fi
  if [[ ! -d "$DRAFT_MODEL" ]]; then
    echo "Error: DRAFT_MODEL directory not found: $DRAFT_MODEL" >&2
    exit 1
  fi
  export DRAFT_MODEL

  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
  if [[ -z "${TP_SIZE:-}" ]]; then
    IFS=',' read -ra _DEVS <<< "$CUDA_VISIBLE_DEVICES"
    TP_SIZE=${#_DEVS[@]}
  fi
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
  TEMPERATURE="${TEMPERATURE:-0.0}"
  TOP_P="${TOP_P:-1.0}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}"
  SPEC_TOKENS="${NUM_SPECULATIVE_TOKENS:-7}"
  SAFETENSORS_LOAD_STRATEGY="${SAFETENSORS_LOAD_STRATEGY:-}"
  if [[ -n "$SAFETENSORS_LOAD_STRATEGY" ]]; then
    EXTRA_FLAGS+=(--safetensors-load-strategy "$SAFETENSORS_LOAD_STRATEGY")
  fi

  _emit_or_exec "$PYTHON_BIN" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
    --skip-mm-profiling \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --default-chat-template-kwargs "{\"enable_thinking\":${ENABLE_THINKING}}" \
    --generation-config vllm \
    --override-generation-config "{\"temperature\":${TEMPERATURE},\"top_p\":${TOP_P},\"max_new_tokens\":${MAX_NEW_TOKENS}}" \
    --mamba-cache-mode align \
    --block-size 128 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --enable-prompt-tokens-details \
    --speculative-config "{\"method\":\"dflash\",\"num_speculative_tokens\":${SPEC_TOKENS},\"draft_sample_method\":\"probabilistic\",\"model\":\"${DRAFT_MODEL}\"}" \
    "${EXTRA_FLAGS[@]}" \
    "$@"
fi

_emit_or_exec bash "$REPO_ROOT/serving/serve_vllm.sh" "${EXTRA_FLAGS[@]}" "$@"
