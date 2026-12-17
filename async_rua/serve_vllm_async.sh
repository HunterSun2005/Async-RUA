#!/usr/bin/env bash
# Launch Fast-RUA vLLM server tuned for Async-RUA v1.2:
# - Single-GPU safe default (`CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}`)
# - Hybrid Mamba/GDN prefix caching aligned (`--mamba-cache-mode align --block-size 128`)
#   without duplicating flags across `SPEC_METHOD=dflash|mtp|none`
# - Chunked Prefill + Automatic Prefix Caching enabled
# - Non-thinking mode (`enable_thinking=false`)
# - Optional FP8 quantization: `FP8_QUANT=0` (off, default), `fp8` (upstream),
#   or `fp8_per_tensor` (local patched vLLM)
# - CUDA Graphs enabled by default (`ENFORCE_EAGER=0`) with compact low-VRAM
#   capture sizes (`CUDAGRAPH_CAPTURE_SIZES=1,2,4,8`) when `SPEC_METHOD != dflash`
#   so 27B FP8 + SAM3 fit comfortably in 48 GB VRAM; set `ENFORCE_EAGER=1` to
#   force eager mode.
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

EXTRA_FLAGS=()
case "$SPEC_METHOD" in
  dflash)
    # serving/serve_vllm.sh already appends --mamba-cache-mode align --block-size 128
    # --enable-prefix-caching --enable-chunked-prefill for SPEC_METHOD=dflash.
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
CUDAGRAPH_CAPTURE_SIZES="${CUDAGRAPH_CAPTURE_SIZES:-1,2,4,8}"
case "$ENFORCE_EAGER" in
  1|true|yes|on)
    EXTRA_FLAGS+=(--enforce-eager)
    ;;
  0|""|false|no|off)
    if [[ "$SPEC_METHOD" != "dflash" ]]; then
      _CG_SIZES="${CUDAGRAPH_CAPTURE_SIZES#[}"
      _CG_SIZES="${_CG_SIZES%]}"
      EXTRA_FLAGS+=(
        --compilation-config "{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"cudagraph_capture_sizes\":[${_CG_SIZES}]}"
      )
    fi
    ;;
  *)
    echo "Error: unknown ENFORCE_EAGER='$ENFORCE_EAGER' (expected: 0 | 1)" >&2
    exit 1
    ;;
esac

exec bash "$REPO_ROOT/serving/serve_vllm.sh" "${EXTRA_FLAGS[@]}" "$@"
