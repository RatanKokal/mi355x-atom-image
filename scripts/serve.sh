#!/usr/bin/env bash
# Serve gpt-oss-120b on one MI355X (TP=1).
#   PROFILE=aiter     (default) AMD's published AITER optimizations
#   PROFILE=baseline  no AITER env vars, minimal flags (for A/B comparison)
#   PROFILE=atom_vllm vLLM + ATOM plugin. No flag turns the plugin on: it activates via
#                     entry points when `atom` is installed next to vllm (per ROCm/ATOM docs).
#                     Look for "Use atom attention backend" in the server log.
#   PROFILE=atom      standalone ATOM server (python -m atom.entrypoints.openai_server)
#   PROFILE=noatom    same image, plugin disabled (ATOM_DISABLE_VLLM_PLUGIN=1): vLLM's own ROCm path
# KV_DTYPE=fp8 adds --kv-cache-dtype fp8 (ATOM's gpt-oss recipe uses fp8 KV; default auto/bf16).
# Extra arguments are passed straight through to `vllm serve`.
set -euo pipefail
source "$(dirname "$0")/env.sh"

PROFILE="${PROFILE:-aiter}"
MODEL_PATH="$MODEL_DIR"
[ -f "$MODEL_DIR/config.json" ] || MODEL_PATH="$MODEL_ID"   # fall back to HF cache

ARGS=(--served-model-name "$SERVED_NAME" --tensor-parallel-size 1 --port "$PORT")

if [ "$PROFILE" = "aiter" ]; then
  export VLLM_ROCM_USE_AITER=1
  export VLLM_USE_AITER_UNIFIED_ATTENTION=1
  export VLLM_ROCM_USE_AITER_MHA=0
  export VLLM_USE_AITER_TRITON_FUSED_SPLIT_QKV_ROPE=1
  export VLLM_USE_AITER_TRITON_FUSED_ADD_RMSNORM_PAD=1
  export TRITON_HIP_PRESHUFFLE_SCALES=1
  export VLLM_USE_AITER_TRITON_GEMM=1
  ARGS+=(--no-enable-prefix-caching --block-size 64)
  # Recipe value; flag names change between vLLM versions. Set COMPILATION_CONFIG="" to skip.
  COMPILATION_CONFIG="${COMPILATION_CONFIG-{\"compile_sizes\":[1,2,4,8,16,24,32,64,128,256,4096,8192],\"cudagraph_mode\":\"FULL\"\}}"
  [ -n "$COMPILATION_CONFIG" ] && ARGS+=(--compilation-config "$COMPILATION_CONFIG")
elif [ "$PROFILE" = "atom_vllm" ]; then
  ARGS+=(--no-enable-prefix-caching)
elif [ "$PROFILE" = "noatom" ]; then
  export ATOM_DISABLE_VLLM_PLUGIN=1
elif [ "$PROFILE" = "atom" ]; then
  echo "PROFILE=atom  model=$MODEL_PATH"
  exec python -m atom.entrypoints.openai_server --model "$MODEL_PATH" --server-port "$PORT" \
    --served-model-name "$SERVED_NAME" --no-enable_prefix_caching \
    ${KV_DTYPE:+--kv_cache_dtype "$KV_DTYPE"} --gpu-memory-utilization "${GPU_MEM_UTIL:-0.9}" "$@"
elif [ "$PROFILE" != "baseline" ]; then
  echo "Unknown PROFILE=$PROFILE (aiter|baseline|atom_vllm|atom|noatom)" >&2; exit 1
fi
[ -n "${KV_DTYPE:-}" ] && ARGS+=(--kv-cache-dtype "$KV_DTYPE")

echo "PROFILE=$PROFILE  model=$MODEL_PATH"
exec vllm serve "$MODEL_PATH" "${ARGS[@]}" "$@"
