#!/usr/bin/env bash
# Download the root HF checkpoint (MXFP4 weights; skips original/ and metal/ copies).
set -euo pipefail
source "$(dirname "$0")/env.sh"

mkdir -p "$MODEL_DIR"
df -h "$WORKSPACE" | tail -1
free_gb=$(df -BG --output=avail "$WORKSPACE" | tail -1 | tr -dc '0-9')
if [ "$free_gb" -lt 100 ]; then
  echo "WARNING: only ${free_gb} GB free in $WORKSPACE; want >= 100 GB" >&2
fi

# hf_transfer is faster if available; ignore if the installed hub doesn't support it.
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
hf download "$MODEL_ID" \
  --local-dir "$MODEL_DIR" \
  --exclude "original/*" --exclude "metal/*"
echo "Model ready in $MODEL_DIR"
