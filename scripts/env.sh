#!/usr/bin/env bash
# Shared settings. Override any of these by exporting them before running a script.
export WORKSPACE="${WORKSPACE:-/workspace}"
export HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"
export MODEL_ID="${MODEL_ID:-openai/gpt-oss-120b}"
export MODEL_DIR="${MODEL_DIR:-$WORKSPACE/models/gpt-oss-120b}"
export SERVED_NAME="${SERVED_NAME:-gpt-oss-120b}"
export PORT="${PORT:-8000}"
export RESULTS_DIR="${RESULTS_DIR:-$WORKSPACE/results}"
