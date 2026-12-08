#!/usr/bin/env bash
# Shared settings. Override any of these by exporting them before running a script.
export WORKSPACE="${WORKSPACE:-/workspace}"
export HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"
export MODEL_ID="${MODEL_ID:-openai/gpt-oss-120b}"
export MODEL_DIR="${MODEL_DIR:-$WORKSPACE/models/gpt-oss-120b}"
export SERVED_NAME="${SERVED_NAME:-gpt-oss-120b}"
export PORT="${PORT:-8000}"
export RESULTS_DIR="${RESULTS_DIR:-$WORKSPACE/results}"
# Results upload (S3). Credentials come from the environment (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN), never from files in the image.
export S3_DEST="${S3_DEST:-s3://ratan-ml-experiments-2026/mi355x-atom}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-ap-south-1}"
export ARMS="${ARMS:-noatom atom_vllm atom}"
