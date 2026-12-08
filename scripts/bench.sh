#!/usr/bin/env bash
# Concurrency sweep against a running server (start scripts/serve.sh first).
# Env: TAG (label for results, default $PROFILE or "run"), INPUT_LEN, OUTPUT_LEN,
#      CONCURRENCIES (space separated).
set -euo pipefail
source "$(dirname "$0")/env.sh"

TAG="${TAG:-${PROFILE:-run}_8k1k}"
INPUT_LEN="${INPUT_LEN:-8192}"
OUTPUT_LEN="${OUTPUT_LEN:-1024}"
CONCURRENCIES="${CONCURRENCIES:-1 4 8 16 32 64 128 256}"
TOKENIZER="$MODEL_DIR"; [ -f "$MODEL_DIR/config.json" ] || TOKENIZER="$MODEL_ID"
OUT="$RESULTS_DIR/$TAG"; mkdir -p "$OUT"

until curl -sf "http://localhost:$PORT/v1/models" >/dev/null; do
  echo "waiting for server on :$PORT ..."; sleep 10
done

for c in $CONCURRENCIES; do
  if [ -f "$OUT/c${c}.json" ] && [ "${SKIP_DONE:-1}" = 1 ]; then echo "=== concurrency $c: already done, skipping"; continue; fi
  n=$(( c * 10 )); [ "$n" -lt 16 ] && n=16     # 10 prompts per concurrency slot (as InferenceX's client)
  echo "=== concurrency $c ($n prompts, $(( c * 2 )) warmup) ==="
  vllm bench serve \
    --backend vllm --base-url "http://localhost:$PORT" \
    --model "$SERVED_NAME" --tokenizer "$TOKENIZER" \
    --dataset-name random --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" \
    --num-prompts "$n" --max-concurrency "$c" --num-warmups $(( c * 2 )) --ignore-eos --temperature=0 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99,99.9 \
    --save-result --result-dir "$OUT" --result-filename "c${c}.json" \
    2>&1 | tee "$OUT/c${c}.log"
done

echo
echo "Results in $OUT  (copy them off before the sandbox is deleted)"
