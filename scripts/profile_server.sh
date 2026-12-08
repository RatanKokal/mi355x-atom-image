#!/usr/bin/env bash
# Profile an arm ONLINE: the server runs under rocprofv3 --kernel-trace, a client drives it, the trace is analysed per phase window.
#   PROFILE=<noatom|atom_vllm|atom>  MODE=isolated|fullrun
#   isolated: phase_client.py (prefill-only and e2e phases per concurrency, 8 levels by default)
#   fullrun : the real bench.sh sweep (default concurrencies 1 16 64 256), one start/end marker pair per level
# Output: $RESULTS_DIR/profiles/<arm>_<mode>/{summary.json,phases.jsonl,kt_*kernel_trace.csv.gz,...}
set -uo pipefail
source "$(dirname "$0")/env.sh"
ARM="${PROFILE:?set PROFILE}"; MODE="${MODE:-isolated}"; T="${ARM}_${MODE}"
D=/workspace/work/profiles/$T; FINAL=$RESULTS_DIR/profiles/$T; L=/workspace/logs; mkdir -p "$L"
stamp() { echo "[$(date +%T)] $*"; }
rm -rf "$D" /workspace/.rocprofv3; mkdir -p "$D" "$FINAL"
export PHASE_LOG=$D/phases.jsonl; : > "$PHASE_LOG"

rocprofv3 --kernel-trace --output-format csv -d "$D" -o kt -- /opt/scripts/serve.sh > "$L/serve_${T}.log" 2>&1 < /dev/null &
RP=$!
for i in $(seq 1 120); do curl -sf "localhost:$PORT/v1/models" >/dev/null && break; kill -0 $RP 2>/dev/null || break; sleep 10; done
if ! curl -sf "localhost:$PORT/v1/models" >/dev/null; then stamp "server $ARM failed to start under rocprofv3 (see $L/serve_${T}.log)"; pkill -f "[r]ocprofv3"; exit 1; fi
stamp "server up ($T)"

if [ "$MODE" = isolated ]; then
  python3 /opt/scripts/phase_client.py > "$L/client_${T}.log" 2>&1; stamp "isolated client exit=$?"
else
  for c in ${PROFILE_CONCS:-1 16 64 256}; do
    python3 /opt/scripts/mark.py "$PHASE_LOG" fullrun "$c" start
    TAG="${ARM}_fullrun_profiled" CONCURRENCIES="$c" SKIP_DONE=0 /opt/scripts/bench.sh >> "$L/bench_${T}.log" 2>&1
    python3 /opt/scripts/mark.py "$PHASE_LOG" fullrun "$c" end
    stamp "fullrun c=$c done"
  done
fi

# clean shutdown so rocprofv3 flushes the trace (known risk: it can hang waiting on child processes)
pkill -INT -f "[v]llm serve|[a]tom.entrypoints"
for i in $(seq 1 60); do kill -0 $RP 2>/dev/null || break; sleep 5; done
if kill -0 $RP 2>/dev/null; then stamp "WARNING rocprofv3 did not exit after 300s, forcing"; pkill -TERM -f "[r]ocprofv3"; sleep 20; pkill -KILL -f "[r]ocprofv3|[E]ngineCore|[v]llm serve|[a]tom.entrypoints"; fi
sleep 5
python3 /opt/scripts/analyze_trace.py "$D" "$PHASE_LOG" "$D/summary.json" >> "$L/analyze_${T}.log" 2>&1; stamp "analyze exit=$?"
find "$D" -name '*kernel_trace.csv' -exec gzip -f {} \;
cp -r "$D"/. "$FINAL"/ && stamp "profile $T copied to $FINAL ($(du -sh "$FINAL" | cut -f1))"
