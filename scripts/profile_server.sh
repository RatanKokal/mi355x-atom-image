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

# Shutdown. rocprofv3 1.x is loaded INTO each process of the server tree (server -> EngineCore -> worker); on SIGINT each
# process flushes + writes its CSV within about a second ("output generation"), but ATOM's own handler then does not exit
# (it sleeps inside the profiler's signal handler, and ignores SIGTERM too). So: one SIGINT to every process in the tree,
# wait for a clean exit, and if processes linger, only KILL them once the trace CSV exists and has stopped growing.
descendants() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done; }
PIDS="$RP $(descendants $RP | tr '\n' ' ')"
stamp "shutdown: signalling process tree: $PIDS"
for p in $PIDS; do kill -INT "$p" 2>/dev/null; done
alive() { local p; for p in $PIDS; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
for i in $(seq 1 12); do alive || break; sleep 5; done
if alive; then
  # wait until the trace is written and stable (size unchanged for 3 consecutive 10s checks, i.e. conversion finished)
  last=-1; stable=0
  for i in $(seq 1 360); do
    sz=$(find "$D" -name '*kernel_trace.csv' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print s+0}')
    if [ "$sz" -gt 0 ] && [ "$sz" = "$last" ]; then stable=$((stable+1)); else stable=0; fi
    last=$sz; [ $stable -ge 3 ] && break; alive || break; sleep 10
  done
  if [ "$stable" -ge 3 ]; then stamp "trace flushed (${last} bytes) but processes did not exit on SIGINT; killing the tree"
  else stamp "ERROR: no stable trace CSV after 1h (size=${last}); killing, results will be incomplete"; fi
  for p in $PIDS; do kill -KILL "$p" 2>/dev/null; done
fi
sleep 5
python3 /opt/scripts/analyze_trace.py "$D" "$PHASE_LOG" "$D/summary.json" >> "$L/analyze_${T}.log" 2>&1; stamp "analyze exit=$?"
find "$D" -name '*kernel_trace.csv' -exec gzip -f {} \;
cp -r "$D"/. "$FINAL"/ && stamp "profile $T copied to $FINAL ($(du -sh "$FINAL" | cut -f1))"
