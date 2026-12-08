#!/usr/bin/env bash
# Run selected stages, each independent so a restarted (e.g. spot) sandbox can resume.
#   STAGES="bench:aiter bench:baseline profile:aiter profile:baseline"   (default: all four)
# After each stage the results sit in $RESULTS_DIR; copy them off before the next one.
set -uo pipefail
source "$(dirname "$0")/env.sh"
STAGES="${STAGES:-bench:aiter bench:baseline profile:aiter profile:baseline}"
L=/workspace/logs; mkdir -p "$L" "$RESULTS_DIR/profiles"
stamp() { echo "[$(date +%T)] $*"; }
stop_server() { pkill -f "[v]llm serve"; pkill -f "[E]ngineCore"; sleep 10; }

do_bench() {   # $1 = aiter|baseline
  local P=$1 T=${1}_8k1k
  local all=1; for c in ${CONCURRENCIES:-1 4 8 16 32 64 128 256}; do [ -f "$RESULTS_DIR/$T/c${c}.json" ] || all=0; done
  if [ "$all" = 1 ] && [ "${SKIP_DONE:-1}" = 1 ]; then stamp "bench $P already done, skipping"; return; fi
  PROFILE=$P setsid nohup /opt/scripts/serve.sh > $L/serve_${P}_8k1k.log 2>&1 < /dev/null &
  for i in $(seq 1 90); do curl -sf localhost:$PORT/v1/models >/dev/null && break; sleep 10; done
  if curl -sf localhost:$PORT/v1/models >/dev/null; then
    PROFILE=$P /opt/scripts/bench.sh > $L/bench_${P}_8k1k.log 2>&1
  else stamp "server $P failed to start"; fi
  stop_server
}
do_profile() { # $1 = aiter|baseline. Traces go to local disk first; only the final files are copied to the results volume.
  local P=$1 FINAL=$RESULTS_DIR/profiles/${1}_8k1k D=/workspace/work/profiles/${1}_8k1k
  if [ -f "$FINAL/summary.json" ] && [ "${SKIP_DONE:-1}" = 1 ]; then stamp "profile $P already done, skipping"; return; fi
  rm -rf "$D" /workspace/.rocprofv3; mkdir -p "$D" "$FINAL"
  PROFILE=$P PHASE_LOG=$D/phases.jsonl timeout 3000 rocprofv3 --kernel-trace --output-format csv -d "$D" -o kt \
    -- python3 /opt/scripts/profile_run.py > $L/profile_${P}_8k1k.log 2>&1
  stamp "profile $P exit=$?"
  python3 /opt/scripts/analyze_trace.py "$D/kt_kernel_trace.csv" "$D/phases.jsonl" "$D/summary.json" >> $L/analyze_$P.log 2>&1
  gzip -f "$D/kt_kernel_trace.csv"
  cp -r "$D"/. "$FINAL"/ && stamp "profile $P copied to $FINAL"
}

for S in $STAGES; do
  stamp "=== stage $S"
  case "$S" in
    bench:*)   do_bench   "${S#bench:}"   ;;
    profile:*) do_profile "${S#profile:}" ;;
    *) stamp "unknown stage $S" ;;
  esac
  stamp "=== stage $S finished"
done
mkdir -p "$RESULTS_DIR/logs" && cp -r "$L"/. "$RESULTS_DIR/logs/" 2>/dev/null
stamp "ALL DONE"
