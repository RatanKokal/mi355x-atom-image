#!/usr/bin/env bash
# Run selected stages; each is independent and resumable (spot sandboxes).
#   Stage names: bench:<arm>  isolated:<arm>  fullrun:<arm>      arms: noatom atom_vllm atom (see ARMS in env.sh)
#   Default order: all benchmarks first (unprofiled), then profiling for every arm.
#   STAGES="bench:noatom isolated:atom" ... overrides.
# After every stage the results are uploaded to $S3_DEST (s3_push.sh verifies sizes). Local raw traces are only
# deleted after a verified upload; without AWS credentials the upload is skipped and everything stays on disk.
set -uo pipefail
source "$(dirname "$0")/env.sh"
if [ -z "${STAGES:-}" ]; then
  STAGES=""; for a in $ARMS; do STAGES="$STAGES bench:$a"; done
  for a in $ARMS; do STAGES="$STAGES isolated:$a fullrun:$a"; done
fi
L=/workspace/logs; mkdir -p "$L" "$RESULTS_DIR/profiles"
stamp() { echo "[$(date +%T)] $*"; }
stop_server() { pkill -f "[v]llm serve"; pkill -f "[a]tom.entrypoints"; pkill -f "[E]ngineCore"; sleep 10; }

do_bench() {   # $1 = arm (unprofiled throughput sweep, 8k/1k)
  local P=$1 T=${1}_8k1k
  local all=1; for c in ${CONCURRENCIES:-1 4 8 16 32 64 128 256}; do [ -f "$RESULTS_DIR/$T/c${c}.json" ] || all=0; done
  if [ "$all" = 1 ] && [ "${SKIP_DONE:-1}" = 1 ]; then stamp "bench $P already done, skipping"; return; fi
  PROFILE=$P setsid nohup /opt/scripts/serve.sh > $L/serve_${P}_8k1k.log 2>&1 < /dev/null &
  for i in $(seq 1 120); do curl -sf localhost:$PORT/v1/models >/dev/null && break; sleep 10; done
  if curl -sf localhost:$PORT/v1/models >/dev/null; then PROFILE=$P /opt/scripts/bench.sh > $L/bench_${P}_8k1k.log 2>&1
  else stamp "server $P failed to start"; fi
  stop_server
  upload "$RESULTS_DIR/$T" "bench/$T"
}
upload() {     # $1 local dir, $2 s3 prefix -> returns 0 only if verified
  /opt/scripts/s3_push.sh "$1" "$2"; local rc=$?; [ $rc = 0 ] && stamp "uploaded $2" || stamp "upload of $2 NOT verified (rc=$rc), files kept on disk"; return $rc
}
do_profile() { # $1 = mode isolated|fullrun, $2 = arm
  local M=$1 P=$2 T=${2}_${1} FINAL=$RESULTS_DIR/profiles/${2}_${1}
  if [ -f "$FINAL/summary.json" ] && [ "${SKIP_DONE:-1}" = 1 ]; then stamp "profile $T already done, skipping"; return; fi
  PROFILE=$P MODE=$M /opt/scripts/profile_server.sh >> $L/profile_${T}.log 2>&1; stamp "profile $T exit=$?"
  stop_server
  if upload "$FINAL" "profiles/$T"; then rm -rf "/workspace/work/profiles/$T"; fi
}

for S in $STAGES; do
  stamp "=== stage $S"
  case "$S" in
    bench:*)    do_bench "${S#bench:}" ;;
    isolated:*) do_profile isolated "${S#isolated:}" ;;
    fullrun:*)  do_profile fullrun  "${S#fullrun:}" ;;
    *) stamp "unknown stage $S" ;;
  esac
  stamp "=== stage $S finished"
done
mkdir -p "$RESULTS_DIR/logs" && cp -r "$L"/. "$RESULTS_DIR/logs/" 2>/dev/null
upload "$RESULTS_DIR/logs" "logs"
stamp "ALL DONE"
