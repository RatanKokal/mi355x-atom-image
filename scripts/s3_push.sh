#!/usr/bin/env bash
# Usage: s3_push.sh <local_dir> <relative_s3_prefix>   -> syncs to $S3_DEST/<prefix>/ and verifies total bytes match.
# Exit 0 only if the upload is verified. Without credentials it exits 2 (nothing deleted by callers in that case).
set -uo pipefail
source "$(dirname "$0")/env.sh"
# keys are refreshed out-of-band into $HOME/.aws_env (mode 600); re-read on every upload so long runs outlive one key
[ -f "$HOME/.aws_env" ] && { set -a; . "$HOME/.aws_env"; set +a; }
SRC="$1"; REL="$2"; DEST="$S3_DEST/$REL"
[ -d "$SRC" ] || { echo "s3_push: $SRC missing"; exit 1; }
if [ -z "${AWS_ACCESS_KEY_ID:-}" ]; then echo "s3_push: no AWS credentials in env, upload skipped for $SRC"; exit 2; fi
aws s3 sync "$SRC" "$DEST/" --only-show-errors || { echo "s3_push: sync failed for $SRC"; exit 1; }
local_bytes=$(find "$SRC" -type f -printf '%s\n' | awk '{s+=$1} END{print s+0}')
remote_bytes=$(aws s3 ls "$DEST/" --recursive --summarize | awk '/Total Size/{print $3}')
if [ "$local_bytes" = "${remote_bytes:-x}" ]; then echo "s3_push: verified $REL ($local_bytes bytes)"; exit 0; fi
echo "s3_push: SIZE MISMATCH $REL local=$local_bytes remote=${remote_bytes:-?}"; exit 1
