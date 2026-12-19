#!/usr/bin/env bash
# Round 27 unified entry point: stages 1-11 (environment ... final validation), then commit + push + remote check.
# Launch:  nohup bash scripts/run_round27_all.sh > logs/round27.log 2>&1 < /dev/null & echo $! > logs/round27.pid
# Restart after an interruption: run the same command again; finished stages and cached queries are skipped.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${ROUND27_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
OUT="${ROUND27_OUT:-outputs/samsum/round27}"
mkdir -p logs "$OUT"
exec 9> "$OUT/run.lock"
if ! flock -n 9; then echo "another Round 27 run holds $OUT/run.lock; exiting"; exit 1; fi
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
echo "[$(date '+%F %T')] Round 27 start (pid $$) on $(hostname), out=$OUT"
"$PY" samsum/run_round27.py --out "$OUT"
rc=$?
echo "[$(date '+%F %T')] pipeline stages exit code $rc"
if [[ "${ROUND27_SKIP_PUBLISH:-0}" == "1" ]]; then echo "publish skipped (ROUND27_SKIP_PUBLISH=1)"; exit $rc; fi
bash samsum/publish_round27.sh all
echo "[$(date '+%F %T')] Round 27 finished; STATUS:"
cat "$OUT/STATUS.json"
exit $rc
