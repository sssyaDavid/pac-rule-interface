#!/usr/bin/env bash
# Round 29 unified entry. Survives SSH/Cursor disconnect when launched with nohup.
# Launch:
#   mkdir -p logs/round29
#   nohup bash scripts/round29/run_all.sh > logs/round29/full_run.log 2>&1 < /dev/null &
#   echo $! > logs/round29/run.pid
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${ROUND29_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
OUT="${ROUND29_OUT:-outputs/samsum/round29}"
mkdir -p logs/round29 "$OUT"
exec 9> "$OUT/run.lock"
if ! flock -n 9; then echo "another Round 29 run holds $OUT/run.lock; exiting"; exit 1; fi
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$ROOT/.deps:$ROOT/samsum:${PYTHONPATH:-}"
echo "[$(date '+%F %T')] Round 29 start (pid $$) on $(hostname), out=$OUT"

"$PY" tests/test_round29.py -v > "$OUT/tests.log" 2>&1
trc=$?
echo "[$(date '+%F %T')] unit tests exit code $trc"
if [[ $trc -ne 0 ]]; then echo "unit tests failed; see $OUT/tests.log"; exit $trc; fi

"$PY" samsum/run_round29.py --smoke
src=$?
echo "[$(date '+%F %T')] smoke exit code $src"
if [[ $src -ne 0 ]]; then echo "smoke failed"; exit $src; fi

"$PY" samsum/run_round29.py
rc=$?
echo "[$(date '+%F %T')] pipeline exit code $rc"
if [[ $rc -eq 0 ]]; then
  "$PY" samsum/round29_analysis.py
  arc=$?
  echo "[$(date '+%F %T')] analysis exit code $arc"
  "$PY" samsum/round29_validate.py
  vrc=$?
  echo "[$(date '+%F %T')] validation exit code $vrc"
  if [[ $arc -eq 0 && $vrc -eq 0 && "${ROUND29_SKIP_PUBLISH:-0}" != "1" ]]; then
    bash samsum/publish_round29.sh all
  fi
  rc=$arc
  if [[ $vrc -ne 0 ]]; then rc=$vrc; fi
fi
echo "[$(date '+%F %T')] Round 29 finished"
exit $rc
