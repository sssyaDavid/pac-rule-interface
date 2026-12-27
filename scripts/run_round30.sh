#!/usr/bin/env bash
# Round 30: tests, smoke, pilot, full experiment, analysis, commit and push.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${ROUND30_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
OUT="outputs/samsum/round30"
mkdir -p logs "$OUT"
exec 9> "$OUT/run.lock"
if ! flock -n 9; then echo "another Round 30 run holds the lock"; exit 1; fi
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$ROOT/.deps:$ROOT/samsum:${PYTHONPATH:-}"
echo "[$(date '+%F %T')] Round 30 start pid $$"

"$PY" tests/test_round30.py -v > "$OUT/tests.log" 2>&1
trc=$?
echo "[$(date '+%F %T')] tests exit $trc"
if [[ $trc -ne 0 ]]; then exit $trc; fi

"$PY" samsum/run_round30.py --mode smoke
src=$?
echo "[$(date '+%F %T')] smoke exit $src"
if [[ $src -ne 0 ]]; then exit $src; fi

"$PY" samsum/run_round30.py --mode pilot
prc=$?
echo "[$(date '+%F %T')] pilot exit $prc"
if [[ $prc -ne 0 ]]; then exit $prc; fi

"$PY" samsum/run_round30.py --mode full
rc=$?
echo "[$(date '+%F %T')] full exit $rc"
if [[ $rc -eq 0 ]]; then
  "$PY" samsum/round30_analysis.py
  arc=$?
  echo "[$(date '+%F %T')] analysis exit $arc"
  if [[ $arc -eq 0 && "${ROUND30_SKIP_PUBLISH:-0}" != "1" ]]; then
    bash samsum/publish_round30.sh all
  fi
  rc=$arc
fi
echo "[$(date '+%F %T')] Round 30 finished rc=$rc"
exit $rc
