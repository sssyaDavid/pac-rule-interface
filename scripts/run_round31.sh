#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${ROUND31_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
OUT="outputs/samsum/round31"
mkdir -p logs "$OUT"
exec 9> "$OUT/run.lock"
if ! flock -n 9; then echo "another Round 31 run holds the lock"; exit 1; fi
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$ROOT/.deps:$ROOT/samsum:${PYTHONPATH:-}"
echo "[$(date '+%F %T')] Round 31 start pid $$"
"$PY" tests/test_round31.py -v > "$OUT/tests.log" 2>&1
trc=$?
echo "[$(date '+%F %T')] tests exit $trc"
if [[ $trc -ne 0 ]]; then exit $trc; fi
"$PY" samsum/run_round31.py --mode smoke
src=$?
echo "[$(date '+%F %T')] smoke exit $src"
if [[ $src -ne 0 ]]; then exit $src; fi
"$PY" samsum/run_round31.py --mode full
rc=$?
echo "[$(date '+%F %T')] full exit $rc"
if [[ $rc -eq 0 ]]; then
  "$PY" samsum/round31_analysis.py
  arc=$?
  echo "[$(date '+%F %T')] analysis exit $arc"
  if [[ $arc -eq 0 && "${ROUND31_SKIP_PUBLISH:-0}" != "1" ]]; then
    bash samsum/publish_round31.sh all
  fi
  rc=$arc
fi
echo "[$(date '+%F %T')] Round 31 finished rc=$rc"
exit $rc
