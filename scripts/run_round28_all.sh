#!/usr/bin/env bash
# Round 28 unified entry: tests, cache-only simulations, analysis, report, then commit + push.
# Launch:  nohup bash scripts/run_round28_all.sh > logs/round28.log 2>&1 < /dev/null & echo $! > logs/round28.pid
# Restart: run the same command again; finished stages are skipped.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${ROUND28_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
OUT="${ROUND28_OUT:-outputs/samsum/round28}"
mkdir -p logs "$OUT"
exec 9> "$OUT/run.lock"
if ! flock -n 9; then echo "another Round 28 run holds $OUT/run.lock; exiting"; exit 1; fi
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$ROOT/.deps:$ROOT/samsum:${PYTHONPATH:-}"
echo "[$(date '+%F %T')] Round 28 start (pid $$) on $(hostname), out=$OUT"
"$PY" tests/test_round28.py -v > "$OUT/tests.log" 2>&1
trc=$?
echo "[$(date '+%F %T')] unit tests exit code $trc"
if [[ $trc -ne 0 ]]; then echo "unit tests failed; see $OUT/tests.log"; exit $trc; fi
"$PY" samsum/run_round28.py --out "$OUT"
rc=$?
echo "[$(date '+%F %T')] pipeline exit code $rc"
if [[ "${ROUND28_SKIP_PUBLISH:-0}" == "1" ]]; then echo "publish skipped (ROUND28_SKIP_PUBLISH=1)"; exit $rc; fi
if [[ $rc -eq 0 ]]; then
  bash samsum/publish_round28.sh all
fi
echo "[$(date '+%F %T')] Round 28 finished; STATUS:"
cat "$OUT/STATUS.json"
exit $rc
