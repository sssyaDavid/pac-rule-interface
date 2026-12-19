#!/usr/bin/env bash
# Round 26 full pipeline.
#
#   bash samsum/run_round26.sh            # start in the background with nohup (default)
#   bash samsum/run_round26.sh --foreground   # run the pipeline in this shell
#
# Steps: 1 environment validation, 2 unit + smoke tests, 3 Round 17 reproduction,
# 4 main experiments, 5 privacy-utility curve, 6 session scaling, 7 statistics,
# 8 figures, 9 Chinese report, 10 integrity validation, 11 git commit, 12 git push.
# Completed steps (markers in outputs/samsum/round26/stages) and completed
# simulation cells are skipped on resume.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${ROUND26_OUT:-outputs/samsum/round26}"
LOGDIR="$OUT/logs"
STAGES="$OUT/stages"
PY="${ROUND26_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
BUDGET_SECONDS="${ROUND26_BUDGET_SECONDS:-39600}"   # 11 hours
HEARTBEAT_SECONDS="${ROUND26_HEARTBEAT_SECONDS:-300}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$LOGDIR" "$STAGES"

if [[ "${1:-}" != "--foreground" ]]; then
  if [[ -f "$LOGDIR/round26.pid" ]] && kill -0 "$(cat "$LOGDIR/round26.pid")" 2>/dev/null; then
    echo "Round 26 pipeline already running with PID $(cat "$LOGDIR/round26.pid")."
    exit 1
  fi
  RUN_ID=$(date +%Y%m%d_%H%M%S)
  LOG="$ROOT/$LOGDIR/round26_${RUN_ID}.log"
  nohup setsid nice -n 10 bash "$ROOT/samsum/run_round26.sh" --foreground > "$LOG" 2>&1 < /dev/null &
  PID=$!
  echo "$PID" > "$LOGDIR/round26.pid"
  echo "$LOG" > "$LOGDIR/current_log.txt"
  echo "PID: $PID"
  echo "Log: $LOG"
  exit 0
fi

exec 9>"$OUT/run.lock"
if ! flock -n 9; then
  echo "Another Round 26 pipeline holds $OUT/run.lock; exiting."
  exit 1
fi
echo $$ > "$LOGDIR/round26.pid"

log() { echo "[$(date '+%F %T')] $*"; }

# ---- compute budget across resumes ----------------------------------------
BUDGET_JSON="$OUT/budget.json"
USED0=$("$PY" -c "import json,sys
try: print(int(json.load(open('$BUDGET_JSON'))['used_seconds']))
except Exception: print(0)")
FIRST_START=$("$PY" -c "import json,datetime
try: print(json.load(open('$BUDGET_JSON'))['first_start'])
except Exception: print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'))")
SEG_START=$(date +%s)
REMAINING=$((BUDGET_SECONDS - USED0))
if (( REMAINING < 0 )); then REMAINING=0; fi
export ROUND26_DEADLINE=$((SEG_START + REMAINING))
log "Pipeline start. Budget used so far ${USED0}s, remaining ${REMAINING}s, deadline $(date -d @"$ROUND26_DEADLINE" '+%F %T')."

write_budget() {
  local now used
  now=$(date +%s); used=$((USED0 + now - SEG_START))
  "$PY" - "$BUDGET_JSON" "$used" "$FIRST_START" "$BUDGET_SECONDS" <<'PYEOF'
import json, sys, datetime
path, used, first, budget = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
json.dump({"first_start": first, "used_seconds": used, "budget_seconds": budget,
           "updated": datetime.datetime.now().astimezone().isoformat(timespec="seconds")},
          open(path + ".tmp", "w"), indent=2)
import os; os.replace(path + ".tmp", path)
PYEOF
}

heartbeat() {
  while true; do
    write_budget
    "$PY" - "$OUT" "$$" <<'PYEOF'
import json, os, sys, datetime
out, pid = sys.argv[1], int(sys.argv[2])
def rd(name, default=None):
    try: return json.load(open(os.path.join(out, name)))
    except Exception: return default
try: stage = open(os.path.join(out, "current_stage.txt")).read().strip()
except Exception: stage = None
prog = rd("progress.json", {}) or {}
cur = (prog.get("stages") or {}).get(prog.get("current_stage") or "", {})
hb = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "pid": pid,
      "pipeline_step": stage, "simulation_stage": prog.get("current_stage"),
      "cells_done": cur.get("cells_done"), "cells_total": cur.get("cells_total"),
      "stage_eta": cur.get("eta"), "budget": rd("budget.json"), "load_average": os.getloadavg()}
json.dump(hb, open(os.path.join(out, "heartbeat.json.tmp"), "w"), indent=2)
os.replace(os.path.join(out, "heartbeat.json.tmp"), os.path.join(out, "heartbeat.json"))
PYEOF
    sleep "$HEARTBEAT_SECONDS"
  done
}
heartbeat &
HB_PID=$!
trap 'kill $HB_PID 2>/dev/null; write_budget' EXIT

: > "$OUT/failed_steps.txt"

# run_step N NAME FATAL CMD...  (exit 3 from CMD = partial: no marker, no retry)
run_step() {
  local n="$1" name="$2" fatal="$3"; shift 3
  local marker="$STAGES/${n}_${name}.done"
  if [[ -f "$marker" ]]; then log "Step $n $name already done; skipping."; return 0; fi
  echo "$n $name" > "$OUT/current_stage.txt"
  local attempt rc
  for attempt in 1 2 3; do
    log "Step $n $name (attempt $attempt)"
    "$@"; rc=$?
    if (( rc == 0 )); then date '+%F %T' > "$marker"; log "Step $n $name done."; return 0; fi
    if (( rc == 3 )); then log "Step $n $name stopped by the compute budget (partial)."; echo "$n $name partial" >> "$OUT/failed_steps.txt"; return 0; fi
    log "Step $n $name failed with exit $rc."
    (( attempt < 3 )) && sleep $((20 * attempt))
  done
  echo "$n $name" >> "$OUT/failed_steps.txt"
  if [[ "$fatal" == "fatal" ]]; then
    log "Fatal step $n $name failed three times; skipping the experiments but still recording status."
    return 1
  fi
  return 0
}

# Analysis steps always rerun (they are cheap and must see the latest cells).
rm -f "$STAGES"/07_* "$STAGES"/08_* "$STAGES"/09_* "$STAGES"/10_*

CORE_OK=1
run_step 01 environment fatal "$PY" samsum/run_round26.py validate-env || CORE_OK=0
if (( CORE_OK )); then
  run_step 02 tests fatal bash -c "\"$PY\" -m unittest tests.test_round26 -v && \"$PY\" samsum/run_round26.py smoke" || CORE_OK=0
fi
if (( CORE_OK )); then
  run_step 03 reproduction fatal "$PY" samsum/run_round26.py reproduce || CORE_OK=0
fi
if (( CORE_OK )); then
  run_step 04 main nonfatal "$PY" samsum/run_round26.py run --stage main
  run_step 05 curve nonfatal "$PY" samsum/run_round26.py run --stage curve
  run_step 06 scaling nonfatal "$PY" samsum/run_round26.py run --stage scaling
  run_step 07 statistics nonfatal "$PY" samsum/analyze_round26.py stats
  run_step 08 figures nonfatal "$PY" samsum/analyze_round26.py figures
  run_step 09 report nonfatal "$PY" samsum/analyze_round26.py report
fi
run_step 10 validation nonfatal "$PY" samsum/analyze_round26.py validate
echo "11 commit" > "$OUT/current_stage.txt"
bash samsum/publish_round26.sh commit
echo "12 push" > "$OUT/current_stage.txt"
bash samsum/publish_round26.sh push
echo "finished" > "$OUT/current_stage.txt"
log "Pipeline finished. Status: $(cat "$OUT/publish_status.json" 2>/dev/null | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print(d.get("experiment_status"), d.get("git_push_status"))' 2>/dev/null)"
