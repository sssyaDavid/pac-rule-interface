#!/usr/bin/env bash
# Show Round 26 pipeline status: PID, step, heartbeat, progress/ETA, log tail.
#   bash samsum/monitor_round26.sh          # one snapshot
#   watch -n 30 bash samsum/monitor_round26.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/${ROUND26_OUT:-outputs/samsum/round26}"
PY="${ROUND26_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
echo "=== process ==="
if [[ -f "$OUT/logs/round26.pid" ]]; then
  PID=$(cat "$OUT/logs/round26.pid")
  if kill -0 "$PID" 2>/dev/null; then
    ps -o pid,etime,pcpu,pmem,cmd -p "$PID" | cut -c1-150
    echo "workers: $(pgrep -f 'samsum/run_round26.py' | wc -l) python processes"
  else
    echo "PID $PID is not running"
  fi
else
  echo "no PID file"
fi
echo "=== current step ==="; cat "$OUT/current_stage.txt" 2>/dev/null || echo none
echo "=== heartbeat ==="; cat "$OUT/heartbeat.json" 2>/dev/null || echo none
echo "=== progress ==="
"$PY" - "$OUT" <<'PYEOF'
import json, os, sys
out = sys.argv[1]
try: p = json.load(open(os.path.join(out, "progress.json")))
except Exception: print("none"); sys.exit()
for name, s in (p.get("stages") or {}).items():
    print(f"{name:8s} {s.get('cells_done')}/{s.get('cells_total')} cells, failed {s.get('cells_failed')}, "
          f"budget-skipped {s.get('cells_skipped_budget')}, ETA {s.get('eta')}, finished {s.get('finished', '-')}")
PYEOF
echo "=== completed steps ==="; ls "$OUT/stages" 2>/dev/null | tr '\n' ' '; echo
echo "=== publish status ==="; cat "$OUT/publish_status.json" 2>/dev/null || echo "not yet"
echo "=== log tail ==="
LOG=$(cat "$OUT/logs/current_log.txt" 2>/dev/null)
[[ -n "$LOG" ]] && { echo "LOG=$LOG"; tail -n 25 "$LOG"; }
