#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/outputs/banking77/round24}"
echo "=== progress ==="
cat "$OUT/progress.json" 2>/dev/null || echo missing
echo "=== heartbeat ==="
cat "$OUT/heartbeat.json" 2>/dev/null || echo missing
echo "=== pid ==="
PID_FILE="$OUT/logs/round24.pid"
if [[ -f "$PID_FILE" ]]; then
  PID=$(cat "$PID_FILE")
  ps -fp "$PID" || echo "pid $PID not running"
else
  echo "no pid file"
fi
echo "=== log tail ==="
if [[ -f "$OUT/logs/current_log.txt" ]]; then
  LOG=$(cat "$OUT/logs/current_log.txt")
  echo "LOG=$LOG"
  tail -n 30 "$LOG" || true
else
  ls -t "$OUT/logs"/*.log 2>/dev/null | head -1 | xargs -r tail -n 30
fi
