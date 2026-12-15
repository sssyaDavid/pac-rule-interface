#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOG_DIR="outputs/banking77/round24/logs"
mkdir -p "$LOG_DIR"
RUN_ID=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/round24_resume_${RUN_ID}.log"
nohup bash banking77/run_round24.sh \
  > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$LOG_DIR/round24.pid"
echo "$LOG_FILE" > "$LOG_DIR/current_log.txt"
echo "PID: $PID"
echo "Log file: $LOG_FILE"
