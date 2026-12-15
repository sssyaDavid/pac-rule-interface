#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY=/home/sleep/miniforge3/envs/tianyu/bin/python
CONFIG="${CONFIG:-banking77/config_round24.yaml}"
if [[ -n "${OUTPUT:-}" ]]; then
  OUTPUT_SET=1
else
  OUTPUT_SET=0
  OUTPUT="outputs/banking77/round24"
fi
SMOKE=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--smoke" || "$arg" == "--smoke-test" ]]; then
    SMOKE=1
  fi
  EXTRA_ARGS+=("$arg")
done
if [[ "$SMOKE" -eq 1 && "$OUTPUT_SET" -eq 0 ]]; then
  OUTPUT="outputs/banking77/round24_smoke"
fi

export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUTPUT/logs" "$OUTPUT/teacher_predictions" "$OUTPUT/figures" "$OUTPUT/checkpoints"

LOCK_FILE="$OUTPUT/run_round24.sh.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "Another Round 24 shell holds $LOCK_FILE" >&2
  exit 1
fi

cleanup() {
  local status=$?
  flock -u 9 || true
  exit "$status"
}
trap cleanup EXIT

START_TS="$(date -Is)"
echo "Round 24 start: $START_TS"
echo "Root: $ROOT"
echo "Python: $PY"
echo "Config: $CONFIG"
echo "Output: $OUTPUT"
echo "Host: $(hostname)"
"$PY" - <<'PY'
from pathlib import Path
import shutil
print("model_exists", Path("/home/sleep/Fzshuo/models/Llama-3.1-8B-Instruct").exists())
usage = shutil.disk_usage("/home/sleep/tianyu")
print("disk_free_gb", round(usage.free / 1024**3, 2))
try:
    import torch
    print("cuda_available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
except Exception as exc:
    print("cuda_probe_error", exc)
PY
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || echo "nvidia-smi failed; continuing without killing other GPU jobs"
fi

STATUS=0
set +e
"$PY" -u banking77/run_round24.py \
  --config "$CONFIG" \
  --output "$OUTPUT" \
  --resume \
  --skip-analyze \
  "${EXTRA_ARGS[@]}"
INFER_STATUS=$?
if [[ "$INFER_STATUS" -eq 0 ]]; then
  "$PY" -u banking77/analyze_round24.py --output "$OUTPUT"
  STATUS=$?
else
  STATUS=$INFER_STATUS
fi
set -e

END_TS="$(date -Is)"
echo "Round 24 end: $END_TS status=$STATUS"

if [[ "$STATUS" -eq 0 ]]; then
  if [[ -f "$OUTPUT/PARTIAL" ]]; then
    echo "PARTIAL $END_TS" > "$OUTPUT/PARTIAL"
  else
    echo "COMPLETED $END_TS" > "$OUTPUT/COMPLETED"
  fi
  rm -f "$OUTPUT/FAILED"
else
  echo "FAILED $END_TS status=$STATUS" > "$OUTPUT/FAILED"
fi

exit "$STATUS"
