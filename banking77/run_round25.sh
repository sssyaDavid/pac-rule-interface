#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PATH="$HOME/miniforge3/envs/tianyu/bin:$PATH"
out=outputs/banking77/round25
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
timeout 39600 bash -ec 'python -m banking77.run_round25 && python -m banking77.replay_round25 && python -m banking77.analyze_round25' 2>&1 | tee -a "$out/run.log"
