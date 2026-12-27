#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="outputs/samsum/round30"
MODE="${1:-all}"
REPORT="实验总结/30-贝叶斯解码与自适应语义One-hot PAC.md"
SUBJECT="Round 30: Bayesian decoding, adaptive privacy allocation and semantic-aware One-hot PAC"
mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] [publish] $*" | tee -a "$OUT/logs/publish.log"; }

collect_files() {
  files=(
    .gitignore
    configs/round30/config_round30.json
    samsum/round30_core.py samsum/round30_bayesian.py samsum/round30_budget.py
    samsum/round30_semantic.py samsum/run_round30.py samsum/round30_analysis.py
    samsum/publish_round30.sh scripts/run_round30.sh tests/test_round30.py
    "$REPORT" "实验总结/README.md"
  )
  local f
  for f in \
    outputs/samsum/round30/cache_audit.json \
    outputs/samsum/round30/reproduction_check.json \
    outputs/samsum/round30/budget_schedules.json \
    outputs/samsum/round30/baselines.json \
    outputs/samsum/round30/main_results.json \
    outputs/samsum/round30/privacy_sweep.json \
    outputs/samsum/round30/entropy_sensitivity.json \
    outputs/samsum/round30/statistical_results.json \
    outputs/samsum/round30/mathematical_notes.md \
    outputs/samsum/round30/runtime.json \
    outputs/samsum/round30/progress.json \
    outputs/samsum/round30/status.json \
    outputs/samsum/round30/analysis_done.json
  do
    [[ -f "$f" ]] && files+=("$f")
  done
  for f in outputs/samsum/round30/tables/* outputs/samsum/round30/figures/*; do
    [[ -f "$f" ]] && files+=("$f")
  done
}

if [[ "$MODE" == "all" || "$MODE" == "commit" ]]; then
  collect_files
  existing=()
  for f in "${files[@]}"; do
    [[ -e "$f" ]] && existing+=("$f")
  done
  git add -- "${existing[@]}"
  if git diff --cached --quiet; then
    log "nothing staged"
  else
    git commit -m "$(cat <<EOF
${SUBJECT}

EOF
)"
    log "committed $(git rev-parse HEAD)"
  fi
fi

if [[ "$MODE" == "all" || "$MODE" == "push" ]]; then
  if git push origin HEAD; then
    log "pushed $(git rev-parse HEAD)"
  else
    log "push failed; retry: bash samsum/publish_round30.sh push"
    exit 1
  fi
fi
