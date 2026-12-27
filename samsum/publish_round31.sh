#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="outputs/samsum/round31"
MODE="${1:-all}"
REPORT="实验总结/31-Bayesian信息价值与One-hot PAC优化.md"
SUBJECT="Round 31: Bayesian value-of-information optimization and session-level decision analysis for One-hot PAC"
mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] [publish] $*" | tee -a "$OUT/logs/publish.log"; }

if [[ "$MODE" == "all" || "$MODE" == "commit" ]]; then
  files=(
    .gitignore configs/round31/config_round31.json
    samsum/round31_core.py samsum/round31_bayesian.py samsum/round31_voi.py
    samsum/round31_crossquery.py samsum/round31_semantic.py
    samsum/run_round31.py samsum/round31_analysis.py samsum/publish_round31.sh
    scripts/run_round31.sh tests/test_round31.py
    "$REPORT" "实验总结/README.md"
    outputs/samsum/round31/pre_registration.md
    outputs/samsum/round31/mathematical_notes.md
    outputs/samsum/round31/proofs.tex
  )
  for f in outputs/samsum/round31/*.json outputs/samsum/round31/tables/* outputs/samsum/round31/figures/*; do
    [[ -f "$f" ]] && files+=("$f")
  done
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
    log "push failed; retry: bash samsum/publish_round31.sh push"
    exit 1
  fi
fi
