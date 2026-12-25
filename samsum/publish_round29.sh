#!/usr/bin/env bash
# Round 29 publishing: commit an explicit file list and push without force.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${ROUND29_OUT:-outputs/samsum/round29}"
MODE="${1:-all}"
REPORT="实验总结/29-面向决策效用的PAC隐私聚合优化.md"
SUBJECT="Round 29: decision-aware PAC privacy optimization for candidate selection utility"
STATE="$OUT/publish_state.json"
ERRLOG="$OUT/publish_error.log"
mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] [publish] $*" | tee -a "$OUT/logs/publish.log"; }

fail() {
  { echo "[$(date '+%F %T')] $1: $2"; } >> "$ERRLOG"
  cat > "$OUT/retry_push_round29.sh" <<EOF
#!/usr/bin/env bash
cd "$ROOT" && bash samsum/publish_round29.sh push
EOF
  chmod +x "$OUT/retry_push_round29.sh"
  log "FAILED ($1): $2. Local commit kept if created; retry with: bash $OUT/retry_push_round29.sh"
}

collect_files() {
  files=(
    .gitignore
    configs/round29/config_round29.json
    samsum/config_round29.json
    samsum/round29_core.py samsum/round29_gauss.py samsum/round29_discrete.py
    samsum/run_round29.py samsum/round29_analysis.py samsum/round29_validate.py
    samsum/publish_round29.sh
    scripts/run_round29_all.sh scripts/round29/run_all.sh
    tests/test_round29.py
    "$REPORT" "实验总结/README.md"
    outputs/samsum/round29/cache_audit.json
    outputs/samsum/round29/experiment_audit.md
    outputs/samsum/round29/preregistration.json
    outputs/samsum/round29/mathematical_notes.md
    outputs/samsum/round29/related_work_audit.md
    outputs/samsum/round29/phase_a_baselines.json
    outputs/samsum/round29/main_gaussian_results.json
    outputs/samsum/round29/main_discrete_results.json
    outputs/samsum/round29/privacy_sweep.json
    outputs/samsum/round29/budget_allocation.json
    outputs/samsum/round29/never_winning_analysis.json
    outputs/samsum/round29/math_checks.json
    outputs/samsum/round29/privacy_feasibility_main.json
    outputs/samsum/round29/projection_diagnostics.json
    outputs/samsum/round29/ranking_stability.json
    outputs/samsum/round29/statistical_results.json
    outputs/samsum/round29/validation.json
    outputs/samsum/round29/status.json
    outputs/samsum/round29/truncated_projection.json
    outputs/samsum/round29/posterior_adaptive_discrete.json
    outputs/samsum/round29/utility_meta.json
    outputs/samsum/round29/runtime_pipeline.json
  )
  local f
  for f in outputs/samsum/round29/tables/* outputs/samsum/round29/figures/*; do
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
    printf '{"upload_status":"pushed","commit":"%s"}\n' "$(git rev-parse HEAD)" > "$STATE"
  else
    fail push "git push failed"
    printf '{"upload_status":"failed","commit":"%s"}\n' "$(git rev-parse HEAD)" > "$STATE"
    exit 1
  fi
fi
