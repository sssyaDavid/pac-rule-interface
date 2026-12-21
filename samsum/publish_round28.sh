#!/usr/bin/env bash
# Round 28 publishing: commit an explicit file list and push without force.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${ROUND28_OUT:-outputs/samsum/round28}"
PY="${ROUND28_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
MODE="${1:-all}"
REPO_SLUG="sssyaDavid/pac-rule-interface"
REPORT="实验总结/28-Select-first机制贡献与零信息基线验证.md"
SUBJECT="Round 28: disentangle Select-first representation, PAC covariance calibration and zero-information utility"
STATE="$OUT/publish_state.json"
ERRLOG="$OUT/publish_error.log"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] [publish] $*" | tee -a "$OUT/logs/publish.log"; }

fail() {
  { echo "[$(date '+%F %T')] $1: $2"; } >> "$ERRLOG"
  cat > "$OUT/retry_push_round28.sh" <<EOF
#!/usr/bin/env bash
cd "$ROOT" && bash samsum/publish_round28.sh push
EOF
  chmod +x "$OUT/retry_push_round28.sh"
  log "FAILED ($1): $2. Local commit kept if created; retry with: bash $OUT/retry_push_round28.sh"
}

collect_files() {
  files=(
    .gitignore
    samsum/config_round28.json
    samsum/round28_core.py samsum/round28_dp.py samsum/round28_pac.py
    samsum/round28_zero_mi.py samsum/round28_analysis.py samsum/round28_validate.py
    samsum/run_round28.py samsum/publish_round28.sh
    scripts/run_round28_all.sh tests/test_round28.py
    "$REPORT" "实验总结/README.md"
  )
  local name f
  for name in cache_audit.json round27_reproduction.csv round27_reproduction_audit.md \
              privacy_accounting.json summary.csv statistical_results.json gates.json \
              phase6_diagnostics.json phase6_per_query.csv phase7_fidelity.json \
              privacy_utility_curves.json zero_mi_diagnostics.json zero_mi_theorem.json \
              main_calibration.json runtime_summary.json validation.json STATUS.json \
              experiment_manifest.json remaining_tasks.json progress.json; do
    [[ -f "$OUT/$name" ]] && files+=("$OUT/$name")
  done
  for f in "$OUT"/tables/*.md "$OUT"/tables/*.csv "$OUT"/tables/*.tex "$OUT"/figures/*.png "$OUT"/figures/*.pdf; do
    [[ -f "$f" ]] && files+=("$f")
  done
  keep=()
  for f in "${files[@]}"; do
    [[ -f "$f" ]] || { log "missing (skipped): $f"; continue; }
    if (( $(stat -c %s "$f") > 8000000 )); then log "too large (skipped): $f"; continue; fi
    case "$f" in */text_cache/*|*/arrays/*|*/cache/*|*.npz|*.npy|*.safetensors|*.pt|*.bin|*.env|*.pem)
      log "forbidden type (skipped): $f"; continue;; esac
    keep+=("$f")
  done
}

secret_scan() {
  git diff --cached -U0 | grep -E -n -i \
    '(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY)'
}

do_commit() {
  local exp val
  exp=$("$PY" -c "import json; d=json.load(open('$OUT/STATUS.json')); print(d.get('experiment_status')); print(d.get('validation_status'))")
  val=$(echo "$exp" | tail -1); exp=$(echo "$exp" | head -1)
  if [[ "$exp" != "SUCCESS" || "$val" != "PASSED" ]]; then
    fail "skipped_not_validated" "experiment_status=$exp validation_status=$val"
    return 1
  fi
  if [[ -n "$(git diff --cached --name-only)" ]]; then
    fail "blocked_preexisting_staged_changes" "index already has staged changes"
    return 1
  fi
  collect_files
  git add -- "${keep[@]}"
  if secret_scan; then
    git reset -q -- "${keep[@]}"; fail "failed_secret_scan" "possible credential in staged diff"; return 1
  fi
  if git diff --cached --quiet; then log "Nothing new to commit."; return 0; fi
  if git commit -q -m "$SUBJECT" -m "Cache-only mechanism diagnosis on the Round 27 SAMSum queries. Raw teacher text, embeddings and caches stay local."; then
    log "Committed $(git rev-parse --short HEAD)"
  else
    fail "failed_git_commit" "git commit failed"; return 1
  fi
}

do_push() {
  local attempt ok=0
  for attempt in 1 2 3; do
    if timeout 180 git fetch -q origin "$BRANCH"; then ok=1; break; fi
    sleep $((30 * attempt))
  done
  (( ok )) || { fail "failed_fetch" "git fetch failed"; return 1; }
  if ! git merge-base --is-ancestor "origin/$BRANCH" HEAD; then
    fail "failed_remote_diverged" "remote diverged; no force push"; return 1
  fi
  if [[ "$(git rev-parse HEAD)" != "$(git rev-parse origin/$BRANCH)" ]]; then
    ok=0
    for attempt in 1 2 3; do
      if timeout 300 git push origin "HEAD:refs/heads/$BRANCH" 2>> "$ERRLOG"; then ok=1; break; fi
      sleep $((30 * attempt))
    done
    (( ok )) || { fail "failed_push" "git push failed"; return 1; }
  fi
  log "Push verified locally against origin/$BRANCH"
}

case "$MODE" in
  all) do_commit && do_push ;;
  push) do_push ;;
  *) echo "usage: $0 all|push"; exit 2 ;;
esac
