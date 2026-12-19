#!/usr/bin/env bash
# Round 27 publishing: commit an explicit file list and push without force, then verify the remote.
#
#   bash samsum/publish_round27.sh all        # commit + push + verify + record status (default)
#   bash samsum/publish_round27.sh push       # retry only the push (after a network/auth failure)
#
# Commits only when STATUS.json says SUCCESS with validation PASSED. Never force-pushes. When the push
# fails the local commit, publish_error.log and a retry script stay in the output directory.
# ROUND27_PUBLISH_DRYRUN=1 lists the files and touches nothing in git.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${ROUND27_OUT:-outputs/samsum/round27}"
PY="${ROUND27_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
MODE="${1:-all}"
DRY="${ROUND27_PUBLISH_DRYRUN:-0}"
REPO_SLUG="sssyaDavid/pac-rule-interface"
REPORT="实验总结/26-原始DP-ESA与Select-first-PAC-ESA直接对比.md"
SUBJECT="Round 26: Compare original DP-ESA and Select-first PAC-ESA on SAMSum"
STATE="$OUT/publish_state.json"
ERRLOG="$OUT/publish_error.log"
BRANCH=$(git rev-parse --abbrev-ref HEAD)

log() { echo "[$(date '+%F %T')] [publish] $*" | tee -a "$OUT/logs/publish.log"; }
mkdir -p "$OUT/logs"

state_get() { "$PY" -c "import json
try: print(json.load(open('$STATE')).get('$1',''))
except Exception: print('')"; }
state_set() { "$PY" - "$STATE" "$1" "$2" <<'PYEOF'
import json, sys, os
path, key, value = sys.argv[1:4]
try: d = json.load(open(path))
except Exception: d = {}
d[key] = value
json.dump(d, open(path + ".tmp", "w"), indent=2, ensure_ascii=False)
os.replace(path + ".tmp", path)
PYEOF
}
status_set() {  # merge key=value pairs into STATUS.json (values parsed as JSON when possible)
  "$PY" - "$OUT/STATUS.json" "$@" <<'PYEOF'
import json, sys, os, time
path = sys.argv[1]
d = json.load(open(path))
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    try: v = json.loads(v)
    except Exception: pass
    d[k] = v
d["updated"] = time.strftime("%F %T")
json.dump(d, open(path + ".tmp", "w"), indent=2, ensure_ascii=False)
os.replace(path + ".tmp", path)
PYEOF
}
fail() {  # fail <push_status> <message>
  state_set push_status "$1"
  { echo "[$(date '+%F %T')] $1: $2"; } >> "$ERRLOG"
  status_set "git_push_status=\"$1\"" "git_commit=\"$(git rev-parse HEAD)\""
  "$PY" - "$OUT/STATUS.json" "$2" <<'PYEOF'
import json, sys
p, msg = sys.argv[1:3]
d = json.load(open(p)); d.setdefault("error_messages", []).append("publish: " + msg)
json.dump(d, open(p, "w"), indent=2, ensure_ascii=False)
PYEOF
  cat > "$OUT/retry_push_round27.sh" <<EOF
#!/usr/bin/env bash
# Re-run the push for the local Round 27 commit (no force push).
cd "$ROOT" && bash samsum/publish_round27.sh push
EOF
  chmod +x "$OUT/retry_push_round27.sh"
  log "FAILED ($1): $2. Local commit kept; retry with: bash $OUT/retry_push_round27.sh"
}

remote_ok() { local url; url=$(git remote get-url origin); [[ "${url%.git}" == *"$REPO_SLUG" ]]; }

collect_files() {
  files=(
    .gitignore
    samsum/round27_core.py samsum/round27_generate.py samsum/round27_eval.py samsum/round27_official.py
    samsum/round27_report.py samsum/round27_report_text.py samsum/round27_validate.py
    samsum/run_round27.py samsum/publish_round27.sh scripts/run_round27_all.sh
    tests/test_round27.py
    "$REPORT" "实验总结/README.md"
  )
  local name f
  for name in config.json manifest.json protocol_audit.md official_reproduction.json dp_results.json pac_results.json \
              summary.csv paired_comparison.csv paired_comparison_all.json utility_retention.csv privacy_accounting.json \
              runtime_summary.json all_method_results.json evaluation_extras.json per_query_results.csv validation.json \
              environment.json generation_plan.json query_overlap_audit.json STATUS.json; do
    [[ -f "$OUT/$name" ]] && files+=("$OUT/$name")
  done
  for f in "$OUT"/tables/*.md "$OUT"/tables/*.csv "$OUT"/tables/*.tex "$OUT"/figures/*.png "$OUT"/figures/*.pdf; do
    [[ -f "$f" ]] && files+=("$f")
  done
  keep=()
  for f in "${files[@]}"; do
    if [[ ! -f "$f" ]]; then log "missing (skipped): $f"; continue; fi
    if (( $(stat -c %s "$f") > 8000000 )); then log "too large (skipped): $f"; continue; fi
    case "$f" in */text_cache/*|*/arrays/*|*.npz|*.npy|*.safetensors|*.pt|*.bin|*.env|*.pem) log "forbidden type (skipped): $f"; continue;; esac
    keep+=("$f")
  done
}

secret_scan() {
  git diff --cached -U0 | grep -E -n -i \
    '(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gho_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|(api[_-]?key|password|secret|access[_-]?token)["'"'"' ]*[:=] *["'"'"'][^"'"'"']{8,})'
}

do_commit() {
  local exp val
  exp=$("$PY" -c "import json; d=json.load(open('$OUT/STATUS.json')); print(d.get('experiment_status')); print(d.get('validation_status'))")
  val=$(echo "$exp" | tail -1); exp=$(echo "$exp" | head -1)
  if [[ "$exp" != "SUCCESS" || "$val" != "PASSED" ]]; then
    state_set commit_status "skipped_experiment_${exp}_validation_${val}"
    fail "skipped_not_validated" "experiment_status=$exp validation_status=$val; results are not committed."
    return 1
  fi
  if ! remote_ok; then fail "blocked_wrong_remote" "origin is not $REPO_SLUG"; return 1; fi
  if [[ -n "$(git diff --cached --name-only)" ]]; then
    fail "blocked_preexisting_staged_changes" "index already has staged changes: $(git -c core.quotePath=false diff --cached --name-only | tr '\n' ' ')"
    return 1
  fi
  # Record the pre-commit publish state inside the committed STATUS.json.
  status_set "git_push_status=\"pending (commit being created)\"" "git_branch=\"$BRANCH\""
  collect_files
  if [[ "$DRY" == "1" ]]; then
    log "DRY RUN: would add ${#keep[@]} files:"; printf '  %s\n' "${keep[@]}"; return 0
  fi
  git add -- "${keep[@]}"
  local staged extra
  staged=$(git -c core.quotePath=false diff --cached --name-only)
  extra=$(comm -23 <(echo "$staged" | sort) <(printf '%s\n' "${keep[@]}" | sort))
  if [[ -n "$extra" ]]; then
    git reset -q -- "${keep[@]}"; fail "failed_unexpected_staged_files" "unexpected staged files: $extra"; return 1
  fi
  if secret_scan; then
    git reset -q -- "${keep[@]}"; fail "failed_secret_scan" "possible credential in the staged diff; nothing committed"; return 1
  fi
  git diff --cached --stat | tail -5
  if git diff --cached --quiet; then
    state_set commit_status "nothing_to_commit"; log "Nothing new to commit."; return 0
  fi
  if git commit -q -m "$SUBJECT" -m "Experiment status: SUCCESS; automatic validation PASSED (see $OUT/validation.json)." \
        -m "Only code, tests, public summary results, figures, LaTeX tables and the Chinese report are included; model weights, raw teacher text, embeddings and caches stay local."; then
    state_set commit_status "committed"; state_set commit_sha "$(git rev-parse HEAD)"
    log "Committed $(git rev-parse --short HEAD): $SUBJECT"
  else
    fail "failed_git_commit" "git commit failed"; return 1
  fi
}

do_push() {
  local cs; cs=$(state_get commit_status)
  if [[ "$cs" != "committed" && "$cs" != "nothing_to_commit" ]]; then
    log "No commit to push (commit status: ${cs:-none})."; return 1
  fi
  [[ "$DRY" == "1" ]] && return 0
  local attempt ok=0 local_sha remote_sha
  for attempt in 1 2 3; do
    if timeout 180 git fetch -q origin "$BRANCH"; then ok=1; break; fi
    log "git fetch failed (attempt $attempt)"; sleep $((30 * attempt))
  done
  (( ok )) || { fail "failed_fetch" "git fetch failed three times"; return 1; }
  local_sha=$(git rev-parse HEAD); remote_sha=$(git rev-parse "origin/$BRANCH")
  if ! git merge-base --is-ancestor "origin/$BRANCH" HEAD; then
    fail "failed_remote_diverged" "origin/$BRANCH ($remote_sha) is not an ancestor of local HEAD ($local_sha); no force push"
    return 1
  fi
  if [[ "$local_sha" != "$remote_sha" ]]; then
    ok=0
    for attempt in 1 2 3; do
      if timeout 300 git push origin "HEAD:refs/heads/$BRANCH" 2>> "$ERRLOG"; then ok=1; break; fi
      log "git push failed (attempt $attempt)"; sleep $((30 * attempt))
    done
    (( ok )) || { fail "failed_push" "git push failed three times (see publish_error.log)"; return 1; }
  fi
  timeout 180 git fetch -q origin "$BRANCH"
  remote_sha=$(git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
  state_set remote_sha "$remote_sha"
  local verify
  verify=$("$PY" - "$BRANCH" "$local_sha" "$remote_sha" "$REPORT" "$OUT" <<'PYEOF'
import json, subprocess, sys
branch, local, remote, report, out = sys.argv[1:6]
names = set(subprocess.run(["git", "-c", "core.quotePath=false", "ls-tree", "-r", "--name-only", f"origin/{branch}"],
                           capture_output=True, text=True).stdout.splitlines())
contains = subprocess.run(["git", "merge-base", "--is-ancestor", local, f"origin/{branch}"]).returncode == 0
figs = [n for n in names if n.startswith(f"{out}/figures/") and n.endswith(".png")]
tabs = [n for n in names if n.startswith(f"{out}/tables/")]
v = {"local_sha": local, "remote_sha": remote, "remote_branch_contains_commit": contains,
     "report_committed": report in names, "tables_committed": len(tabs),
     "summary_committed": f"{out}/summary.csv" in names, "figures_committed": len(figs),
     "tests_committed": "tests/test_round27.py" in names}
print(json.dumps(v))
PYEOF
)
  "$PY" - "$STATE" "$verify" <<'PYEOF'
import json, sys, os
path, v = sys.argv[1], json.loads(sys.argv[2])
d = json.load(open(path)); d["verification"] = v
json.dump(d, open(path + ".tmp", "w"), indent=2, ensure_ascii=False); os.replace(path + ".tmp", path)
PYEOF
  if echo "$verify" | "$PY" -c "import json,sys; v=json.load(sys.stdin); sys.exit(0 if v['remote_branch_contains_commit'] and v['report_committed'] and v['tables_committed']>0 and v['summary_committed'] and v['figures_committed']>0 and v['tests_committed'] else 1)"; then
    state_set push_status "pushed_verified"
    log "Pushed and verified: $local_sha"
    return 0
  fi
  fail "failed_verification" "remote verification failed: $verify"
  return 1
}

record_final() {
  # Final STATUS.json (local) and a best-effort follow-up commit so the remote copy is current too.
  local sha; sha=$(state_get commit_sha)
  status_set "git_commit=\"$sha\"" "git_push_status=\"pushed_verified\"" "git_branch=\"$BRANCH\"" \
             "remote_url=\"https://github.com/$REPO_SLUG/commit/$sha\""
  git add -- "$OUT/STATUS.json"
  if ! git diff --cached --quiet && [[ "$(git -c core.quotePath=false diff --cached --name-only)" == "$OUT/STATUS.json" ]]; then
    git commit -q -m "Round 26: record final publish status for the SAMSum DP-ESA vs Select-first PAC-ESA run" \
      && timeout 300 git push -q origin "HEAD:refs/heads/$BRANCH" \
      && log "Follow-up status commit pushed: $(git rev-parse --short HEAD)" \
      || log "Follow-up status commit not pushed (main result commit is already verified)"
  fi
}

case "$MODE" in
  all)  do_commit && do_push && record_final ;;
  push) do_push && record_final ;;
  *) echo "usage: $0 all|push"; exit 2 ;;
esac
rc=$?
log "publish finished (exit $rc): push_status=$(state_get push_status)"
exit 0
