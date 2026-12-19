#!/usr/bin/env bash
# Round 26 publishing: commit explicit result files and push without force.
#
#   bash samsum/publish_round26.sh commit   # step 11
#   bash samsum/publish_round26.sh push     # step 12 (push + remote verification)
#
# Reads outputs/samsum/round26/integrity.json. FAILED results are not committed.
# PARTIAL results are committed with a [PARTIAL] subject. Remote divergence stops
# the upload and keeps the local commit. Writes outputs/samsum/round26/publish_status.json.
# ROUND26_PUBLISH_DRYRUN=1 lists what would be committed and touches nothing in git.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${ROUND26_OUT:-outputs/samsum/round26}"
PY="${ROUND26_PY:-$HOME/miniforge3/envs/tianyu/bin/python}"
MODE="${1:-all}"
DRY="${ROUND26_PUBLISH_DRYRUN:-0}"
REPO_SLUG="sssyaDavid/pac-rule-interface"
REPORT="实验总结/26-PAC与DP直接效用对比.md"
SUBJECT="Round 26: Direct PAC vs DP comparison with finite-world Gaussian calibration and session-level utility analysis"
STATE="$OUT/publish_state.json"

log() { echo "[$(date '+%F %T')] [publish] $*"; }

state_get() { "$PY" -c "import json,sys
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

write_status() {
  # Assemble publish_status.json from pipeline files and the publish state.
  "$PY" - "$OUT" "$STATE" "$REPO_SLUG" "$REPORT" <<'PYEOF'
import json, os, sys, datetime, urllib.parse
out, state_path, slug, report = sys.argv[1:5]
def rd(p, default=None):
    try: return json.load(open(p))
    except Exception: return default
st = rd(state_path, {}) or {}
integ = rd(os.path.join(out, "integrity.json"), {}) or {}
budget = rd(os.path.join(out, "budget.json"), {}) or {}
stages_dir = os.path.join(out, "stages")
completed = sorted(f[:-5] for f in os.listdir(stages_dir) if f.endswith(".done")) if os.path.isdir(stages_dir) else []
try:
    failed = [l.strip() for l in open(os.path.join(out, "failed_steps.txt")) if l.strip()]
except Exception:
    failed = []
for k in ("commit_status", "push_status"):
    if st.get(k, "").startswith(("failed", "skipped", "blocked")):
        failed.append(f"{k}: {st[k]}")
if st.get("commit_status") in ("committed", "nothing_to_commit"):
    completed.append("11_commit")
if st.get("push_status") in ("pushed_verified", "already_up_to_date"):
    completed.append("12_push")
sha = st.get("commit_sha") or None
url = (f"https://github.com/{slug}/blob/{sha}/" + urllib.parse.quote(report)) if sha and st.get("push_status") in ("pushed_verified", "already_up_to_date") else None
now = datetime.datetime.now().astimezone()
first = budget.get("first_start")
status = {
    "experiment_status": integ.get("status", "UNKNOWN"),
    "completed_tasks": completed,
    "failed_tasks": failed,
    "start_time": first,
    "finish_time": now.isoformat(timespec="seconds"),
    "runtime": budget.get("used_seconds"),
    "runtime_note": "compute seconds used by the pipeline across resumes",
    "git_commit_sha": sha,
    "git_branch": st.get("branch"),
    "git_push_status": st.get("push_status") or st.get("commit_status") or "not_started",
    "git_commit_status": st.get("commit_status"),
    "github_report_url": url,
    "remote_commit_sha": st.get("remote_sha"),
    "verification": st.get("verification"),
    "errors": st.get("errors"),
}
json.dump(status, open(os.path.join(out, "publish_status.json"), "w"), indent=2, ensure_ascii=False)
print(json.dumps(status, indent=2, ensure_ascii=False))
PYEOF
}

STATUS=$("$PY" -c "import json
try: print(json.load(open('$OUT/integrity.json'))['status'])
except Exception: print('MISSING')")
BRANCH=$(git rev-parse --abbrev-ref HEAD)
state_set branch "$BRANCH"

remote_ok() {
  local url; url=$(git remote get-url origin)
  [[ "${url%.git}" == *"$REPO_SLUG" ]]
}

do_commit() {
  if [[ "$STATUS" == "FAILED" || "$STATUS" == "MISSING" ]]; then
    log "Integrity status $STATUS: results are not committed."
    state_set commit_status "skipped_failed_validation"
    return 0
  fi
  if ! remote_ok; then
    log "origin is not $REPO_SLUG; refusing to commit for upload."
    state_set commit_status "blocked_wrong_remote"; return 0
  fi
  if [[ -n "$(git diff --cached --name-only)" ]]; then
    log "The index already has staged changes; refusing to mix them into the Round 26 commit."
    git diff --cached --name-only
    state_set commit_status "blocked_preexisting_staged_changes"; return 0
  fi
  local files=(
    samsum/round26_core.py samsum/run_round26.py samsum/analyze_round26.py samsum/config_round26.json
    samsum/run_round26.sh samsum/monitor_round26.sh samsum/resume_round26.sh samsum/publish_round26.sh
    tests/test_round26.py
    "$REPORT" "实验总结/README.md"
  )
  local name
  for name in summary.json table.md method_results.csv comparisons.csv privacy_utility_curve.csv curve_methods.csv \
              session_scaling.csv session_level.csv gates.csv statistical_results.json round16_manifest.json \
              config.json environment.json integrity.json progress.json remaining_tasks.json cache_choice.json \
              failures.json reproduction/reproduction.json reproduction/round17_legacy_rerun.json \
              reproduction/round17_rebuilt_rerun.json; do
    [[ -f "$OUT/$name" ]] && files+=("$OUT/$name")
  done
  local f
  for f in "$OUT"/figures/*.png "$OUT"/figures/*.pdf; do [[ -f "$f" ]] && files+=("$f"); done
  # Size guard: no large binaries.
  local keep=()
  for f in "${files[@]}"; do
    if [[ ! -f "$f" ]]; then log "missing (skipped): $f"; continue; fi
    if (( $(stat -c %s "$f") > 10000000 )); then log "too large (skipped): $f"; continue; fi
    keep+=("$f")
  done
  if [[ "$DRY" == "1" ]]; then
    log "DRY RUN: would add ${#keep[@]} files:"; printf '  %s\n' "${keep[@]}"
    state_set commit_status "dry_run"; return 0
  fi
  git add -- "${keep[@]}"
  # Only the explicit files may be staged.
  local staged extra
  staged=$(git -c core.quotePath=false diff --cached --name-only)
  extra=$(comm -23 <(echo "$staged" | sort) <(printf '%s\n' "${keep[@]}" | sort))
  if [[ -n "$extra" ]]; then
    log "Unexpected staged files: $extra"; git reset -q -- "${keep[@]}"
    state_set commit_status "failed_unexpected_staged_files"; return 0
  fi
  if git diff --cached -U0 | grep -E -n -i \
      '(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gho_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|(api[_-]?key|password|secret|access[_-]?token)["'"'"' ]*[:=] *["'"'"'][^"'"'"']{8,})' ; then
    log "Possible credential in the staged diff; unstaging and stopping."
    git reset -q -- "${keep[@]}"
    state_set commit_status "failed_secret_scan"; return 0
  fi
  log "Staged diff:"; git diff --cached --stat
  if [[ -z "$staged" ]] || git diff --cached --quiet; then
    log "Nothing new to commit."
    state_set commit_status "nothing_to_commit"
    state_set commit_sha "$(git rev-parse HEAD)"
    return 0
  fi
  local subject="$SUBJECT" body
  if [[ "$STATUS" == "PARTIAL" ]]; then
    subject="[PARTIAL] $SUBJECT"
    body=$("$PY" -c "import json
d=json.load(open('$OUT/integrity.json'))
print('PARTIAL: not every configured cell finished within the compute budget.')
print('Missing cells per stage:', d.get('missing_cells'))")
  else
    body="All configured cells completed; integrity validation passed."
  fi
  if git commit -q -m "$subject" -m "$body" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; then
    state_set commit_status "committed"
    state_set commit_sha "$(git rev-parse HEAD)"
    log "Committed $(git rev-parse --short HEAD): $subject"
  else
    state_set commit_status "failed_git_commit"
  fi
}

do_push() {
  local cs; cs=$(state_get commit_status)
  if [[ "$cs" != "committed" && "$cs" != "nothing_to_commit" ]]; then
    log "No commit to push (commit status: ${cs:-none})."
    state_set push_status "skipped_${cs:-no_commit}"; return 0
  fi
  if [[ "$DRY" == "1" ]]; then state_set push_status "dry_run"; return 0; fi
  local attempt ok=0
  for attempt in 1 2 3; do
    if timeout 180 git fetch -q origin "$BRANCH"; then ok=1; break; fi
    log "git fetch failed (attempt $attempt)"; sleep $((30 * attempt))
  done
  if (( ! ok )); then state_set push_status "failed_fetch"; state_set errors "git fetch failed 3 times"; return 0; fi
  local local_sha remote_sha
  local_sha=$(git rev-parse HEAD)
  remote_sha=$(git rev-parse "origin/$BRANCH")
  if ! git merge-base --is-ancestor "origin/$BRANCH" HEAD; then
    log "Remote $BRANCH has commits not in the local branch; keeping the local commit and stopping."
    state_set push_status "failed_remote_diverged"
    state_set errors "origin/$BRANCH ($remote_sha) is not an ancestor of local HEAD ($local_sha); no force push."
    return 0
  fi
  if [[ "$local_sha" != "$remote_sha" ]]; then
    ok=0
    for attempt in 1 2 3; do
      if timeout 300 git push origin "HEAD:refs/heads/$BRANCH"; then ok=1; break; fi
      log "git push failed (attempt $attempt)"; sleep $((30 * attempt))
    done
    if (( ! ok )); then state_set push_status "failed_push"; state_set errors "git push failed 3 times"; return 0; fi
  fi
  # Verification against the remote.
  timeout 180 git fetch -q origin "$BRANCH"
  remote_sha=$(git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
  state_set remote_sha "$remote_sha"
  local verify
  verify=$("$PY" - "$BRANCH" "$local_sha" "$remote_sha" "$REPORT" "$OUT" <<'PYEOF'
import json, subprocess, sys
branch, local, remote, report, out = sys.argv[1:6]
names = set(subprocess.run(["git", "ls-tree", "-r", "--name-only", f"origin/{branch}"],
                           capture_output=True, text=True).stdout.splitlines())
contains = subprocess.run(["git", "merge-base", "--is-ancestor", local, f"origin/{branch}"]).returncode == 0
figs = [n for n in names if n.startswith(f"{out}/figures/") and n.endswith(".png")]
v = {"local_sha": local, "remote_sha": remote, "remote_equals_local": local == remote,
     "remote_branch_contains_commit": contains, "report_committed": report in names,
     "table_committed": f"{out}/table.md" in names, "summary_committed": f"{out}/summary.json" in names,
     "comparisons_committed": f"{out}/comparisons.csv" in names, "figures_committed": len(figs)}
print(json.dumps(v))
PYEOF
)
  "$PY" - "$STATE" "$verify" <<'PYEOF'
import json, sys, os
path, v = sys.argv[1], json.loads(sys.argv[2])
d = json.load(open(path)); d["verification"] = v
json.dump(d, open(path + ".tmp", "w"), indent=2, ensure_ascii=False); os.replace(path + ".tmp", path)
PYEOF
  if echo "$verify" | "$PY" -c "import json,sys; v=json.load(sys.stdin); sys.exit(0 if v['remote_equals_local'] and v['remote_branch_contains_commit'] and v['report_committed'] and v['table_committed'] and v['figures_committed']>0 else 1)"; then
    state_set push_status "pushed_verified"
    log "Pushed and verified: $local_sha"
  else
    state_set push_status "failed_verification"
    log "Push verification failed: $verify"
  fi
}

case "$MODE" in
  commit) do_commit ;;
  push) do_push ;;
  all) do_commit; do_push ;;
  *) echo "usage: $0 commit|push|all"; exit 2 ;;
esac
write_status > /dev/null
exit 0
