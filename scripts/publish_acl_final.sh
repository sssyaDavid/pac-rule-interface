#!/bin/bash
set -eu
source "$(dirname "$0")/acl_env.sh"
exec 7>logs/acl_final_publish.lock
flock 7
branch=experiment/acl-gh200-round36-39
[[ $(git branch --show-current) == "$branch" ]]
python -m pytest -q tests/test_acl_final.py tests/test_round32.py
python -m acl_final.report
case $1 in
36) msg='Independent decision-boundary analysis';;
37) msg='Cross-model Bayesian PAC generalization';;
38) msg='Robustness to prior misspecification';;
39) msg='Statistical and VOI estimator robustness';;
40) msg='Final ACL experimental consolidation';;
esac
paths=()
for dir in outputs/cross_task/round36 outputs/cross_model/round37 outputs/prior_shift/round38 outputs/robustness/round39 outputs/acl_final_evaluation;do
 while read -r p;do paths+=("$p");done < <(find "$dir" -maxdepth 1 -type f -size -32M \( -name '*.csv' -o -name '*.md' -o -name '*.tex' -o -name '*.pdf' -o -name '*.png' -o -name '*.json' \) ! -name hardware_manifest.json ! -name progress.json)
done
shopt -s nullglob
paths+=(实验总结/3[6789]-*.md 实验总结/40-*.md)
git add -- "${paths[@]}"
if ! git diff --cached --quiet -- "${paths[@]}";then git commit -m "Round $1: $msg" -- "${paths[@]}";fi
for delay in 0 12 45;do
 sleep "$delay"
 if GIT_TERMINAL_PROMPT=0 git push origin HEAD:"$branch";then echo "pushed $(git rev-parse --short HEAD)" > logs/acl_final_publish.status;exit 0;fi
done
echo failed >logs/acl_final_publish.status
exit 1
