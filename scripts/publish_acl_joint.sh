#!/bin/bash
set -eu
source "$(dirname "$0")/acl_env.sh"
exec 7>logs/publish.lock
flock 7
branch=experiment/acl-gh200-round32-34
[[ $(git branch --show-current) == "$branch" ]]
python -m cross_task.report
python -m pytest -q tests/test_round3{2,3,4}.py tests/test_acl_joint.py
paths=()
for dir in outputs/cross_task/round32 outputs/samsum/round{33,34} outputs/dialogsum/round34 outputs/acl_joint_evaluation;do
 while read -r p;do paths+=("$p");done < <(find "$dir" -maxdepth 1 -type f -size -20M \( -name '*.csv' -o -name '*.md' -o -name '*.tex' -o -name '*.pdf' -o -name '*.png' -o -name '*.json' \) ! -name environment.json ! -name hardware_manifest.json ! -name progress.json)
done
paths+=(实验总结/3[2345]-*.md)
git add -- "${paths[@]}"
if ! git diff --cached --quiet -- "${paths[@]}";then git commit -m "Round $1: ACL joint evaluation validated aggregates and availability audit" -- "${paths[@]}";fi
for delay in 0 10 30;do
 sleep "$delay"
 if GIT_TERMINAL_PROMPT=0 git push origin HEAD:"$branch";then echo pushed >logs/publish.status;exit 0;fi
done
echo failed >logs/publish.status
exit 1
