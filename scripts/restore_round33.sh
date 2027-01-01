#!/bin/bash
set -eu
source "$(dirname "$0")/acl_env.sh"
exec 6>logs/restore33.lock
flock -n 6 || exit 0
export CUDA_VISIBLE_DEVICES="" GH_PROMPT_DISABLED=1
dir=outputs/samsum/round33
if grep -q COMPLETED "$dir/validation.json";then exit 0;fi
for i in $(seq 1 144); do
 echo "$(date -u) attempt $i"
 if [[ -f outputs/samsum/round27/arrays/0099.npz ]] || gh release view round27-cache-v1 -R sssyaDavid/pac-rule-cache --json url;then
  python -m cross_task.restore33
  python -m pytest -q tests/test_round31.py tests/test_round33.py
  export ACL33_WORKERS=$(python -c 'import json;print(json.load(open("outputs/samsum/round33/benchmark.json"))["workers"])')
  exec bash scripts/acl_analysis.sh 33 existing 0 >>logs/round33.log 2>&1
 fi
 sleep 300
done
exit 1
