#!/bin/bash
set -eu
source "$(dirname "$0")/acl_env.sh"
if [[ $1 == 33 ]]; then
 exec 5>logs/round33-analysis.lock
 flock -n 5 || exit 0
 if grep -q COMPLETED outputs/samsum/round33/validation.json;then exit 0;fi
fi
exec 8>logs/cpu.lock
flock 8
echo "$(date) start $*"
if python -m cross_task.sim "$@";then
 if [[ $1 == 33 ]];then python -m cross_task.length;fi
else echo "Analysis blocked or failed $*";exit 1;fi
flock -u 8
bash scripts/publish_acl_joint.sh "$1" >>logs/publish.log 2>&1
