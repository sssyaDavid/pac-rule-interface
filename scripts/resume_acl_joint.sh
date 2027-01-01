#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs
if systemctl --user show-environment >/dev/null 2>&1;then
 systemd-run --user --collect --unit="acl-joint-$(date +%s)" --working-directory="$PWD" --setenv=PATH="$PATH" bash -c 'exec nohup bash scripts/run_acl_joint.sh --resume >>logs/acl_joint.log 2>&1 </dev/null'
else
 nohup bash scripts/run_acl_joint.sh --resume >>logs/acl_joint.log 2>&1 </dev/null &
 echo "start pid $!"
fi
