#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs
if systemctl --user show-environment >/dev/null 2>&1;then
 systemd-run --user --collect --unit="acl-final-$(date +%s)" --working-directory="$PWD" --setenv=PATH="$PATH" --setenv=ROUND="${ROUND:-all}" bash -c 'exec nohup bash scripts/run_acl_final.sh --resume >>logs/acl_final.log 2>&1 </dev/null'
else
 nohup bash scripts/run_acl_final.sh --resume >> logs/acl_final.log 2>&1 </dev/null &
 echo "PID $!"
fi
