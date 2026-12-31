#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
nohup bash scripts/run_acl_joint.sh --resume >> logs/acl_joint.log 2>&1 </dev/null &
echo "start pid $!"
