#!/bin/bash
cd "$(dirname "$0")/.."
ps -p "$(cat logs/acl_joint.pid)" -o pid,stat,etime,cmd
cat outputs/acl_joint_evaluation/progress.json
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv
tail -4 logs/publish.log
