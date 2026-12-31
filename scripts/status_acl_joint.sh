#!/bin/bash
cd "$(dirname "$0")/.."
ps -p "$(cat logs/acl_joint.pid)" -o pid,stat,etime,cmd
for d in outputs/cross_task/round32 outputs/samsum/round{33,34};do
 echo "$d";head -c 600 "$d/progress.json";echo;cat "$d/validation.json" 2>/dev/null
done
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv
tail -4 logs/publish.log
