#!/bin/bash
set -eu
source "$(dirname "$0")/acl_env.sh"
exec 8>logs/gpu.lock
flock 8
mode=${1:-all}
localdir=outputs/acl_final_evaluation/local
if [[ -e $localdir/gpu_done ]];then mv "$localdir/gpu_done" "$localdir/previous_done";fi
CUDA_VISIBLE_DEVICES="" python -m acl_final.eval new "$mode" >>logs/acl_final.log 2>&1 &
evaluator=$!
for model in llama qwen;do
 log=logs/round36.log
 if [[ $model == qwen ]];then log=logs/round37.log;fi
 python -m acl_final.infer run "$model" "$mode" >>"$log" 2>&1 || echo "GPU failure $model"
done
touch "$localdir/gpu_done"
wait "$evaluator"
bash scripts/publish_acl_final.sh 40 >>logs/acl_final_publish.log 2>&1
