#!/bin/bash
set -eu
source "$(dirname "$0")/acl_env.sh"
exec 9>logs/acl_final.lock
flock -n 9 || { echo "Already running";exit 1; }
echo $$ >logs/acl_final.pid
mode=${ROUND:-all}
localdir=outputs/acl_final_evaluation/local
mkdir -p "$localdir"
touch logs/round{36,37,38,39}.log logs/acl_final_publish.log
python -m pytest -q tests/test_acl_final.py tests/test_round32.py
python -m acl_final.base register
if [[ ! -e outputs/acl_final_evaluation/cpu_benchmark.json ]]; then python -m acl_final.base system;python -m acl_final.bench;fi
for model in llama qwen;do
 if [[ ! -f outputs/acl_final_evaluation/${model}_benchmark.json ]];then flock logs/gpu.lock python -m acl_final.infer bench "$model";fi
done
publish_final(){
 bash scripts/publish_acl_final.sh "$1" >>logs/acl_final_publish.log 2>&1 || echo "publish retry needed $1"
}
if [[ -f $localdir/gpu_done ]];then mv "$localdir/gpu_done" "$localdir/previous_done";fi
declare -a pids=()
if [[ $mode == all || $mode == 38 ]];then
 (CUDA_VISIBLE_DEVICES="" python -m acl_final.eval shift;publish_final 38) >>logs/round38.log 2>&1 &
 pids+=($!)
fi
if [[ $mode == all || $mode == 39 ]];then
 (CUDA_VISIBLE_DEVICES="" python -m acl_final.eval robust;publish_final 39) >>logs/round39.log 2>&1 &
 pids+=($!)
fi
if [[ $mode != 38 ]];then
 (CUDA_VISIBLE_DEVICES="" python -m acl_final.eval new "$mode") >>logs/acl_final.log 2>&1 &
 pids+=($!)
 (
 exec 8>logs/gpu.lock;flock 8
 trap 'touch "$localdir/gpu_done"' EXIT
 for model in llama qwen;do
  log=logs/round36.log
  if [[ $model == qwen ]];then log=logs/round37.log;fi
  python -m acl_final.infer run "$model" "$mode" >>"$log" 2>&1 || echo "GPU failure $model"
 done
 ) &
 pids+=($!)
fi
declare -A sent=()
while true;do
 python -m acl_final.status || echo "monitor error"
 for r in 36 37 39;do
  if [[ -z ${sent[$r]:-} ]] && python -c "import json;d=json.load(open('outputs/acl_final_evaluation/progress.json'))['$r'];exit(d['validated_units']!=d['total'])"; then
   publish_final "$r";sent[$r]=1
  fi
 done
 live=0
 for pid in "${pids[@]}";do if kill -0 "$pid" 2>/dev/null;then live=1;fi;done
 if [[ $live == 0 ]];then break;fi
 sleep 60
done
for pid in "${pids[@]}";do wait "$pid" || echo "stage failed pid=$pid";done
publish_final 40
python -m acl_final.status
echo "Finished $(date -u)"
