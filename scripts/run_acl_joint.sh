#!/bin/bash
set -eu
source "$(dirname "$0")/acl_env.sh"
exec 9>logs/joint.lock
flock -n 9 || exit 1
echo $$ >logs/acl_joint.pid
mode=${ROUND:-all}
python -m cross_task.monitor >>logs/monitor.log 2>&1 9>&- &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python - <<'PY'
from cross_task.common import *
if not (joint/'hardware_manifest.json').exists():hardware()
for r in dirs:setup(r)
write(root/'dialogsum/round34/cache_audit.json',dict(status='BLOCKED',reason='Round20 replacement-world summaries only, no complete teacher and candidate caches'))
PY
python -m pytest -q tests/test_round3{2,3,4}.py tests/test_acl_joint.py
test -f outputs/acl_joint_evaluation/cpu_benchmark.json || python -m cross_task.sim bench
if [[ $mode == all || $mode == 33 ]];then bash scripts/acl_analysis.sh 33 existing 0 >>logs/round33.log 2>&1 & cpu_pid=$!;fi
if [[ $mode != 33 ]];then flock logs/gpu.lock python -m cross_task.gpu "$mode" || echo GPU_ERROR;fi
if [[ -n "${cpu_pid:-}" ]];then wait "$cpu_pid" || true;fi
bash scripts/publish_acl_joint.sh 35 >>logs/publish.log 2>&1
