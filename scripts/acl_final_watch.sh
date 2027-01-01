#!/bin/bash
set -eu
source "$(dirname "$0")/acl_env.sh"
exec 4>logs/acl_final_watch.lock
flock -n 4 || exit 0
while systemctl --user is-active --quiet acl-final-gpu || kill -0 "$(cat logs/acl_final.pid)" 2>/dev/null;do
 python -m acl_final.status
 for r in 36 37 39;do
  if python -c "from acl_final.base import *;d=read(J/'progress.json')['$r'];exit(not(d['validated_units']==d['total'] and d['state']!='COMPLETED'))";then
   bash scripts/publish_acl_final.sh "$r" >>logs/acl_final_publish.log 2>&1 || true
  fi
 done
 sleep 120
done
python -m acl_final.status
if ! python -c "from acl_final.base import *;assert all((d/'validation.json').exists() and read(d/'validation.json')['status']=='COMPLETED' for d in R.values())";then
 bash scripts/run_acl_final.sh --resume >>logs/acl_final.log 2>&1
fi
