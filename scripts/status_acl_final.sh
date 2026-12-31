#!/bin/bash
cd "$(dirname "$0")/.."
ps -p "$(cat logs/acl_final.pid)" -o pid,etime,stat,cmd
systemctl --user show acl-final-gpu acl-final-watch -p Id -p MainPID -p ActiveState 2>/dev/null || true
cat outputs/acl_final_evaluation/progress.json
echo
tail -3 logs/acl_final_publish.log
