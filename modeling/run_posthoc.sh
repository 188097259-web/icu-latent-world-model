#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; Q=runs_tune/queue.log
echo "可解释性分析开始 $(date '+%m-%d %H:%M')" >> $Q
for db in mimic eicu; do
  $PY tune_events.py --db $db --family xgb --posthoc > runs_tune/${db}_xgb_posthoc.log 2>&1 &
  $PY tune_events.py --db $db --family wm --posthoc > runs_tune/${db}_wm_posthoc.log 2>&1
  wait
  echo "$(date '+%m-%d %H:%M') $db 可解释性分析结束" >> $Q
done
echo "可解释性分析全部结束 $(date '+%m-%d %H:%M')" >> $Q
