#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; Q=runs_tune/queue.log
for db in mimic eicu; do
  $PY tune_events.py --db $db --family wm --posthoc > runs_tune/${db}_wm_posthoc.log 2>&1
  echo "$(date '+%m-%d %H:%M') $db 世界模型可解释性分析结束" >> $Q
done
