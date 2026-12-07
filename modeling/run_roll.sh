#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; mkdir -p runs_roll
for db in mimic eicu; do
  for f in seq xgb; do
    $PY roll_predict.py --db $db --family $f >> runs_roll/${db}_$f.log 2>&1
  done
done
echo "逐小时预测全部结束 $(date '+%m-%d %H:%M')" >> runs_roll/queue.log
