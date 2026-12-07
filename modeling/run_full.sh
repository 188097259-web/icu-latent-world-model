#!/bin/sh
cd "$(dirname "$0")"
PY=../environment/.venv/bin/python
date "+开始 %Y-%m-%d %H:%M:%S" > runs_full/queue.log
for db in mimic eicu; do
  $PY train_lgb_h.py --db $db > runs_full/${db}_lgb_h.log 2>&1 &
  for m in direct_gru direct_gru_fa direct_tf direct_tf_fa wm_det wm; do
    date "+%H:%M:%S $db $m 开始" >> runs_full/queue.log
    $PY train_full.py --db $db --model $m > runs_full/${db}_${m}.log 2>&1
    echo "$(date +%H:%M:%S) $db $m 结束（退出码 $?）" >> runs_full/queue.log
  done
  wait
  date "+%H:%M:%S $db LightGBM 已结束" >> runs_full/queue.log
done
date "+全部结束 %Y-%m-%d %H:%M:%S" >> runs_full/queue.log
