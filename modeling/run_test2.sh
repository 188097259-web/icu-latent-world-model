#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; Q=runs_tune/queue.log
echo "测试集预测续跑 $(date '+%m-%d %H:%M')" >> $Q
for db in mimic eicu; do
  ( for f in wm tcn gru tf lstm mlp lr lgb xgb rf; do
      [ -f runs_tune/$db/test/pred_$f.npy ] && continue
      $PY tune_events.py --db $db --family $f --test > runs_tune/${db}_${f}_test.log 2>&1; echo "$(date '+%m-%d %H:%M') $db $f 测试集预测结束（退出码 $?）" >> $Q; done ) &
done
wait
echo "测试集预测全部结束 $(date '+%m-%d %H:%M')" >> $Q
