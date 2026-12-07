#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; mkdir -p runs_tune; Q=runs_tune/queue.log
echo "开始 $(date '+%m-%d %H:%M')" >> $Q
one() { # 库 模型
  $PY tune_events.py --db $1 --family $2 --trials 20 >> runs_tune/$1_$2.log 2>&1; echo "$(date '+%m-%d %H:%M') $1 $2 搜索结束（退出码 $?）" >> $Q
  $PY tune_events.py --db $1 --family $2 --final >> runs_tune/$1_$2.log 2>&1; echo "$(date '+%m-%d %H:%M') $1 $2 重训结束（退出码 $?）" >> $Q
}
for db in mimic eicu; do
  ( for f in lgb xgb lr rf mlp; do one $db $f; done ) &
  for f in gru wm lstm tcn tf; do one $db $f; done
  wait
  echo "$(date '+%m-%d %H:%M') $db 全部结束" >> $Q
done
echo "全部结束 $(date '+%m-%d %H:%M')" >> $Q
