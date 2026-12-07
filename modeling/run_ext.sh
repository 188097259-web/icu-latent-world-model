#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; Q=runs_ext/queue.log
echo "外部验证开始 $(date '+%m-%d %H:%M')" >> $Q
one() { # 场景 模型 每个进程最多新跑几个种子
  last=$2; [ "$2" = wm ] && last=wm_nodyn
  k=0; while [ ! -f runs_ext/$1/final/$last.json ] && [ $k -lt 15 ]; do
    $PY tune_events.py --scenario $1 --family $2 --max_new $3 >> runs_ext/$1_$2.log 2>&1; k=$((k+1)); done
  echo "$(date '+%m-%d %H:%M') $1 $2 结束（$( [ -f runs_ext/$1/final/$last.json ] && echo 成功 || echo 未完成)）" >> $Q
}
for sc in x2e e2x hosp time; do
  ( for f in xgb lgb lr rf mlp; do one $sc $f 1000; done ) &
  for f in wm tcn gru tf lstm; do one $sc $f 1; done
  wait
  echo "$(date '+%m-%d %H:%M') $sc 全部结束" >> $Q
done
echo "外部验证全部结束 $(date '+%m-%d %H:%M')" >> $Q
