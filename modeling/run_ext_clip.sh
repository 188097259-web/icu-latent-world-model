#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; mkdir -p runs_ext_clip; Q=runs_ext_clip/queue.log
echo "截断敏感性分析开始 $(date '+%m-%d %H:%M')" >> $Q
for sc in x2e e2x hosp time; do
  for f in lr mlp; do
    k=0
    while [ ! -f runs_ext_clip/$sc/final/$f.json ] && [ $k -lt 5 ]; do
      $PY tune_events.py --scenario $sc --family $f --clipz 5 --max_new 1000 >> runs_ext_clip/${sc}_$f.log 2>&1; k=$((k+1))
    done
    if [ -f runs_ext_clip/$sc/final/$f.json ]; then r=成功; else r=未完成; fi
    echo "$(date '+%m-%d %H:%M') $sc $f 结束（$r）" >> $Q
  done
done
echo "截断敏感性分析全部结束 $(date '+%m-%d %H:%M')" >> $Q
