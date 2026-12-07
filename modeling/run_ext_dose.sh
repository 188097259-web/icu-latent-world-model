#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; mkdir -p runs_ext_dose; Q=runs_ext_dose/queue.log
echo "剂量反应实验开始 $(date '+%m-%d %H:%M')" >> $Q
for sc in x2e e2x hosp time; do
  for w in 0.3 1 3; do
    k=0
    while [ ! -f runs_ext_dose/$sc/final/wm_w$w.json ] && [ $k -lt 10 ]; do
      $PY tune_events.py --scenario $sc --family wm --wdyn $w --max_new 1 >> runs_ext_dose/${sc}_w$w.log 2>&1; k=$((k+1))
    done
    if [ -f runs_ext_dose/$sc/final/wm_w$w.json ]; then r=成功; else r=未完成; fi
    echo "$(date '+%m-%d %H:%M') $sc 推演权重 $w 结束（$r）" >> $Q
  done
done
echo "剂量反应实验全部结束 $(date '+%m-%d %H:%M')" >> $Q
