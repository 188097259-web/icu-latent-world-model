#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; mkdir -p runs_tune; Q=runs_tune/queue.log
echo "续跑开始 $(date '+%m-%d %H:%M')" >> $Q
todo() { $PY - "$1" "$2" <<'P'
import sys, json, glob
n = 0
for i in range(20):
    try:
        r = json.load(open(f"runs_tune/{sys.argv[1]}/trials/{sys.argv[2]}/trial_{i:02d}.json")); n += ("error" in r and not r.get("retried"))
    except FileNotFoundError:
        n += 1
print(n)
P
}
one() { # 库 模型 每个进程跑几组
  last=$2; [ "$2" = wm ] && last=wm_nodyn
  [ -f runs_tune/$1/final/$last.json ] && return
  k=0; while [ "$(todo $1 $2)" -gt 0 ] && [ $k -lt 45 ]; do $PY tune_events.py --db $1 --family $2 --trials 20 --max_new $3 >> runs_tune/$1_$2.log 2>&1; k=$((k+1)); done
  echo "$(date '+%m-%d %H:%M') $1 $2 搜索结束（还剩 $(todo $1 $2) 组没跑成）" >> $Q
  k=0; while [ ! -f runs_tune/$1/final/$last.json ] && [ $k -lt 12 ]; do $PY tune_events.py --db $1 --family $2 --final --max_new $3 >> runs_tune/$1_$2.log 2>&1; k=$((k+1)); done
  echo "$(date '+%m-%d %H:%M') $1 $2 重训结束" >> $Q
}
for db in mimic eicu; do
  ( for f in lgb xgb lr rf mlp; do one $db $f 1000; done ) &
  for f in gru wm lstm tcn tf; do one $db $f 1; done
  wait
  echo "$(date '+%m-%d %H:%M') $db 全部结束" >> $Q
done
echo "全部结束 $(date '+%m-%d %H:%M')" >> $Q
