#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python; mkdir -p runs_fewshot
for sc in x2e e2x; do
  $PY fewshot.py --scenario $sc >> runs_fewshot/$sc.log 2>&1
  echo "$(date '+%m-%d %H:%M') $sc 结束（退出码 $?）" >> runs_fewshot/queue.log
done
