#!/bin/sh
cd "$(dirname "$0")"; PY=../environment/.venv/bin/python
until grep -q "剂量反应实验全部结束" runs_ext_dose/queue.log 2>/dev/null; do sleep 120; done
tail -15 runs_ext_dose/queue.log
$PY ext_eval_dose.py 2>&1 | grep -v findfont
$PY cf_eval.py --dose 2>&1 | tail -3
$PY cf_eval.py --summary 2>&1 | grep -v findfont | tail -25
