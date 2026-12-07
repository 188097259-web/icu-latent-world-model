#!/bin/sh
cd "$(dirname "$0")"
PY=../environment/.venv/bin/python
for db in mimic eicu; do
  $PY train.py --db $db > runs/${db}_train.log 2>&1 &
  $PY train_lgb.py --db $db > runs/${db}_lgb.log 2>&1 &
  wait
done
