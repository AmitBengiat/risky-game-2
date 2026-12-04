#!/bin/bash
# Stage 9: retrain without the withdrawal penalty in the reward (kappa_withdraw = 0) and evaluate (R1#4, R2#9).
#   bash run_stage9.sh [python] [eval_workers]
set -u
PY=${1:-python}
EW=${2:-30}
cd "$(dirname "$0")"
mkdir -p runs/logs
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
echo "$(stamp) stage 9 start: kappa0 training" >> runs/logs/pipeline.log
$PY batch_runner.py runs/jobs/09a_kappa_train.jsonl --workers 1 > runs/logs/09a_kappa_train.log 2>&1
echo "$(stamp) 09a_kappa_train finished (exit $?)" >> runs/logs/pipeline.log
$PY batch_runner.py runs/jobs/09b_kappa_eval.jsonl --workers "$EW" > runs/logs/09b_kappa_eval.log 2>&1
echo "$(stamp) 09b_kappa_eval finished (exit $?)" >> runs/logs/pipeline.log
echo "$(stamp) STAGE 9 DONE" >> runs/logs/pipeline.log
