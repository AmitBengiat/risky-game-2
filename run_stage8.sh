#!/bin/bash
# Stage 8: retrain and evaluate under stronger / longer-range reputational spillover (RQ1).
# Runs alongside the main pipeline (run_revision.sh) with a limited number of workers.
# Restartable: finished evaluation jobs are skipped.
#   bash run_stage8.sh [python] [train_workers] [eval_workers]
set -u
PY=${1:-python}
TW=${2:-5}
EW=${3:-12}
cd "$(dirname "$0")"
mkdir -p runs/logs
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
echo "$(stamp) stage 8 start: spillover training (${TW} workers)" >> runs/logs/pipeline.log
$PY batch_runner.py runs/jobs/08a_spill_train.jsonl --workers "$TW" > runs/logs/08a_spill_train.log 2>&1
echo "$(stamp) 08a_spill_train finished (exit $?)" >> runs/logs/pipeline.log
$PY batch_runner.py runs/jobs/08b_spill_eval.jsonl --workers "$EW" > runs/logs/08b_spill_eval.log 2>&1
echo "$(stamp) 08b_spill_eval finished (exit $?)" >> runs/logs/pipeline.log
echo "$(stamp) STAGE 8 DONE" >> runs/logs/pipeline.log
