#!/bin/bash
# Runs every revision experiment in order (see REVISION.md). Restartable: finished jobs are skipped.
#   bash run_revision.sh [python]
set -u
PY=${1:-python}
cd "$(dirname "$0")"
mkdir -p runs/logs
$PY make_jobs.py --root runs > runs/logs/make_jobs.log 2>&1
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
echo "$(stamp) start: training (15 runs) + runs without DRL" >> runs/logs/pipeline.log
$PY batch_runner.py runs/jobs/01_train.jsonl --workers 15 > runs/logs/01_train.log 2>&1 &
TRAIN=$!
$PY batch_runner.py runs/jobs/02_no_drl.jsonl --workers 8 > runs/logs/02_no_drl.log 2>&1 &
NODRL=$!
wait $TRAIN; echo "$(stamp) training finished (exit $?)" >> runs/logs/pipeline.log
for j in 03_checkpoints 04_main_eval 05_ablation_eval 06_sensitivity 07_variants; do
  $PY batch_runner.py runs/jobs/$j.jsonl --workers 15 > runs/logs/$j.log 2>&1
  echo "$(stamp) $j finished (exit $?)" >> runs/logs/pipeline.log
done
wait $NODRL; echo "$(stamp) 02_no_drl finished (exit $?)" >> runs/logs/pipeline.log
$PY analysis_revision/make_tables.py  --root runs --out runs/out/tables      > runs/logs/analysis.log 2>&1
$PY analysis_revision/make_figures.py --root runs --out runs/out/figures    >> runs/logs/analysis.log 2>&1
$PY analysis_revision/lotka_mle.py    --root runs --out runs/out/tables/lotka_mle.tex >> runs/logs/analysis.log 2>&1
echo "$(stamp) ALL DONE" >> runs/logs/pipeline.log
