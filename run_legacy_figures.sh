#!/bin/bash
# Figures 2, 4, 5, 6 with the ORIGINAL plotting scripts of the submitted manuscript (identical look).
#   bash run_legacy_figures.sh [python]
set -u
PY=${1:-python}
cd "$(dirname "$0")"
$PY batch_runner.py runs/jobs/02b_history.jsonl --workers 1          # per-step history for Figure 2 (skipped if done)
$PY analysis_revision/export_legacy.py --root runs --out runs/out/legacy
E=evaluation_results_20260223_181936
for f in Population_dynamic_over_time Ultimatum_behavior_by_agent_type \
         Temporal_dynamics_of_ultimatums_within_paper_lifecycle generate_lotka_plot; do
  PYTHONIOENCODING=utf-8 MPLBACKEND=Agg $PY $E/$f.py runs/out/legacy > runs/out/legacy/$f.log 2>&1
  echo "$f exit $?"
done
$PY analysis_revision/fig7_training_progress.py --run runs/train/main_s1 --out runs/out/fig7/main_s1
