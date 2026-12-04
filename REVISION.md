# Revision pipeline (Scientometrics major revision)

Code that produces every result of the revised manuscript. The response letter is in
`paper/revision/response_letter_v2.md`, and the plan is in `paper/revision/fix_and_run_plan_he.md`.

## What changed relative to the submitted code (commit 2a18fc8)

| Area | Change | Reviewer |
|---|---|---|
| Speed | Constant-time agent lookup, set-based membership, a single BFS for path strengths, incremental candidate lists. Verified **bit-identical** to the submitted code (`tests/`) | R2#17 |
| Configuration | `sim_config.SimConfig` holds every parameter; defaults reproduce the submitted code | R1#9, R2#8, R2#17 |
| Seeds | Every run is seeded (`set_global_seed`) and fully deterministic | R1#7, R2#7 |
| Single entry point | `simulation.py` (build, run, summarize) and `run_experiment.py` (CLI) | R2#17 |
| Bugs | Destroyed papers were counted twice. Ultimatum counters and the active-paper list (DRL features) were never updated. One feature used the agent's first paper instead of the current one. The ξ feature was a constant. Finished teams were never removed from the network | R2#19, R1#4 |
| DRL (`drl_v2.py`) | All three heads are trained, including "do not raise". Credit is deferred until the paper ends (optionally plus a W-week window). Reward shaping was removed. Discount is γ^Δt. Training uses Monte-Carlo targets. Dropout is off when acting | R1#4–#6, R2#9–#11 |
| Heuristics (`policies.py`) | Greedy, always-withdraw, never-raise | R1#4, R2#10 |
| Options (off by default) | `spillover`, `phi_contrib`/`clip_phi`, `apply_withdraw_penalty`, `rho_per_step`, `eps_cross`, `path_mode=maxprod`, `topology=lognormal_config`, `credit_regime=top2`, `het_top2_fraction` | R1#4, #10–#12, R2#3, #6, #15 |
| Analysis | `aggregate.py` (metrics and 95% CI, explicit denominators), `analysis_revision/` (tables, 2D Fig 3, Fig 2/4/5/7b, sensitivity, degrees, Lotka MLE) | R1#7, #15, #17, R2#19 |

## Running everything

```bash
python -m unittest discover -s tests -v          # equivalence and regression tests (~30 s)
# 1. set the advisor decisions in configs/base_sim.json and configs/base_train.json (see configs/README.md)
python make_jobs.py --root runs                  # writes runs/jobs/01..07_*.jsonl
python batch_runner.py runs/jobs/01_train.jsonl --workers 14      # all training runs in parallel
python batch_runner.py runs/jobs/02_no_drl.jsonl --workers 8      # can run at the same time
python batch_runner.py runs/jobs/03_checkpoints.jsonl --workers 20
python batch_runner.py runs/jobs/04_main_eval.jsonl --workers 20
python batch_runner.py runs/jobs/05_ablation_eval.jsonl --workers 20
python batch_runner.py runs/jobs/06_sensitivity.jsonl --workers 20
python batch_runner.py runs/jobs/07_variants.jsonl --workers 20
python analysis_revision/make_tables.py  --root runs --out paper/revision/tables
python analysis_revision/make_figures.py --root runs --out paper/revision/figures
python analysis_revision/lotka_mle.py    --root runs --out paper/revision/tables/lotka_mle.tex
```

`batch_runner.py` skips jobs whose output exists, so an interrupted batch can be restarted.
Training and evaluation seeds never overlap: training episodes use `seed*100000+episode`, and evaluations use 1001–1010.

A dress rehearsal of the full pipeline (all 1,075 jobs at n=300, T=150, 100 episodes) ran with no errors on 27.11.2026.

## Figures and tables of the revised manuscript

All figures and tables are produced from the raw results in two steps; nothing is rescaled or transformed.

```
python analysis_revision/run_summaries.py --root runs --out runs/out/summaries --workers 12
python analysis_revision/paper_outputs.py --summaries runs/out/summaries --out runs/out/paper
python analysis_revision/fig7_training_progress.py --run runs/train/main_s1 --out runs/out/fig7/main_s1
```

| Manuscript | File | Produced by |
|---|---|---|
| Fig. 2 (a-c) | `fig2a_paper_dynamics.png`, `fig2b_utility.png`, `fig2c_network.png` | `paper_outputs.py: fig2` |
| Fig. 3 | `fig3_utility_distributions.png` | `paper_outputs.py: fig3` |
| Fig. 4 (a-d) | `fig4a_*.png` ... `fig4d_*.png` | `paper_outputs.py: fig4` |
| Fig. 5 (a-b) | `fig5a_timing_kde.png`, `fig5b_outcome_by_timing.png` | `paper_outputs.py: fig5` |
| Fig. 6 | `fig6_lotka_ccdf.png` | `paper_outputs.py: fig6` (fits: `lotka`) |
| Checkpoints figure | `fig7b_checkpoints.png` | `paper_outputs.py: fig7b` |
| Sensitivity figure | `fig_sensitivity.png` | `paper_outputs.py: fig_sensitivity` |
| Training progress (Appendix) | `fig_utility.png`, `fig_completions.png`, `fig_destructions.png`, `fig_completion_rate.png` | `fig7_training_progress.py` |
| Spillover figure (Appendix) | `fig_spillover_premium.png` | `paper_outputs.py: fig_spillover` |
| Degree distribution (Appendix) | `fig_initial_degrees.png` | `make_figures.py` |
| Table 2 and Appendix tables | `tables/*.tex` | `paper_outputs.py: table_*`, `lotka`, `credit_analysis` |
| Numbers quoted in the text | `numbers.json` | `paper_outputs.py` |

Main evaluation = pooled over the three training runs (`results/main`, `results/train_seed_2`,
`results/train_seed_3`) x 10 evaluation seeds = 30 runs per composition (10 greedy runs at 0%).
