# Revision pipeline (Scientometrics major revision)

**Release v1.3** (tag `v1.3`) matches the revised manuscript. Trained policies: Zenodo, doi:10.5281/zenodo.24860295.

Earlier tags are kept unchanged:
- `v1.2` / `v1.2.1`: the same numbers; Figs. 7, 10 and 11 before restyling.
- `v1.1`: before pooling theta = 5 in Table 10 / Fig. 11, and before the restyled figures.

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
python analysis_revision/paper_outputs.py --summaries runs/out/summaries --out runs/out/paper   # --runs defaults to runs/
python analysis_revision/export_per_seed.py --summaries runs/out/summaries --out runs/out/paper/robustness_per_seed.csv
python analysis_revision/fig7_training_progress.py --run runs/train/main_s1 --out runs/out/fig7/main_s1
```

| Manuscript | File | Produced by |
|---|---|---|
| Fig. 1 (schematic) | `schem.png` | built from `fig1_schematic.tex` (TikZ) |
| Fig. 2 (a-c) | `fig2a_paper_dynamics.png`, `fig2b_utility.png`, `fig2c_network.png` | `paper_outputs.py: fig2` |
| Fig. 3 (11 panels + legend) | `fig3_p000.png` ... `fig3_p100.png`, `fig3_legend.png` | `paper_outputs.py: fig3` (also writes the combined `fig3_utility_distributions.png`) |
| Fig. 4 (a-d) | `fig4a_initiation_rate.png`, `fig4b_outcome_distribution.png`, `fig4c_response_behavior.png`, `fig4d_success_by_gap.png` | `paper_outputs.py: fig4` |
| Fig. 5 (a-b) | `fig5a_timing_kde.png`, `fig5b_outcome_by_timing.png` | `paper_outputs.py: fig5` |
| Fig. 6 | `fig6_lotka_ccdf.png` | `paper_outputs.py: fig6` (fits: `lotka`) |
| Fig. 7 (checkpoints, 4 panels) | `fig7_ckpt_a_completion.png`, `fig7_ckpt_b_destruction.png`, `fig7_ckpt_c_praise.png`, `fig7_ckpt_d_acceptance.png` | `paper_outputs.py: fig7b` (also writes the combined `fig7b_checkpoints.png`) |
| Fig. 8 (sensitivity) | `fig_sensitivity.png` | `paper_outputs.py: fig_sensitivity` |
| Fig. 9 (training progress, Appendix) | `fig_utility.png`, `fig_completions.png`, `fig_destructions.png`, `fig_completion_rate.png` | `fig7_training_progress.py --run runs/train/main_s1` |
| Fig. 10 (initial degrees, Appendix) | `fig_initial_degrees.png` | `plot_fig10.py`, from `initial_degree_hist.csv` written by `initial_degree_hist.py` |
| Fig. 11 (spillover, Appendix) | `fig_spillover_premium.png` | `paper_outputs.py: fig_spillover` |
| Table 2 and all other tables | `tables/*.tex` | `paper_outputs.py: table_*`, `lotka`, `credit_analysis` |
| Numbers quoted in the text | `numbers.json` | `paper_outputs.py` |
| Per-run values of every setting | `robustness_per_seed.csv` | `export_per_seed.py` |

```
python analysis_revision/initial_degree_hist.py --root runs --out runs/out/paper/initial_degree_hist.csv
python analysis_revision/plot_fig10.py runs/out/paper/initial_degree_hist.csv runs/out/paper/figures/fig_initial_degrees.png 3.0
```

Confidence intervals: pooled 30-run groups use a two-stage percentile bootstrap (training runs, then evaluation
seeds within each; B = 4,000); single-policy groups use a t-interval over their seeds.

Main evaluation = pooled over the three training runs (`results/main`, `results/train_seed_2`,
`results/train_seed_3`) x 10 evaluation seeds = 30 runs per composition (10 greedy runs at 0%).
