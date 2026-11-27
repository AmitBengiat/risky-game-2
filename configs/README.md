# Experiment configuration

* `base_sim.json`: environment (`sim_config.SimConfig`). The defaults reproduce the code of the submitted manuscript.
* `base_train.json`: DRL training (`drl_v2.TrainConfig`).

`make_jobs.py` reads both files and writes every job list. To change a setting for all experiments, edit these files and regenerate the jobs.

## Keys that depend on the advisor's decisions (`paper/revision/advisor_decisions_he.md`)

| Decision | File / key | Current value (submitted code) | Recommended |
|---|---|---|---|
| 1 Normalize contributions in φ, clip φ | `base_sim.phi_contrib`, `base_sim.clip_phi` | `"raw"`, `false` | `"share"`, `true` |
| 2 Time unit of ρ | `base_train.gamma_week`, `base_sim.rho_per_step` | `0.99906` (=5%/yr), `0.0` | per year: `0.99906`, `0.000939` |
| 3 Credit window W | `base_train.credit_mode`, `base_train.credit_window` | `"paper"`, `0` | `"horizon"`, `52` or `104` |
| 4 Withdrawal penalty | `base_sim.apply_withdraw_penalty` | `false` | `true` |
| 5–6 u¹ form and Table 1 values | (code values kept: `position_factor` 4, `theta` 0.3, `alpha` 2, `utility_factor` 5) | — | align the text |
| 8 Credit regime | `credit_regime: "top2"`, `key_roles` | A: top two positions | A |
| 9 Alternative topology | `topology: "lognormal_config"`, `lognormal_sigma` | log-normal configuration model | — |
| 13 Update frequency | `base_train.train_every` | `4` | — |
| 14 Episodes | `base_train.episodes` | `500` | — |
