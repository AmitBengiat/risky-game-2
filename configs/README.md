# Experiment configuration

* `base_sim.json`: environment (`sim_config.SimConfig`).
* `base_train.json`: DRL training (`drl_v2.TrainConfig`).

`make_jobs.py` reads both files and writes every job list.

## Final settings (advisor decisions, `paper/revision/decisions/`)

| Decision | Key | Value |
|---|---|---|
| Normalized contributions in φ (Eq. 2), φ clipped to [0,1] | `phi_contrib`, `clip_phi` | `"share"`, `true` |
| Table 1 reputation values | `theta`, `alpha` | 0.5, 1.0 |
| Withdrawal penalty δ_withdraw = 0.05 (friendship ties, Sec. 2.2) | `apply_withdraw_penalty`, `delta_withdraw` | `true`, 0.05 |
| ρ = 0.001 per week; γ_RL = (1+ρ)^-1 per week | `rho_per_step`, `gamma_week` | 0.001, 0.999001 |
| Reward: publication utility + withdrawal penalty (δ·u⁰u¹(j)) + destruction penalty (λ·share·u⁰); no shaping, no credit window | `drl_v2` | — |
| Semi-Markov Double DQN, target network, update every 4 decisions, 500 episodes | `train_every`, `episodes`, `target_update_steps` | 4, 500, 1000 |
| Utility scale: code values kept (u⁰ ∈ [50,500], u¹ = (4−η)/(j+ξ), η ∈ [0,0.25], ξ ∈ [0,0.2]); the paper's Table 1 and Sec. 3.1 will be corrected to these values | `utility_factor`, `credit_regime` | `5.0`, `"smooth"` |
