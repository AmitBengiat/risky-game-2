"""
Generate the job lists for the revision experiments (stage-2 plan).

    python make_jobs.py --root runs             # writes runs/jobs/*.jsonl
    python batch_runner.py runs/jobs/01_train.jsonl --workers 14
    python batch_runner.py runs/jobs/02_no_drl.jsonl --workers 8     # can run alongside training
    ... after training finished:
    python batch_runner.py runs/jobs/03_checkpoints.jsonl
    python batch_runner.py runs/jobs/04_main_eval.jsonl
    python batch_runner.py runs/jobs/05_ablation_eval.jsonl
    python batch_runner.py runs/jobs/06_sensitivity.jsonl
    python batch_runner.py runs/jobs/07_variants.jsonl

Environment and training settings come from configs/base_sim.json and configs/base_train.json
(the advisor decisions are set there; see configs/README.md). Seeds: training episodes use
seed*100000+episode; evaluation seeds start at 1001, so training and evaluation never share seeds.
"""
import argparse
import json
import os

FRACTIONS = [round(0.1 * i, 1) for i in range(11)]
EVAL_SEEDS = list(range(1001, 1011))          # 10 evaluation seeds
SENS_SEEDS = list(range(1001, 1006))          # 5 seeds for sensitivity / checkpoints
TRAIN_SEEDS = [1, 2, 3]


def ckpt(root, run, episode):
    return os.path.join(root, "train", run, "checkpoints", f"checkpoint_episode_{episode:04d}.pt")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs")
    ap.add_argument("--configs", default="configs")
    ap.add_argument("--n-eval", type=int, default=10000)
    ap.add_argument("--n-small", type=int, default=1000)
    a = ap.parse_args(argv)

    base_sim = json.load(open(os.path.join(a.configs, "base_sim.json")))
    base_train = json.load(open(os.path.join(a.configs, "base_train.json")))
    episodes = base_train.get("episodes", 500)
    R = a.root
    jobs = {k: [] for k in ("01_train", "02_no_drl", "03_checkpoints", "04_main_eval",
                            "05_ablation_eval", "06_sensitivity", "07_variants",
                            "08a_spill_train", "08b_spill_eval", "09a_kappa_train", "09b_kappa_eval")}

    def sim(**kw):
        d = dict(base_sim); d.update(kw); return d

    def tr(**kw):
        d = dict(base_train); d.update(kw); return d

    def ev(group, name, config, fraction, policy, seed, checkpoint=None, snapshot_every=0, detailed=False):
        out = os.path.join(R, "results", group, f"{name}_f{int(round(fraction * 100)):03d}_s{seed}.json.gz")
        j = {"config": config, "fraction": fraction, "policy": policy, "seed": seed, "out": out,
             "snapshot_every": snapshot_every, "detailed": detailed}
        if checkpoint:
            j["checkpoint"] = checkpoint
        return j

    # ---------------- 1. training (all in parallel) ---------------------------------------------
    train_runs = {}
    for s in TRAIN_SEEDS:
        train_runs[f"main_s{s}"] = (sim(n_agents=a.n_small), tr(seed=s))
    for lam in (0.0, 0.5, 2.0):
        train_runs[f"abl_lambda{lam:g}_s1"] = (sim(n_agents=a.n_small), tr(seed=1, lambda_destr=lam))
    train_runs["abl_nospill_s1"] = (sim(n_agents=a.n_small, spillover=False), tr(seed=1))
    train_runs["abl_nospill_lambda0_s1"] = (sim(n_agents=a.n_small, spillover=False), tr(seed=1, lambda_destr=0.0))
    # sensitivity parameters for which the policy is retrained: gamma, theta, rho (advisor decision 10)
    g0, th0 = base_sim.get("gamma", 0.2), base_sim.get("theta", 0.5)
    sens_retrain = {"gamma_low": (dict(gamma=g0 / 2), {}), "gamma_high": (dict(gamma=g0 * 2), {}),
                    "theta_low": (dict(theta=th0 / 2), {}), "theta_high": (dict(theta=th0 * 2), {})}
    for rho in (0.05, 0.01):                       # rho = 0.001 is the baseline
        sens_retrain[f"rho{rho:g}"] = (dict(rho_per_step=rho), dict(gamma_week=1 / (1 + rho)))
    for name, (s_kw, t_kw) in sens_retrain.items():
        train_runs[f"sens_{name}_s1"] = (sim(n_agents=a.n_small, **s_kw), tr(seed=1, **t_kw))
    train_runs["credit_top2_s1"] = (sim(n_agents=a.n_small, credit_regime="top2"), tr(seed=1))
    for run, (s_cfg, t_cfg) in train_runs.items():
        jobs["01_train"].append({"train": True, "sim": s_cfg, "train_cfg": t_cfg,
                                 "out_dir": os.path.join(R, "train", run)})

    final = lambda run: ckpt(R, run, episodes)
    big = sim(n_agents=a.n_eval)
    small = sim(n_agents=a.n_small)

    # ---------------- 2. runs without DRL (alongside training) ----------------------------------
    for s in EVAL_SEEDS:
        jobs["02_no_drl"].append(ev("main", "greedy", big, 0.0, "greedy", s, snapshot_every=5, detailed=True))
        for f in FRACTIONS[1:]:
            for pol in ("always_withdraw", "never_raise"):
                jobs["02_no_drl"].append(ev("benchmarks", pol, big, f, pol, s))
        for name, kw in {"eps_cross0.001": dict(eps_cross=0.001), "eps_cross0.01": dict(eps_cross=0.01),
                         "maxprod": dict(path_mode="maxprod"), "lognormal": dict(topology="lognormal_config"),
                         "nospill": dict(spillover=False)}.items():
            jobs["02_no_drl"].append(ev("variants", f"{name}_greedy", sim(n_agents=a.n_eval, **kw), 0.0, "greedy", s,
                                        snapshot_every=25))

    # ---------------- 3. frozen checkpoints in a fixed environment (R1#6) -----------------------
    for s_train in TRAIN_SEEDS:
        for ep in range(50, episodes + 1, 50):
            for s in SENS_SEEDS:
                jobs["03_checkpoints"].append(ev(f"checkpoints/main_s{s_train}", f"ep{ep:04d}", small, 0.5, "drl", s,
                                                 checkpoint=ckpt(R, f"main_s{s_train}", ep)))

    # ---------------- 4. main evaluation: 11 compositions x 10 seeds (+ n=1000 generalization) ---
    for s in EVAL_SEEDS:
        for f in FRACTIONS[1:]:
            jobs["04_main_eval"].append(ev("main", "drl", big, f, "drl", s, checkpoint=final("main_s1"),
                                           detailed=True))
            jobs["04_main_eval"].append(ev("generalization_n1000", "drl", small, f, "drl", s,
                                           checkpoint=final("main_s1")))
        jobs["04_main_eval"].append(ev("generalization_n1000", "greedy", small, 0.0, "greedy", s))
        for s_train in TRAIN_SEEDS[1:]:      # full 10-100% sweep for every trained model (pooled Figs 2-6)
            for f in FRACTIONS[1:]:
                jobs["04_main_eval"].append(ev(f"train_seed_{s_train}", "drl", big, f, "drl", s,
                                               checkpoint=final(f"main_s{s_train}"), detailed=True))

    # ---------------- 5. ablation policies ------------------------------------------------------
    for s in EVAL_SEEDS:
        for run in ("abl_lambda0_s1", "abl_lambda0.5_s1", "abl_lambda2_s1"):
            for f in (0.1, 0.5, 1.0):
                jobs["05_ablation_eval"].append(ev("ablations", run, big, f, "drl", s, checkpoint=final(run)))
        for run in ("abl_nospill_s1", "abl_nospill_lambda0_s1"):
            for f in (0.0, 0.1, 0.5, 1.0):
                jobs["05_ablation_eval"].append(ev("ablations", run, sim(n_agents=a.n_eval, spillover=False), f,
                                                   "drl" if f > 0 else "greedy", s,
                                                   checkpoint=final(run) if f > 0 else None))

    # ---------------- 6. one-at-a-time sensitivity at n=1000 (R1#9, R2#8) -----------------------
    bs = base_sim
    fixed = {
        "alpha_low": dict(alpha=bs.get("alpha", 1.0) / 2), "alpha_high": dict(alpha=bs.get("alpha", 1.0) * 2),
        "density_low": dict(lambda_friendship=bs.get("lambda_friendship", 3.0) / 2),
        "density_high": dict(lambda_friendship=bs.get("lambda_friendship", 3.0) * 2),
        "explore_low": dict(exploration_mean=0.01, exploration_std=0.005),
        "explore_high": dict(exploration_mean=0.2, exploration_std=0.05),
        "duration_short": dict(duration_min=4, duration_max=44),
        "duration_long": dict(duration_min=16, duration_max=176),
        "team_small": dict(lambda_clique=2.0, max_clique_size=4),
        "team_large": dict(lambda_clique=5.0, max_clique_size=12),
        "init_weak": dict(mu_weight=0.3), "init_strong": dict(mu_weight=0.7),
        "init_sd_low": dict(sigma_weight=0.1), "init_sd_high": dict(sigma_weight=0.3),
        "topology_lognormal": dict(topology="lognormal_config"),
    }
    for s in SENS_SEEDS:
        for name, kw in fixed.items():
            for f in (0.0, 0.5, 1.0):
                jobs["06_sensitivity"].append(ev("sensitivity", name, sim(n_agents=a.n_small, **kw), f,
                                                 "drl" if f > 0 else "greedy", s,
                                                 checkpoint=final("main_s1") if f > 0 else None))
        for name, (kw, _) in sens_retrain.items():
            for f in (0.0, 0.5, 1.0):
                jobs["06_sensitivity"].append(ev("sensitivity", name, sim(n_agents=a.n_small, **kw), f,
                                                 "drl" if f > 0 else "greedy", s,
                                                 checkpoint=final(f"sens_{name}_s1") if f > 0 else None))
        for f in (0.0, 0.5, 1.0):
            jobs["06_sensitivity"].append(ev("sensitivity", "baseline", small, f, "drl" if f > 0 else "greedy", s,
                                             checkpoint=final("main_s1") if f > 0 else None))

    # ---------------- 7. variants with the learned policy ---------------------------------------
    for s in EVAL_SEEDS:
        for name, kw in {"eps_cross0.001": dict(eps_cross=0.001), "eps_cross0.01": dict(eps_cross=0.01),
                         "maxprod": dict(path_mode="maxprod"), "lognormal": dict(topology="lognormal_config")}.items():
            for f in (0.5, 1.0):
                jobs["07_variants"].append(ev("variants", name, sim(n_agents=a.n_eval, **kw), f, "drl", s,
                                              checkpoint=final("main_s1")))
        for f in (0.0, 0.5, 1.0):
            jobs["07_variants"].append(ev("variants", "top2", sim(n_agents=a.n_eval, credit_regime="top2"), f,
                                          "drl" if f > 0 else "greedy", s,
                                          checkpoint=final("credit_top2_s1") if f > 0 else None))
            jobs["07_variants"].append(ev("variants", "het_top2_0.5", sim(n_agents=a.n_eval, het_top2_fraction=0.5),
                                          f, "drl" if f > 0 else "greedy", s,
                                          checkpoint=final("main_s1") if f > 0 else None,
                                          detailed=True))      # author lists for within/across-type patterns (R1#12)

    # ---------------- 8. stronger / longer-range reputational spillover (RQ1) --------------------
    # Retrain under spillover settings stronger than the sensitivity range of stage 6, then evaluate.
    # oldphi = the phi of the submitted code (raw contributions, unclipped, theta=0.3, alpha=2).
    spill = {"theta5": dict(theta=5.0), "theta2": dict(theta=2.0), "alpha0.25": dict(alpha=0.25),
             "oldphi": dict(phi_contrib="raw", clip_phi=False, theta=0.3, alpha=2.0)}
    spill_runs = {"spill_theta5_s1": ("theta5", 1), "spill_theta5_s2": ("theta5", 2),
                  "spill_theta2_s1": ("theta2", 1), "spill_alpha0.25_s1": ("alpha0.25", 1),
                  "spill_oldphi_s1": ("oldphi", 1)}
    for run, (name, s) in spill_runs.items():
        jobs["08a_spill_train"].append({"train": True, "sim": sim(n_agents=a.n_small, **spill[name]),
                                        "train_cfg": tr(seed=s), "out_dir": os.path.join(R, "train", run)})
    for s in EVAL_SEEDS:
        for name, kw in spill.items():          # greedy-only baseline under the same spillover
            jobs["08b_spill_eval"].append(ev("spillover", f"{name}_greedy", sim(n_agents=a.n_eval, **kw), 0.0,
                                             "greedy", s, detailed=True))
        for run, (name, _) in spill_runs.items():
            for f in (0.1, 0.5, 1.0):
                jobs["08b_spill_eval"].append(ev("spillover", run, sim(n_agents=a.n_eval, **spill[name]), f, "drl", s,
                                                 checkpoint=final(run), detailed=True))

    # ---------------- 9. no withdrawal penalty in the reward (kappa_withdraw = 0; R1#4, R2#9) ------
    # The network effect of a withdrawal (delta_withdraw on the ties) is unchanged; only the reward term is removed.
    jobs["09a_kappa_train"].append({"train": True, "sim": sim(n_agents=a.n_small),
                                    "train_cfg": tr(seed=1, delta_withdraw=0.0),
                                    "out_dir": os.path.join(R, "train", "abl_kappa0_s1")})
    for s in EVAL_SEEDS:
        for f in (0.1, 0.5, 1.0):
            jobs["09b_kappa_eval"].append(ev("ablations", "abl_kappa0_s1", big, f, "drl", s,
                                             checkpoint=final("abl_kappa0_s1")))

    os.makedirs(os.path.join(R, "jobs"), exist_ok=True)
    for name, lst in jobs.items():
        path = os.path.join(R, "jobs", f"{name}.jsonl")
        with open(path, "w") as f:
            for j in lst:
                f.write(json.dumps(j) + "\n")
        print(f"{path}: {len(lst)} jobs")


if __name__ == "__main__":
    main()
