"""
Revision figures (all with uncertainty over seeds).

    python analysis_revision/make_figures.py --root runs --out paper/revision/figures [--only NAME ...]

  baseline      Fig 2  pure-greedy dynamics: papers, utility/Gini, network (clustering vs ER, components)
  utility2d     Fig 3  2D replacement of the 3D plot: utility distributions by type and composition (R1#17)
  ultimatums    Fig 4  initiation, outcome by initiator type, acceptance by responder type, success by gap
  timing        Fig 5  timing of ultimatums within the paper lifecycle and outcome by timing
  checkpoints   Fig 7b frozen checkpoints in a fixed environment (R1#6)
  sensitivity   new    restraint / destruction / premium per parameter setting (R1#9, R2#8)
  degrees       new    initial degree distribution vs Poisson(2*lambda) and the log-normal variant (R2#15)
"""
import argparse
import glob
import math
import os
from collections import defaultdict

import numpy as np

from common import (style, iter_results, by_fraction, mean_ci, STRATEGIC, GREEDY, SLOT3, SLOT4, MUTED, INK)


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    print("wrote", os.path.join(out, name))


def fig_baseline(R, out, plt):
    runs = [res for _, res in iter_results(os.path.join(R, "main", "greedy_f000_*.json*")) if res.get("series")]
    if not runs:
        print("baseline: no greedy runs with series"); return
    steps = np.array([r["step"] for r in runs[0]["series"]])

    def band(key):
        arr = np.array([[r[key] for r in res["series"]] for res in runs], float)
        m = arr.mean(0); h = 1.96 * arr.std(0, ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else 0 * m
        return m, h
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ax = axes[0]
    for key, lab, c in (("completed", "completed", STRATEGIC), ("terminated", "terminated", GREEDY)):
        m, h = band(key); ax.plot(steps, m, color=c, label=lab); ax.fill_between(steps, m - h, m + h, color=c, alpha=.2, lw=0)
    ax.set_xlabel("week"); ax.set_ylabel("cumulative papers"); ax.legend(); ax.set_title("(a) paper production")
    ax = axes[1]
    m, h = band("gini_utility"); ax.plot(steps, m, color=STRATEGIC); ax.fill_between(steps, m - h, m + h, color=STRATEGIC, alpha=.2, lw=0)
    ax.set_xlabel("week"); ax.set_ylabel("Gini of cumulative utility"); ax.set_title("(b) inequality")
    ax = axes[2]
    m, h = band("clustering"); ax.plot(steps, m, color=STRATEGIC, label="observed $C$")
    ax.fill_between(steps, m - h, m + h, color=STRATEGIC, alpha=.2, lw=0)
    k, _ = band("mean_degree"); n = runs[0]["config"]["n_agents"]
    ax.plot(steps, k / n, color=MUTED, ls="--", label="Erdős–Rényi $\\langle k\\rangle/N$")
    ax.set_yscale("log"); ax.set_xlabel("week"); ax.set_ylabel("clustering coefficient"); ax.legend()
    ax.set_title("(c) clustering")
    fig.tight_layout(); _save(fig, out, "fig2_baseline_dynamics"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    m, h = band("n_components"); ax.plot(steps, m, color=STRATEGIC); ax.fill_between(steps, m - h, m + h, color=STRATEGIC, alpha=.2, lw=0)
    ax.set_xlabel("week"); ax.set_ylabel("connected components"); ax.set_title("friendship-network fragmentation")
    fig.tight_layout(); _save(fig, out, "fig2d_components"); plt.close(fig)


def fig_utility2d(R, out, plt):
    per_f = defaultdict(lambda: {"s": [], "g": []})
    for _, res in iter_results(os.path.join(R, "main", "*.json*")):
        f = round(res["job"]["fraction"], 1)
        for a in res["agents"]:
            per_f[f]["s" if a["strategic"] else "g"].append(a["utility"])
    fr = sorted(per_f)
    if not fr:
        print("utility2d: no main runs"); return
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    pos_s, pos_g, ds, dg = [], [], [], []
    for i, f in enumerate(fr):
        if per_f[f]["g"]:
            pos_g.append(i - 0.18); dg.append(per_f[f]["g"])
        if per_f[f]["s"]:
            pos_s.append(i + 0.18); ds.append(per_f[f]["s"])
    for pos, data, c, lab in ((pos_g, dg, GREEDY, "greedy"), (pos_s, ds, STRATEGIC, "strategic")):
        if not data:
            continue
        vp = ax.violinplot(data, positions=pos, widths=0.34, showmedians=True, showextrema=False)
        for b in vp["bodies"]:
            b.set_facecolor(c); b.set_edgecolor(c); b.set_alpha(0.45)
        vp["cmedians"].set_color(INK)
        ax.plot([], [], color=c, lw=6, alpha=.45, label=lab)
    ax.set_xticks(range(len(fr))); ax.set_xticklabels([f"{int(f * 100)}%" for f in fr])
    ax.set_xlabel("share of strategic agents"); ax.set_ylabel("cumulative utility per agent")
    ax.legend(loc="upper left", ncol=2); ax.set_title("Utility distributions by agent type (pooled over seeds; line = median)")
    fig.tight_layout(); _save(fig, out, "fig3_utility_distributions_2d"); plt.close(fig)


def _ult_rows(R):
    rows = []
    for _, res in iter_results(os.path.join(R, "main", "*.json*")):
        f = round(res["job"]["fraction"], 1)
        for u in res["ultimatums"]:
            rows.append((f, u))
    return rows


def fig_ultimatums(R, out, plt):
    rows = _ult_rows(R)
    if not rows:
        print("ultimatums: no data"); return
    runs = by_fraction(os.path.join(R, "main", "*.json*"))
    fr = [f for f in runs if 0 < f < 1] or list(runs)
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3))
    for t, c in (("strategic", STRATEGIC), ("greedy", GREEDY)):
        for ax, key, ylab in ((axes[0], f"initiation_per_completed_authorship_{t}", "ultimatums / authorship"),
                              (axes[1], f"restraint_rate_{t}", "withdraw | rejected"),
                              (axes[2], f"acceptance_by_responder_{t}", "acceptance as responder")):
            mc = [mean_ci([m.get(key, float('nan')) for m in runs[f]]) for f in fr]
            ax.errorbar([f * 100 for f in fr], [m for m, _ in mc], yerr=[h for _, h in mc], color=c, marker="o",
                        capsize=2, label=t)
            ax.set_ylabel(ylab); ax.set_xlabel("strategic share (%)")
    axes[0].set_title("(a) initiation"); axes[1].set_title("(b) restraint"); axes[2].set_title("(c) responding")
    axes[0].legend()
    ax = axes[3]
    for t, c in (("strategic", STRATEGIC), ("greedy", GREEDY)):
        acc = defaultdict(lambda: [0, 0])
        for _, u in rows:
            if u["initiator_strategic"] == (t == "strategic"):
                gap = min(4, u["current_position"] - u["desired_position"])
                acc[gap][0] += u["outcome"] == "accepted"; acc[gap][1] += 1
        gaps = sorted(acc)
        ax.plot(gaps, [acc[g][0] / acc[g][1] for g in gaps], color=c, marker="o", label=t)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["1", "2", "3", "≥4"]); ax.set_xlabel("positions demanded")
    ax.set_ylabel("acceptance rate"); ax.set_title("(d) success by gap")
    fig.tight_layout(); _save(fig, out, "fig4_ultimatum_behavior"); plt.close(fig)


def fig_timing(R, out, plt):
    rows = _ult_rows(R)
    if not rows:
        print("timing: no data"); return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    bins = np.linspace(0, 1, 11)
    for t, c in (("strategic", STRATEGIC), ("greedy", GREEDY)):
        x = np.array([u["week"] / u["duration_weeks"] for _, u in rows if u["initiator_strategic"] == (t == "strategic")])
        if len(x) == 0:
            continue
        h, _ = np.histogram(x, bins=bins, density=True)
        axes[0].plot((bins[:-1] + bins[1:]) / 2, h, color=c, marker="o", label=f"{t} (n={len(x):,})")
    axes[0].set_xlabel("time of ultimatum / paper duration"); axes[0].set_ylabel("density"); axes[0].legend()
    axes[0].set_title("(a) timing")
    idx = np.digitize([u["week"] / u["duration_weeks"] for _, u in rows], bins[1:-1])
    for out_name, c in (("accepted", STRATEGIC), ("withdrawn", SLOT3), ("terminated", GREEDY)):
        shares = []
        for b in range(len(bins) - 1):
            sel = [u for (_, u), i in zip(rows, idx) if i == b]
            shares.append(sum(u["outcome"] == out_name for u in sel) / len(sel) if sel else np.nan)
        axes[1].plot((bins[:-1] + bins[1:]) / 2, shares, color=c, marker="o", label=out_name)
    axes[1].set_xlabel("time of ultimatum / paper duration"); axes[1].set_ylabel("share of outcomes")
    axes[1].legend(); axes[1].set_title("(b) outcome by timing")
    fig.tight_layout(); _save(fig, out, "fig5_ultimatum_timing"); plt.close(fig)


def fig_checkpoints(R, out, plt):
    base = os.path.join(R, "checkpoints")
    runs = sorted(d for d in glob.glob(os.path.join(base, "*")) if os.path.isdir(d))
    if not runs:
        print("checkpoints: no data"); return
    keys = [("destruction_rate", "destruction rate"), ("completion_rate", "completion rate"),
            ("restraint_rate_strategic", "withdraw | rejected"), ("utility_mean_all", "mean utility")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.2))
    colors = [STRATEGIC, GREEDY, SLOT3, SLOT4]
    from aggregate import run_metrics
    for ci, d in enumerate(runs):
        eps = defaultdict(list)
        for p, res in iter_results(os.path.join(d, "*.json*")):
            ep = int(os.path.basename(p).split("_")[0][2:])
            eps[ep].append(run_metrics(res))
        x = sorted(eps)
        for ax, (k, lab) in zip(axes, keys):
            mc = [mean_ci([m.get(k, float('nan')) for m in eps[e]]) for e in x]
            ax.errorbar(x, [m for m, _ in mc], yerr=[h for _, h in mc], color=colors[ci % 4], marker="o",
                        capsize=2, label=os.path.basename(d).replace("main_", "training seed "))
            ax.set_xlabel("training episode"); ax.set_title(lab)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=len(l))
    _save(fig, out, "fig7b_frozen_checkpoints"); plt.close(fig)


def fig_sensitivity(R, out, plt):
    groups = defaultdict(lambda: defaultdict(list))
    from aggregate import run_metrics
    for p, res in iter_results(os.path.join(R, "sensitivity", "*.json*")):
        name = os.path.basename(p).rsplit("_f", 1)[0]
        groups[name][round(res["job"]["fraction"], 1)].append(run_metrics(res))
    if not groups:
        print("sensitivity: no data"); return
    names = ["baseline"] + sorted(n for n in groups if n != "baseline")
    keys = [("destruction_rate", 0.0, "destruction rate\n(0% strategic)", GREEDY),
            ("destruction_rate", 1.0, "destruction rate\n(100% strategic)", STRATEGIC),
            ("restraint_rate_strategic", 0.5, "restraint, strategic\n(50% strategic)", STRATEGIC),
            ("premium_rel", 0.5, "utility premium\n(50% strategic)", STRATEGIC)]
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 0.22 * len(names) + 1.2), sharey=True)
    for ax, (k, f, title, c) in zip(axes, keys):
        for i, n in enumerate(names):
            m, h = mean_ci([r.get(k, float('nan')) for r in groups[n].get(f, [])])
            ax.errorbar(m, i, xerr=h, color=c, marker="o", capsize=2)
        b, _ = mean_ci([r.get(k, float('nan')) for r in groups["baseline"].get(f, [])])
        if not math.isnan(b):
            ax.axvline(b, color=MUTED, lw=0.8, ls="--")
        ax.set_title(title)
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names); axes[0].invert_yaxis()
    fig.tight_layout(); _save(fig, out, "fig_sensitivity"); plt.close(fig)


def fig_degrees(R, out, plt):
    from scipy.stats import poisson
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    found = False
    for pattern, c, lab in ((os.path.join(R, "main", "greedy_f000_*.json*"), STRATEGIC, "nomination (paper)"),
                            (os.path.join(R, "variants", "lognormal_greedy_*.json*"), SLOT3, "log-normal configuration")):
        degs = [d for _, res in iter_results(pattern) for d in res.get("initial_degrees", [])]
        if not degs:
            continue
        found = True
        degs = np.array(degs)
        k = np.arange(0, degs.max() + 1)
        ax.plot(k, np.bincount(degs, minlength=len(k)) / len(degs), color=c, marker="o",
                label=f"{lab}: mean {degs.mean():.2f}, var {degs.var():.2f}")
    if not found:
        print("degrees: no data"); return
    lam = 3.0
    k = np.arange(0, 25)
    ax.plot(k, poisson.pmf(k, 2 * lam), color=MUTED, ls="--", label="Poisson($2\\lambda$)")
    ax.set_yscale("log"); ax.set_xlabel("initial degree"); ax.set_ylabel("share of researchers"); ax.legend(fontsize=7)
    fig.tight_layout(); _save(fig, out, "fig_initial_degrees"); plt.close(fig)


FIGS = {"baseline": fig_baseline, "utility2d": fig_utility2d, "ultimatums": fig_ultimatums, "timing": fig_timing,
        "checkpoints": fig_checkpoints, "sensitivity": fig_sensitivity, "degrees": fig_degrees}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="paper/revision/figures")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style()
    R = os.path.join(a.root, "results")
    for name in (a.only or FIGS):
        FIGS[name](R, a.out, plt)


if __name__ == "__main__":
    main()
