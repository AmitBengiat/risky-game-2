"""
Training curves per episode, for following convergence while training runs.

    python analysis_revision/plot_training.py --root runs                 # once
    python analysis_revision/plot_training.py --root runs --watch 300     # refresh every 5 minutes

Writes runs/out/training/
  training_main.png     the three main training seeds, all metrics
  training_all.png      every training run (one row per run), key metrics
Raw values are thin and faint; the bold line is a 10-episode moving average.
Note: during training the strategic share and epsilon change at the same time as the policy (R1#6);
the convergence evidence for the paper comes from the frozen-checkpoint evaluation (Fig 7b).
"""
import argparse
import glob
import json
import os
import time

import numpy as np

from common import style, STRATEGIC, GREEDY, SLOT3, MUTED

METRICS = [
    ("completion_rate", "completion rate", lambda r: r["completion_rate"]),
    ("terminated", "papers destroyed / episode", lambda r: r["terminated"]),
    ("mean_utility", "mean utility (all agents)", lambda r: r["mean_utility"]),
    ("restraint", "strategic: withdraw | rejected", lambda r: _ratio(r["strategic_ultimatums"].get("withdrawn", 0),
                                                                     r["strategic_ultimatums"].get("terminated", 0))),
    ("raise_rate", "strategic: P(raise | proposal)", lambda r: _ratio(r["decisions"].get("raise_1", 0),
                                                                      r["decisions"].get("raise_0", 0))),
    ("accept_rate", "strategic: P(accept)", lambda r: _ratio(r["decisions"].get("agree_1", 0),
                                                             r["decisions"].get("agree_0", 0))),
    ("mean_loss", "TD loss (last 500 updates)", lambda r: r["mean_loss"] if r["mean_loss"] is not None else np.nan),
    ("n_strategic", "strategic agents (schedule)", lambda r: r["n_strategic"]),
]


def _ratio(a, b):
    return a / (a + b) if (a + b) > 0 else np.nan


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def smooth(y, w=10):
    y = np.asarray(y, float)
    out = np.full_like(y, np.nan)
    for i in range(len(y)):
        seg = y[max(0, i - w + 1): i + 1]
        seg = seg[~np.isnan(seg)]
        out[i] = seg.mean() if len(seg) else np.nan
    return out


def plot(root, out, plt):
    runs = {os.path.basename(os.path.dirname(p)): load(p)
            for p in sorted(glob.glob(os.path.join(root, "train", "*", "metrics.jsonl")))}
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        print("no metrics yet"); return
    os.makedirs(out, exist_ok=True)
    colors = [STRATEGIC, GREEDY, SLOT3]

    main = [k for k in sorted(runs) if k.startswith("main_")]
    if main:
        fig, axes = plt.subplots(2, 4, figsize=(11, 5))
        for ax, (key, title, fn) in zip(axes.flat, METRICS):
            for c, k in zip(colors, main):
                ep = [r["episode"] for r in runs[k]]
                y = [fn(r) for r in runs[k]]
                ax.plot(ep, y, color=c, lw=0.6, alpha=0.3)
                ax.plot(ep, smooth(y), color=c, lw=1.6, label=k.replace("main_", "seed "))
            ax.set_title(title); ax.set_xlabel("episode")
        h, l = axes.flat[0].get_legend_handles_labels()
        last = max(r["episode"] for k in main for r in runs[k][-1:])
        fig.suptitle(f"Main training runs, episode {last} — updated {time.strftime('%d.%m %H:%M')}")
        fig.tight_layout(rect=(0, 0.05, 1, 0.96)); fig.legend(h, l, loc="lower center", ncol=3)
        fig.savefig(os.path.join(out, "training_main.png")); plt.close(fig)

    keys = [m for m in METRICS if m[0] in ("completion_rate", "restraint", "raise_rate", "mean_loss")]
    names = sorted(runs)
    fig, axes = plt.subplots(len(names), len(keys), figsize=(10, 1.3 * len(names) + 0.6), squeeze=False)
    for i, k in enumerate(names):
        ep = [r["episode"] for r in runs[k]]
        for j, (key, title, fn) in enumerate(keys):
            ax = axes[i, j]
            y = [fn(r) for r in runs[k]]
            ax.plot(ep, y, color=STRATEGIC, lw=0.6, alpha=0.3)
            ax.plot(ep, smooth(y), color=STRATEGIC, lw=1.4)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"{k}\n(ep {ep[-1]})", fontsize=7, rotation=0, ha="right", va="center")
            ax.tick_params(labelsize=6)
    fig.suptitle(f"All training runs — updated {time.strftime('%d.%m %H:%M')}")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(out, "training_all.png")); plt.close(fig)
    print(time.strftime("%H:%M"), "updated", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--watch", type=int, default=0, help="refresh every N seconds (0 = once)")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style()
    out = a.out or os.path.join(a.root, "out", "training")
    while True:
        try:
            plot(a.root, out, plt)
        except Exception as e:                       # a half-written metrics line must not stop the watcher
            print("plot failed:", e)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
