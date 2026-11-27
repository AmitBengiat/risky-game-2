"""
Figure 7 (Appendix): training progress over 500 episodes, in exactly the look of the submitted figure
(training_results_20251227_073925/plot_fix.py): four separate panels, raw values in black, a 15-episode
moving average in orange, a linear fit as a red dashed line, bold 14-pt axis labels, no titles.

    python analysis_revision/fig7_training_progress.py --run runs/train/main_s1 --out runs/out/fig7/main_s1

Writes fig_utility.png, fig_completions.png, fig_destructions.png, fig_completion_rate.png
(same file names as in the manuscript, so they can replace the old files 1:1).
Source: <run>/metrics.jsonl written by drl_v2.train (one row per episode).
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats


# ---- identical to make_single_plot / moving_average of the submitted plot_fix.py ----------------
def moving_average(data, window=15):
    if len(data) < window:
        return data, np.arange(len(data))
    cumsum = np.cumsum(np.insert(data, 0, 0))
    ma = (cumsum[window:] - cumsum[:-window]) / float(window)
    return ma, np.arange(window - 1, len(data))


def make_single_plot(episodes, y_data, title, ylabel, out_path, n_episodes=500):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(episodes, y_data, color='black', alpha=0.55, linewidth=0.7)
    ma_vals, ma_eps = moving_average(y_data, 15)
    ax.plot(ma_eps, ma_vals, color='orange', linewidth=2.2, alpha=0.9, label='MA (15 steps)')
    slope, intercept, r_value, _, _ = stats.linregress(episodes, y_data)
    reg_line = slope * episodes + intercept
    if abs(slope) < 0.01:
        label_str = f'Linear: y={slope:.4f}x+{intercept:.3f} (R²={r_value**2:.3f})'
    else:
        label_str = f'Linear: y={slope:.2f}x+{intercept:.1f} (R²={r_value**2:.3f})'
    ax.plot(episodes, reg_line, 'r--', alpha=0.7, linewidth=1.5, label=label_str)
    ax.set_xlabel('Episode', fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.set_xlim(0, n_episodes)
    ymin, ymax = np.min(y_data), np.max(y_data)
    ax.set_ylim(ymin * 0.95, ymax * 1.05)
    ax.set_xticks(np.arange(0, n_episodes + 1, 50))
    ax.yaxis.set_major_locator(plt.MaxNLocator(10))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=9, frameon=False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return {"slope": slope, "intercept": intercept, "r2": r_value ** 2}
# -------------------------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/train/main_s1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--episodes", type=int, default=500, help="x-axis limit")
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(os.path.join(a.run, "metrics.jsonl")) if l.strip()]
    if len(rows) < 3:
        raise SystemExit("not enough episodes yet")
    out = a.out or os.path.join("runs", "out", "fig7", os.path.basename(os.path.normpath(a.run)))
    os.makedirs(out, exist_ok=True)
    utilities = np.array([r["mean_utility"] for r in rows], float)
    completions = np.array([r["completed"] for r in rows], float)
    destructions = np.array([r["terminated"] for r in rows], float)
    total = completions + destructions
    rates = np.where(total > 0, completions / np.maximum(total, 1), 0.0)
    episodes = np.arange(len(rows))
    fits = {
        "utility": make_single_plot(episodes, utilities, 'Average Utility per Episode', 'Utility',
                                    os.path.join(out, 'fig_utility.png'), a.episodes),
        "completions": make_single_plot(episodes, completions, 'Papers Completed per Episode', 'Count',
                                        os.path.join(out, 'fig_completions.png'), a.episodes),
        "destructions": make_single_plot(episodes, destructions, 'Papers Destroyed per Episode', 'Count',
                                         os.path.join(out, 'fig_destructions.png'), a.episodes),
        "completion_rate": make_single_plot(episodes, rates, 'Paper Completion Rate', 'Rate',
                                            os.path.join(out, 'fig_completion_rate.png'), a.episodes),
    }
    with open(os.path.join(out, "fits.json"), "w") as f:
        json.dump({"episodes": len(rows), **fits}, f, indent=1)


if __name__ == "__main__":
    main()
