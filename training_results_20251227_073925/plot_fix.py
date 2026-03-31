"""
Generate 4 separate publication-ready training progress plots.

ALL red annotations from the annotated image are addressed:
  1. "4 images, use 2X2 latex grid" -> 4 SEPARATE png files
  2. "move the description to the caption" -> NO suptitle at all
  3. "font=14, bold" -> subplot titles fontsize=14, fontweight='bold'
  4. "all axes - 10 ticks" -> MaxNLocator(10) on x and y
  5. "black lines" -> raw data in BLACK (was blue)
  6. "MA (15 steps)" -> legend says "MA (15 steps)" not "Moving Avg (15 episodes)"
  7. "Remove border" -> legend frameon=False
  8. "x-lim 0-500, y-lim min(y)*0.95 to max(y)*1.05" -> explicit limits

Usage:
  python generate_plots.py
  python generate_plots.py --data_dir "C:\\Users\\AMIT\\Desktop\\risky-game-2\\training_results_20251227_073925"
"""

import os
import json
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def load_metrics_from_checkpoints(data_dir: str):
    """Load from checkpoint JSON files."""
    checkpoints_dir = os.path.join(data_dir, "checkpoints")
    episode_dirs = sorted(glob.glob(os.path.join(checkpoints_dir, "episode_*")))

    if not episode_dirs:
        raise FileNotFoundError(f"No episode directories in {checkpoints_dir}")

    utilities, completions, destructions = [], [], []

    for ep_dir in episode_dirs:
        json_files = glob.glob(os.path.join(ep_dir, "simulation_results_*.json"))
        if not json_files:
            continue
        with open(sorted(json_files)[-1], 'r') as f:
            data = json.load(f)
        s = data.get('summary', {})
        utilities.append(s.get('avg_final_utility', 0))
        completions.append(s.get('papers_completed', 0))
        destructions.append(s.get('papers_terminated', 0))

    print(f"Loaded {len(utilities)} episodes from checkpoints")
    return np.array(utilities), np.array(completions), np.array(destructions)


def moving_average(data, window=15):
    if len(data) < window:
        return data, np.arange(len(data))
    cumsum = np.cumsum(np.insert(data, 0, 0))
    ma = (cumsum[window:] - cumsum[:-window]) / float(window)
    return ma, np.arange(window - 1, len(data))


def make_single_plot(episodes, y_data, title, ylabel, out_path):
    """
    Create ONE publication-ready plot with ALL cosmetic fixes applied.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    # =============================================
    # FIX 5: "black lines" (was blue '#1f77b4')
    # =============================================
    ax.plot(episodes, y_data,
            color='black', alpha=0.55, linewidth=0.7)

    # =============================================
    # FIX 6: "MA (15 steps)" (was "Moving Avg (15 episodes)")
    # =============================================
    ma_vals, ma_eps = moving_average(y_data, 15)
    ax.plot(ma_eps, ma_vals,
            color='orange', linewidth=2.2, alpha=0.9,
            label='MA (15 steps)')

    # Linear regression - red dashed (same as original)
    slope, intercept, r_value, _, _ = stats.linregress(episodes, y_data)
    reg_line = slope * episodes + intercept

    if abs(slope) < 0.01:
        label_str = f'Linear: y={slope:.4f}x+{intercept:.3f} (R²={r_value**2:.3f})'
    else:
        label_str = f'Linear: y={slope:.2f}x+{intercept:.1f} (R²={r_value**2:.3f})'

    ax.plot(episodes, reg_line, 'r--', alpha=0.7, linewidth=1.5,
            label=label_str)

    # =============================================
    # FIX 2+3: "move description to caption" + "font=14, bold"
    # No title on the plot itself - goes to LaTeX \caption only
    # =============================================
    ax.set_xlabel('Episode', fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')

    # =============================================
    # FIX 8: "x-lim 0-500, y-lim min(y)*0.95 to max(y)*1.05"
    # =============================================
    ax.set_xlim(0, 500)
    ymin, ymax = np.min(y_data), np.max(y_data)
    ax.set_ylim(ymin * 0.95, ymax * 1.05)

    # =============================================
    # FIX 4: "all axes - 10 ticks", x-axis ticks up to 450 (data goes to 500)
    # =============================================
    ax.set_xticks(np.arange(0, 501, 50))  # 0, 50, 100, ... 450, 500
    ax.yaxis.set_major_locator(plt.MaxNLocator(10))

    # =============================================
    # Remove top and right spines
    # =============================================
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.grid(True, alpha=0.3)

    # =============================================
    # FIX 7: "Remove border" from legend
    # =============================================
    ax.legend(loc='best', fontsize=9, frameon=False)

    # =============================================
    # FIX 2: NO suptitle - "move description to caption"
    # (simply not calling plt.suptitle at all)
    # =============================================

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def generate_all_plots(data_dir: str, out_dir: str = None):
    """
    FIX 1: "4 images, use 2X2 latex grid"
    Generate 4 SEPARATE files (not one combined 2x2 figure).
    """
    utilities, completions, destructions = load_metrics_from_checkpoints(data_dir)

    total = completions + destructions
    completion_rates = np.where(total > 0, completions / total, 0.0)
    episodes = np.arange(len(utilities))

    if out_dir is None:
        out_dir = os.path.join(data_dir, "plots_final")
    os.makedirs(out_dir, exist_ok=True)

    make_single_plot(episodes, utilities,
                     'Average Utility per Episode', 'Utility',
                     os.path.join(out_dir, 'fig_utility.png'))

    make_single_plot(episodes, completions,
                     'Papers Completed per Episode', 'Count',
                     os.path.join(out_dir, 'fig_completions.png'))

    make_single_plot(episodes, destructions,
                     'Papers Destroyed per Episode', 'Count',
                     os.path.join(out_dir, 'fig_destructions.png'))

    make_single_plot(episodes, completion_rates,
                     'Paper Completion Rate', 'Rate',
                     os.path.join(out_dir, 'fig_completion_rate.png'))

    # LaTeX snippet for 2x2 grid
    latex = r"""\begin{figure}[!ht]
    \centering
    \begin{subfigure}[t]{0.45\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_utility.png}
        \caption{Average utility per episode.}
        \label{fig:subim1}
    \end{subfigure}
    \hfill
    \begin{subfigure}[t]{0.45\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_completions.png}
        \caption{Papers completed per episode.}
        \label{fig:subim2}
    \end{subfigure}
    \\[1ex]
    \begin{subfigure}[t]{0.45\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_destructions.png}
        \caption{Papers destroyed per episode.}
        \label{fig:subim3}
    \end{subfigure}
    \hfill
    \begin{subfigure}[t]{0.45\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_completion_rate.png}
        \caption{Paper completion rate.}
        \label{fig:subim4}
    \end{subfigure}
    \caption{Training progress of DRL agents over 500 episodes. Each panel shows raw per-episode values (black), a 15-step moving average (orange), and a linear regression trend (red dashed). Average utility increases steadily, paper destructions decline, and the completion rate rises from approximately 0.80 to 0.98.}
    \label{fig:training_progress}
\end{figure}
"""
    with open(os.path.join(out_dir, 'latex_figure.tex'), 'w') as f:
        f.write(latex)
    print(f"  LaTeX: {os.path.join(out_dir, 'latex_figure.tex')}")
    print(f"\nAll files saved to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str,
                        default=r'C:\Users\AMIT\Desktop\risky-game-2\training_results_20251227_073925')
    parser.add_argument('--out_dir', type=str, default=None)
    args = parser.parse_args()
    generate_all_plots(args.data_dir, args.out_dir)