"""
Generate a log-log CCDF plot of completed papers per author (Lotka-style).

For each configuration (0%-100% strategic), plots the complementary cumulative
distribution P(X >= x) of the number of completed papers per author, with
separate curves for strategic and greedy agents.

Optionally fits a power-law tail and reports the exponent.

Usage:
    python generate_lotka_plot.py [path_to_evaluation_dir]
"""

import os, sys, json, glob, re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit
from collections import Counter, defaultdict


# ── Default path ────────────────────────────────────────────────────────────
DEFAULT_DIR = r"C:\Users\AMIT\Desktop\risky-game-2\evaluation_results_20260223_181936"


# ── Extract per-agent paper counts from a single file ──────────────────────
def extract_paper_counts(filepath: str):
    """
    Returns:
        strategic_counts: list of int (papers completed per strategic agent)
        greedy_counts:    list of int (papers completed per greedy agent)
        all_counts:       list of int (papers completed per agent, regardless of type)
        pct:              int  (strategic percentage, from filename)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    basename = os.path.basename(filepath)
    match = re.search(r'(\d{3})pct_strategic', basename)
    pct = int(match.group(1)) if match else -1

    n_agents = data.get('config', {}).get('n_agents', 10000)

    # ── Build strategic ID set from agent_utilities ──────────────────────
    strategic_ids = set()
    agents_dict = data.get('agent_utilities', {})
    if isinstance(agents_dict, dict):
        for aid, info in agents_dict.items():
            if isinstance(info, dict) and info.get('is_strategic', False):
                strategic_ids.add(int(aid))

    # ── Strategy 1: Count from top-level 'papers' list (10%+ files) ─────
    papers = data.get('papers', [])
    if papers and len(papers) > 10:
        agent_paper_count = Counter()
        n_completed_found = 0
        for paper in papers:
            if not isinstance(paper, dict):
                continue
            if paper.get('status', '') != 'completed':
                continue
            n_completed_found += 1
            author_ids = paper.get('author_ids', paper.get('author_list', []))
            for aid in author_ids:
                agent_paper_count[int(aid)] += 1

        if n_completed_found > 0:
            print(f"    -> Counted {n_completed_found} completed papers from 'papers' list")
            all_counts = []
            strategic_counts = []
            greedy_counts = []
            for aid in range(1, n_agents + 1):
                nc = agent_paper_count.get(aid, 0)
                all_counts.append(nc)
                if aid in strategic_ids:
                    strategic_counts.append(nc)
                else:
                    greedy_counts.append(nc)
            return strategic_counts, greedy_counts, all_counts, pct

    # ── Strategy 2: Count from history.paper_outcomes (Simulator 0%) ────
    history = data.get('history', {})
    paper_outcomes = history.get('paper_outcomes', [])
    if paper_outcomes and len(paper_outcomes) > 0:
        agent_paper_count = Counter()
        n_completed_found = 0
        for paper in paper_outcomes:
            if not isinstance(paper, dict):
                continue
            if paper.get('status', '') != 'completed':
                continue
            n_completed_found += 1
            authors = paper.get('author_list', paper.get('author_ids', []))
            for aid in authors:
                agent_paper_count[int(aid)] += 1

        if n_completed_found > 0:
            print(f"    -> Counted {n_completed_found} completed papers from 'history.paper_outcomes'")
            all_counts = []
            greedy_counts = []
            for aid in range(1, n_agents + 1):
                nc = agent_paper_count.get(aid, 0)
                all_counts.append(nc)
                greedy_counts.append(nc)  # Simulator = all greedy
            return [], greedy_counts, all_counts, pct

    # ── No usable paper-level data ──────────────────────────────────────
    print(f"    ** No per-paper data available in {basename} "
          f"(papers: {len(papers)} items, paper_outcomes: {len(paper_outcomes)} items)")
    print(f"       Lotka plot will skip this configuration.")
    return [], [], [], pct


# ── Compute CCDF ───────────────────────────────────────────────────────────
def compute_ccdf(counts):
    """
    Given a list of integer counts, return (x_vals, ccdf_vals) for the CCDF.
    x_vals:    sorted unique values (only > 0)
    ccdf_vals: P(X >= x) for each x
    """
    counts = [c for c in counts if c > 0]  # exclude zero-paper authors for log-log
    if not counts:
        return np.array([]), np.array([])

    counts = np.array(sorted(counts))
    n = len(counts)
    unique_vals = np.unique(counts)

    ccdf = []
    for x in unique_vals:
        ccdf.append(np.sum(counts >= x) / n)

    return unique_vals, np.array(ccdf)


# ── Fit power law to CCDF tail ─────────────────────────────────────────────
def fit_power_law(x, y, x_min=None):
    """
    Fit P(X >= x) ~ C * x^(-alpha+1) to the CCDF tail via OLS in log-log.
    Returns dict with: alpha, x_min, r2, slope, intercept (log10 scale),
    and arrays x_fit, y_fit for plotting the fitted line.
    Returns None if fit is not possible.
    """
    if len(x) < 5:
        return None

    log_x = np.log10(x.astype(float))
    log_y = np.log10(y.astype(float))

    # Auto-detect x_min: use upper 50% of data range
    if x_min is None:
        midpoint = len(log_x) // 2
        if midpoint < 3:
            midpoint = max(2, len(log_x) - 3)
    else:
        midpoint = np.searchsorted(x, x_min)

    log_x_tail = log_x[midpoint:]
    log_y_tail = log_y[midpoint:]

    if len(log_x_tail) < 3:
        log_x_tail = log_x[max(0, len(log_x) - 5):]
        log_y_tail = log_y[max(0, len(log_y) - 5):]
        midpoint = max(0, len(log_x) - 5)

    if len(log_x_tail) < 2:
        return None

    try:
        coeffs = np.polyfit(log_x_tail, log_y_tail, 1)
        slope, intercept = coeffs[0], coeffs[1]
        alpha = -slope + 1  # CCDF: P(X>=x) ~ x^{-(alpha-1)}

        # R-squared
        y_pred = np.polyval(coeffs, log_x_tail)
        ss_res = np.sum((log_y_tail - y_pred) ** 2)
        ss_tot = np.sum((log_y_tail - np.mean(log_y_tail)) ** 2)
        r_sq = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        # Generate fitted line over full x range for plotting
        x_fit = np.logspace(np.log10(x[midpoint]), np.log10(x[-1]), 50)
        y_fit = 10**intercept * x_fit**slope

        return {
            'alpha': alpha, 'x_min': float(x[midpoint]), 'r2': r_sq,
            'slope': slope, 'intercept': intercept,
            'x_fit': x_fit, 'y_fit': y_fit,
        }
    except Exception:
        return None


# ── Fit lognormal CCDF ────────────────────────────────────────────────────
def fit_lognormal(counts):
    """
    Fit a lognormal distribution to the raw count data (values > 0).
    Returns dict with: mu, sigma, r2, x_fit, y_fit for plotting.
    Returns None if fit is not possible.
    """
    from scipy.stats import lognorm

    vals = np.array([c for c in counts if c > 0], dtype=float)
    if len(vals) < 10:
        return None

    try:
        # Fit lognormal parameters via MLE
        shape, loc, scale = lognorm.fit(vals, floc=0)  # shape=sigma, scale=exp(mu)
        mu = np.log(scale)
        sigma = shape

        # Compute theoretical CCDF = 1 - CDF = survival function
        x_unique = np.sort(np.unique(vals))
        x_fit = np.logspace(np.log10(x_unique[0]), np.log10(x_unique[-1]), 100)
        y_fit = lognorm.sf(x_fit, shape, loc=loc, scale=scale)

        # Compute R² against empirical CCDF
        x_emp, y_emp = compute_ccdf(counts)
        if len(x_emp) < 3:
            return None
        # Interpolate theoretical onto empirical x values
        y_theo = lognorm.sf(x_emp.astype(float), shape, loc=loc, scale=scale)
        # R² in log space
        log_emp = np.log10(np.clip(y_emp, 1e-10, 1))
        log_theo = np.log10(np.clip(y_theo, 1e-10, 1))
        ss_res = np.sum((log_emp - log_theo) ** 2)
        ss_tot = np.sum((log_emp - np.mean(log_emp)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        return {
            'mu': mu, 'sigma': sigma, 'r2': r2,
            'x_fit': x_fit, 'y_fit': y_fit,
        }
    except Exception:
        return None


# ── Create single-panel CCDF plot for one configuration ────────────────────
def plot_single_config(ax, strategic_counts, greedy_counts, pct, colors):
    """Plot CCDF for one configuration on a given axes, with fitted curves."""
    plotted = False
    text_y = 0.95  # running y-position for annotation text

    for label, counts, color, marker in [
        ('Greedy',    greedy_counts,    colors['greedy'],    'o'),
        ('Strategic', strategic_counts, colors['strategic'], 's'),
    ]:
        if not counts:
            continue
        x_emp, y_emp = compute_ccdf(counts)
        if len(x_emp) == 0:
            continue

        # Empirical CCDF
        ax.plot(x_emp, y_emp, f'{marker}-', color=color, alpha=0.7,
                markersize=3, linewidth=1.2, label=label)

        # Power-law fit (dashed line)
        pl = fit_power_law(x_emp, y_emp)
        if pl is not None:
            ax.plot(pl['x_fit'], pl['y_fit'], '--', color=color, alpha=0.5,
                    linewidth=1.5, label=f'{label} PL (α={pl["alpha"]:.2f})')

        # Lognormal fit (dotted line)
        ln = fit_lognormal(counts)
        if ln is not None:
            ax.plot(ln['x_fit'], ln['y_fit'], ':', color=color, alpha=0.5,
                    linewidth=1.5, label=f'{label} LN (μ={ln["mu"]:.2f})')

        # Annotation box
        parts = []
        if pl is not None:
            parts.append(f'PL α={pl["alpha"]:.2f} (R²={pl["r2"]:.2f})')
        if ln is not None:
            parts.append(f'LN μ={ln["mu"]:.2f},σ={ln["sigma"]:.2f} (R²={ln["r2"]:.2f})')
        if parts:
            txt = f'{label}: ' + '; '.join(parts)
            ax.text(0.97, text_y, txt, transform=ax.transAxes, ha='right', va='top',
                    fontsize=6, color=color,
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8, edgecolor=color))
            text_y -= 0.10

        plotted = True

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_title(f'{pct}% Strategic', fontsize=10, weight='bold')
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    if plotted:
        ax.legend(fontsize=6, loc='lower left', framealpha=0.9)

    return plotted


# ── Save each panel as a separate image in a dedicated subfolder ────────────
def create_individual_panel_figures(all_data, results_dir):
    """
    For each configuration, saves a single standalone figure (one panel per file).
    All images are stored in: results_dir/lotka_panels/
    """
    panels_dir = os.path.join(results_dir, 'lotka_panels')
    os.makedirs(panels_dir, exist_ok=True)
    print(f"Individual panel output directory: {panels_dir}")

    colors = {'strategic': '#2166AC', 'greedy': '#B2182B'}
    saved_paths = []

    for s_counts, g_counts, a_counts, pct in sorted(all_data, key=lambda x: x[3]):
        fig, ax = plt.subplots(figsize=(6, 5))

        plotted = plot_single_config(ax, s_counts, g_counts, pct, colors)

        ax.set_xlabel('Completed Papers per Author', fontsize=12)
        ax.set_ylabel(r'$P(X \geq x)$', fontsize=12)

        fig.suptitle(
            f'Productivity Distribution: Log–Log CCDF\n'
            f'{pct}% Strategic Population',
            fontsize=12, weight='bold'
        )

        plt.tight_layout()

        filename = f'lotka_panel_{pct:03d}pct_strategic.png'
        path_png = os.path.join(panels_dir, filename)
        plt.savefig(path_png, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        saved_paths.append(path_png)
        print(f"  ✓ Saved: {filename}")

    print(f"✓ All {len(saved_paths)} individual panels saved to: {panels_dir}")
    return saved_paths


# ── Create the main multi-panel figure ─────────────────────────────────────
def create_lotka_figure(all_data, results_dir):
    """
    all_data: list of (strategic_counts, greedy_counts, all_counts, pct)
    Saves a unified multi-panel figure AND individual panel images in a subfolder.
    """
    all_data.sort(key=lambda x: x[3])
    n_configs = len(all_data)

    # Layout: up to 4 columns
    ncols = min(4, n_configs)
    nrows = (n_configs + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows),
                             squeeze=False)

    colors = {'strategic': '#2166AC', 'greedy': '#B2182B'}

    for idx, (s_counts, g_counts, a_counts, pct) in enumerate(all_data):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row][col]
        plot_single_config(ax, s_counts, g_counts, pct, colors)

    # Hide unused axes
    for idx in range(n_configs, nrows * ncols):
        row = idx // ncols
        col = idx % ncols
        axes[row][col].set_visible(False)

    # Common axis labels
    fig.text(0.5, 0.02, 'Completed Papers per Author', ha='center', fontsize=14)
    fig.text(0.02, 0.5, r'$P(X \geq x)$', va='center', rotation='vertical', fontsize=14)

    fig.suptitle('Productivity Distribution: Log–Log CCDF of Papers per Author\n'
                 '(Lotka-style Heavy-Tail Analysis)',
                 fontsize=15, weight='bold', y=0.98)

    plt.tight_layout(rect=[0.04, 0.05, 1, 0.94])

    path_png = os.path.join(results_dir, 'lotka_ccdf_panels.png')
    plt.savefig(path_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Multi-panel figure saved to: {path_png}")
    plt.close()

    # ── Save each panel as a separate image in lotka_panels/ ────────────
    create_individual_panel_figures(all_data, results_dir)

    return path_png


# ── Create overlay figure (all configs in one plot) ────────────────────────
def create_overlay_figure(all_data, results_dir):
    """Single plot with all configurations overlaid, split by agent type."""
    all_data.sort(key=lambda x: x[3])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    cmap_greedy = plt.cm.Reds(np.linspace(0.3, 0.9, len(all_data)))
    cmap_strat = plt.cm.Blues(np.linspace(0.3, 0.9, len(all_data)))

    # Left panel: Greedy agents across configs
    for idx, (s_counts, g_counts, a_counts, pct) in enumerate(all_data):
        if g_counts:
            x, y = compute_ccdf(g_counts)
            if len(x) > 0:
                ax1.plot(x, y, 'o-', color=cmap_greedy[idx], alpha=0.8,
                         markersize=2, linewidth=1.2, label=f'{pct}%')

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel('Completed Papers per Author', fontsize=12)
    ax1.set_ylabel(r'$P(X \geq x)$', fontsize=12)
    ax1.set_title('Greedy Agents', fontsize=13, weight='bold', color='#B2182B')
    ax1.legend(title='Strategic %', fontsize=8, title_fontsize=9, loc='lower left')
    ax1.grid(True, alpha=0.3, which='both', linestyle='--')

    # Right panel: Strategic agents across configs
    for idx, (s_counts, g_counts, a_counts, pct) in enumerate(all_data):
        if s_counts:
            x, y = compute_ccdf(s_counts)
            if len(x) > 0:
                ax2.plot(x, y, 's-', color=cmap_strat[idx], alpha=0.8,
                         markersize=2, linewidth=1.2, label=f'{pct}%')

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Completed Papers per Author', fontsize=12)
    ax2.set_ylabel(r'$P(X \geq x)$', fontsize=12)
    ax2.set_title('Strategic Agents', fontsize=13, weight='bold', color='#2166AC')
    ax2.legend(title='Strategic %', fontsize=8, title_fontsize=9, loc='lower left')
    ax2.grid(True, alpha=0.3, which='both', linestyle='--')

    fig.suptitle('Productivity CCDF by Agent Type Across Population Compositions',
                 fontsize=14, weight='bold', y=1.01)

    plt.tight_layout()
    path_png = os.path.join(results_dir, 'lotka_ccdf_overlay.png')
    plt.savefig(path_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Overlay figure saved to: {path_png}")
    plt.close()

    return path_png


# ── Save summary statistics to file ────────────────────────────────────────
def save_summary(all_data, results_dir):
    """Save tail exponents and descriptive stats."""
    rows = []
    for s_counts, g_counts, a_counts, pct in sorted(all_data, key=lambda x: x[3]):
        row = {'strategic_pct': pct}

        for label, counts in [('all', a_counts), ('strategic', s_counts), ('greedy', g_counts)]:
            counts_pos = [c for c in counts if c > 0]
            if counts_pos:
                row[f'{label}_n_authors'] = len(counts)
                row[f'{label}_n_active'] = len(counts_pos)
                row[f'{label}_mean'] = float(np.mean(counts_pos))
                row[f'{label}_median'] = float(np.median(counts_pos))
                row[f'{label}_max'] = int(np.max(counts_pos))
                row[f'{label}_std'] = float(np.std(counts_pos))

                # Power-law fit
                x, y = compute_ccdf(counts)
                pl = fit_power_law(x, y)
                row[f'{label}_pl_alpha'] = pl['alpha'] if pl else None
                row[f'{label}_pl_xmin'] = pl['x_min'] if pl else None
                row[f'{label}_pl_r2'] = pl['r2'] if pl else None

                # Lognormal fit
                ln = fit_lognormal(counts)
                row[f'{label}_ln_mu'] = ln['mu'] if ln else None
                row[f'{label}_ln_sigma'] = ln['sigma'] if ln else None
                row[f'{label}_ln_r2'] = ln['r2'] if ln else None

                # Top-10% share of production
                counts_sorted = np.sort(counts_pos)[::-1]
                top10_n = max(1, len(counts_sorted) // 10)
                top10_share = np.sum(counts_sorted[:top10_n]) / np.sum(counts_sorted)
                row[f'{label}_top10pct_share'] = float(top10_share)
            else:
                row[f'{label}_n_authors'] = 0

        rows.append(row)

    path_json = os.path.join(results_dir, 'lotka_summary.json')
    with open(path_json, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2)
    print(f"✓ Summary stats saved to: {path_json}")

    # Also print a concise table
    print(f"\n{'='*90}")
    print("LOTKA PRODUCTIVITY SUMMARY")
    print(f"{'='*90}")
    print(f"{'Strat%':>7} │ {'Type':>10} │ {'Mean':>6} │ {'Max':>5} │ "
          f"{'PL α':>6} │ {'PL R²':>6} │ "
          f"{'LN μ':>6} │ {'LN σ':>6} │ {'LN R²':>6} │ {'Top10%':>7}")
    print(f"{'─'*7}─┼─{'─'*10}─┼─{'─'*6}─┼─{'─'*5}─┼─"
          f"{'─'*6}─┼─{'─'*6}─┼─"
          f"{'─'*6}─┼─{'─'*6}─┼─{'─'*6}─┼─{'─'*7}")

    for row in rows:
        pct = row['strategic_pct']
        for label in ['greedy', 'strategic', 'all']:
            if row.get(f'{label}_n_active', 0) == 0:
                continue
            def f(key, fmt='.2f'):
                v = row.get(f'{label}_{key}')
                return f'{v:{fmt}}' if v is not None else '---'

            print(f"{pct:>7} │ {label:>10} │ {f('mean', '.1f'):>6} │ {row[f'{label}_max']:>5} │ "
                  f"{f('pl_alpha'):>6} │ {f('pl_r2', '.3f'):>6} │ "
                  f"{f('ln_mu'):>6} │ {f('ln_sigma'):>6} │ {f('ln_r2', '.3f'):>6} │ "
                  f"{row.get(f'{label}_top10pct_share', 0):.1%}")

    return rows


# ── Generate LaTeX snippet for the paper ───────────────────────────────────
def generate_latex_snippet(rows, results_dir):
    """Generate a LaTeX table with power-law + lognormal fit stats."""
    lines = []
    lines.append(r"""
\begin{table}[ht!]
\centering
\caption{Productivity distribution statistics (Lotka-style analysis). For each population composition, we report the mean number of completed papers per active author, the power-law tail exponent $\hat{\alpha}$ and its $R^2$, the lognormal fit parameters $\hat{\mu}$ and $\hat{\sigma}$ with $R^2$, and the share of total production attributable to the top 10\% most productive authors. Power-law exponents are estimated via OLS on the log--log CCDF; lognormal parameters via MLE.}
\label{tab:lotka_stats}
\resizebox{\textwidth}{!}{%
\begin{tabular}{c|cccc|cccc|cccc}
\hline
 & \multicolumn{4}{c|}{\textbf{All Agents}} & \multicolumn{4}{c|}{\textbf{Strategic}} & \multicolumn{4}{c}{\textbf{Greedy}} \\
\textbf{Strat.\%} & $\bar{x}$ & $\hat{\alpha}$ (PL) & $\hat{\mu},\hat{\sigma}$ (LN) & Top10\% & $\bar{x}$ & $\hat{\alpha}$ & $\hat{\mu},\hat{\sigma}$ & Top10\% & $\bar{x}$ & $\hat{\alpha}$ & $\hat{\mu},\hat{\sigma}$ & Top10\% \\
\hline""")

    for row in rows:
        pct = row['strategic_pct']
        parts = [str(pct)]
        for label in ['all', 'strategic', 'greedy']:
            if row.get(f'{label}_n_active', 0) > 0:
                mean_s = f"{row[f'{label}_mean']:.1f}"
                # Power-law
                pl_a = row.get(f'{label}_pl_alpha')
                pl_r = row.get(f'{label}_pl_r2')
                if pl_a is not None:
                    alpha_s = f"{pl_a:.2f}"
                    if pl_r is not None:
                        alpha_s += f" ({pl_r:.2f})"
                else:
                    alpha_s = '---'
                # Lognormal
                ln_mu = row.get(f'{label}_ln_mu')
                ln_sig = row.get(f'{label}_ln_sigma')
                ln_r = row.get(f'{label}_ln_r2')
                if ln_mu is not None:
                    ln_s = f"{ln_mu:.2f},{ln_sig:.2f}"
                    if ln_r is not None:
                        ln_s += f" ({ln_r:.2f})"
                else:
                    ln_s = '---'
                # Top 10%
                top10_s = f"{row[f'{label}_top10pct_share']*100:.1f}\\%" \
                    if f'{label}_top10pct_share' in row else '---'
                parts.extend([mean_s, alpha_s, ln_s, top10_s])
            else:
                parts.extend(['---', '---', '---', '---'])

        lines.append(' & '.join(parts) + r' \\')

    lines.append(r"""\hline
\end{tabular}%
}
\end{table}""")

    latex = '\n'.join(lines)

    path_tex = os.path.join(results_dir, 'lotka_stats_table.tex')
    with open(path_tex, 'w', encoding='utf-8') as f:
        f.write(latex)
    print(f"✓ LaTeX table saved to: {path_tex}")

    print("\n" + "=" * 80)
    print("LATEX TABLE (copy-paste into your paper):")
    print("=" * 80)
    print(latex)

    return latex


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    eval_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR

    if not os.path.isdir(eval_dir):
        print(f"ERROR: Directory not found: {eval_dir}")
        sys.exit(1)

    results_dir = os.path.join(eval_dir, "lotka_results")
    os.makedirs(results_dir, exist_ok=True)
    print(f"Output directory: {results_dir}")

    pattern = os.path.join(eval_dir, "simulation_detailed_*pct_strategic.json")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"ERROR: No detailed JSON files found in {eval_dir}")
        sys.exit(1)

    print(f"Found {len(files)} files:")
    for f in files:
        print(f"  {os.path.basename(f)}")

    all_data = []
    for filepath in files:
        try:
            s_counts, g_counts, a_counts, pct = extract_paper_counts(filepath)
            if not a_counts or max(a_counts) == 0:
                print(f"  ⊘ {os.path.basename(filepath)}: skipped (no paper count data)")
                continue
            total_active = sum(1 for c in a_counts if c > 0)
            print(f"  ✓ {os.path.basename(filepath)}: {pct}% strategic, "
                  f"{len(a_counts)} agents, {total_active} with ≥1 paper, "
                  f"max={max(a_counts) if a_counts else 0}")
            all_data.append((s_counts, g_counts, a_counts, pct))
        except Exception as e:
            import traceback
            print(f"  ✗ {os.path.basename(filepath)}: ERROR - {e}")
            traceback.print_exc()

    if not all_data:
        print("ERROR: No files processed.")
        sys.exit(1)

    # Generate plots
    print("\nGenerating plots...")
    create_lotka_figure(all_data, results_dir)
    create_overlay_figure(all_data, results_dir)

    # Summary stats + LaTeX
    print("\nComputing summary statistics...")
    rows = save_summary(all_data, results_dir)
    generate_latex_snippet(rows, results_dir)

    print(f"\n{'=' * 60}")
    print(f"ALL RESULTS SAVED TO: {results_dir}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()