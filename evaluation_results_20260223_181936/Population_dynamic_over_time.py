"""
Figure D — Population Dynamics Over Time (0% Baseline)

3-panel time series sharing x-axis:
  Panel A: Number of active / completed / terminated papers over time
  Panel B: Average agent utility over time
  Panel C: Network metrics — clustering coefficient, avg shortest path, density

Usage:
    python generate_figure_d.py [path_to_evaluation_dir]
"""

import os, sys, json, glob, re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.ndimage import gaussian_filter1d


DEFAULT_DIR = r"C:\Users\AMIT\Desktop\risky-game-2\evaluation_results_20260223_181936"


# ── Helpers ────────────────────────────────────────────────────────────────
def is_bad(v):
    """Return True if value is None, NaN, or Inf."""
    if v is None:
        return True
    try:
        return np.isnan(v) or np.isinf(v)
    except (TypeError, ValueError):
        return True


# ── Extract time series data from 0% file ─────────────────────────────────
def extract_time_series(filepath: str):
    """
    Extract population_stats and network_states time series from 0% file.
    Returns dict with arrays for each metric, or None if data unavailable.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    basename = os.path.basename(filepath)
    history = data.get('history', {})

    if not history:
        print(f"    ⚠ No history data in {basename}")
        return None

    pop_stats = history.get('population_stats', [])
    net_states = history.get('network_states', [])
    agent_utilities_history = history.get('agent_utilities', [])

    if not pop_stats:
        print(f"    ⚠ No population_stats in {basename}")
        return None

    print(f"    ✓ {basename}: {len(pop_stats)} population steps, "
          f"{len(net_states)} network steps, "
          f"{len(agent_utilities_history)} utility snapshots")

    # ── Parse population_stats ────────────────────────────────────────
    steps = []
    n_active = []
    n_completed = []
    n_terminated = []
    avg_utility = []
    completion_rate = []

    for entry in pop_stats:
        if not isinstance(entry, dict):
            continue
        steps.append(entry.get('step', 0))
        n_active.append(entry.get('n_active_papers', 0))
        n_completed.append(entry.get('n_completed_papers', 0))
        n_terminated.append(entry.get('n_terminated_papers', 0))
        avg_utility.append(entry.get('avg_agent_utility', 0))
        cr = entry.get('completion_rate', 0)
        completion_rate.append(cr if cr is not None else 0)

    # ── Parse network_states ──────────────────────────────────────────
    net_steps = []
    clustering = []
    avg_path = []
    density = []
    n_components = []
    n_edges = []

    for entry in net_states:
        if not isinstance(entry, dict):
            continue
        net_steps.append(entry.get('step', 0))
        clustering.append(entry.get('avg_clustering', 0))

        # FIX: treat None, 0, NaN, and Inf as missing (fragmented network)
        ap = entry.get('avg_shortest_path', None)
        if ap is not None and ap > 0 and not np.isinf(ap) and not np.isnan(ap):
            avg_path.append(float(ap))
        else:
            avg_path.append(np.nan)

        density.append(entry.get('network_density', 0))
        n_components.append(entry.get('n_connected_components', 0))
        n_edges.append(entry.get('n_friendship_edges', 0))

    # ── Parse agent_utilities for Gini over time ──────────────────────
    gini_steps = []
    gini_values = []
    utility_std = []

    for entry in agent_utilities_history:
        if not isinstance(entry, dict):
            continue
        step = entry.get('step', 0)
        utils = entry.get('utilities', {})
        if isinstance(utils, dict) and utils:
            vals = np.array([float(v) for v in utils.values()])
            if len(vals) > 0:
                gini_steps.append(step)
                utility_std.append(float(np.std(vals)))

                # FIX: guard against zero-sum utilities (all agents at 0)
                total = float(np.sum(vals))
                if total <= 0:
                    gini_values.append(np.nan)
                    continue

                sorted_vals = np.sort(vals)
                n = len(sorted_vals)
                index = np.arange(1, n + 1)
                gini = (2 * np.sum(index * sorted_vals) / (n * total)) - (n + 1) / n
                gini_values.append(float(gini))

    result = {
        'steps': np.array(steps),
        'n_active': np.array(n_active),
        'n_completed': np.array(n_completed),
        'n_terminated': np.array(n_terminated),
        'avg_utility': np.array(avg_utility),
        'completion_rate': np.array(completion_rate),
        # Network
        'net_steps': np.array(net_steps),
        'clustering': np.array(clustering),
        'avg_path': np.array(avg_path, dtype=float),
        'density': np.array(density),
        'n_components': np.array(n_components),
        'n_edges': np.array(n_edges),
        # Gini
        'gini_steps': np.array(gini_steps),
        'gini_values': np.array(gini_values, dtype=float),
        'utility_std': np.array(utility_std, dtype=float),
    }

    # Summary info
    config = data.get('config', {})
    result['n_agents'] = config.get('n_agents', 10000)
    result['n_steps'] = config.get('n_steps', len(steps))
    result['summary'] = data.get('summary', {})

    # Diagnostics
    n_valid_gini = int(np.sum(~np.isnan(result['gini_values'])))
    n_valid_path = int(np.sum(~np.isnan(result['avg_path'])))
    print(f"    ✓ Valid Gini snapshots: {n_valid_gini} / {len(gini_values)}")
    print(f"    ✓ Valid avg-path steps: {n_valid_path} / {len(avg_path)} "
          f"(rest are ∞ — fragmented network)")

    return result


# ── Create the main 3-panel figure ─────────────────────────────────────────
def create_figure_d(ts, results_dir):
    """Create the 3-panel Figure D."""

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle('Simulation Dynamics Over Time (0% Strategic — Pure Greedy Baseline)',
                 fontsize=15, weight='bold', y=0.98)

    # Smoothing parameter
    sigma = 5

    # ── Panel A: Paper counts over time ───────────────────────────────
    ax = axes[0]

    steps = ts['steps']

    active_smooth    = gaussian_filter1d(ts['n_active'].astype(float),    sigma=sigma)
    completed_smooth = gaussian_filter1d(ts['n_completed'].astype(float), sigma=sigma)
    terminated_smooth= gaussian_filter1d(ts['n_terminated'].astype(float),sigma=sigma)

    ax.plot(steps, completed_smooth, color='#4DAF4A', linewidth=2, label='Completed (cumulative)')
    ax.fill_between(steps, 0, completed_smooth, alpha=0.15, color='#4DAF4A')

    ax.plot(steps, terminated_smooth, color='#E41A1C', linewidth=2, label='Terminated (cumulative)')
    ax.fill_between(steps, 0, terminated_smooth, alpha=0.15, color='#E41A1C')

    ax2 = ax.twinx()
    ax2.plot(steps, active_smooth, color='#377EB8', linewidth=2, linestyle='--',
             label='Active papers', alpha=0.8)
    ax2.set_ylabel('Active Papers', fontsize=11, color='#377EB8')
    ax2.tick_params(axis='y', labelcolor='#377EB8')

    ax.set_ylabel('Cumulative Papers', fontsize=11)
    ax.set_title('A. Paper Production Dynamics', fontsize=13, weight='bold')

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper left')
    ax.grid(axis='both', alpha=0.3, linestyle='--')

    summary = ts['summary']
    final_completed = summary.get('papers_completed', ts['n_completed'][-1])
    final_terminated= summary.get('papers_terminated', ts['n_terminated'][-1])
    final_active    = summary.get('papers_active', ts['n_active'][-1])
    comp_rate       = summary.get('completion_rate', 0)

    ax.text(0.98, 0.55,
            f'Final: {final_completed:,} completed\n'
            f'{final_terminated:,} terminated\n'
            f'{final_active:,} active\n'
            f'Rate: {comp_rate:.1%}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.9, edgecolor='gray'))

    # ── Panel B: Average utility + Gini ───────────────────────────────
    ax = axes[1]

    util_smooth = gaussian_filter1d(ts['avg_utility'].astype(float), sigma=sigma)
    ax.plot(steps, util_smooth, color='#984EA3', linewidth=2, label='Mean Utility')

    if len(ts['utility_std']) > 10:
        gini_steps = ts['gini_steps']
        std_smooth  = gaussian_filter1d(ts['utility_std'].astype(float), sigma=sigma)
        std_interp  = np.interp(steps, gini_steps, std_smooth)
        util_upper  = util_smooth + std_interp
        util_lower  = np.maximum(0, util_smooth - std_interp)
        ax.fill_between(steps, util_lower, util_upper, alpha=0.15, color='#984EA3',
                        label='±1 SD')

    ax.set_ylabel('Mean Agent Utility', fontsize=11, color='#984EA3')
    ax.tick_params(axis='y', labelcolor='#984EA3')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:,.0f}'))

    # FIX: only plot Gini where we have valid (non-NaN) values
    valid_gini_mask = ~np.isnan(ts['gini_values'])
    n_valid_gini = np.sum(valid_gini_mask)

    if n_valid_gini > 10:
        g_steps = ts['gini_steps'][valid_gini_mask]
        g_vals  = ts['gini_values'][valid_gini_mask]
        gini_smooth = gaussian_filter1d(g_vals.astype(float), sigma=sigma)

        ax2 = ax.twinx()
        ax2.plot(g_steps, gini_smooth, color='#FF7F00', linewidth=2,
                 linestyle='--', label='Gini Coefficient', alpha=0.8)
        ax2.set_ylabel('Gini Coefficient', fontsize=11, color='#FF7F00')
        ax2.tick_params(axis='y', labelcolor='#FF7F00')

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper left')

        final_gini_str = f'{g_vals[-1]:.3f}'
    else:
        ax.legend(fontsize=9, loc='upper left')
        final_gini_str = 'N/A (all utilities=0 at start)'

    ax.set_title('B. Utility Accumulation and Inequality', fontsize=13, weight='bold')
    ax.grid(axis='both', alpha=0.3, linestyle='--')

    final_util = summary.get('avg_final_utility', ts['avg_utility'][-1])
    ax.text(0.98, 0.35,
            f'Final mean: {final_util:,.0f}\nFinal Gini: {final_gini_str}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.9, edgecolor='gray'))

    # ── Panel C: Network metrics ──────────────────────────────────────
    ax = axes[2]

    if len(ts['net_steps']) > 10:
        net_steps = ts['net_steps']

        clust_smooth = gaussian_filter1d(ts['clustering'].astype(float), sigma=sigma)
        ax.plot(net_steps, clust_smooth, color='#E41A1C', linewidth=2,
                label='Clustering Coeff. C(t)')
        ax.set_ylabel('Clustering Coefficient', fontsize=11, color='#E41A1C')
        ax.tick_params(axis='y', labelcolor='#E41A1C')

        ax2 = ax.twinx()

        # FIX: filter both NaN and Inf before smoothing
        path_vals  = ts['avg_path'].copy()
        valid_mask = ~np.isnan(path_vals)   # NaN already encodes Inf values
        n_valid_path = np.sum(valid_mask)

        if n_valid_path > 10:
            path_clean = np.interp(np.arange(len(path_vals)),
                                   np.where(valid_mask)[0],
                                   path_vals[valid_mask])
            path_smooth = gaussian_filter1d(path_clean, sigma=sigma)
            ax2.plot(net_steps, path_smooth, color='#377EB8', linewidth=2,
                     linestyle='--', label='Avg Path Length L(t) — giant component', alpha=0.8)
        else:
            ax2.text(0.5, 0.5,
                     f'Avg path unavailable\n(network has {ts["n_components"][-1]:,} components)',
                     transform=ax2.transAxes, ha='center', va='center',
                     fontsize=10, color='#377EB8', style='italic')

        ax2.set_ylabel('Avg Shortest Path', fontsize=11, color='#377EB8')
        ax2.tick_params(axis='y', labelcolor='#377EB8')

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper left')

        # Annotation — FIX: guard inf/nan for final path display
        final_clust   = ts['clustering'][-1]
        last_path_val = ts['avg_path'][-1]
        path_str      = f'{last_path_val:.2f}' if not is_bad(last_path_val) else 'N/A (fragmented)'
        final_density = ts['density'][-1]
        final_comps   = ts['n_components'][-1]
        final_edges   = ts['n_edges'][-1]

        ax.text(0.98, 0.95,
                f'Final C={final_clust:.4f}\n'
                f'Final L={path_str}\n'
                f'Density={final_density:.6f}\n'
                f'Components={final_comps:,}\n'
                f'Edges={final_edges:,}',
                transform=ax.transAxes, ha='right', va='top', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.9, edgecolor='gray'))
    else:
        ax.text(0.5, 0.5, 'No network time series data available',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=14, color='gray')

    ax.set_xlabel('Simulation Step', fontsize=12)
    ax.set_title('C. Network Evolution (Small-World Diagnostics)', fontsize=13, weight='bold')
    ax.grid(axis='both', alpha=0.3, linestyle='--')

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    path_png = os.path.join(results_dir, 'figure_d_dynamics.png')
    plt.savefig(path_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Figure D saved to: {path_png}")
    plt.close()

    return path_png


# ── Create separate small-world diagnostics figure ─────────────────────────
def create_smallworld_figure(ts, results_dir):
    """
    Dedicated small-world figure with random-graph baselines.
    """
    if len(ts['net_steps']) < 10:
        print("    ⚠ Not enough network data for small-world figure")
        return None

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle('Small-World Diagnostics Over Time\n'
                 '(0% Strategic — Pure Greedy Baseline)',
                 fontsize=14, weight='bold', y=1.01)

    sigma     = 5
    net_steps = ts['net_steps']
    n_agents  = ts['n_agents']

    # ── Panel A: Clustering Coefficient ───────────────────────────────
    clust_smooth = gaussian_filter1d(ts['clustering'].astype(float), sigma=sigma)
    ax1.plot(net_steps, clust_smooth, color='#E41A1C', linewidth=2.5,
             label='Observed C(t)')
    ax1.fill_between(net_steps, 0, clust_smooth, alpha=0.1, color='#E41A1C')

    c_random = None
    if len(ts['n_edges']) > 0:
        avg_degree_series = 2 * ts['n_edges'].astype(float) / n_agents
        c_random          = avg_degree_series / n_agents
        c_random_smooth   = gaussian_filter1d(c_random, sigma=sigma)
        ax1.plot(net_steps, c_random_smooth, color='gray', linewidth=1.5,
                 linestyle=':', label=r'Random baseline: $C_{ER} \approx \langle k \rangle / N$')

    ax1.set_ylabel('Clustering Coefficient C(t)', fontsize=12)
    ax1.set_title('A. Global Clustering Coefficient', fontsize=13, weight='bold')
    ax1.legend(fontsize=10, loc='upper left')
    ax1.grid(axis='both', alpha=0.3, linestyle='--')

    if c_random is not None and ts['clustering'][-1] > 0 and c_random[-1] > 0:
        c_ratio = ts['clustering'][-1] / c_random[-1]
        ax1.text(0.98, 0.85, f'$C / C_{{ER}}$ = {c_ratio:.1f}×',
                 transform=ax1.transAxes, ha='right', va='top', fontsize=12,
                 fontweight='bold', color='#E41A1C',
                 bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.9))

    # ── Panel B: Average Shortest Path ────────────────────────────────
    # FIX: NaN already encodes Inf — same filter as in figure D
    path_vals  = ts['avg_path'].copy()
    valid_mask = ~np.isnan(path_vals)
    n_valid    = np.sum(valid_mask)

    pct_valid = 100 * n_valid / max(len(path_vals), 1)
    note_frag = (f'⚠ {100-pct_valid:.0f}% of steps have fragmented network (L=∞)\n'
                 f'Curve shows giant-component path length only')

    if n_valid > 10:
        path_clean  = np.interp(np.arange(len(path_vals)),
                                np.where(valid_mask)[0],
                                path_vals[valid_mask])
        path_smooth = gaussian_filter1d(path_clean, sigma=sigma)
        ax2.plot(net_steps, path_smooth, color='#377EB8', linewidth=2.5,
                 label='Observed L(t) — giant component')
        ax2.fill_between(net_steps, 0, path_smooth, alpha=0.1, color='#377EB8')

        if len(ts['n_edges']) > 0:
            avg_k       = 2 * ts['n_edges'].astype(float) / n_agents
            avg_k_safe  = np.clip(avg_k, 1.01, None)
            l_random    = np.log(n_agents) / np.log(avg_k_safe)
            l_random_sm = gaussian_filter1d(l_random, sigma=sigma)
            ax2.plot(net_steps, l_random_sm, color='gray', linewidth=1.5,
                     linestyle=':', label=r'Random baseline: $L_{ER} \approx \ln N / \ln \langle k \rangle$')

            if path_smooth[-1] > 0 and l_random_sm[-1] > 0:
                l_ratio = path_smooth[-1] / l_random_sm[-1]
                ax2.text(0.98, 0.85, f'$L / L_{{ER}}$ = {l_ratio:.2f}',
                         transform=ax2.transAxes, ha='right', va='top', fontsize=12,
                         fontweight='bold', color='#377EB8',
                         bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.9))

        ax2.text(0.02, 0.97, note_frag,
                 transform=ax2.transAxes, ha='left', va='top', fontsize=8,
                 color='gray', style='italic')
    else:
        ax2.text(0.5, 0.5,
                 f'Avg path unavailable for all steps\n'
                 f'(network has {ts["n_components"][-1]:,} components — fully fragmented)',
                 transform=ax2.transAxes, ha='center', va='center',
                 fontsize=12, color='gray', style='italic')

    ax2.set_xlabel('Simulation Step', fontsize=12)
    ax2.set_ylabel('Avg Shortest Path L(t)', fontsize=12)
    ax2.set_title('B. Average Path Length (Giant Component)', fontsize=13, weight='bold')
    ax2.legend(fontsize=10, loc='upper left')
    ax2.grid(axis='both', alpha=0.3, linestyle='--')

    plt.tight_layout()

    path_png = os.path.join(results_dir, 'figure_d_smallworld.png')
    plt.savefig(path_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Small-world diagnostics saved to: {path_png}")
    plt.close()

    return path_png


# ── Print summary statistics ──────────────────────────────────────────────
def print_statistics(ts, results_dir):
    """Print and save key statistics."""
    stats = {}

    print(f"\n{'='*60}")
    print(f"  SIMULATION DYNAMICS SUMMARY")
    print(f"{'='*60}")

    # Paper production
    if len(ts['n_completed']) > 1:
        comp_diff = np.diff(ts['n_completed'].astype(float))
        if len(comp_diff) > 100:
            n10        = max(10, len(comp_diff) // 10)
            early_rate = float(np.mean(comp_diff[:n10]))
            late_rate  = float(np.mean(comp_diff[-n10:]))
            stats['paper_production'] = {
                'early_rate': early_rate,
                'late_rate' : late_rate,
                'ratio'     : late_rate / early_rate if early_rate > 0 else 0,
            }
            print(f"  Paper completion rate:")
            print(f"    Early (first 10%): {early_rate:.2f} papers/step")
            print(f"    Late  (last  10%): {late_rate:.2f} papers/step")
            print(f"    Ratio: {stats['paper_production']['ratio']:.2f}")

    # Utility growth
    if len(ts['avg_utility']) > 1:
        util_diff = np.diff(ts['avg_utility'].astype(float))
        if len(util_diff) > 100:
            n10          = max(10, len(util_diff) // 10)
            early_growth = float(np.mean(util_diff[:n10]))
            late_growth  = float(np.mean(util_diff[-n10:]))
            stats['utility_growth'] = {
                'early_rate': early_growth,
                'late_rate' : late_growth,
                'final_mean': float(ts['avg_utility'][-1]),
            }
            print(f"  Utility growth:")
            print(f"    Early: {early_growth:.1f} util/step")
            print(f"    Late:  {late_growth:.1f} util/step")
            print(f"    Final mean: {ts['avg_utility'][-1]:,.0f}")

    # Gini evolution — FIX: use nanmax / nanmin, report valid count
    valid_gini = ts['gini_values'][~np.isnan(ts['gini_values'])]
    if len(valid_gini) > 0:
        stats['gini'] = {
            'initial'    : float(valid_gini[0]),
            'final'      : float(valid_gini[-1]),
            'max'        : float(np.nanmax(ts['gini_values'])),
            'min'        : float(np.nanmin(ts['gini_values'])),
            'n_valid'    : int(len(valid_gini)),
            'n_total'    : int(len(ts['gini_values'])),
        }
        print(f"  Gini coefficient ({len(valid_gini)}/{len(ts['gini_values'])} valid snapshots):")
        print(f"    Initial: {stats['gini']['initial']:.4f}")
        print(f"    Final:   {stats['gini']['final']:.4f}")
        print(f"    Range:   [{stats['gini']['min']:.4f}, {stats['gini']['max']:.4f}]")
    else:
        print(f"  Gini coefficient: all snapshots are NaN (utilities were 0 throughout)")
        stats['gini'] = {'note': 'all NaN — utilities summed to 0 at every snapshot'}

    # Network — FIX: guard inf/nan for avg_path
    if len(ts['clustering']) > 10:
        last_path  = ts['avg_path'][-1]
        path_final = float(last_path) if not is_bad(last_path) else None

        valid_path_vals = ts['avg_path'][~np.isnan(ts['avg_path'])]
        n_valid_path    = len(valid_path_vals)

        stats['network'] = {
            'final_clustering' : float(ts['clustering'][-1]),
            'final_avg_path'   : path_final,
            'final_density'    : float(ts['density'][-1]),
            'final_edges'      : int(ts['n_edges'][-1]),
            'final_components' : int(ts['n_components'][-1]),
            'pct_steps_fragmented': round(100 * (1 - n_valid_path / max(len(ts['avg_path']), 1)), 1),
        }
        print(f"  Network (final state):")
        print(f"    Clustering:  {stats['network']['final_clustering']:.6f}")
        if path_final is not None:
            print(f"    Avg path:    {path_final:.2f}")
        else:
            print(f"    Avg path:    N/A (network fragmented — {ts['n_components'][-1]:,} components)")
        print(f"    Density:     {stats['network']['final_density']:.6f}")
        print(f"    Edges:       {stats['network']['final_edges']:,}")
        print(f"    Components:  {stats['network']['final_components']:,}")
        print(f"    % steps fragmented: {stats['network']['pct_steps_fragmented']:.1f}%")

    # Save
    path_json = os.path.join(results_dir, 'figure_d_statistics.json')
    with open(path_json, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    print(f"\n✓ Statistics saved to: {path_json}")

    return stats


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    eval_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR

    if not os.path.isdir(eval_dir):
        print(f"ERROR: Directory not found: {eval_dir}")
        sys.exit(1)

    results_dir = os.path.join(eval_dir, "figure_d_results")
    os.makedirs(results_dir, exist_ok=True)
    print(f"Output directory: {results_dir}")

    # Find the 0% file specifically
    pattern_0 = os.path.join(eval_dir, "simulation_detailed_000pct_strategic.json")
    files = glob.glob(pattern_0)

    if not files:
        pattern_all = os.path.join(eval_dir, "simulation_detailed_*pct_strategic.json")
        all_files   = sorted(glob.glob(pattern_all))
        print(f"No 0% file found. Checking {len(all_files)} files for history data...")
        for f in all_files:
            with open(f, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
            if 'history' in data and data['history'].get('population_stats'):
                files = [f]
                print(f"  Found history data in: {os.path.basename(f)}")
                break

    if not files:
        print("ERROR: No file with time series data found.")
        sys.exit(1)

    filepath = files[0]
    print(f"Using file: {os.path.basename(filepath)}")

    # Extract data
    ts = extract_time_series(filepath)
    if ts is None:
        print("ERROR: Could not extract time series data.")
        sys.exit(1)

    # Generate figures
    print("\nGenerating Figure D (main)...")
    create_figure_d(ts, results_dir)

    print("\nGenerating small-world diagnostics...")
    create_smallworld_figure(ts, results_dir)

    # Statistics
    print_statistics(ts, results_dir)

    print(f"\n{'='*60}")
    print(f"ALL RESULTS SAVED TO: {results_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()