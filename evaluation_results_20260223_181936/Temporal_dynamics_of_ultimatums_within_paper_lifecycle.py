"""
Figure B — "When do conflicts erupt?"
Temporal dynamics of ultimatums within the paper lifecycle.

2-panel figure:
  Panel A: Distribution of ultimatum timing (week) — strategic vs greedy initiators
  Panel B: Outcome by timing — does when you raise an ultimatum predict success?

Usage:
    python generate_figure_b.py [path_to_evaluation_dir]
"""

import os, sys, json, glob, re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from collections import defaultdict
from scipy.ndimage import gaussian_filter1d


DEFAULT_DIR = r"C:\Users\AMIT\Desktop\risky-game-2\evaluation_results_20260223_181936"


# ── Extract ultimatum timing data from a file ─────────────────────────────
def extract_timing_data(filepath: str):
    """
    Returns a dict with:
        pct: int
        ultimatums: list of dicts with timing + type + outcome info
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    basename = os.path.basename(filepath)
    match = re.search(r'(\d{3})pct_strategic', basename)
    pct = int(match.group(1)) if match else -1

    # Build strategic ID set
    strategic_ids = set()
    agents_dict = data.get('agent_utilities', {})
    if isinstance(agents_dict, dict):
        for aid, info in agents_dict.items():
            if isinstance(info, dict) and info.get('is_strategic', False):
                strategic_ids.add(int(aid))

    # No longer skipping files with 0 strategic agents

    papers = data.get('papers', [])
    if not papers or len(papers) < 10:
        print(f"    ⚠ No paper data in {basename} — skipping")
        return None

    ultimatums = []
    for paper in papers:
        ult_list = paper.get('ultimatums', [])
        if not ult_list:
            continue

        paper_n_authors = len(paper.get('author_ids', []))

        for ult in ult_list:
            if not isinstance(ult, dict):
                continue

            initiator_id = ult.get('agent_id')
            if initiator_id is None:
                continue
            initiator_id = int(initiator_id)

            week = ult.get('week')
            if week is None:
                continue
            week = int(week)

            outcome = ult.get('outcome', 'unknown')
            initiator_type = 'strategic' if initiator_id in strategic_ids else 'greedy'

            current_pos = ult.get('current_position', 0)
            desired_pos = ult.get('desired_position', 0)
            gap = abs(current_pos - desired_pos)

            ultimatums.append({
                'week': week,
                'initiator_type': initiator_type,
                'outcome': outcome,
                'position_gap': gap,
                'demands_first': desired_pos == 0,
                'n_authors': paper_n_authors,
            })

    if not ultimatums:
        print(f"    ⚠ No ultimatum data in {basename} — skipping")
        return None

    print(f"    ✓ {basename}: {pct}% strategic, {len(ultimatums)} ultimatums with timing data")
    return {
        'pct': pct,
        'ultimatums': ultimatums,
    }


# ── Create the 2-panel figure ─────────────────────────────────────────────
def create_figure_b(all_file_data, results_dir):
    """Create the 2-panel Figure B."""

    # Aggregate all ultimatums across configurations
    all_ults = []
    for fd in all_file_data:
        for ult in fd['ultimatums']:
            ult_copy = dict(ult)
            ult_copy['config_pct'] = fd['pct']
            all_ults.append(ult_copy)

    if not all_ults:
        print("ERROR: No ultimatum data to plot")
        return

    strategic_weeks = [u['week'] for u in all_ults if u['initiator_type'] == 'strategic']
    greedy_weeks = [u['week'] for u in all_ults if u['initiator_type'] == 'greedy']

    max_week = max(u['week'] for u in all_ults)

    color_s = '#2166AC'
    color_g = '#B2182B'
    color_acc = '#4DAF4A'
    color_with = '#FF7F00'
    color_term = '#E41A1C'

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Temporal Dynamics of Ultimatums Within Paper Lifecycle',
                 fontsize=15, weight='bold', y=1.02)

    # ── Panel A: KDE of ultimatum timing ──────────────────────────────
    ax = axes[0]

    bin_edges = np.linspace(0, max_week + 1, 40)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    if strategic_weeks:
        hist_s, _ = np.histogram(strategic_weeks, bins=bin_edges, density=True)
        hist_s_smooth = gaussian_filter1d(hist_s, sigma=1.5)
        ax.fill_between(bin_centers, hist_s_smooth, alpha=0.3, color=color_s)
        ax.plot(bin_centers, hist_s_smooth, color=color_s, linewidth=2,
                label=f'Strategic (n={len(strategic_weeks):,})')

    if greedy_weeks:
        hist_g, _ = np.histogram(greedy_weeks, bins=bin_edges, density=True)
        hist_g_smooth = gaussian_filter1d(hist_g, sigma=1.5)
        ax.fill_between(bin_centers, hist_g_smooth, alpha=0.3, color=color_g)
        ax.plot(bin_centers, hist_g_smooth, color=color_g, linewidth=2,
                label=f'Greedy (n={len(greedy_weeks):,})')

    # Add median lines
    if strategic_weeks:
        med_s = np.median(strategic_weeks)
        ax.axvline(med_s, color=color_s, linestyle='--', alpha=0.7, linewidth=1.5)
        ax.text(med_s + 1, ax.get_ylim()[1] * 0.92, f'Med={med_s:.0f}',
                color=color_s, fontsize=9, fontweight='bold')
    if greedy_weeks:
        med_g = np.median(greedy_weeks)
        ax.axvline(med_g, color=color_g, linestyle='--', alpha=0.7, linewidth=1.5)
        ax.text(med_g + 1, ax.get_ylim()[1] * 0.82, f'Med={med_g:.0f}',
                color=color_g, fontsize=9, fontweight='bold')

    ax.set_xlabel('Week Within Paper', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('A. When Are Ultimatums Raised?', fontsize=13, weight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(axis='both', alpha=0.3, linestyle='--')

    # ── Panel B: Outcome by timing (binned) ───────────────────────────
    ax = axes[1]

    # Bin weeks into intervals
    n_bins = 8
    week_bins = np.linspace(0, max_week + 1, n_bins + 1)
    bin_labels = []
    bin_accepted = []
    bin_withdrawn = []
    bin_terminated = []
    bin_totals = []

    for i in range(n_bins):
        lo, hi = week_bins[i], week_bins[i + 1]
        label = f'{int(lo)}-{int(hi)}'
        bin_labels.append(label)

        ults_in_bin = [u for u in all_ults if lo <= u['week'] < hi]
        total = len(ults_in_bin)
        bin_totals.append(total)

        if total > 0:
            n_acc = sum(1 for u in ults_in_bin if u['outcome'] == 'accepted')
            n_with = sum(1 for u in ults_in_bin if u['outcome'] == 'withdrawn')
            n_term = sum(1 for u in ults_in_bin
                         if u['outcome'] in ('terminated', 'insist', 'destroy'))
            bin_accepted.append(n_acc / total * 100)
            bin_withdrawn.append(n_with / total * 100)
            bin_terminated.append(n_term / total * 100)
        else:
            bin_accepted.append(0)
            bin_withdrawn.append(0)
            bin_terminated.append(0)

    x_pos = np.arange(n_bins)
    bar_w = 0.65

    ax.bar(x_pos, bin_accepted, bar_w, color=color_acc, alpha=0.85,
           label='Accepted', edgecolor='white')
    ax.bar(x_pos, bin_withdrawn, bar_w, bottom=bin_accepted,
           color=color_with, alpha=0.85, label='Withdrawn', edgecolor='white')
    bottoms = [a + w for a, w in zip(bin_accepted, bin_withdrawn)]
    ax.bar(x_pos, bin_terminated, bar_w, bottom=bottoms,
           color=color_term, alpha=0.85, label='Terminated', edgecolor='white')

    # Annotate totals
    for i, total in enumerate(bin_totals):
        if total > 0:
            ax.text(i, 102, f'n={total:,}', ha='center', va='bottom',
                    fontsize=7, fontweight='bold', rotation=0)

    ax.set_xlabel('Week Interval', fontsize=12)
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('B. Outcome by Timing', fontsize=13, weight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(bin_labels, fontsize=8, rotation=30)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()

    path_png = os.path.join(results_dir, 'figure_b_timing.png')
    plt.savefig(path_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Figure B saved to: {path_png}")
    plt.close()

    return path_png


# ── Create per-configuration breakdown figure ─────────────────────────────
def create_figure_b_per_config(all_file_data, results_dir):
    """Additional: per-config timing comparison."""
    n_configs = len(all_file_data)
    if n_configs < 2:
        return None

    fig, axes = plt.subplots(1, n_configs, figsize=(5 * n_configs, 5), squeeze=False)
    fig.suptitle('Ultimatum Timing by Population Composition',
                 fontsize=14, weight='bold', y=1.02)

    color_s = '#2166AC'
    color_g = '#B2182B'

    for idx, fd in enumerate(sorted(all_file_data, key=lambda d: d['pct'])):
        ax = axes[0, idx]

        s_weeks = [u['week'] for u in fd['ultimatums'] if u['initiator_type'] == 'strategic']
        g_weeks = [u['week'] for u in fd['ultimatums'] if u['initiator_type'] == 'greedy']

        max_week = max(u['week'] for u in fd['ultimatums']) if fd['ultimatums'] else 100
        bins = np.linspace(0, max_week + 1, 30)

        if g_weeks:
            ax.hist(g_weeks, bins=bins, density=True, alpha=0.5, color=color_g,
                    label=f'Greedy (n={len(g_weeks)})', edgecolor='white')
        if s_weeks:
            ax.hist(s_weeks, bins=bins, density=True, alpha=0.5, color=color_s,
                    label=f'Strategic (n={len(s_weeks)})', edgecolor='white')

        ax.set_title(f'{fd["pct"]}% Strategic', fontsize=11, weight='bold')
        ax.set_xlabel('Week', fontsize=10)
        if idx == 0:
            ax.set_ylabel('Density', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()

    path_png = os.path.join(results_dir, 'figure_b_per_config.png')
    plt.savefig(path_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Per-config timing figure saved to: {path_png}")
    plt.close()
    return path_png


# ── Print detailed statistics ─────────────────────────────────────────────
def print_statistics(all_file_data, results_dir):
    """Print and save timing statistics."""

    stats = {}
    for fd in sorted(all_file_data, key=lambda d: d['pct']):
        pct = fd['pct']
        print(f"\n{'='*60}")
        print(f"  {pct}% Strategic")
        print(f"{'='*60}")

        s_weeks = [u['week'] for u in fd['ultimatums'] if u['initiator_type'] == 'strategic']
        g_weeks = [u['week'] for u in fd['ultimatums'] if u['initiator_type'] == 'greedy']

        config_stats = {}
        for label, weeks in [('strategic', s_weeks), ('greedy', g_weeks)]:
            if weeks:
                config_stats[label] = {
                    'n': len(weeks),
                    'mean': float(np.mean(weeks)),
                    'median': float(np.median(weeks)),
                    'std': float(np.std(weeks)),
                    'q25': float(np.percentile(weeks, 25)),
                    'q75': float(np.percentile(weeks, 75)),
                    'min': int(np.min(weeks)),
                    'max': int(np.max(weeks)),
                }
                s = config_stats[label]
                print(f"  {label.capitalize()} initiators (n={s['n']}):")
                print(f"    Mean week: {s['mean']:.1f} ± {s['std']:.1f}")
                print(f"    Median: {s['median']:.0f}, IQR: [{s['q25']:.0f}, {s['q75']:.0f}]")
                print(f"    Range: [{s['min']}, {s['max']}]")
            else:
                config_stats[label] = {'n': 0}
                print(f"  {label.capitalize()} initiators: no data")

        # Early vs late analysis
        all_weeks = [u['week'] for u in fd['ultimatums']]
        if all_weeks:
            median_week = np.median(all_weeks)
            early = [u for u in fd['ultimatums'] if u['week'] <= median_week]
            late = [u for u in fd['ultimatums'] if u['week'] > median_week]

            early_acc = sum(1 for u in early if u['outcome'] == 'accepted') / len(early) * 100 if early else 0
            late_acc = sum(1 for u in late if u['outcome'] == 'accepted') / len(late) * 100 if late else 0

            early_term = sum(1 for u in early if u['outcome'] in ('terminated', 'insist', 'destroy')) / len(early) * 100 if early else 0
            late_term = sum(1 for u in late if u['outcome'] in ('terminated', 'insist', 'destroy')) / len(late) * 100 if late else 0

            config_stats['timing_outcome'] = {
                'median_split_week': float(median_week),
                'early_n': len(early),
                'late_n': len(late),
                'early_acceptance_rate': early_acc,
                'late_acceptance_rate': late_acc,
                'early_termination_rate': early_term,
                'late_termination_rate': late_term,
            }

            print(f"  Early vs Late (split at week {median_week:.0f}):")
            print(f"    Early: acceptance={early_acc:.1f}%, termination={early_term:.1f}% (n={len(early)})")
            print(f"    Late:  acceptance={late_acc:.1f}%, termination={late_term:.1f}% (n={len(late)})")

            # First-authorship demand timing
            first_demand_weeks = [u['week'] for u in fd['ultimatums'] if u['demands_first']]
            other_demand_weeks = [u['week'] for u in fd['ultimatums'] if not u['demands_first']]

            if first_demand_weeks and other_demand_weeks:
                config_stats['first_vs_other_timing'] = {
                    'first_authorship_mean_week': float(np.mean(first_demand_weeks)),
                    'first_authorship_n': len(first_demand_weeks),
                    'other_demand_mean_week': float(np.mean(other_demand_weeks)),
                    'other_demand_n': len(other_demand_weeks),
                }
                print(f"  First-authorship demands: mean week={np.mean(first_demand_weeks):.1f} (n={len(first_demand_weeks)})")
                print(f"  Other demands: mean week={np.mean(other_demand_weeks):.1f} (n={len(other_demand_weeks)})")

        stats[pct] = config_stats

    # Save
    path_json = os.path.join(results_dir, 'figure_b_statistics.json')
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

    results_dir = os.path.join(eval_dir, "figure_b_results")
    os.makedirs(results_dir, exist_ok=True)
    print(f"Output directory: {results_dir}")

    pattern = os.path.join(eval_dir, "simulation_detailed_*pct_strategic.json")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"ERROR: No files found in {eval_dir}")
        sys.exit(1)

    print(f"Found {len(files)} files")

    all_file_data = []
    for filepath in files:
        try:
            fd = extract_timing_data(filepath)
            if fd is not None:
                all_file_data.append(fd)
        except Exception as e:
            import traceback
            print(f"  ✗ {os.path.basename(filepath)}: ERROR - {e}")
            traceback.print_exc()

    if not all_file_data:
        print("ERROR: No usable data files.")
        sys.exit(1)

    # Generate figures
    print("\nGenerating Figure B...")
    create_figure_b(all_file_data, results_dir)
    create_figure_b_per_config(all_file_data, results_dir)

    # Statistics
    print("\nDetailed Statistics:")
    print_statistics(all_file_data, results_dir)

    print(f"\n{'='*60}")
    print(f"ALL RESULTS SAVED TO: {results_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()