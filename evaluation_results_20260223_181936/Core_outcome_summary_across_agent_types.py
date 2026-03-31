"""
Generate a LaTeX table summarising mixed-population evaluation results.

Reads the per-configuration detailed JSON files produced by SimulationEvaluator
and computes:
  - Ultimata per paper (total + accepted / withdrawn / terminated breakdown)
  - Paper destruction rate, completion rate
  - Mean papers completed per agent
  - Mean U_total (+ SD) for strategic, greedy, and all agents
  - Gini(U_total) for all, strategic, and greedy agents

Output: a ready-to-paste LaTeX table saved to the evaluation directory.

Usage:
    python generate_table.py [path_to_evaluation_dir]

If no path is given, defaults to the directory below.
"""

import os, sys, json, glob, re
import numpy as np


# ── Default path ────────────────────────────────────────────────────────────
DEFAULT_DIR = r"C:\Users\AMIT\Desktop\risky-game-2\evaluation_results_20260223_181936"


# ── Helper: Gini coefficient ───────────────────────────────────────────────
def gini(values):
    """Compute the Gini coefficient of a list/array of non-negative values."""
    a = np.array(values, dtype=float)
    if len(a) == 0 or np.sum(a) == 0:
        return 0.0
    a = np.sort(a)
    n = len(a)
    index = np.arange(1, n + 1)
    return (2.0 * np.sum(index * a) - (n + 1) * np.sum(a)) / (n * np.sum(a))


# ── Extract agent utilities from either format ────────────────────────────
def extract_agent_utilities(data: dict):
    """
    Returns (all_utils, strategic_utils, greedy_utils) as three lists.

    Handles two formats:
      A) Mixed-population (from _collect_detailed_simulation_data):
         data['agent_utilities'] = { "123": {"utility": 500, "is_strategic": true}, ... }
      B) Pure-greedy / Simulator output:
         data['history']['agent_utilities'][-1]['utilities'] = { "123": 500.0, ... }
    """
    all_utils = []
    strategic_utils = []
    greedy_utils = []

    # ── Try format A (mixed-population detailed files) ──────────────────
    agents = data.get('agent_utilities', {})
    if agents and isinstance(agents, dict):
        sample_val = next(iter(agents.values()), None)
        if isinstance(sample_val, dict):
            # Format A: each value is {"utility": ..., "is_strategic": ...}
            for aid, info in agents.items():
                u = info.get('utility', 0)
                all_utils.append(u)
                if info.get('is_strategic', False):
                    strategic_utils.append(u)
                else:
                    greedy_utils.append(u)
            return all_utils, strategic_utils, greedy_utils

    # ── Try format B (Simulator output — history.agent_utilities) ───────
    history = data.get('history', {})
    agent_history = history.get('agent_utilities', [])
    if agent_history and isinstance(agent_history, list):
        last_entry = agent_history[-1]
        utilities_dict = last_entry if isinstance(last_entry, dict) and 'utilities' not in last_entry \
            else last_entry.get('utilities', last_entry)
        if isinstance(utilities_dict, dict):
            for aid, val in utilities_dict.items():
                if isinstance(val, (int, float)):
                    u = float(val)
                elif isinstance(val, dict):
                    u = float(val.get('utility', val.get('total_utility', 0)))
                else:
                    continue
                all_utils.append(u)
                greedy_utils.append(u)  # Simulator = all greedy
            return all_utils, strategic_utils, greedy_utils

    # ── Fallback: use summary avg if nothing else works ─────────────────
    summary = data.get('summary', {})
    avg_u = summary.get('avg_final_utility', None)
    n_agents = data.get('config', {}).get('n_agents', 0)
    if avg_u is not None and n_agents > 0:
        # We can't compute Gini / SD but can set mean
        all_utils = [avg_u]  # single-element placeholder
        greedy_utils = [avg_u]
        print(f"    ⚠ Using summary avg_final_utility={avg_u:.0f} (no per-agent data found)")

    return all_utils, strategic_utils, greedy_utils


# ── Extract ultimatum breakdown from paper-level data ─────────────────────
def extract_ultimatum_counts(data: dict):
    """
    Returns (total, accepted, withdrawn, terminated) ultimatum counts.
    Handles both 'papers' list format and 'history.paper_outcomes' format.
    """
    total = accepted = withdrawn = terminated = 0

    # ── Try format A: 'papers' list with 'ultimatums' per paper ─────────
    papers = data.get('papers', [])
    if papers and isinstance(papers, list):
        for paper in papers:
            if not isinstance(paper, dict):
                continue
            ults = paper.get('ultimatums', paper.get('ultimatum_history', []))
            if not isinstance(ults, list):
                continue
            for u in ults:
                if not isinstance(u, dict):
                    continue
                total += 1
                outcome = u.get('outcome', u.get('status', ''))
                if outcome == 'accepted':
                    accepted += 1
                elif outcome == 'withdrawn':
                    withdrawn += 1
                elif outcome in ('terminated', 'insist', 'destroy'):
                    terminated += 1
        return total, accepted, withdrawn, terminated

    # ── Try format B: history.paper_outcomes ────────────────────────────
    history = data.get('history', {})
    paper_outcomes = history.get('paper_outcomes', [])
    if paper_outcomes and isinstance(paper_outcomes, list):
        for entry in paper_outcomes:
            if not isinstance(entry, dict):
                continue
            ults = entry.get('ultimatums', entry.get('ultimatum_history', []))
            if not isinstance(ults, list):
                continue
            for u in ults:
                if not isinstance(u, dict):
                    continue
                total += 1
                outcome = u.get('outcome', u.get('status', ''))
                if outcome == 'accepted':
                    accepted += 1
                elif outcome == 'withdrawn':
                    withdrawn += 1
                elif outcome in ('terminated', 'insist', 'destroy'):
                    terminated += 1
        return total, accepted, withdrawn, terminated

    # ── Fallback: use top-level ultimatum_stats if present ──────────────
    ult_stats = data.get('ultimatum_stats', {})
    if ult_stats:
        total = ult_stats.get('total_ultimatums', 0)
        accepted = ult_stats.get('accepted', 0)
        withdrawn = ult_stats.get('withdrawn', 0)
        terminated = ult_stats.get('terminated', 0)

    return total, accepted, withdrawn, terminated


# ── Load and process one detailed JSON file ────────────────────────────────
def process_file(filepath: str) -> dict:
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    config  = data.get('config', {})
    summary = data.get('summary', {})

    n_agents = config.get('n_agents', 10_000)
    num_strategic = config.get('num_strategic', summary.get('num_strategic_agents', 0))
    num_greedy    = config.get('num_greedy', summary.get('num_greedy_agents', n_agents - num_strategic))

    # ── Infer strategic_pct from filename if config doesn't have it ─────
    # (the 0% file from Simulator has no num_strategic field)
    basename = os.path.basename(filepath)
    pct_from_filename = None
    match = re.search(r'(\d{3})pct_strategic', basename)
    if match:
        pct_from_filename = int(match.group(1))

    if num_strategic == 0 and pct_from_filename is not None and pct_from_filename == 0:
        num_greedy = n_agents  # confirm all greedy

    # ── Paper-level counts ──────────────────────────────────────────────
    total_papers = summary.get('total_papers_started', 0)
    completed    = summary.get('papers_completed', 0)
    terminated   = summary.get('papers_terminated', 0)

    completion_rate  = completed / total_papers if total_papers > 0 else 0
    destruction_rate = terminated / total_papers if total_papers > 0 else 0

    # ── Ultimatum breakdown ─────────────────────────────────────────────
    ult_total, ult_accepted, ult_withdrawn, ult_terminated = extract_ultimatum_counts(data)

    ult_per_paper            = ult_total / total_papers if total_papers > 0 else 0
    ult_accepted_per_paper   = ult_accepted / total_papers if total_papers > 0 else 0
    ult_withdrawn_per_paper  = ult_withdrawn / total_papers if total_papers > 0 else 0
    ult_terminated_per_paper = ult_terminated / total_papers if total_papers > 0 else 0

    # Warn if papers were terminated but no ultimatum data was found
    if terminated > 0 and ult_total == 0:
        print(f"    ⚠ {terminated} papers terminated but no per-paper ultimatum data available "
              f"(Simulator format). Ultimata columns will show 0.")

    # ── Agent utilities (handles both formats) ──────────────────────────
    all_utils, strategic_utils, greedy_utils = extract_agent_utilities(data)

    def safe_stats(vals):
        if not vals or len(vals) < 2:
            if vals and len(vals) == 1:
                return {'mean': vals[0], 'std': 0.0}
            return {'mean': None, 'std': None}
        return {'mean': np.mean(vals), 'std': np.std(vals)}

    stats_all       = safe_stats(all_utils)
    stats_strategic = safe_stats(strategic_utils)
    stats_greedy    = safe_stats(greedy_utils)

    # If we only have summary avg (fallback), override mean
    if stats_all['mean'] is None:
        avg_u = summary.get('avg_final_utility', None)
        if avg_u is not None:
            stats_all['mean'] = avg_u
            stats_all['std'] = None
            stats_greedy['mean'] = avg_u
            stats_greedy['std'] = None

    gini_all       = gini(all_utils) if len(all_utils) > 1 else None
    gini_strategic = gini(strategic_utils) if len(strategic_utils) > 1 else None
    gini_greedy    = gini(greedy_utils) if len(greedy_utils) > 1 else None

    papers_per_agent = completed / n_agents if n_agents > 0 else 0

    strategic_pct = pct_from_filename if pct_from_filename is not None \
        else (int(round(num_strategic / n_agents * 100)) if n_agents else 0)

    return {
        'strategic_pct':   strategic_pct,
        'num_strategic':   num_strategic,
        'num_greedy':      num_greedy,
        # papers
        'total_papers':    total_papers,
        'completed':       completed,
        'terminated_papers': terminated,
        'completion_rate': completion_rate,
        'destruction_rate': destruction_rate,
        'papers_per_agent': papers_per_agent,
        # ultimata
        'ult_per_paper':          ult_per_paper,
        'ult_accepted_per_paper': ult_accepted_per_paper,
        'ult_withdrawn_per_paper': ult_withdrawn_per_paper,
        'ult_terminated_per_paper': ult_terminated_per_paper,
        # utilities
        'mean_all':  stats_all['mean'],   'std_all':  stats_all['std'],
        'mean_strat': stats_strategic['mean'], 'std_strat': stats_strategic['std'],
        'mean_greedy': stats_greedy['mean'],   'std_greedy': stats_greedy['std'],
        # gini
        'gini_all':       gini_all,
        'gini_strategic': gini_strategic,
        'gini_greedy':    gini_greedy,
    }


# ── Format a number for LaTeX (with thousands separator) ──────────────────
def fmt(val, decimals=2, thousands=False):
    if val is None:
        return '---'
    if thousands:
        # format with {,} for LaTeX thousands separator
        integer_part = int(round(val))
        return f'{integer_part:,}'.replace(',', '{,}')
    return f'{val:.{decimals}f}'


# ── Generate LaTeX table ──────────────────────────────────────────────────
def generate_latex(rows: list) -> str:
    rows.sort(key=lambda r: r['strategic_pct'])

    lines = []
    lines.append(r"""
\begin{table}[ht!]
\centering
\caption{Core outcome summary across mixed-population configurations. Each row corresponds to a simulation with $n=10{,}000$ agents over $T=1{,}565$ steps. Ultimata columns report the average number of ultimata per paper, broken down by outcome. Utility columns report the mean cumulative utility ($\mu$) and standard deviation ($\sigma$) for strategic, greedy, and all agents. Gini coefficients measure inequality of cumulative utilities within each subpopulation and overall.}
\label{tab:core_outcomes}
\resizebox{\textwidth}{!}{%
\begin{tabular}{c|cccc|cc|c|ccc|ccc|ccc}
\hline
 & \multicolumn{4}{c|}{\textbf{Ultimata / Paper}} & \multicolumn{2}{c|}{\textbf{Paper Rates}} & & \multicolumn{3}{c|}{\textbf{$\mu_{U}$ ($\sigma_{U}$)}} & \multicolumn{3}{c|}{\textbf{Advantage}} & \multicolumn{3}{c}{\textbf{Gini}} \\
\textbf{Strat.\%} & Total & Acc. & With. & Term. & Compl. & Destr. & Pap/Ag & Strat. & Greedy & All & Abs. & Rel.\% & & All & Strat. & Greedy \\
\hline""")

    for r in rows:
        pct = r['strategic_pct']

        # Advantage
        if r['mean_strat'] is not None and r['mean_greedy'] is not None:
            adv_abs = r['mean_strat'] - r['mean_greedy']
            adv_rel = (adv_abs / r['mean_greedy'] * 100) if r['mean_greedy'] > 0 else 0
            adv_abs_s = fmt(adv_abs, 0, thousands=True)
            adv_rel_s = fmt(adv_rel, 1)
        else:
            adv_abs_s = '---'
            adv_rel_s = '---'

        def util_sd(mean, std):
            if mean is None:
                return '---'
            return f'{fmt(mean, 0, thousands=True)} ({fmt(std, 0, thousands=True)})'

        row_str = (
            f"{pct} & "
            f"{fmt(r['ult_per_paper'], 3)} & "
            f"{fmt(r['ult_accepted_per_paper'], 3)} & "
            f"{fmt(r['ult_withdrawn_per_paper'], 3)} & "
            f"{fmt(r['ult_terminated_per_paper'], 3)} & "
            f"{fmt(r['completion_rate'], 3)} & "
            f"{fmt(r['destruction_rate'], 3)} & "
            f"{fmt(r['papers_per_agent'], 3)} & "
            f"{util_sd(r['mean_strat'], r['std_strat'])} & "
            f"{util_sd(r['mean_greedy'], r['std_greedy'])} & "
            f"{util_sd(r['mean_all'], r['std_all'])} & "
            f"{adv_abs_s} & "
            f"{adv_rel_s} & "
            f" & "  # empty spacer
            f"{fmt(r['gini_all'], 3)} & "
            f"{fmt(r['gini_strategic'], 3)} & "
            f"{fmt(r['gini_greedy'], 3)} \\\\"
        )
        lines.append(row_str)

    lines.append(r"""\hline
\end{tabular}%
}
\end{table}""")

    return '\n'.join(lines)


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    eval_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR

    if not os.path.isdir(eval_dir):
        print(f"ERROR: Directory not found: {eval_dir}")
        sys.exit(1)

    # ── Create results subdirectory ─────────────────────────────────────
    results_dir = os.path.join(eval_dir, "table_results")
    os.makedirs(results_dir, exist_ok=True)
    print(f"Output directory: {results_dir}")

    # Find all detailed files
    pattern = os.path.join(eval_dir, "simulation_detailed_*pct_strategic.json")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"ERROR: No detailed JSON files found in {eval_dir}")
        print(f"  Looked for pattern: {pattern}")
        sys.exit(1)

    print(f"Found {len(files)} detailed simulation files:")
    for f in files:
        print(f"  {os.path.basename(f)}")

    rows = []
    for filepath in files:
        try:
            row = process_file(filepath)
            rows.append(row)
            print(f"  ✓ {os.path.basename(filepath)}: {row['strategic_pct']}% strategic, "
                  f"{row['total_papers']} papers, completion={row['completion_rate']:.3f}")
        except Exception as e:
            import traceback
            print(f"  ✗ {os.path.basename(filepath)}: ERROR - {e}")
            traceback.print_exc()

    if not rows:
        print("ERROR: No files processed successfully.")
        sys.exit(1)

    # Check which percentages are present
    present = sorted([r['strategic_pct'] for r in rows])
    expected = list(range(0, 101, 10))
    missing = [p for p in expected if p not in present]
    if missing:
        print(f"\n⚠ Missing configurations: {missing}")
        print(f"  Table will include only: {present}")
        print(f"  Re-run after remaining simulations complete for the full table.")

    # Generate LaTeX
    latex = generate_latex(rows)

    # Save LaTeX
    tex_path = os.path.join(results_dir, "table_core_outcomes.tex")
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(latex)
    print(f"\n✓ LaTeX table saved to: {tex_path}")

    # Print to console
    print("\n" + "=" * 80)
    print("LATEX OUTPUT (copy-paste into your paper):")
    print("=" * 80)
    print(latex)

    # Save CSV
    csv_path = os.path.join(results_dir, "table_core_outcomes.csv")
    with open(csv_path, 'w', encoding='utf-8') as f:
        headers = [
            'strategic_pct', 'ult_per_paper', 'ult_accepted_pp', 'ult_withdrawn_pp',
            'ult_terminated_pp', 'completion_rate', 'destruction_rate', 'papers_per_agent',
            'mean_strat', 'std_strat', 'mean_greedy', 'std_greedy',
            'mean_all', 'std_all', 'advantage_abs', 'advantage_rel_pct',
            'gini_all', 'gini_strategic', 'gini_greedy'
        ]
        f.write(','.join(headers) + '\n')
        for r in sorted(rows, key=lambda x: x['strategic_pct']):
            adv_abs = ''
            adv_rel = ''
            if r['mean_strat'] is not None and r['mean_greedy'] is not None:
                adv_abs = f"{r['mean_strat'] - r['mean_greedy']:.2f}"
                adv_rel = f"{(r['mean_strat'] - r['mean_greedy']) / r['mean_greedy'] * 100:.2f}" \
                    if r['mean_greedy'] > 0 else ''
            vals = [
                str(r['strategic_pct']),
                f"{r['ult_per_paper']:.4f}",
                f"{r['ult_accepted_per_paper']:.4f}",
                f"{r['ult_withdrawn_per_paper']:.4f}",
                f"{r['ult_terminated_per_paper']:.4f}",
                f"{r['completion_rate']:.4f}",
                f"{r['destruction_rate']:.4f}",
                f"{r['papers_per_agent']:.4f}",
                f"{r['mean_strat']:.2f}" if r['mean_strat'] is not None else '',
                f"{r['std_strat']:.2f}" if r['std_strat'] is not None else '',
                f"{r['mean_greedy']:.2f}" if r['mean_greedy'] is not None else '',
                f"{r['std_greedy']:.2f}" if r['std_greedy'] is not None else '',
                f"{r['mean_all']:.2f}" if r['mean_all'] is not None else '',
                f"{r['std_all']:.2f}" if r['std_all'] is not None else '',
                adv_abs, adv_rel,
                f"{r['gini_all']:.4f}" if r['gini_all'] is not None else '',
                f"{r['gini_strategic']:.4f}" if r['gini_strategic'] is not None else '',
                f"{r['gini_greedy']:.4f}" if r['gini_greedy'] is not None else '',
            ]
            f.write(','.join(vals) + '\n')
    print(f"✓ CSV saved to: {csv_path}")

    # Save raw data as JSON too
    raw_path = os.path.join(results_dir, "table_raw_data.json")
    with open(raw_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, default=lambda x: float(x) if isinstance(x, np.generic) else str(x))
    print(f"✓ Raw data saved to: {raw_path}")

    print(f"\n{'=' * 60}")
    print(f"ALL RESULTS SAVED TO: {results_dir}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()