"""
Table — Ultimatum Dynamics: Detailed Breakdown by Agent Type and Population Composition

Generates a comprehensive LaTeX table with:
  - Initiation rates (per agent) — strategic vs greedy
  - Outcome probabilities by initiator type
  - Response behavior by responder type
  - Demand aggressiveness — mean gap, Pr(demand 1st authorship)

Usage:
    python generate_table_ultimatum.py [path_to_evaluation_dir]
"""

import os, sys, json, glob, re
import numpy as np
from collections import Counter, defaultdict


DEFAULT_DIR = r"C:\Users\AMIT\Desktop\risky-game-2\evaluation_results_20260223_181936"


# ── Extract all ultimatum data from a file ─────────────────────────────────
def extract_data(filepath: str):
    """Returns structured ultimatum data or None."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    basename = os.path.basename(filepath)
    match = re.search(r'(\d{3})pct_strategic', basename)
    pct = int(match.group(1)) if match else -1

    # Strategic IDs
    strategic_ids = set()
    agents_dict = data.get('agent_utilities', {})
    if isinstance(agents_dict, dict):
        for aid, info in agents_dict.items():
            if isinstance(info, dict) and info.get('is_strategic', False):
                strategic_ids.add(int(aid))

    if not strategic_ids:
        print(f"    ⚠ No strategic agents in {basename} — skipping")
        return None

    papers = data.get('papers', [])
    if not papers or len(papers) < 10:
        print(f"    ⚠ No paper data in {basename} — skipping")
        return None

    # Papers per agent
    agent_paper_count = Counter()
    for paper in papers:
        for aid in paper.get('author_ids', []):
            agent_paper_count[int(aid)] += 1

    # Parse ultimatums
    ultimatums = []
    for paper in papers:
        for ult in paper.get('ultimatums', []):
            if not isinstance(ult, dict):
                continue
            initiator_id = ult.get('agent_id')
            if initiator_id is None:
                continue
            initiator_id = int(initiator_id)

            responses = []
            for resp in ult.get('responses', []):
                if isinstance(resp, (list, tuple)) and len(resp) == 2:
                    responses.append({
                        'id': int(resp[0]),
                        'vote': bool(resp[1]),
                        'type': 'strategic' if int(resp[0]) in strategic_ids else 'greedy',
                    })

            ultimatums.append({
                'initiator_id': initiator_id,
                'initiator_type': 'strategic' if initiator_id in strategic_ids else 'greedy',
                'current_position': ult.get('current_position', 0),
                'desired_position': ult.get('desired_position', 0),
                'gap': abs(ult.get('current_position', 0) - ult.get('desired_position', 0)),
                'demands_first': ult.get('desired_position', -1) == 0,
                'outcome': ult.get('outcome', 'unknown'),
                'week': ult.get('week'),
                'responses': responses,
                'n_responses': len(responses),
            })

    n_strategic = len(strategic_ids)
    n_greedy = len(agents_dict) - n_strategic

    print(f"    ✓ {basename}: {pct}% strategic ({n_strategic} S / {n_greedy} G), "
          f"{len(ultimatums)} ultimatums")

    return {
        'pct': pct,
        'strategic_ids': strategic_ids,
        'agent_paper_count': agent_paper_count,
        'ultimatums': ultimatums,
        'n_strategic': n_strategic,
        'n_greedy': n_greedy,
        'n_agents': len(agents_dict),
        'n_papers': len(papers),
    }


# ── Compute all metrics for one configuration ─────────────────────────────
def compute_row(fd):
    """Compute all table columns for one configuration."""
    row = {'pct': fd['pct']}

    ults = fd['ultimatums']
    total_ults = len(ults)
    n_papers = fd['n_papers']

    row['total_ultimatums'] = total_ults
    row['ults_per_1000_papers'] = total_ults / max(1, n_papers) * 1000

    # ── Initiation rate per agent ─────────────────────────────────────
    ult_count_by_agent = Counter()
    for u in ults:
        ult_count_by_agent[u['initiator_id']] += 1

    for agent_type in ['strategic', 'greedy']:
        rates = []
        for aid, n_papers_agent in fd['agent_paper_count'].items():
            if n_papers_agent == 0:
                continue
            is_strat = aid in fd['strategic_ids']
            if (agent_type == 'strategic' and is_strat) or (agent_type == 'greedy' and not is_strat):
                rate = ult_count_by_agent.get(aid, 0) / n_papers_agent
                rates.append(rate)

        row[f'init_rate_{agent_type}'] = float(np.mean(rates)) if rates else 0
        row[f'init_rate_{agent_type}_se'] = float(np.std(rates) / np.sqrt(len(rates))) if len(rates) > 1 else 0

    # ── Initiated counts ──────────────────────────────────────────────
    s_initiated = [u for u in ults if u['initiator_type'] == 'strategic']
    g_initiated = [u for u in ults if u['initiator_type'] == 'greedy']

    row['n_initiated_strategic'] = len(s_initiated)
    row['n_initiated_greedy'] = len(g_initiated)

    row['ults_per_1000_strategic'] = len(s_initiated) / max(1, n_papers) * 1000
    row['ults_per_1000_greedy'] = len(g_initiated) / max(1, n_papers) * 1000

    # ── Outcome by initiator type ─────────────────────────────────────
    for agent_type, subset in [('strategic', s_initiated), ('greedy', g_initiated)]:
        total = len(subset)
        if total > 0:
            n_acc = sum(1 for u in subset if u['outcome'] == 'accepted')
            n_with = sum(1 for u in subset if u['outcome'] == 'withdrawn')
            n_term = sum(1 for u in subset if u['outcome'] in ('terminated', 'insist', 'destroy'))
            row[f'pr_accepted_{agent_type}'] = n_acc / total
            row[f'pr_withdrawn_{agent_type}'] = n_with / total
            row[f'pr_terminated_{agent_type}'] = n_term / total
        else:
            row[f'pr_accepted_{agent_type}'] = 0
            row[f'pr_withdrawn_{agent_type}'] = 0
            row[f'pr_terminated_{agent_type}'] = 0

    # ── Response behavior ─────────────────────────────────────────────
    votes = defaultdict(lambda: {'accept': 0, 'reject': 0})
    for u in ults:
        for resp in u['responses']:
            rtype = resp['type']
            if resp['vote']:
                votes[rtype]['accept'] += 1
            else:
                votes[rtype]['reject'] += 1

    for rtype in ['strategic', 'greedy']:
        total_votes = votes[rtype]['accept'] + votes[rtype]['reject']
        row[f'resp_accept_{rtype}'] = votes[rtype]['accept'] / total_votes if total_votes > 0 else 0
        row[f'resp_total_{rtype}'] = total_votes

    # Mean coalition size for accepted ultimatums
    accepted_ults = [u for u in ults if u['outcome'] == 'accepted']
    if accepted_ults:
        coalition_sizes = [u['n_responses'] for u in accepted_ults]
        row['mean_coalition_size'] = float(np.mean(coalition_sizes))
    else:
        row['mean_coalition_size'] = 0

    # ── Escalation control ────────────────────────────────────────────
    # Withdrawal-to-termination ratio: how often does the agent back down
    # instead of destroying? Higher = more restrained.
    for agent_type, subset in [('strategic', s_initiated), ('greedy', g_initiated)]:
        if subset:
            n_with = sum(1 for u in subset if u['outcome'] == 'withdrawn')
            n_term = sum(1 for u in subset if u['outcome'] in ('terminated', 'insist', 'destroy'))
            row[f'n_withdrawn_{agent_type}'] = n_with
            row[f'n_terminated_{agent_type}'] = n_term
            # Ratio: among failed ultimatums, what fraction ended in withdrawal (not destruction)?
            n_failed = n_with + n_term
            row[f'restraint_rate_{agent_type}'] = n_with / n_failed if n_failed > 0 else 1.0
            # Destruction rate: among all ultimatums by this type, what fraction ended in destruction?
            row[f'destruction_rate_{agent_type}'] = n_term / len(subset) if subset else 0
        else:
            row[f'n_withdrawn_{agent_type}'] = 0
            row[f'n_terminated_{agent_type}'] = 0
            row[f'restraint_rate_{agent_type}'] = 0
            row[f'destruction_rate_{agent_type}'] = 0

    return row


# ── Generate LaTeX table ──────────────────────────────────────────────────
def generate_latex(rows, results_dir):
    """Generate the full LaTeX table."""

    lines = []
    lines.append(r"""
\begin{table}[ht!]
\centering
\caption{Ultimatum dynamics by agent type and population composition. \textit{Init.\ rate}: mean ultimatums raised per paper participated, per agent. \textit{Pr(Acc/Wd/Term)}: probability of acceptance, withdrawal, or termination conditional on initiator type. \textit{Resp.\ accept}: fraction of ``yes'' votes when an agent of this type is a responder. \textit{Restraint}: among failed ultimatums (not accepted), the fraction that ended in voluntary withdrawal rather than paper destruction. \textit{Destr.\ rate}: fraction of all ultimatums by this type that resulted in paper destruction.}
\label{tab:ultimatum_dynamics}
\resizebox{\textwidth}{!}{%
\begin{tabular}{c|cc|ccc|ccc|cc|cc|cc}
\hline
 & \multicolumn{2}{c|}{\textbf{Init.\ Rate}} 
 & \multicolumn{3}{c|}{\textbf{Outcome (Strat.\ Init.)}} 
 & \multicolumn{3}{c|}{\textbf{Outcome (Greedy Init.)}} 
 & \multicolumn{2}{c|}{\textbf{Resp.\ Accept}} 
 & \multicolumn{2}{c|}{\textbf{Restraint}} 
 & \multicolumn{2}{c}{\textbf{Destr.\ Rate}} \\
\textbf{Strat.\%} 
 & S & G 
 & Acc & Wd & Term 
 & Acc & Wd & Term 
 & S & G 
 & S & G 
 & S & G \\
\hline""")

    for row in rows:
        pct = row['pct']
        parts = [str(pct)]

        # Initiation rates
        s_rate = f"{row['init_rate_strategic']:.3f}"
        g_rate = f"{row['init_rate_greedy']:.3f}"
        parts.extend([s_rate, g_rate])

        # Outcome — strategic initiator
        parts.append(f"{row['pr_accepted_strategic']:.2f}")
        parts.append(f"{row['pr_withdrawn_strategic']:.2f}")
        parts.append(f"{row['pr_terminated_strategic']:.2f}")

        # Outcome — greedy initiator
        parts.append(f"{row['pr_accepted_greedy']:.2f}")
        parts.append(f"{row['pr_withdrawn_greedy']:.2f}")
        parts.append(f"{row['pr_terminated_greedy']:.2f}")

        # Response accept
        parts.append(f"{row['resp_accept_strategic']:.2f}")
        parts.append(f"{row['resp_accept_greedy']:.2f}")

        # Restraint rate
        parts.append(f"{row['restraint_rate_strategic']:.2f}")
        parts.append(f"{row['restraint_rate_greedy']:.2f}")

        # Destruction rate
        parts.append(f"{row['destruction_rate_strategic']:.2f}")
        parts.append(f"{row['destruction_rate_greedy']:.2f}")

        lines.append(' & '.join(parts) + r' \\')

    lines.append(r"""\hline
\end{tabular}%
}
\end{table}""")

    latex = '\n'.join(lines)

    path_tex = os.path.join(results_dir, 'table_ultimatum_dynamics.tex')
    with open(path_tex, 'w', encoding='utf-8') as f:
        f.write(latex)
    print(f"✓ LaTeX table saved to: {path_tex}")

    return latex


# ── Generate CSV backup ──────────────────────────────────────────────────
def generate_csv(rows, results_dir):
    """Generate a CSV version of the table."""
    import csv

    columns = [
        'pct',
        'total_ultimatums', 'ults_per_1000_papers',
        'n_initiated_strategic', 'n_initiated_greedy',
        'init_rate_strategic', 'init_rate_strategic_se',
        'init_rate_greedy', 'init_rate_greedy_se',
        'pr_accepted_strategic', 'pr_withdrawn_strategic', 'pr_terminated_strategic',
        'pr_accepted_greedy', 'pr_withdrawn_greedy', 'pr_terminated_greedy',
        'resp_accept_strategic', 'resp_total_strategic',
        'resp_accept_greedy', 'resp_total_greedy',
        'mean_coalition_size',
        'restraint_rate_strategic', 'restraint_rate_greedy',
        'destruction_rate_strategic', 'destruction_rate_greedy',
        'n_withdrawn_strategic', 'n_terminated_strategic',
        'n_withdrawn_greedy', 'n_terminated_greedy',
    ]

    path_csv = os.path.join(results_dir, 'table_ultimatum_dynamics.csv')
    with open(path_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"✓ CSV saved to: {path_csv}")


# ── Print summary to console ─────────────────────────────────────────────
def print_table(rows):
    """Print a readable table to console."""
    print(f"\n{'='*120}")
    print("ULTIMATUM DYNAMICS TABLE")
    print(f"{'='*120}")

    header = (f"{'Pct':>4} │ {'Ults':>6} │ {'S init':>7} {'G init':>7} │ "
              f"{'S→Acc':>6} {'S→Wd':>6} {'S→Trm':>6} │ "
              f"{'G→Acc':>6} {'G→Wd':>6} {'G→Trm':>6} │ "
              f"{'S resp':>7} {'G resp':>7} │ "
              f"{'S rstr':>7} {'G rstr':>7} │ "
              f"{'S dest':>7} {'G dest':>7}")
    print(header)
    print('─' * len(header))

    for row in rows:
        print(f"{row['pct']:>4} │ {row['total_ultimatums']:>6,} │ "
              f"{row['init_rate_strategic']:>7.4f} {row['init_rate_greedy']:>7.4f} │ "
              f"{row['pr_accepted_strategic']:>6.1%} {row['pr_withdrawn_strategic']:>6.1%} {row['pr_terminated_strategic']:>6.1%} │ "
              f"{row['pr_accepted_greedy']:>6.1%} {row['pr_withdrawn_greedy']:>6.1%} {row['pr_terminated_greedy']:>6.1%} │ "
              f"{row['resp_accept_strategic']:>7.1%} {row['resp_accept_greedy']:>7.1%} │ "
              f"{row['restraint_rate_strategic']:>7.1%} {row['restraint_rate_greedy']:>7.1%} │ "
              f"{row['destruction_rate_strategic']:>7.1%} {row['destruction_rate_greedy']:>7.1%}")

    # Key findings
    print(f"\n{'─'*60}")
    print("KEY FINDINGS:")
    for row in rows:
        pct = row['pct']
        # Initiation difference
        s_rate = row['init_rate_strategic']
        g_rate = row['init_rate_greedy']
        if g_rate > 0:
            init_diff = (s_rate - g_rate) / g_rate * 100
            print(f"  {pct}%: Strategic initiate {init_diff:+.1f}% vs greedy", end="")
        # Acceptance difference
        s_acc = row['pr_accepted_strategic']
        g_acc = row['pr_accepted_greedy']
        if g_acc > 0:
            acc_diff = (s_acc - g_acc) / g_acc * 100
            print(f" | acceptance {acc_diff:+.1f}%", end="")
        # Response difference
        s_resp = row['resp_accept_strategic']
        g_resp = row['resp_accept_greedy']
        if g_resp > 0:
            resp_diff = (s_resp - g_resp) / g_resp * 100
            print(f" | resp accept {resp_diff:+.1f}%")
        else:
            print()
        # Restraint & destruction
        s_restr = row['restraint_rate_strategic']
        g_restr = row['restraint_rate_greedy']
        s_dest = row['destruction_rate_strategic']
        g_dest = row['destruction_rate_greedy']
        print(f"       Restraint: S={s_restr:.1%} vs G={g_restr:.1%} | "
              f"Destruction: S={s_dest:.1%} vs G={g_dest:.1%}")


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    eval_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR

    if not os.path.isdir(eval_dir):
        print(f"ERROR: Directory not found: {eval_dir}")
        sys.exit(1)

    results_dir = os.path.join(eval_dir, "table_ultimatum_results")
    os.makedirs(results_dir, exist_ok=True)
    print(f"Output directory: {results_dir}")

    pattern = os.path.join(eval_dir, "simulation_detailed_*pct_strategic.json")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"ERROR: No files found")
        sys.exit(1)

    print(f"Found {len(files)} files")

    all_file_data = []
    for filepath in files:
        try:
            fd = extract_data(filepath)
            if fd is not None:
                all_file_data.append(fd)
        except Exception as e:
            import traceback
            print(f"  ✗ {os.path.basename(filepath)}: ERROR - {e}")
            traceback.print_exc()

    if not all_file_data:
        print("ERROR: No usable data.")
        sys.exit(1)

    # Compute rows
    print("\nComputing table rows...")
    rows = []
    for fd in sorted(all_file_data, key=lambda d: d['pct']):
        row = compute_row(fd)
        rows.append(row)

    # Print
    print_table(rows)

    # Generate outputs
    print("\nGenerating outputs...")
    latex = generate_latex(rows, results_dir)
    generate_csv(rows, results_dir)

    # Save raw data
    path_json = os.path.join(results_dir, 'table_ultimatum_raw.json')
    with open(path_json, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2)
    print(f"✓ Raw data saved to: {path_json}")

    print(f"\n{'─'*60}")
    print("LATEX TABLE:")
    print(f"{'─'*60}")
    print(latex)

    print(f"\n{'='*60}")
    print(f"ALL RESULTS SAVED TO: {results_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()