"""
Figure A — "Who starts fights, and who wins?"
Ultimatum behavior by agent type (strategic vs greedy).

4-panel figure:
  Panel A: Initiation rate (ultimatums raised / papers participated) per agent type
  Panel B: Outcome distribution per initiator type (accepted/withdrawn/terminated)
  Panel C: Response behavior — accept vs reject rate by responder type
  Panel D: Success rate by position gap (desired - current)

Usage:
    python generate_figure_a.py [path_to_evaluation_dir]
"""

import os, sys, json, glob, re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from collections import Counter, defaultdict


DEFAULT_DIR = r"C:\Users\AMIT\Desktop\risky-game-2\evaluation_results_20260223_181936"


# ── Extract all ultimatum data from a file ─────────────────────────────────
def extract_ultimatum_data(filepath: str):
    """
    Returns a dict with:
        pct: int
        strategic_ids: set of int
        papers: list of paper dicts (with ultimatums)
        agent_paper_count: {agent_id: int} — number of papers each agent participated in
        ultimatums: list of enriched ultimatum records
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

    if not strategic_ids:
        print(f"    ⚠ No strategic agents found in {basename} — skipping")
        return None

    papers = data.get('papers', [])
    if not papers or len(papers) < 10:
        print(f"    ⚠ No paper data in {basename} — skipping")
        return None

    # Count papers per agent (for rate calculation)
    agent_paper_count = Counter()
    for paper in papers:
        for aid in paper.get('author_ids', []):
            agent_paper_count[int(aid)] += 1

    # Extract and enrich all ultimatum records
    ultimatums = []
    for paper in papers:
        paper_authors = [int(a) for a in paper.get('author_ids', [])]
        paper_num_authors = len(paper_authors)

        ult_list = paper.get('ultimatums', [])
        if not ult_list:
            continue

        for ult in ult_list:
            if not isinstance(ult, dict):
                continue

            initiator_id = ult.get('agent_id')
            if initiator_id is None:
                continue
            initiator_id = int(initiator_id)

            current_pos = ult.get('current_position', 0)
            desired_pos = ult.get('desired_position', 0)
            outcome = ult.get('outcome', 'unknown')
            week = ult.get('week', None)
            responses = ult.get('responses', [])

            # Classify initiator
            initiator_type = 'strategic' if initiator_id in strategic_ids else 'greedy'

            # Parse responses: each is [agent_id, bool]
            response_records = []
            for resp in responses:
                if isinstance(resp, (list, tuple)) and len(resp) == 2:
                    resp_id = int(resp[0])
                    resp_vote = bool(resp[1])
                    resp_type = 'strategic' if resp_id in strategic_ids else 'greedy'
                    response_records.append({
                        'responder_id': resp_id,
                        'vote': resp_vote,  # True = accept
                        'responder_type': resp_type,
                    })

            ultimatums.append({
                'paper_id': paper.get('id'),
                'initiator_id': initiator_id,
                'initiator_type': initiator_type,
                'current_position': current_pos,
                'desired_position': desired_pos,
                'position_gap': current_pos - desired_pos,  # positive = demanding higher (lower number)
                'demands_first': desired_pos == 0,
                'outcome': outcome,
                'week': week,
                'responses': response_records,
                'n_authors': paper_num_authors,
            })

    print(f"    ✓ {basename}: {pct}% strategic, {len(ultimatums)} ultimatums, "
          f"{len(strategic_ids)} strategic agents")

    return {
        'pct': pct,
        'strategic_ids': strategic_ids,
        'agent_paper_count': agent_paper_count,
        'ultimatums': ultimatums,
        'n_agents': len(agents_dict),
    }


# ── Panel A: Initiation rate ──────────────────────────────────────────────
def compute_initiation_rates(file_data):
    """
    Returns per-agent initiation rate: ultimatums raised / papers participated,
    split by agent type.
    """
    ult_count_by_agent = Counter()
    for ult in file_data['ultimatums']:
        ult_count_by_agent[ult['initiator_id']] += 1

    strategic_rates = []
    greedy_rates = []

    for aid, n_papers in file_data['agent_paper_count'].items():
        if n_papers == 0:
            continue
        rate = ult_count_by_agent.get(aid, 0) / n_papers
        if aid in file_data['strategic_ids']:
            strategic_rates.append(rate)
        else:
            greedy_rates.append(rate)

    return {
        'strategic_mean': np.mean(strategic_rates) if strategic_rates else 0,
        'strategic_se': np.std(strategic_rates) / np.sqrt(len(strategic_rates)) if len(strategic_rates) > 1 else 0,
        'greedy_mean': np.mean(greedy_rates) if greedy_rates else 0,
        'greedy_se': np.std(greedy_rates) / np.sqrt(len(greedy_rates)) if len(greedy_rates) > 1 else 0,
        'strategic_n': len(strategic_rates),
        'greedy_n': len(greedy_rates),
    }


# ── Panel B: Outcome distribution by initiator type ───────────────────────
def compute_outcome_distribution(file_data):
    """
    Returns outcome counts by initiator type.
    """
    outcomes = defaultdict(lambda: defaultdict(int))
    for ult in file_data['ultimatums']:
        itype = ult['initiator_type']
        outcome = ult['outcome']
        outcomes[itype][outcome] += 1

    result = {}
    for itype in ['strategic', 'greedy']:
        total = sum(outcomes[itype].values())
        if total > 0:
            result[itype] = {
                'accepted': outcomes[itype].get('accepted', 0),
                'withdrawn': outcomes[itype].get('withdrawn', 0),
                'terminated': outcomes[itype].get('terminated', 0) +
                              outcomes[itype].get('insist', 0) +
                              outcomes[itype].get('destroy', 0),
                'total': total,
            }
            # Compute rates
            result[itype]['accepted_rate'] = result[itype]['accepted'] / total
            result[itype]['withdrawn_rate'] = result[itype]['withdrawn'] / total
            result[itype]['terminated_rate'] = result[itype]['terminated'] / total
        else:
            result[itype] = {
                'accepted': 0, 'withdrawn': 0, 'terminated': 0, 'total': 0,
                'accepted_rate': 0, 'withdrawn_rate': 0, 'terminated_rate': 0,
            }
    return result


# ── Panel C: Response behavior by responder type ──────────────────────────
def compute_response_behavior(file_data):
    """
    Returns accept rate by responder type.
    """
    votes = defaultdict(lambda: {'accept': 0, 'reject': 0})

    for ult in file_data['ultimatums']:
        for resp in ult['responses']:
            rtype = resp['responder_type']
            if resp['vote']:
                votes[rtype]['accept'] += 1
            else:
                votes[rtype]['reject'] += 1

    result = {}
    for rtype in ['strategic', 'greedy']:
        total = votes[rtype]['accept'] + votes[rtype]['reject']
        if total > 0:
            result[rtype] = {
                'accept_rate': votes[rtype]['accept'] / total,
                'reject_rate': votes[rtype]['reject'] / total,
                'total_votes': total,
            }
        else:
            result[rtype] = {'accept_rate': 0, 'reject_rate': 0, 'total_votes': 0}

    return result


# ── Panel D: Success rate by position gap ─────────────────────────────────
def compute_success_by_gap(file_data):
    """
    Returns acceptance rate by position gap (how many positions the
    initiator demands to move up).
    """
    gap_outcomes = defaultdict(lambda: {'accepted': 0, 'total': 0})

    for ult in file_data['ultimatums']:
        gap = ult['position_gap']  # positive = demanding higher
        if gap <= 0:
            gap = abs(ult['desired_position'] - ult['current_position'])
        gap_outcomes[gap]['total'] += 1
        if ult['outcome'] == 'accepted':
            gap_outcomes[gap]['accepted'] += 1

    result = {}
    for gap in sorted(gap_outcomes.keys()):
        total = gap_outcomes[gap]['total']
        if total > 0:
            result[gap] = {
                'acceptance_rate': gap_outcomes[gap]['accepted'] / total,
                'total': total,
            }
    return result


# ── Build the 4-panel figure ──────────────────────────────────────────────
def create_figure_a(all_file_data, results_dir):
    """Create the 4-panel Figure A."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('Ultimatum Behavior by Agent Type',
                 fontsize=16, weight='bold', y=0.98)

    color_s = '#2166AC'  # strategic blue
    color_g = '#B2182B'  # greedy red
    color_acc = '#4DAF4A'    # accepted green
    color_with = '#FF7F00'   # withdrawn orange
    color_term = '#E41A1C'   # terminated red

    pcts = sorted([d['pct'] for d in all_file_data])
    x_positions = np.arange(len(pcts))
    bar_width = 0.35

    # ── Panel A: Initiation rate ──────────────────────────────────────
    ax = axes[0, 0]
    s_means, g_means = [], []
    s_ses, g_ses = [], []

    for fd in sorted(all_file_data, key=lambda d: d['pct']):
        rates = compute_initiation_rates(fd)
        s_means.append(rates['strategic_mean'])
        g_means.append(rates['greedy_mean'])
        s_ses.append(rates['strategic_se'])
        g_ses.append(rates['greedy_se'])

    ax.bar(x_positions - bar_width/2, s_means, bar_width, yerr=s_ses,
           color=color_s, alpha=0.8, label='Strategic', capsize=4, edgecolor='white')
    ax.bar(x_positions + bar_width/2, g_means, bar_width, yerr=g_ses,
           color=color_g, alpha=0.8, label='Greedy', capsize=4, edgecolor='white')

    ax.set_xlabel('Strategic Agent %', fontsize=11)
    ax.set_ylabel('Ultimatums / Papers Participated', fontsize=11)
    ax.set_title('A. Initiation Rate per Agent', fontsize=12, weight='bold')
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f'{p}%' for p in pcts])
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # ── Panel B: Outcome distribution ─────────────────────────────────
    ax = axes[0, 1]

    # Aggregate across all files
    outcome_agg = defaultdict(lambda: defaultdict(int))
    for fd in all_file_data:
        outcomes = compute_outcome_distribution(fd)
        for itype in ['strategic', 'greedy']:
            for key in ['accepted', 'withdrawn', 'terminated', 'total']:
                outcome_agg[itype][key] += outcomes[itype][key]

    categories = ['Strategic\nInitiator', 'Greedy\nInitiator']
    acc_vals, with_vals, term_vals = [], [], []

    for itype in ['strategic', 'greedy']:
        total = outcome_agg[itype]['total']
        if total > 0:
            acc_vals.append(outcome_agg[itype]['accepted'] / total * 100)
            with_vals.append(outcome_agg[itype]['withdrawn'] / total * 100)
            term_vals.append(outcome_agg[itype]['terminated'] / total * 100)
        else:
            acc_vals.append(0)
            with_vals.append(0)
            term_vals.append(0)

    x_b = np.arange(len(categories))
    w = 0.5
    ax.bar(x_b, acc_vals, w, color=color_acc, alpha=0.85, label='Accepted', edgecolor='white')
    ax.bar(x_b, with_vals, w, bottom=acc_vals, color=color_with, alpha=0.85,
           label='Withdrawn', edgecolor='white')
    bottoms = [a + wi for a, wi in zip(acc_vals, with_vals)]
    ax.bar(x_b, term_vals, w, bottom=bottoms, color=color_term, alpha=0.85,
           label='Terminated', edgecolor='white')

    # Add count annotations
    for i, itype in enumerate(['strategic', 'greedy']):
        total = outcome_agg[itype]['total']
        ax.text(i, 102, f'n={total:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_ylabel('Percentage (%)', fontsize=11)
    ax.set_title('B. Outcome by Initiator Type', fontsize=12, weight='bold')
    ax.set_xticks(x_b)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # ── Panel C: Response behavior ────────────────────────────────────
    ax = axes[1, 0]

    # Per-configuration bars
    s_accept_rates, g_accept_rates = [], []
    for fd in sorted(all_file_data, key=lambda d: d['pct']):
        resp = compute_response_behavior(fd)
        s_accept_rates.append(resp['strategic']['accept_rate'] * 100)
        g_accept_rates.append(resp['greedy']['accept_rate'] * 100)

    ax.bar(x_positions - bar_width/2, s_accept_rates, bar_width,
           color=color_s, alpha=0.8, label='Strategic Responder', edgecolor='white')
    ax.bar(x_positions + bar_width/2, g_accept_rates, bar_width,
           color=color_g, alpha=0.8, label='Greedy Responder', edgecolor='white')

    ax.set_xlabel('Strategic Agent %', fontsize=11)
    ax.set_ylabel('Accept Rate (%)', fontsize=11)
    ax.set_title('C. Response: Accept Rate by Responder Type', fontsize=12, weight='bold')
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f'{p}%' for p in pcts])
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # ── Panel D: Success rate by position gap ─────────────────────────
    ax = axes[1, 1]

    # Aggregate across all files
    gap_agg = defaultdict(lambda: {'accepted': 0, 'total': 0})
    for fd in all_file_data:
        gap_data = compute_success_by_gap(fd)
        for gap, vals in gap_data.items():
            gap_agg[gap]['total'] += vals['total']
            gap_agg[gap]['accepted'] += int(vals['acceptance_rate'] * vals['total'])

    gaps = sorted(gap_agg.keys())
    if gaps:
        gap_rates = []
        gap_totals = []
        for g in gaps:
            total = gap_agg[g]['total']
            rate = gap_agg[g]['accepted'] / total * 100 if total > 0 else 0
            gap_rates.append(rate)
            gap_totals.append(total)

        bars = ax.bar(gaps, gap_rates, color='#7570B3', alpha=0.85, edgecolor='white')

        # Annotate counts on bars
        for bar, total in zip(bars, gap_totals):
            height = bar.get_height()
            if total > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'n={total:,}', ha='center', va='bottom', fontsize=7)

    ax.set_xlabel('Position Gap Demanded (positions up)', fontsize=11)
    ax.set_ylabel('Acceptance Rate (%)', fontsize=11)
    ax.set_title('D. Success Rate by Demand Size', fontsize=12, weight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    path_png = os.path.join(results_dir, 'figure_a_ultimatum_behavior.png')
    plt.savefig(path_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Figure A saved to: {path_png}")
    plt.close()

    path_pdf = os.path.join(results_dir, 'figure_a_ultimatum_behavior.pdf')
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 11))
    plt.close(fig2)  # PDF will be same as PNG
    # Just copy the PNG workflow — PDF optional
    return path_png


# ── Print detailed statistics ─────────────────────────────────────────────
def print_statistics(all_file_data, results_dir):
    """Print and save detailed statistics."""
    stats = {}

    for fd in sorted(all_file_data, key=lambda d: d['pct']):
        pct = fd['pct']
        print(f"\n{'='*60}")
        print(f"  {pct}% Strategic")
        print(f"{'='*60}")

        # Initiation
        rates = compute_initiation_rates(fd)
        print(f"  Initiation rate (ult/paper):")
        print(f"    Strategic: {rates['strategic_mean']:.4f} ± {rates['strategic_se']:.4f} "
              f"(n={rates['strategic_n']})")
        print(f"    Greedy:    {rates['greedy_mean']:.4f} ± {rates['greedy_se']:.4f} "
              f"(n={rates['greedy_n']})")

        # Outcomes
        outcomes = compute_outcome_distribution(fd)
        for itype in ['strategic', 'greedy']:
            o = outcomes[itype]
            print(f"  Outcomes ({itype} initiator): "
                  f"accepted={o['accepted']} ({o['accepted_rate']:.1%}), "
                  f"withdrawn={o['withdrawn']} ({o['withdrawn_rate']:.1%}), "
                  f"terminated={o['terminated']} ({o['terminated_rate']:.1%}), "
                  f"total={o['total']}")

        # Response
        resp = compute_response_behavior(fd)
        for rtype in ['strategic', 'greedy']:
            r = resp[rtype]
            print(f"  Response behavior ({rtype} responder): "
                  f"accept={r['accept_rate']:.1%}, "
                  f"total_votes={r['total_votes']}")

        # Gap
        gap_data = compute_success_by_gap(fd)
        print(f"  Success by position gap:")
        for gap in sorted(gap_data.keys()):
            g = gap_data[gap]
            print(f"    Gap {gap}: accepted={g['acceptance_rate']:.1%} (n={g['total']})")

        stats[pct] = {
            'initiation_rates': rates,
            'outcomes': outcomes,
            'response_behavior': resp,
            'gap_success': {str(k): v for k, v in gap_data.items()},
        }

    # Save JSON
    path_json = os.path.join(results_dir, 'figure_a_statistics.json')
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

    results_dir = os.path.join(eval_dir, "figure_a_results")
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
            fd = extract_ultimatum_data(filepath)
            if fd is not None:
                all_file_data.append(fd)
        except Exception as e:
            import traceback
            print(f"  ✗ {os.path.basename(filepath)}: ERROR - {e}")
            traceback.print_exc()

    if not all_file_data:
        print("ERROR: No usable data files.")
        sys.exit(1)

    # Generate figure
    print("\nGenerating Figure A...")
    create_figure_a(all_file_data, results_dir)

    # Print stats
    print("\nDetailed Statistics:")
    print_statistics(all_file_data, results_dir)

    print(f"\n{'='*60}")
    print(f"ALL RESULTS SAVED TO: {results_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()