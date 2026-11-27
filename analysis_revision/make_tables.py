"""
LaTeX tables with mean ± 95% CI over seeds (R1#7, R2#7, R2#19).

    python analysis_revision/make_tables.py --root runs --out paper/revision/tables

Writes:
  core_outcomes.tex   Table 2: outcomes by strategic share (main evaluation, greedy at 0%)
  mixed_utility.tex   Table 3: utility by agent type, premium, Gini, quantiles
  benchmarks.tex      learned policy vs always-withdraw vs never-raise (R1#4, R2#10)
  ablations.tex       lambda_destr sweep and no-spillover (R1#4, R2#9)
"""
import argparse
import os

from common import by_fraction, mean_ci, fmt

CORE = [("ultimatums_per_paper", "Ult./paper"), ("accepted_per_paper", "Acc."), ("withdrawn_per_paper", "Wit."),
        ("terminated_per_paper", "Ter."), ("completion_rate", "Completion"), ("destruction_rate", "Destruction"),
        ("papers_per_agent", "Papers/agent")]
UTIL = [("utility_mean_strategic", "$\\mu_U$ strategic", 0), ("utility_mean_greedy", "$\\mu_U$ greedy", 0),
        ("premium_rel", "Premium (rel.)", 3), ("gini_all", "Gini", 3), ("utility_p10_all", "P10", 0),
        ("utility_p50_all", "P50", 0), ("utility_p90_all", "P90", 0)]


def table(rows, header, caption, label):
    cols = "l" + "c" * (len(header) - 1)
    lines = ["\\begin{table}[ht!]", "\\centering", "\\scriptsize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{cols}}}", "\\hline", " & ".join(header) + " \\\\", "\\hline"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="paper/revision/tables")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    R = os.path.join(a.root, "results")

    main_runs = by_fraction(os.path.join(R, "main", "*.json*"))
    n_seeds = max((len(v) for v in main_runs.values()), default=0)
    rows = []
    for f, ms in main_runs.items():
        rows.append([f"{int(round(f * 100))}\\%"] + [fmt(*mean_ci([m[k] for m in ms])) for k, _ in CORE])
    with open(os.path.join(a.out, "core_outcomes.tex"), "w") as fh:
        fh.write(table(rows, ["Strategic"] + [h for _, h in CORE],
                       f"Core outcomes by share of strategic agents (mean $\\pm$ 95\\% CI over {n_seeds} seeds). "
                       "Per-paper rates are divided by all papers started; completion and destruction rates by "
                       "papers that ended.", "tab:core_outcomes"))
    rows = []
    for f, ms in main_runs.items():
        rows.append([f"{int(round(f * 100))}\\%"] + [fmt(*mean_ci([m.get(k, float('nan')) for m in ms]), d)
                                                     for k, _, d in UTIL])
    with open(os.path.join(a.out, "mixed_utility.tex"), "w") as fh:
        fh.write(table(rows, ["Strategic"] + [h for _, h, _ in UTIL],
                       f"Cumulative utility by agent type (mean $\\pm$ 95\\% CI over {n_seeds} seeds).",
                       "tab:mixed_results"))

    bench = {"Learned (DRL)": main_runs,
             "Always withdraw": by_fraction(os.path.join(R, "benchmarks", "always_withdraw_*.json*")),
             "Never raise": by_fraction(os.path.join(R, "benchmarks", "never_raise_*.json*"))}
    keys = [("destruction_rate", "Destruction", 3), ("completion_rate", "Completion", 3),
            ("restraint_rate_strategic", "Restraint (strat.)", 3), ("utility_mean_strategic", "$\\mu_U$ strat.", 0),
            ("premium_rel", "Premium", 3)]
    rows = []
    for name, runs in bench.items():
        for f in (0.1, 0.5, 1.0):
            if f in runs:
                rows.append([name, f"{int(f * 100)}\\%"] + [fmt(*mean_ci([m.get(k, float('nan')) for m in runs[f]]), d)
                                                             for k, _, d in keys])
    with open(os.path.join(a.out, "benchmarks.tex"), "w") as fh:
        fh.write(table(rows, ["Policy", "Strategic"] + [h for _, h, _ in keys],
                       "Learned policy versus transparent heuristic policies (mean $\\pm$ 95\\% CI).",
                       "tab:benchmarks"))

    abl = {}
    for run, label in [("abl_lambda0_s1", "$\\lambda_{destr}=0$"), ("abl_lambda0.5_s1", "$\\lambda_{destr}=0.5$"),
                       ("abl_lambda2_s1", "$\\lambda_{destr}=2$"), ("abl_nospill_s1", "no spillover"),
                       ("abl_nospill_lambda0_s1", "no spillover, $\\lambda_{destr}=0$")]:
        abl[label] = by_fraction(os.path.join(R, "ablations", f"{run}_f*.json*"))
    abl = {"$\\lambda_{destr}=1$ (main)": main_runs, **abl}
    rows = []
    for name, runs in abl.items():
        for f in (0.1, 0.5, 1.0):
            if f in runs:
                rows.append([name, f"{int(f * 100)}\\%"] + [fmt(*mean_ci([m.get(k, float('nan')) for m in runs[f]]), d)
                                                             for k, _, d in keys])
    with open(os.path.join(a.out, "ablations.tex"), "w") as fh:
        fh.write(table(rows, ["Training", "Strategic"] + [h for _, h, _ in keys],
                       "Ablations of the destruction penalty and of reputational spillover (mean $\\pm$ 95\\% CI).",
                       "tab:ablations"))
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
