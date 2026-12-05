"""
Tables, figures and numbers for the revised manuscript, from the per-run summaries (run_summaries.py).

    python analysis_revision/paper_outputs.py --summaries runs/out/summaries --out runs/out/paper

Main evaluation = POOLED over the three training runs (main_s1 -> results/main, main_s2 -> train_seed_2,
main_s3 -> train_seed_3) x 10 evaluation seeds = 30 runs per composition; 0% = 10 greedy runs.
All numbers are means over runs with 95% t-intervals; nothing is rescaled or transformed.
Figures keep the layout and colours of the submitted figures but are drawn by this script.
"""
import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

FR = [i / 10 for i in range(11)]
C_STRAT, C_GREEDY = "#1f77b4", "#d62728"               # blue / red, as in the submitted figures
C_ACC, C_WD, C_TERM = "#66bb6a", "#fd9227", "#e83c3e"   # accepted / withdrawn / terminated


# ----------------------------------------------------------------------------- loading
def t975(df):
    from scipy.stats import t
    return float(t.ppf(0.975, df))


N_TRAIN, N_SEEDS, B = 3, 10, 4000


def _clean(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def _boot_means(vals, rng):
    """Bootstrap distribution of the mean.
    Pooled main evaluation (exactly 3 training runs x 10 seeds, in that order; see Store.main): two-stage
    cluster bootstrap, resampling training runs and then seeds within each, so that the interval reflects the
    variation between training runs. Otherwise: ordinary bootstrap over runs."""
    if len(vals) == N_TRAIN * N_SEEDS:
        blocks = [[x for x in vals[i * N_SEEDS:(i + 1) * N_SEEDS] if x is not None] for i in range(N_TRAIN)]
        blocks = [np.array(b, float) for b in blocks if b]
        k = len(blocks)
        out = np.empty(B)
        pick = rng.integers(0, k, size=(B, k))
        for r in range(B):
            parts = [blocks[j][rng.integers(0, len(blocks[j]), len(blocks[j]))] for j in pick[r]]
            out[r] = np.concatenate(parts).mean()
        return out
    v = np.array([x for x in vals if x is not None], float)
    return v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1)


def mci(vals):
    """Mean and half-width of a 95% confidence interval.
    Pooled main evaluation (30 values): percentile cluster bootstrap (see _boot_means).
    Other groups (independent runs of one policy): t-interval."""
    vals = [_clean(x) for x in vals]
    v = np.array([x for x in vals if x is not None], float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    if len(v) == 1:
        return float(v[0]), float("nan"), 1
    if len(vals) == N_TRAIN * N_SEEDS:
        bm = _boot_means(vals, np.random.default_rng(0))
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return float(v.mean()), float(max(v.mean() - lo, hi - v.mean())), len(v)
    return float(v.mean()), float(t975(len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))), len(v)


def t_interval(vals):
    v = np.array([x for x in map(_clean, vals) if x is not None], float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    if len(v) == 1:
        return float(v[0]), float("nan"), 1
    return float(v.mean()), float(t975(len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))), len(v)


def mci_blocks(blocks):
    """Mean and 95% CI half-width for values grouped by training run (one list per run).
    Several runs: two-stage percentile bootstrap (resample runs, then seeds within each; B replicates;
    half-width = larger distance from the mean to the bounds). One run: t-interval over its seeds."""
    blocks = [np.array([x for x in map(_clean, b) if x is not None], float) for b in blocks]
    blocks = [b for b in blocks if len(b)]
    if not blocks:
        return float("nan"), float("nan"), 0
    allv = np.concatenate(blocks)
    if len(blocks) == 1:
        return t_interval(list(allv))
    rng = np.random.default_rng(0)
    bm = np.empty(B)
    for r in range(B):
        parts = [blocks[j][rng.integers(0, len(blocks[j]), len(blocks[j]))]
                 for j in rng.integers(0, len(blocks), len(blocks))]
        bm[r] = np.concatenate(parts).mean()
    lo, hi = np.percentile(bm, [2.5, 97.5])
    m = float(allv.mean())
    return m, float(max(m - lo, hi - m)), len(allv)


def diff_ci(a, b):
    """Difference of means a-b with a 95% bootstrap CI (cluster bootstrap for the pooled 30-run groups)."""
    a = [_clean(x) for x in a]; b = [_clean(x) for x in b]
    rng = np.random.default_rng(0)
    d = _boot_means(a, rng) - _boot_means(b, rng)
    m = float(np.mean([x for x in a if x is not None]) - np.mean([x for x in b if x is not None]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return m, float(max(m - lo, hi - m))


class Store:
    def __init__(self, root):
        self.root = root
        self.cache = {}

    def runs(self, group, config):
        key = (group, config)
        if key not in self.cache:
            files = sorted(glob.glob(os.path.join(self.root, group, f"{config}_s[0-9]*.json")))
            self.cache[key] = [json.load(open(f, encoding="utf-8")) for f in files]
        return self.cache[key]

    def main(self, f, pooled=True):
        if f == 0:
            return self.runs("main", "greedy_f000")
        cfg = f"drl_f{int(round(f * 100)):03d}"
        out = list(self.runs("main", cfg))
        if pooled:
            out += self.runs("train_seed_2", cfg) + self.runs("train_seed_3", cfg)
        return out


def M(runs, key):
    return [r["metrics"].get(key) for r in runs]


def p_raise(r):
    d = r.get("decisions") or {}
    n = d.get("raise_0", 0) + d.get("raise_1", 0)
    return d.get("raise_1", 0) / n if n else float("nan")


def p_agree(r):
    d = r.get("decisions") or {}
    n = d.get("agree_0", 0) + d.get("agree_1", 0)
    return d.get("agree_1", 0) / n if n else float("nan")


def outcome_share(r, t, o):
    c = r["types"][t]["outcomes"]
    n = sum(c.values())
    return c.get(o, 0) / n if n else float("nan")


def resp_acc(r, t):
    x = r["types"][t]
    return x["resp_accepted"] / x["resp_total"] if x["resp_total"] else float("nan")


# ----------------------------------------------------------------------------- formatting
def f_num(m, d=3):
    return "--" if m is None or (isinstance(m, float) and math.isnan(m)) else f"{m:,.{d}f}".replace(",", "{,}")


def f_ci(m, h, d=3):
    if m is None or math.isnan(m):
        return "--"
    if h is None or math.isnan(h):
        return f_num(m, d)
    return f"{f_num(m, d)} {{\\tiny $\\pm${f_num(h, d)}}}"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


# ----------------------------------------------------------------------------- tables
def table_core(S, out, numbers):
    rows = []
    for f in FR:
        R = S.main(f)
        mu = lambda k, d=3: f_ci(*mci(M(R, k))[:2], d)
        prem = mci([x * 100 if x is not None else None for x in M(R, "premium_rel")])
        rows.append(" & ".join([
            f"{int(f * 100)}", mu("ultimatums_per_paper"), f_num(mci(M(R, "accepted_per_paper"))[0]),
            f_num(mci(M(R, "withdrawn_per_paper"))[0]), f_num(mci(M(R, "terminated_per_paper"))[0]),
            mu("completion_rate"), f_num(mci(M(R, "destruction_rate"))[0]), mu("papers_per_agent", 2),
            mu("utility_mean_strategic", 0) if f > 0 else "---",
            mu("utility_mean_greedy", 0) if f < 1 else "---",
            f_ci(*prem[:2], 1) if 0 < f < 1 else "---",
            mu("gini_all")]) + " \\\\")
    text = ("\\begin{table}[!ht]\n\\centering\n"
            "\\caption{System-level indicators of ultimatum behavior, paper throughput, utility, and inequality across "
            "population compositions. Values are means over 30 runs (10 runs at 0\\%) with 95\\% confidence "
            "intervals in small font (two-stage bootstrap over training runs and evaluation seeds). Ultimatums per paper are divided by initiated papers; completion and "
            "destruction rates by papers that ended. \\textit{Rel.\\,\\%}: relative utility premium of strategic over "
            "greedy agents.}\n\\label{tab:core_outcomes}\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{c|cccc|cc|c|cc|c|c}\n\\hline\n"
            " & \\multicolumn{4}{c|}{\\textbf{Ultimata / Paper}} & \\multicolumn{2}{c|}{\\textbf{Paper Rates}} & "
            "& \\multicolumn{2}{c|}{\\textbf{$\\mu_{U}$}} & & \\\\\n"
            "\\textbf{Strat.\\%} & Total & Acc. & With. & Term. & Compl. & Destr. & Pap/Ag & Strat. & Greedy & "
            "Rel.\\% & Gini \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n")
    write(os.path.join(out, "tables", "core_outcomes.tex"), text)

    # effect sizes 100% vs 0%
    a, b = S.main(1.0), S.main(0.0)
    eff = {}
    for k in ("completion_rate", "destruction_rate", "ultimatums_per_paper", "papers_per_agent",
              "utility_mean_all", "gini_all", "utility_p10_all", "utility_p50_all", "utility_p90_all",
              "authorships_per_author"):
        d, h = diff_ci([x for x in M(a, k)], [x for x in M(b, k)])
        eff[k] = {"diff": d, "ci": h, "at100": mci(M(a, k))[:2], "at0": mci(M(b, k))[:2]}
    numbers["effect_100_vs_0"] = eff


def table_mixed(S, out, numbers):
    rows = []
    for f in FR:
        R = S.main(f)
        g = lambda k, d=0: f_num(mci(M(R, k))[0], d)
        rows.append(" & ".join([
            f"{int(f * 100)}",
            f"{g('utility_mean_strategic')} ({g('utility_sd_strategic')})" if f > 0 else "---",
            f"{g('utility_mean_greedy')} ({g('utility_sd_greedy')})" if f < 1 else "---",
            f_ci(*mci(M(R, "premium_abs"))[:2], 0) if 0 < f < 1 else "---",
            f_ci(*mci([x * 100 if x is not None else None for x in M(R, "premium_rel")])[:2], 1) if 0 < f < 1 else "---",
            g("gini_all", 3), g("gini_strategic", 3) if f > 0 else "---", g("gini_greedy", 3) if f < 1 else "---",
            g("utility_p10_all"), g("utility_p50_all"), g("utility_p90_all")]) + " \\\\")
    text = ("\\begin{table}[H]\n\\centering\n"
            "\\caption{Utility distribution statistics by agent type and population composition (means over 30 runs; "
            "10 runs at 0\\%). $\\mu$ ($\\sigma$): mean and within-run standard deviation of cumulative utility. "
            "\\textit{Advantage}: $\\mu_{\\text{Strat}} - \\mu_{\\text{Greedy}}$; \\textit{Rel.\\,\\%}: advantage as a "
            "percentage of the greedy mean, with 95\\% confidence intervals. P10, P50, P90: percentiles of cumulative "
            "utility over all agents.}\n\\label{tab:mixed_results}\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{c|cc|cc|ccc|ccc}\n\\hline\n"
            "\\textbf{Strat.\\%} & $\\mu_{\\text{Strat}}$ ($\\sigma$) & $\\mu_{\\text{Greedy}}$ ($\\sigma$) & "
            "Advantage & Rel.\\% & Gini All & Gini Strat. & Gini Greedy & P10 & P50 & P90 \\\\\n\\hline\n"
            + "\n".join(rows) + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n")
    write(os.path.join(out, "tables", "mixed_results.tex"), text)
    numbers["greedy_utility_by_f"] = {int(f * 100): mci(M(S.main(f), "utility_mean_greedy"))[:2] for f in FR if f < 1}
    numbers["premium_by_f"] = {int(f * 100): mci([x * 100 if x is not None else None
                                                   for x in M(S.main(f), "premium_rel")])[:2] for f in FR if 0 < f < 1}
    numbers["premium_by_model"] = {
        name: {int(f * 100): mci([x * 100 for x in M(S.runs(g, f"drl_f{int(f * 100):03d}"), "premium_rel")])[:2]
               for f in FR if 0 < f < 1}
        for name, g in (("m1", "main"), ("m2", "train_seed_2"), ("m3", "train_seed_3"))}


def table_ultimatum_dynamics(S, out, numbers):
    rows = []
    for f in FR[1:]:
        R = S.main(f)
        c = lambda fn, d=2: f_num(mci([fn(r) for r in R])[0], d)
        cells = [f"{int(f * 100)}", c(p_raise, 4)]
        for t in ("strategic", "greedy"):
            cells += [c(lambda r, t=t: (r["types"][t]["init_rate_mean"] if r["types"][t]["init_rate_mean"] is not None
                                        else float("nan")), 3)]
        for t in ("strategic", "greedy"):
            # pooled over runs (sum of outcomes / sum of ultimatums): runs with few ultimatums are not over-weighted
            tot = sum(sum(r["types"][t]["outcomes"].values()) for r in R)
            cells += [f_num(sum(r["types"][t]["outcomes"].get(o, 0) for r in R) / tot, 2) if tot else "--"
                      for o in ("accepted", "withdrawn", "terminated")]
        cells += [c(lambda r: resp_acc(r, "strategic")), c(lambda r: resp_acc(r, "greedy"))]
        raised = mci([r["metrics"]["raised_strategic"] for r in R])[0]
        cells += [f_num(raised, 0)]
        rows.append(" & ".join(cells) + " \\\\")
    text = ("\\begin{table}[H]\n\\centering\n"
            "\\caption{Ultimatum dynamics by agent type and population composition (means over 30 runs). "
            "$P(\\text{raise})$: probability that a strategic agent raises an ultimatum when the decision is available. "
            "\\textit{Init.\\ rate}: ultimatums raised per paper participated, averaged over agents. "
            "\\textit{Outcome}: shares of accepted, withdrawn, and terminated ultimatums by initiator type, pooled over all runs. "
            "\\textit{Resp.\\ accept}: share of acceptances when an agent of this type responds to an ultimatum. "
            "\\textit{Raised (S)}: number of ultimatums raised by strategic agents per run.}\n"
            "\\label{tab:ultimatum_dynamics}\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{c|c|cc|ccc|ccc|cc|c}\n\\hline\n"
            " & & \\multicolumn{2}{c|}{\\textbf{Init.\\ Rate}} & \\multicolumn{3}{c|}{\\textbf{Outcome (Strat.\\ Init.)}} & "
            "\\multicolumn{3}{c|}{\\textbf{Outcome (Greedy Init.)}} & \\multicolumn{2}{c|}{\\textbf{Resp.\\ Accept}} & \\\\\n"
            "\\textbf{Strat.\\%} & $P(\\text{raise})$ & S & G & Acc & Wd & Term & Acc & Wd & Term & S & G & "
            "Raised (S) \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n")
    write(os.path.join(out, "tables", "ultimatum_dynamics.tex"), text)
    numbers["p_raise_by_f"] = {int(f * 100): mci([p_raise(r) for r in S.main(f)])[:2] for f in FR[1:]}
    numbers["resp_acc_strategic_by_f"] = {int(f * 100): mci([resp_acc(r, "strategic") for r in S.main(f)])[:2]
                                          for f in FR[1:]}
    numbers["resp_acc_greedy_by_f"] = {int(f * 100): mci([resp_acc(r, "greedy") for r in S.main(f)])[:2]
                                       for f in FR[:-1]}
    tot = defaultdict(int)
    for f in FR[1:]:
        for r in S.main(f):
            for o, n in r["types"]["strategic"]["outcomes"].items():
                tot[o] += n
    numbers["strategic_initiated_outcomes_all_mixed"] = dict(tot)


def lotka(S, out, numbers):
    import contextlib, io
    import powerlaw
    res = {}
    lines = []
    for f in FR:
        R = S.main(f)
        for t in ("strategic", "greedy"):
            data = np.array([x for r in R for x in r["authorships"][t] if x > 0])
            if len(data) < 50:
                continue
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                fit = powerlaw.Fit(data, discrete=True, verbose=False)
                r_ln, p_ln = fit.distribution_compare("power_law", "lognormal", normalized_ratio=True)
                r_ex, p_ex = fit.distribution_compare("power_law", "exponential", normalized_ratio=True)
            top = np.sort(data)[::-1]
            d = {"mean": float(data.mean()), "alpha": float(fit.power_law.alpha), "se": float(fit.power_law.sigma),
                 "xmin": float(fit.power_law.xmin), "n_tail": int((data >= fit.power_law.xmin).sum()), "n": len(data),
                 "R_ln": float(r_ln), "p_ln": float(p_ln), "R_exp": float(r_ex), "p_exp": float(p_ex),
                 "top10": float(top[: max(1, len(top) // 10)].sum() / top.sum())}
            res[f"{int(f * 100)}_{t}"] = d
            lines.append(f"{int(f * 100)} & {t} & {d['mean']:.1f} & {d['alpha']:.2f} ($\\pm${d['se']:.2f}) & "
                         f"{d['xmin']:.0f} & {d['n_tail']:,} & {d['R_ln']:.2f} ({d['p_ln']:.3f}) & "
                         f"{d['R_exp']:.2f} ({d['p_exp']:.3f}) & {100 * d['top10']:.1f}\\% \\\\".replace(",", "{,}"))
    text = ("\\begin{table}[ht!]\n\\centering\n"
            "\\caption{Productivity distribution statistics (completed papers per author, pooled over 30 runs; "
            "10 runs at 0\\%). $\\bar{x}$: mean. $\\hat{\\alpha}$: exponent of a discrete power law fitted by maximum "
            "likelihood to the tail $x \\ge x_{\\min}$, with $x_{\\min}$ selected by the Kolmogorov--Smirnov "
            "statistic; $n_{\\text{tail}}$: number of authors in the tail. $R$: normalized log-likelihood ratio of the "
            "power law against the log-normal (LN) and exponential (Exp) distributions, with its $p$-value; $R<0$ "
            "favours the alternative \\cite{clauset2009power}. Top10\\%: share of production of the top 10\\% "
            "authors.}\n\\label{tab:lotka_stats}\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{cc|ccccccc}\n\\hline\n"
            "\\textbf{Strat.\\%} & \\textbf{Type} & $\\bar{x}$ & $\\hat{\\alpha}$ ($\\pm$SE) & $x_{\\min}$ & "
            "$n_{\\text{tail}}$ & $R$ vs LN ($p$) & $R$ vs Exp ($p$) & Top10\\% \\\\\n\\hline\n"
            + "\n".join(lines) + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n")
    write(os.path.join(out, "tables", "lotka_stats.tex"), text)
    numbers["lotka"] = res
    return res


def policy_rows(label, runs_by_f, fracs=(0.1, 0.5, 1.0)):
    rows = []
    for f in fracs:
        R = runs_by_f(f)
        if not R:
            continue
        prem = mci([x * 100 if x is not None else None for x in M(R, "premium_rel")])
        rows.append(" & ".join([
            label if f == fracs[0] else "", f"{int(f * 100)}\\%",
            f_ci(*mci(M(R, "completion_rate"))[:2]),
            f_num(mci([r["metrics"]["raised_strategic"] for r in R])[0], 0),
            (f_num(mci([resp_acc(r, "strategic") for r in R])[0], 2)
             if mci([r["metrics"]["raised_strategic"] for r in R])[0] >= 1 or f < 1 else "--"),
            f_ci(*mci(M(R, "utility_mean_strategic"))[:2], 0),
            f_ci(*prem[:2], 1) if f < 1 else "---"]) + " \\\\")
    return rows


def table_benchmarks_ablations(S, out, numbers):
    head = ("\\begin{tabular}{ll|ccccc}\n\\hline\n\\textbf{Policy} & \\textbf{Strat.} & Completion & "
            "Raised (S) & Resp.\\ accept (S) & $\\mu_U$ strat. & Rel.\\,\\% \\\\\n\\hline\n")
    pol = {"Learned (pooled)": lambda f: S.main(f),
           "Always withdraw": lambda f: S.runs("benchmarks", f"always_withdraw_f{int(f * 100):03d}"),
           "Never raise": lambda f: S.runs("benchmarks", f"never_raise_f{int(f * 100):03d}")}
    rows = []
    for k, fn in pol.items():
        rows += policy_rows(k, fn) + ["\\hline"]
    write(os.path.join(out, "tables", "benchmarks.tex"),
          "\\begin{table}[!ht]\n\\centering\n\\caption{Learned policy versus transparent heuristic policies (means "
          "with 95\\% confidence intervals; 30 runs for the learned policy and 10 runs for each heuristic). "
          "\\textit{Raised (S)}: ultimatums raised by strategic agents per run. \\textit{Resp.\\ accept (S)}: share "
          "of acceptances when a strategic agent responds to an ultimatum.}\n\\label{tab:benchmarks}\n"
          "\\resizebox{\\textwidth}{!}{%\n" + head + "\n".join(rows[:-1]) + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n")
    abl = {"$\\lambda_{\\text{destr}}=1$ (first run)": lambda f: S.main(f, pooled=False),
           "$\\lambda_{\\text{destr}}=0$": lambda f: S.runs("ablations", f"abl_lambda0_s1_f{int(f * 100):03d}"),
           "$\\lambda_{\\text{destr}}=0.5$": lambda f: S.runs("ablations", f"abl_lambda0.5_s1_f{int(f * 100):03d}"),
           "$\\lambda_{\\text{destr}}=2$": lambda f: S.runs("ablations", f"abl_lambda2_s1_f{int(f * 100):03d}"),
           "No spillover": lambda f: S.runs("ablations", f"abl_nospill_s1_f{int(f * 100):03d}"),
           "No spillover, $\\lambda_{\\text{destr}}=0$":
               lambda f: S.runs("ablations", f"abl_nospill_lambda0_s1_f{int(f * 100):03d}"),
           "$\\kappa_{\\text{withdraw}}=0$": lambda f: S.runs("ablations", f"abl_kappa0_s1_f{int(f * 100):03d}")}
    rows = []
    for k, fn in abl.items():
        rows += policy_rows(k, fn) + ["\\hline"]
    write(os.path.join(out, "tables", "ablations.tex"),
          "\\begin{table}[!ht]\n\\centering\n\\caption{Policies retrained without the destruction penalty, with "
          "other penalty values, and without reputational spillover (means with 95\\% confidence intervals over "
          "10 runs). Columns as in Table~\\ref{tab:benchmarks}.}\n\\label{tab:ablations}\n"
          "\\resizebox{\\textwidth}{!}{%\n" + head.replace("Policy", "Training") + "\n".join(rows[:-1])
          + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n")
    numbers["benchmarks"] = {k: {int(f * 100): {"completion": mci(M(fn(f), "completion_rate"))[:2],
                                                "U_strat": mci(M(fn(f), "utility_mean_strategic"))[:2],
                                                "premium": mci([x * 100 if x is not None else None
                                                                for x in M(fn(f), "premium_rel")])[:2]}
                                 for f in (0.1, 0.5, 1.0)} for k, fn in pol.items()}
    numbers["ablations"] = {k: {int(f * 100): {"completion": mci(M(fn(f), "completion_rate"))[:2],
                                               "raised": mci([r["metrics"]["raised_strategic"] for r in fn(f)])[:2],
                                               "resp_acc": mci([resp_acc(r, "strategic") for r in fn(f)])[:2],
                                               "destroyed_by_strategic": mci([r["types"]["strategic"]["outcomes"].get("terminated", 0) for r in fn(f)])[:2],
                                               "U_strat": mci(M(fn(f), "utility_mean_strategic"))[:2],
                                               "premium": mci([x * 100 if x is not None else None
                                                               for x in M(fn(f), "premium_rel")])[:2]}
                                for f in (0.1, 0.5, 1.0)} for k, fn in abl.items()}
    # outcomes of the ultimatums raised by strategic agents, per run (kappa_withdraw = 0 vs the first training run)
    def outcomes(runs):
        return {o: mci([r["types"]["strategic"]["outcomes"].get(o, 0) for r in runs])[:2]
                for o in ("accepted", "withdrawn", "terminated")}
    numbers["kappa0_detail"] = {
        name: {int(f * 100): {"p_raise": mci([p_raise(r) for r in fn(f)])[:2], "outcomes_per_run": outcomes(fn(f)),
                              "n_runs": len(fn(f))} for f in (0.1, 0.5, 1.0)}
        for name, fn in (("kappa0", abl["$\\kappa_{\\text{withdraw}}=0$"]),
                         ("main_s1", abl["$\\lambda_{\\text{destr}}=1$ (first run)"]))}


def table_variants(S, out, numbers):
    var = [("Baseline (first run)", "main", "greedy_f000", "drl_f050", "drl_f100"),
           ("Cross-component, $\\epsilon_{\\text{cross}}=0.001$", "variants", "eps_cross0.001_greedy_f000",
            "eps_cross0.001_f050", "eps_cross0.001_f100"),
           ("Cross-component, $\\epsilon_{\\text{cross}}=0.01$", "variants", "eps_cross0.01_greedy_f000",
            "eps_cross0.01_f050", "eps_cross0.01_f100"),
           ("Maximum-product path", "variants", "maxprod_greedy_f000", "maxprod_f050", "maxprod_f100"),
           ("Log-normal topology", "variants", "lognormal_greedy_f000", "lognormal_f050", "lognormal_f100"),
           ("Two key roles", "variants", "top2_f000", "top2_f050", "top2_f100"),
           ("Mixed credit preferences", "variants", "het_top2_0.5_f000", "het_top2_0.5_f050", "het_top2_0.5_f100")]
    rows, num = [], {}
    for label, g, c0, c50, c100 in var:
        R0, R50, R100 = S.runs(g, c0), S.runs(g, c50), S.runs(g, c100)
        prem = mci([x * 100 for x in M(R50, "premium_rel")])
        rows.append(" & ".join([label, f_ci(*mci(M(R0, "completion_rate"))[:2]), f_ci(*mci(M(R50, "completion_rate"))[:2]),
                                f_ci(*mci(M(R100, "completion_rate"))[:2]), f_ci(*prem[:2], 1),
                                f_num(mci([r["final_network"]["n_components"] for r in R0])[0], 0),
                                f_num(mci([r["final_network"]["giant_size"] for r in R0])[0], 0)]) + " \\\\")
        num[label] = {"c0": mci(M(R0, "completion_rate"))[:2], "c50": mci(M(R50, "completion_rate"))[:2],
                      "c100": mci(M(R100, "completion_rate"))[:2], "prem50": prem[:2],
                      "comp0": mci([r["final_network"]["n_components"] for r in R0])[:2]}
    write(os.path.join(out, "tables", "variants.tex"),
          "\\begin{table}[!ht]\n\\centering\n\\caption{Main outcomes under alternative network-construction rules "
          "and authorship-credit regimes (means with 95\\% confidence intervals over 10 runs). Completion at 0\\%, "
          "50\\%, and 100\\% strategic agents; relative utility premium at 50\\%; number of connected components "
          "and size of the giant component of the final network at 0\\%.}\n\\label{tab:variants}\n"
          "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l|ccc|c|cc}\n\\hline\n"
          "\\textbf{Variant} & Compl.\\ 0\\% & Compl.\\ 50\\% & Compl.\\ 100\\% & Rel.\\,\\% (50\\%) & Components & "
          "Giant \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n")
    numbers["variants"] = num


def credit_analysis(S, out, numbers):
    """R1#12: collaboration patterns within and across credit types (mixed population, 50% two-key-roles)."""
    res = {}
    rows = []
    for f in (0.0, 0.5, 1.0):
        R = S.runs("variants", f"het_top2_0.5_f{int(f * 100):03d}")
        share, compl = defaultdict(list), defaultdict(list)
        for r in R:
            teams = r["credit"]["teams"]
            tot = sum(sum(v.values()) for v in teams.values())
            for comp, v in teams.items():
                share[comp].append(sum(v.values()) / tot)
                ended = v.get("completed", 0) + v.get("terminated", 0)
                compl[comp].append(v.get("completed", 0) / ended if ended else float("nan"))
        ult, term, util, auth = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for r in R:
            c = r["credit"]
            for k in ("smooth", "top2"):
                u = c["ultimatums"].get(k, {})
                n = sum(u.values())
                ult[k].append(n / c["participations"][k])
                term[k].append(u.get("terminated", 0) / n if n else float("nan"))
                util[k].append(float(np.mean(c["utilities"][k])))
                auth[k].append(float(np.mean(c["authorships"][k])))
        d = {"share": {k: mci(v)[:2] for k, v in share.items()}, "completion": {k: mci(v)[:2] for k, v in compl.items()},
             "ult_per_participation": {k: mci(v)[:2] for k, v in ult.items()},
             "term_share": {k: mci(v)[:2] for k, v in term.items()},
             "utility": {k: mci(v)[:2] for k, v in util.items()}, "authorships": {k: mci(v)[:2] for k, v in auth.items()}}
        res[int(f * 100)] = d
        for comp, lab in (("only_smooth", "Smooth only"), ("mixed", "Mixed"), ("only_top2", "Two key roles only")):
            rows.append(" & ".join([f"{int(f * 100)}\\%" if comp == "only_smooth" else "", lab,
                                    f_ci(*d["share"][comp], 3), f_ci(*d["completion"][comp], 3)]) + " \\\\")
        rows.append("\\hline")
    rows2 = []
    for f in (0, 50, 100):
        d = res[f]
        for k, lab in (("smooth", "Smooth"), ("top2", "Two key roles")):
            rows2.append(" & ".join([f"{f}\\%" if k == "smooth" else "", lab, f_ci(*d["ult_per_participation"][k], 3),
                                     f_ci(*d["term_share"][k], 3), f_ci(*d["authorships"][k], 1),
                                     f_ci(*d["utility"][k], 0)]) + " \\\\")
        rows2.append("\\hline")
    write(os.path.join(out, "tables", "credit_types.tex"),
          "\\begin{table}[!ht]\n\\centering\n\\caption{Collaboration patterns within and across credit types in the "
          "mixed population, in which half of the researchers value only the two key roles (means with 95\\% "
          "confidence intervals over 10 runs). Top: share of papers and completion rate by the credit types of the "
          "team. Bottom: ultimatums raised per paper participated, share of these ultimatums that terminated the "
          "paper, completed papers per author, and mean utility, by credit type.}\n\\label{tab:credit_types}\n"
          "\\begin{tabular}{ll|cc}\n\\hline\n\\textbf{Strat.} & \\textbf{Team} & Share of papers & Completion \\\\\n"
          "\\hline\n" + "\n".join(rows[:-1]) + "\n\\hline\n\\end{tabular}\n\\vspace{2mm}\n\n"
          "\\begin{tabular}{ll|cccc}\n\\hline\n\\textbf{Strat.} & \\textbf{Credit type} & Ult./participation & "
          "Term.\\ share & Papers/author & $\\mu_U$ \\\\\n\\hline\n" + "\n".join(rows2[:-1])
          + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
    numbers["credit_types"] = res


SENS = [("baseline", "Baseline"), ("gamma_low", "$\\gamma$ low$^\\dagger$"), ("gamma_high", "$\\gamma$ high$^\\dagger$"),
        ("theta_low", "$\\theta$ low$^\\dagger$"), ("theta_high", "$\\theta$ high$^\\dagger$"),
        ("alpha_low", "$\\alpha$ low"), ("alpha_high", "$\\alpha$ high"),
        ("rho0.01", "$\\rho=0.01^\\dagger$"), ("rho0.05", "$\\rho=0.05^\\dagger$"),
        ("density_low", "Density low"), ("density_high", "Density high"),
        ("explore_low", "Exploration low"), ("explore_high", "Exploration high"),
        ("duration_short", "Duration short"), ("duration_long", "Duration long"),
        ("team_small", "Team small"), ("team_large", "Team large"),
        ("init_weak", "$\\mu_w$ low"), ("init_strong", "$\\mu_w$ high"),
        ("init_sd_low", "$\\sigma_w$ low"), ("init_sd_high", "$\\sigma_w$ high"),
        ("topology_lognormal", "Log-normal topology")]


def table_sensitivity(S, out, numbers):
    rows, num = [], {}
    for key, lab in SENS:
        R = {f: S.runs("sensitivity", f"{key}_f{f:03d}") for f in (0, 50, 100)}
        if not R[0]:
            continue
        prem = mci([x * 100 for x in M(R[50], "premium_rel")])
        d = {f: mci(M(R[f], "completion_rate"))[:2] for f in (0, 50, 100)}
        dest100 = mci([r["types"]["strategic"]["outcomes"].get("terminated", 0) for r in R[100]])[:2]
        raised50 = mci([r["metrics"]["raised_strategic"] for r in R[50]])[:2]
        acc50 = mci([resp_acc(r, "strategic") for r in R[50]])[:2]
        rows.append(" & ".join([lab, f_ci(*d[0]), f_ci(*d[50]), f_ci(*d[100]), f_ci(*prem[:2], 1),
                                f_num(raised50[0], 0), f_num(acc50[0], 2), f_num(dest100[0], 0)]) + " \\\\")
        num[key] = {"c": d, "prem50": prem[:2], "raised50": raised50, "acc50": acc50, "destroyed_by_strat_100": dest100}
    write(os.path.join(out, "tables", "sensitivity.tex"),
          "\\begin{table}[!ht]\n\\centering\n\\caption{One-at-a-time sensitivity analysis ($n=1{,}000$; means with "
          "95\\% confidence intervals over 5 runs). Completion rate at 0\\%, 50\\%, and 100\\% strategic agents; "
          "relative utility premium, ultimatums raised by strategic agents, and their acceptance rate as responders "
          "at 50\\%; papers terminated by strategic agents at 100\\%. $^\\dagger$: policy retrained under the "
          "setting.}\n\\label{tab:sensitivity}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l|ccc|cccc}\n\\hline\n"
          "\\textbf{Setting} & Compl.\\ 0\\% & Compl.\\ 50\\% & Compl.\\ 100\\% & Rel.\\,\\% (50\\%) & Raised (S) & "
          "Resp.\\ accept (S) & Destr.\\ (S, 100\\%) \\\\\n\\hline\n" + "\n".join(rows)
          + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n")
    numbers["sensitivity"] = num


SPILL = [("Baseline (pooled)", None), ("$\\theta=2$", ["spill_theta2_s1"]), ("$\\alpha=0.25$", ["spill_alpha0.25_s1"]),
         ("$\\theta=5$", ["spill_theta5_s1", "spill_theta5_s2"])]


def spill_blocks(S, runs, f):
    """One list of per-seed summaries per training run."""
    if runs is None:
        cfg = f"drl_f{int(round(f * 100)):03d}"
        return [S.runs(g, cfg) for g in ("main", "train_seed_2", "train_seed_3")]
    return [S.runs("spillover", f"{run}_f{int(round(f * 100)):03d}") for run in runs]


def spill_stat(S, runs, f, fn, ci=None):
    blocks = [[fn(r) for r in b] for b in spill_blocks(S, runs, f)]
    return (ci or mci_blocks)(blocks if ci is None else [x for b in blocks for x in b])
SPILL_GREEDY = {"spill_theta2_s1": None, "spill_alpha0.25_s1": "alpha0.25_greedy_f000"}


def table_spillover(S, out, numbers):
    rows, num = [], {}
    prem = lambda r: r["metrics"]["premium_rel"] * 100 if r["metrics"].get("premium_rel") is not None else None
    comp = lambda r: r["metrics"]["completion_rate"]
    raised = lambda r: r["metrics"]["raised_strategic"]
    acc = lambda r: resp_acc(r, "strategic")
    term = lambda r: r["types"]["strategic"]["outcomes"].get("terminated", 0)
    for lab, runs in SPILL:
        st = lambda f, fn: spill_stat(S, runs, f, fn)
        p10, p50, c50, c100 = st(0.1, prem), st(0.5, prem), st(0.5, comp), st(1.0, comp)
        r50, a50, t50, t100 = st(0.5, raised), st(0.5, acc), st(0.5, term), st(1.0, term)
        rows.append(" & ".join([lab, f_ci(*p10[:2], 1), f_ci(*p50[:2], 1), f_ci(*c50[:2]), f_ci(*c100[:2]),
                                f_num(r50[0], 0), f_num(a50[0], 2)]) + " \\\\")
        num[lab] = {"p10": p10[:2], "p50": p50[:2], "c50": c50[:2], "c100": c100[:2], "raised50": r50[:2],
                    "acc50": a50[:2], "terminated_by_strategic50": t50[:2], "terminated_by_strategic100": t100[:2],
                    "n_training_runs": 3 if runs is None else len(runs)}
        if runs is not None and len(runs) > 1:          # also a t-interval over all seeds of both runs
            tt = lambda f, fn: spill_stat(S, runs, f, fn, ci=t_interval)
            num[lab]["t_interval_over_seeds"] = {
                "p10": tt(0.1, prem)[:2], "p50": tt(0.5, prem)[:2], "c50": tt(0.5, comp)[:2], "c100": tt(1.0, comp)[:2],
                "raised50": tt(0.5, raised)[:2], "acc50": tt(0.5, acc)[:2],
                "terminated_by_strategic50": tt(0.5, term)[:2], "terminated_by_strategic100": tt(1.0, term)[:2],
                "n_seeds": tt(0.5, comp)[2]}
    write(os.path.join(out, "tables", "spillover.tex"),
          "\\begin{table}[!ht]\n\\centering\n\\caption{Policies retrained under stronger reputational spillover "
          "($n=10{,}000$; means with 95\\% confidence intervals: 10 runs of one training run, or two-stage bootstrap over "
          "training runs and seeds for $\\theta=5$, 2 training runs $\\times$ 10 seeds, and for the baseline, 3 $\\times$ 10). Relative utility "
          "premium at 10\\% and 50\\% strategic agents, completion rate at 50\\% and 100\\%, and, at 50\\%, "
          "ultimatums raised by strategic agents and their acceptance rate as responders.}\n\\label{tab:spillover}\n"
          "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l|cc|cc|cc}\n\\hline\n"
          "\\textbf{Training} & Rel.\\,\\% (10\\%) & Rel.\\,\\% (50\\%) & Compl.\\ 50\\% & Compl.\\ 100\\% & "
          "Raised (S) & Resp.\\ accept (S) \\\\\n\\hline\n" + "\n".join(rows)
          + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n")
    numbers["spillover"] = num


NEWMAN = [("MEDLINE", "18.1", "0.066", "92.6\\%", "4.6"), ("Physics (arXiv)", "9.7", "0.43", "85.4\\%", "5.9"),
          ("High-energy physics (SPIRES)", "173", "0.726", "88.7\\%", "4.0"),
          ("Computer science (NCSTRL)", "3.59", "0.496", "57.2\\%", "9.7")]


def table_network(S, out, numbers):
    R = S.main(0.0)
    ini = {k: mci([r["initial_network"][k] for r in R])[:2] for k in ("mean_degree", "clustering", "giant_size", "n_components")}
    fin = {k: mci([r["final_network"][k] for r in R])[:2] for k in ("mean_degree", "clustering", "giant_size",
                                                                         "n_components", "avg_path_giant")}
    n = R[0]["n_agents"]
    rows = [f"Model, $t=0$ & {ini['mean_degree'][0]:.2f} & {ini['clustering'][0]:.4f} & "
            f"{100 * ini['giant_size'][0] / n:.1f}\\% & -- \\\\",
            f"Model, $t=T$ & {fin['mean_degree'][0]:.1f} & {fin['clustering'][0]:.3f} & "
            f"{100 * fin['giant_size'][0] / n:.1f}\\% & {fin['avg_path_giant'][0]:.2f} \\\\", "\\hline"]
    rows += [" & ".join(x) + " \\\\" for x in NEWMAN]
    write(os.path.join(out, "tables", "network.tex"),
          "\\begin{table}[!ht]\n\\centering\n\\caption{Basic statistics of the simulated friendship network under the "
          "pure greedy regime (means over 10 runs) and of empirical co-authorship networks \\cite{newman2001structure}. "
          "Mean degree, global clustering coefficient, share of researchers in the giant component, and mean "
          "shortest-path length in the giant component.}\n\\label{tab:network}\n"
          "\\begin{tabular}{l|cccc}\n\\hline\n\\textbf{Network} & Mean degree & Clustering & Giant component & "
          "Mean distance \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
    numbers["network"] = {"initial": ini, "final": fin, "n": n,
                          "degree_mean_var": mci([np.mean(r.get("initial_degrees_mean", [np.nan])) for r in R])[:2]}


def extra_numbers(S, out, numbers, results_root="runs/results", train_root="runs/train"):
    """Numbers quoted in the text that are not part of a table."""
    import gzip
    ex = {}
    # acceptance of strategic responders at 50% for each training run
    ex["resp_acc_strategic_50_by_run"] = {g: mci([resp_acc(r, "strategic") for r in S.runs(g, "drl_f050")])[:2]
                                          for g in ("main", "train_seed_2", "train_seed_3")}
    # ultimatums raised and papers terminated by strategic agents under theta = 5 and the credit variants
    for g, runs in (("spillover", ("spill_theta5_s1", "spill_theta5_s2")), ("variants", ("top2", "het_top2_0.5"))):
        for run in runs:
            for f in (50, 100):
                R = S.runs(g, f"{run}_f{f:03d}")
                ex[f"{run}_f{f}"] = {"raised": mci([r["metrics"]["raised_strategic"] for r in R])[:2],
                                     "terminated_by_strategic":
                                         mci([r["types"]["strategic"]["outcomes"].get("terminated", 0) for r in R])[:2]}
    # training curves (first vs last 15 episodes) of the three main training runs
    tc = {}
    for run in ("main_s1", "main_s2", "main_s3"):
        path = os.path.join(train_root, run, "metrics.jsonl")
        if os.path.exists(path):
            L = [json.loads(x) for x in open(path, encoding="utf-8")]
            tc[run] = {k: (float(np.mean([x[k] for x in L[:15]])), float(np.mean([x[k] for x in L[-15:]])))
                       for k in ("mean_utility", "completed", "terminated", "completion_rate")}
    ex["training_curves_first_last15"] = tc
    # initial degree distribution over the 10 greedy evaluation seeds (n = 10,000)
    means, varis = [], []
    for path in sorted(glob.glob(os.path.join(results_root, "main", "greedy_f000_s*.json*"))):
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8") as fh:
            d = np.asarray(json.load(fh)["initial_degrees"], float)
        means.append(float(d.mean())); varis.append(float(d.var()))
    if means:
        ex["initial_degree"] = {"mean": float(np.mean(means)), "mean_range": (min(means), max(means)),
                                "var": float(np.mean(varis)), "var_range": (min(varis), max(varis))}
    numbers["extra"] = ex


# ----------------------------------------------------------------------------- figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
                         "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.labelsize": 14, "axes.labelweight": "bold",
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12, "legend.title_fontsize": 12})
    return plt


def finish(ax, keep_right=False):
    """Paper style: no top spine; no right spine unless it carries a secondary y-axis; bold tick labels."""
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def secondary(ax2):
    """Secondary y-axis in black: only the right spine is kept."""
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("black")
    ax2.tick_params(axis="y", colors="black")
    ax2.yaxis.label.set_color("black")
    finish(ax2, keep_right=True)


GRAY = "0.6"          # light-gray bands


def bold_math(s):
    """Bold every symbol inside $...$ (matplotlib ignores fontweight in mathtext), for bold tick labels."""
    tok = re.compile(r"\\[A-Za-z]+|[A-Za-z0-9.]+")
    return re.sub(r"\$([^$]*)\$",
                  lambda m: "$" + tok.sub(lambda t: r"\boldsymbol{" + t.group(0) + "}", m.group(1)) + "$", s)


def band(ax, x, ys, color, label, ls="-", lw=2, band_color=GRAY, alpha=0.35):
    ys = np.asarray(ys, float)
    m = np.nanmean(ys, axis=0)
    h = np.array([mci(ys[:, j])[1] for j in range(ys.shape[1])])
    ax.plot(x, m, color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(x, m - h, m + h, color=band_color, alpha=alpha, lw=0)
    return m


def fig2(S, out, numbers):
    plt = style()
    R = [r for r in S.main(0.0) if r.get("series")]
    L = min(len(r["series"]) for r in R)
    x = np.array([R[0]["series"][i]["step"] for i in range(L)])
    A = lambda k: np.array([[r["series"][i][k] for i in range(L)] for r in R], float)
    d = os.path.join(out, "figures")
    os.makedirs(d, exist_ok=True)

    # (a) completed solid, terminated dashed, active (right axis) dotted; all black
    fig, ax = plt.subplots(figsize=(13, 3.714))
    band(ax, x, A("completed"), "black", "Completed (cumulative)", ls="-")
    band(ax, x, A("terminated"), "black", "Terminated (cumulative)", ls="--")
    ax.set_xlabel("Simulation Step"); ax.set_ylabel("Cumulative Papers"); ax.set_xlim(0, x.max()); ax.set_ylim(bottom=0)
    ax2 = ax.twinx()
    band(ax2, x, A("active"), "black", "Active papers (right axis)", ls=":")
    ax2.set_ylabel("Active Papers"); ax2.set_ylim(0, 6500)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    finish(ax); secondary(ax2)
    fig.savefig(os.path.join(d, "fig2a_paper_dynamics.png")); plt.close(fig)

    # (b) mean utility solid with light-gray +-1 SD band; Gini (right axis) dashed; legend top centre
    fig, ax = plt.subplots(figsize=(13, 3.714))
    mu = A("mean_utility"); sd = A("std_utility")
    m = mu.mean(0); s = sd.mean(0)
    ax.plot(x, m, color="black", lw=2, ls="-", label="Mean utility")
    ax.fill_between(x, m - s, m + s, color=GRAY, alpha=0.35, lw=0, label="$\\pm 1$ SD")
    ax.set_xlabel("Simulation Step"); ax.set_ylabel("Cumulative Utility"); ax.set_xlim(0, x.max())
    ax2 = ax.twinx()
    band(ax2, x, A("gini_utility"), "black", "Gini coefficient (right axis)", ls="--")
    ax2.set_ylabel("Gini Coefficient"); ax2.set_ylim(0, 1)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3)
    finish(ax); secondary(ax2)
    fig.savefig(os.path.join(d, "fig2b_utility.png")); plt.close(fig)

    # (c) clustering solid; components (right axis) dashed with light-gray CI band; legend lower middle
    fig, ax = plt.subplots(figsize=(13, 3.714))
    band(ax, x, A("clustering"), "black", "Clustering coefficient $C(t)$", ls="-")
    ax.set_xlabel("Simulation Step"); ax.set_ylabel("Clustering coeff."); ax.set_xlim(0, x.max())
    ax2 = ax.twinx()
    band(ax2, x, A("n_components"), "black", "Connected components (right axis)", ls="--")
    ax2.set_ylabel("Components")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", bbox_to_anchor=(0.97, 0.03), ncol=1)
    finish(ax); secondary(ax2)
    fig.savefig(os.path.join(d, "fig2c_network.png")); plt.close(fig)

    comp = A("completed")
    early = (comp[:, x <= 200][:, -1] - comp[:, x >= 100][:, 0]) / (x[x <= 200][-1] - x[x >= 100][0])
    late = (comp[:, -1] - comp[:, x >= x.max() - 300][:, 0]) / (x[-1] - x[x >= x.max() - 300][0])
    numbers["fig2"] = {"gini_first": mci(A("gini_utility")[:, 1])[:2], "gini_last": mci(A("gini_utility")[:, -1])[:2],
                       "completed_per_step_100_200": mci(early)[:2], "completed_per_step_last300": mci(late)[:2],
                       "components_first": mci(A("n_components")[:, 0])[:2],
                       "components_last": mci(A("n_components")[:, -1])[:2],
                       "clustering_last": mci(A("clustering")[:, -1])[:2],
                       "active_mean_after100": float(A("active")[:, x >= 100].mean()),
                       "step_of_series": int(x[1] - x[0])}


def kde(values, grid):
    from scipy.stats import gaussian_kde
    v = np.asarray(values, float)
    if len(v) > 40000:
        v = np.random.default_rng(0).choice(v, 40000, replace=False)
    return gaussian_kde(v)(grid)


def fig3(S, out, numbers):
    plt = style()
    allu = [u for f in FR for r in S.main(f) for t in ("strategic", "greedy") for u in r["utilities"][t]]
    grid = np.linspace(0, np.percentile(allu, 99.7), 400)
    curves, med, ymax = {}, {}, 0.0
    for f in FR:
        R = S.main(f)
        for t in ("strategic", "greedy"):
            u = [x for r in R for x in r["utilities"][t]]
            if len(u) >= 50:
                curves[(f, t)] = kde(u, grid)
                ymax = max(ymax, curves[(f, t)].max())
                med[f"{int(f * 100)}_{t}"] = float(np.median(u))
    numbers["fig3_medians"] = med

    # combined overview (not used in the manuscript)
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True, sharey=True)
    for i, f in enumerate(FR):
        ax = axes.flat[i]
        for t, c, lab in (("strategic", C_STRAT, "Strategic"), ("greedy", C_GREEDY, "Greedy")):
            if (f, t) in curves:
                ax.plot(grid, curves[(f, t)], color=c, lw=2, label=lab)
                ax.fill_between(grid, curves[(f, t)], color=c, alpha=0.15, lw=0)
        ax.set_title(f"{int(f * 100)}% strategic")
        finish(ax)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "fig3_utility_distributions.png")); plt.close(fig)

    # one file per panel (printed at 0.24 textwidth), same data, colours and axis limits
    size = (3.2, 2.6)
    for f in FR:
        fig, ax = plt.subplots(figsize=size)
        for t, c in (("strategic", C_STRAT), ("greedy", C_GREEDY)):
            if (f, t) in curves:
                ax.plot(grid, curves[(f, t)] * 1e5, color=c, lw=2)
                ax.fill_between(grid, curves[(f, t)] * 1e5, color=c, alpha=0.15, lw=0)
        ax.set_xlim(grid[0], grid[-1]); ax.set_ylim(0, ymax * 1e5 * 1.05)
        ax.set_xlabel("Cumulative utility"); ax.set_ylabel("Density ($\\times 10^{-5}$)")
        ax.set_xticks([0, 10000, 20000, 30000]); ax.set_xticklabels(["0", "10k", "20k", "30k"])
        finish(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "figures", f"fig3_p{int(round(f * 100)):03d}.png"), bbox_inches=fig.bbox_inches)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=size)
    ax.axis("off")
    from matplotlib.lines import Line2D
    leg = ax.legend([Line2D([], [], color=C_STRAT, lw=5), Line2D([], [], color=C_GREEDY, lw=5)], ["Strategic", "Greedy"],
                    loc="center", fontsize=16, frameon=True, handlelength=2.2)
    for txt in leg.get_texts():
        txt.set_fontweight("bold")
    fig.savefig(os.path.join(out, "figures", "fig3_legend.png"), bbox_inches=fig.bbox_inches); plt.close(fig)


def errbar(ax, xs, runs_by_x, fn, color, label, marker="o", ls="-", mfc=None, clip_on=True, dx=0.0):
    m, h = [], []
    for x in xs:
        a, b, _ = mci([fn(r) for r in runs_by_x(x)])
        m.append(a); h.append(b)
    eb = ax.errorbar([x + dx for x in xs], m, yerr=h, color=color, ecolor=color, marker=marker, ls=ls, capsize=4, lw=2, ms=7,
                     mfc=mfc or color, label=label)
    for art in [eb.lines[0]] + list(eb.lines[1]) + list(eb.lines[2]):
        art.set_clip_on(clip_on)
    return m, h


def fig4(S, out, numbers):
    plt = style()
    d = os.path.join(out, "figures")
    pct = [int(f * 100) for f in FR]
    by = lambda p: S.main(p / 100)

    # (a) black; strategic circles, greedy squares; xlim exactly 0-100
    fig, ax = plt.subplots(figsize=(9.3, 3.0))
    ini = lambda t: (lambda r: r["types"][t]["init_rate_mean"] if r["types"][t]["init_rate_mean"] is not None else float("nan"))
    ms, _ = errbar(ax, pct[1:], by, ini("strategic"), "black", "Strategic", marker="o", clip_on=False)
    mg, _ = errbar(ax, pct[:-1], by, ini("greedy"), "black", "Greedy", marker="s", mfc="white", clip_on=False)
    ax.set_xlabel("Strategic Agents (%)"); ax.set_ylabel("Ultimatums per\nPaper Participated")
    ax.set_xticks(pct); ax.set_xlim(0, 100)
    ax.legend(); finish(ax)
    fig.savefig(os.path.join(d, "fig4a_initiation_rate.png")); plt.close(fig)

    # (b) stacked outcome shares by initiator type (colours kept)
    fig, ax = plt.subplots(figsize=(9.3, 3.0))
    tot = {t: defaultdict(int) for t in ("strategic", "greedy")}
    for f in FR[1:-1]:
        for r in S.main(f):
            for t in tot:
                for o, n in r["types"][t]["outcomes"].items():
                    tot[t][o] += n
    for i, t in enumerate(("strategic", "greedy")):
        n = sum(tot[t].values()); bottom = 0
        for o, c in (("accepted", C_ACC), ("withdrawn", C_WD), ("terminated", C_TERM)):
            v = 100 * tot[t].get(o, 0) / n if n else 0
            ax.bar(i, v, 0.5, bottom=bottom, color=c, edgecolor="white", label=o.capitalize() if i == 0 else None)
            if v >= 3:
                ax.text(i, bottom + v / 2, f"{v:.1f}%", ha="center", va="center", fontweight="bold", fontsize=12)
            bottom += v
        ax.text(i, 103, f"n={n:,}", ha="center", fontweight="bold", fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Strategic\nInitiator", "Greedy\nInitiator"])
    ax.set_ylim(0, 112); ax.set_ylabel("Percentage (%)"); ax.legend(loc="center")
    finish(ax)
    fig.savefig(os.path.join(d, "fig4b_outcome_distribution.png")); plt.close(fig)
    numbers["fig4b_totals"] = {t: dict(v) for t, v in tot.items()}

    # (c) as (a)
    fig, ax = plt.subplots(figsize=(9.3, 3.0))
    errbar(ax, pct[1:], by, lambda r: resp_acc(r, "strategic"), "black", "Strategic responder", marker="o", clip_on=False,
           dx=-0.8)
    errbar(ax, pct[:-1], by, lambda r: resp_acc(r, "greedy"), "black", "Greedy responder", marker="s", mfc="white",
           clip_on=False, dx=0.8)
    ax.set_xlabel("Strategic Agents (%)"); ax.set_ylabel("Acceptance Rate")
    ax.set_xticks(pct); ax.set_xlim(0, 100); ax.set_ylim(0, 1)
    ax.legend(); finish(ax)
    fig.savefig(os.path.join(d, "fig4c_response_behavior.png")); plt.close(fig)

    # (d) acceptance by gap; two-stage bootstrap (training runs, then runs within each; the 10 pure-greedy runs
    # are resampled within their own group and always included); hollow bars, labels above the error bars
    fig, ax = plt.subplots(figsize=(9.3, 3.0))
    groups = [[r for f in FR[1:] for r in S.runs(g, f"drl_f{int(round(f * 100)):03d}")]
              for g in ("main", "train_seed_2", "train_seed_3")]
    greedy0 = S.main(0.0)
    gaps = list(range(1, 8))
    rng = np.random.default_rng(0)
    m, h = [], []
    for g in gaps:
        val = lambda r: (r["gap"][str(g)][0] / r["gap"][str(g)][1]
                         if str(g) in r["gap"] and r["gap"][str(g)][1] > 0 else None)
        gv = [np.array([v for v in map(val, grp) if v is not None], float) for grp in groups]
        g0 = np.array([v for v in map(val, greedy0) if v is not None], float)
        allv = np.concatenate(gv + [g0])
        if len(allv) == 0:
            m.append(float("nan")); h.append(float("nan")); continue
        bm = np.empty(B)
        for b in range(B):
            parts = [gv[j][rng.integers(0, len(gv[j]), len(gv[j]))] for j in rng.integers(0, len(gv), len(gv))]
            if len(g0):
                parts.append(g0[rng.integers(0, len(g0), len(g0))])
            bm[b] = np.concatenate(parts).mean()
        lo, hi = np.percentile(bm, [2.5, 97.5])
        mean = float(allv.mean())
        m.append(mean); h.append(float(max(mean - lo, hi - mean)))
    ax.bar(gaps, m, yerr=h, capsize=5, color="white", edgecolor="black", linewidth=1.5,
           error_kw={"ecolor": "black", "elinewidth": 1.5})
    for g, v, e in zip(gaps, m, h):
        if not math.isnan(v):
            ax.text(g, v + (0 if math.isnan(e) else e) + 0.02, f"{100 * v:.0f}%", ha="center", va="bottom",
                    fontweight="bold", fontsize=12)
    ax.set_xlabel("Position Gap Demanded"); ax.set_ylabel("Acceptance Rate"); ax.set_xticks(gaps); ax.set_ylim(0, 1)
    finish(ax)
    fig.savefig(os.path.join(d, "fig4d_success_by_gap.png")); plt.close(fig)
    numbers["fig4"] = {"init_strategic": dict(zip(pct[1:], ms)), "init_greedy": dict(zip(pct[:-1], mg)),
                       "acc_by_gap": dict(zip(gaps, m)), "acc_by_gap_ci": dict(zip(gaps, h))}


def fig5(S, out, numbers):
    plt = style()
    d = os.path.join(out, "figures")
    weeks = {t: defaultdict(int) for t in ("strategic", "greedy")}
    by_bin = defaultdict(lambda: defaultdict(int))
    edges = [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 89]
    for f in FR[1:-1]:
        for r in S.main(f):
            for t in weeks:
                for o, ws in r["timing"][t].items():
                    for w, c in ws.items():
                        w = int(w)
                        weeks[t][w] += c
                        b = min(np.searchsorted(edges, w, side="right") - 1, len(edges) - 2)
                        by_bin[b][o] += c
    fig, ax = plt.subplots(figsize=(13, 3.714))
    med = {}
    for t, c, lab in (("strategic", C_STRAT, "Strategic"), ("greedy", C_GREEDY, "Greedy")):
        w = np.array(sorted(weeks[t])); n = np.array([weeks[t][k] for k in w])
        if n.sum() == 0:
            continue
        dens = np.zeros(int(w.max()) + 1); dens[w] = n / n.sum()
        k = np.ones(5) / 5
        sm = np.convolve(dens, k, mode="same") / np.convolve(np.ones_like(dens), k, mode="same")  # edge-normalized
        xs = np.arange(len(sm))
        ax.plot(xs, sm, color=c, lw=2, label=f"{lab} (n={n.sum():,})")
        ax.fill_between(xs, sm, color=c, alpha=0.25, lw=0)
        cum = np.cumsum(n) / n.sum()
        med[t] = int(w[np.searchsorted(cum, 0.5)])
    if len(set(med.values())) == 1:        # both medians coincide: one line
        ax.axvline(next(iter(med.values())), color="black", ls="--", lw=1.5,
                   label=f"Median (both types) = {next(iter(med.values()))}")
    else:
        for t, c in (("strategic", C_STRAT), ("greedy", C_GREEDY)):
            if t in med:
                ax.axvline(med[t], color=c, ls="--", lw=1.5, label=f"Median {t} = {med[t]}")
    ax.set_xlabel("Week within Paper (week of ultimatum)"); ax.set_ylabel("Density"); ax.set_xlim(left=0)
    ax.legend(); finish(ax)
    fig.savefig(os.path.join(d, "fig5a_timing_kde.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.179))
    labels = [f"{edges[i]}-{edges[i + 1] - 1}" for i in range(len(edges) - 1)]
    shares = {}
    for i in range(len(edges) - 1):
        n = sum(by_bin[i].values()); bottom = 0
        shares[labels[i]] = {o: by_bin[i].get(o, 0) / n if n else float("nan") for o in ("accepted", "withdrawn", "terminated")}
        shares[labels[i]]["n"] = n
        for o, c in (("accepted", C_ACC), ("withdrawn", C_WD), ("terminated", C_TERM)):
            v = 100 * by_bin[i].get(o, 0) / n if n else 0
            ax.bar(i, v, 0.65, bottom=bottom, color=c, edgecolor="white", label=o.capitalize() if i == 0 else None)
            if v >= 3:
                ax.text(i, bottom + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=10, fontweight="bold")
            bottom += v
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Week Interval")
    ax.set_ylabel("Percentage (%)"); ax.set_ylim(0, 105)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)   # above the bars
    finish(ax)
    fig.savefig(os.path.join(d, "fig5b_outcome_by_timing.png")); plt.close(fig)
    numbers["fig5"] = {"medians": med, "n": {t: sum(v.values()) for t, v in weeks.items()}, "by_bin": shares}


def fig6(S, out, numbers, fits):
    plt = style()
    import matplotlib.cm as cm
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.571))
    for ax, t, cmap, fr, mk in ((axes[0], "greedy", cm.Reds, FR[1:-1], "o"), (axes[1], "strategic", cm.Blues, FR[1:], "s")):
        for j, f in enumerate(fr):
            col = cmap(0.35 + 0.6 * j / max(1, len(fr) - 1))
            data = np.sort(np.array([x for r in S.main(f) for x in r["authorships"][t] if x > 0]))
            xs, cnt = np.unique(data, return_counts=True)
            ccdf = 1 - np.concatenate([[0], np.cumsum(cnt)[:-1]]) / len(data)
            ax.plot(xs, ccdf, color=col, marker=mk, ms=2, lw=1.2, label=f"{int(f * 100)}%")
            ft = fits.get(f"{int(f * 100)}_{t}")
            if ft:
                x0 = ft["xmin"]; p0 = (data >= x0).mean()
                xx = np.linspace(x0, data.max(), 50)
                ax.plot(xx, p0 * (xx / x0) ** (1 - ft["alpha"]), color=col, ls="--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Completed Papers per Author")
        ax.set_ylabel("$P(X \\geq x)$"); ax.legend(title="Strategic %", loc="lower left", ncol=2)
        finish(ax)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "fig6_lotka_ccdf.png")); plt.close(fig)


RUN_STYLE = (("main_s1", "o", "-", "Training run 1"), ("main_s2", "s", "--", "Training run 2"),
             ("main_s3", "^", ":", "Training run 3"))


def fig7b(S, out, numbers):
    plt = style()
    eps = sorted({int(re.search(r"ep(\d+)", os.path.basename(p)).group(1))
                  for p in glob.glob(os.path.join(S.root, "checkpoints", "main_s1", "ep*_f050_s*.json"))})
    panels = (("a_completion", lambda r: r["metrics"]["completion_rate"], "Completion rate"),
              ("b_destruction", lambda r: r["metrics"]["destruction_rate"], "Destruction rate"),
              ("c_praise", p_raise, "$P$(raise),\nstrategic"),
              ("d_acceptance", lambda r: resp_acc(r, "strategic"), "Acceptance,\nstrategic responder"))
    res = {}
    # combined overview (not used in the manuscript)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for run, mk, ls, lab in RUN_STYLE:
        get = lambda e, run=run: S.runs(os.path.join("checkpoints", run), f"ep{e:04d}_f050")
        for ax, (_, fn, title) in zip(axes, panels):
            m, h = errbar(ax, eps, get, fn, "black", lab, marker=mk, ls=ls, mfc="white" if mk != "o" else None)
            ax.set_ylabel(title); ax.set_xlabel("Training episode")
            res.setdefault(run, {})[title] = dict(zip(eps, m))
    for ax in axes:
        finish(ax)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "fig7b_checkpoints.png")); plt.close(fig)
    numbers["checkpoints"] = res
    limits = [ax.get_ylim() for ax in axes]

    # one file per panel, no legend; same data and axis limits
    for (name, fn, ylab), ylim in zip(panels, limits):
        fig, ax = plt.subplots(figsize=(5.5, 4.652))
        for run, mk, ls, lab in RUN_STYLE:
            get = lambda e, run=run: S.runs(os.path.join("checkpoints", run), f"ep{e:04d}_f050")
            errbar(ax, eps, get, fn, "black", lab, marker=mk, ls=ls, mfc="white" if mk != "o" else None)
        ax.set_ylim(ylim); ax.set_xlabel("Training episode"); ax.set_ylabel(ylab)
        ax.set_xticks([100, 200, 300, 400, 500])
        finish(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "figures", f"fig7_ckpt_{name}.png"), bbox_inches=fig.bbox_inches); plt.close(fig)

    # separate one-row legend
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(11, 0.846))
    handles = [Line2D([], [], color="black", marker=mk, ls=ls, lw=2, ms=8, mfc="white" if mk != "o" else "black")
               for _, mk, ls, _ in RUN_STYLE]
    leg = fig.legend(handles, [lab for *_, lab in RUN_STYLE], loc="center", ncol=3, frameon=False, fontsize=13,
                     handlelength=3)
    for txt in leg.get_texts():
        txt.set_fontweight("bold")
    fig.savefig(os.path.join(out, "figures", "fig7_legend.png"), bbox_inches=fig.bbox_inches); plt.close(fig)


def fig_sensitivity(S, out, numbers):
    plt = style()
    keys = [k for k, _ in SENS if S.runs("sensitivity", f"{k}_f000")]
    labs = {k: l.replace("$^\\dagger$", "*").replace("^\\dagger", "*") for k, l in SENS}
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.067), sharey=True)
    y = np.arange(len(keys))[::-1]
    for f, mk, mfc in ((0, "s", "white"), (50, "D", "black"), (100, "o", "black")):
        m = [mci(M(S.runs("sensitivity", f"{k}_f{f:03d}"), "completion_rate")) for k in keys]
        axes[0].errorbar([a for a, _, _ in m], y, xerr=[b for _, b, _ in m], fmt=mk, color="black", mfc=mfc,
                         mec="black", ecolor="black", ms=7, mew=1.5, elinewidth=1.5, capsize=3,
                         label=f"{f}% strategic")
    m = [mci([x * 100 for x in M(S.runs("sensitivity", f"{k}_f050"), "premium_rel")]) for k in keys]
    axes[1].errorbar([a for a, _, _ in m], y, xerr=[b for _, b, _ in m], fmt="D", color="black", mfc="black",
                     ecolor="black", ms=7, elinewidth=1.5, capsize=3)
    axes[1].axvline(0, color="0.5", lw=0.8)
    axes[0].set_yticks(y); axes[0].set_yticklabels([bold_math(labs[k]) for k in keys])
    axes[0].set_xlabel("Completion rate"); axes[1].set_xlabel("Relative utility premium at 50% strategic (%)")
    axes[0].legend(loc="lower left")
    for ax in axes:
        finish(ax)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "fig_sensitivity.png")); plt.close(fig)


def fig_spillover(S, out, numbers):
    plt = style()
    labs, p10, p50 = [], [], []
    prem = lambda r: r["metrics"]["premium_rel"] * 100 if r["metrics"].get("premium_rel") is not None else None
    for lab, runs in SPILL:
        labs.append(lab.replace("Baseline (pooled)", "Baseline"))
        p10.append(spill_stat(S, runs, 0.1, prem))
        p50.append(spill_stat(S, runs, 0.5, prem))
    fig, ax = plt.subplots(figsize=(9.3, 4.133))
    x = np.arange(len(labs))
    ax.errorbar(x - 0.08, [a for a, _, _ in p10], yerr=[b for _, b, _ in p10], fmt="o", color="black", mfc="black",
                ecolor="black", ms=8, elinewidth=1.5, capsize=4, label="10% strategic")
    ax.errorbar(x + 0.08, [a for a, _, _ in p50], yerr=[b for _, b, _ in p50], fmt="s", color="black", mfc="white",
                mec="black", ecolor="black", ms=8, mew=1.5, elinewidth=1.5, capsize=4, label="50% strategic")
    ax.set_xticks(x); ax.set_xticklabels([bold_math(l) for l in labs]); ax.set_ylabel("Relative utility premium (%)")
    ax.set_ylim(bottom=0)
    ax.legend(); finish(ax); fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "fig_spillover_premium.png")); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", default="runs/out/summaries")
    ap.add_argument("--out", default="runs/out/paper")
    ap.add_argument("--skip-lotka", action="store_true")
    ap.add_argument("--runs", default=None,
                    help="runs directory with results/ and train/ (default: two levels above --summaries)")
    a = ap.parse_args(argv)
    S = Store(a.summaries)
    runs = a.runs or os.path.dirname(os.path.dirname(os.path.abspath(a.summaries)))
    for sub in ("results", "train"):
        if not os.path.isdir(os.path.join(runs, sub)):
            raise SystemExit(f"{os.path.join(runs, sub)} not found; pass --runs")
    numbers = {}
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    for fn in (table_core, table_mixed, table_ultimatum_dynamics, table_benchmarks_ablations, table_variants,
               credit_analysis, table_sensitivity, table_spillover, table_network):
        fn(S, a.out, numbers); print("done", fn.__name__, flush=True)
    extra_numbers(S, a.out, numbers, results_root=os.path.join(runs, "results"), train_root=os.path.join(runs, "train"))
    print("done extra_numbers", flush=True)
    fits = {} if a.skip_lotka else lotka(S, a.out, numbers)
    print("done lotka", flush=True)
    for fn in (fig2, fig3, fig4, fig5, fig7b, fig_sensitivity, fig_spillover):
        fn(S, a.out, numbers); print("done", fn.__name__, flush=True)
    fig6(S, a.out, numbers, fits)
    with open(os.path.join(a.out, "numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(numbers, fh, indent=1, default=float)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
