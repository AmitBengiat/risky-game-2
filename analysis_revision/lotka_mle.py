"""
Productivity distribution (Lotka) with maximum-likelihood fits (R1#15).

Replaces the OLS fit on the log-log CCDF by the procedure of Clauset, Shalizi & Newman (2009):
discrete power law with x_min chosen by the KS statistic, and log-likelihood-ratio tests of the power law
against the log-normal and the exponential (Vuong's normalized R with p-value), via the `powerlaw` package.

    python analysis_revision/lotka_mle.py --root runs --out paper/revision/tables/lotka_mle.tex

Unit: completed authorships per author with >= 1 completed paper, pooled over seeds per composition.
"""
import argparse
import os
from collections import defaultdict

import numpy as np

from common import iter_results


def fit(counts):
    import powerlaw
    data = np.asarray([c for c in counts if c > 0])
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        f = powerlaw.Fit(data, discrete=True, verbose=False)
    out = {"n": len(data), "alpha": f.power_law.alpha, "sigma": f.power_law.sigma, "xmin": f.power_law.xmin,
           "n_tail": int((data >= f.power_law.xmin).sum()), "ks": f.power_law.D}
    for alt in ("lognormal", "exponential"):
        R, p = f.distribution_compare("power_law", alt, normalized_ratio=True)
        out[f"R_{alt}"], out[f"p_{alt}"] = R, p
    top = np.sort(data)[::-1]
    out["top10_share"] = top[: max(1, len(top) // 10)].sum() / top.sum()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="paper/revision/tables/lotka_mle.tex")
    a = ap.parse_args(argv)
    pooled = defaultdict(lambda: {"strategic": [], "greedy": []})
    for _, res in iter_results(os.path.join(a.root, "results", "main", "*.json*")):
        f = round(res["job"]["fraction"], 1)
        for ag in res["agents"]:
            pooled[f]["strategic" if ag["strategic"] else "greedy"].append(ag["papers_completed"])
    lines = ["\\begin{table}[ht!]", "\\centering", "\\scriptsize",
             "\\caption{Productivity distributions: discrete power-law MLE (Clauset et al., 2009) and "
             "likelihood-ratio tests against log-normal and exponential alternatives ($R>0$ favours the power law; "
             "$p$ is the significance of the sign of $R$).}", "\\label{tab:lotka_stats}",
             "\\begin{tabular}{llcccccc}", "\\hline",
             "Strategic & Type & $\\hat\\alpha$ ($\\pm$SE) & $x_{\\min}$ & $n_{tail}$ & $R$ vs LN ($p$) & "
             "$R$ vs Exp ($p$) & Top-10\\% \\\\", "\\hline"]
    for f in sorted(pooled):
        for t in ("strategic", "greedy"):
            c = pooled[f][t]
            if len([x for x in c if x > 0]) < 50:
                continue
            r = fit(c)
            lines.append(f"{int(f * 100)}\\% & {t} & {r['alpha']:.2f} ($\\pm${r['sigma']:.2f}) & {r['xmin']:.0f} & "
                         f"{r['n_tail']} & {r['R_lognormal']:.2f} ({r['p_lognormal']:.3f}) & "
                         f"{r['R_exponential']:.2f} ({r['p_exponential']:.3f}) & {r['top10_share']:.3f} \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
