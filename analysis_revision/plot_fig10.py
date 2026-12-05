#!/usr/bin/env python3
"""Figure 10 (initial degree distribution), restyled.

Input: a CSV with the columns
    degree,count_nomination,count_lognormal
holding the pooled histogram of initial degrees over the 10 evaluation seeds
(n = 10,000) for the nomination construction and for the log-normal
configuration model, i.e. the data plotted in fig_initial_degrees.png.

Usage:
    python plot_fig10.py initial_degree_hist.csv fig_initial_degrees.png [lambda_friendship]

What changes relative to the current figure (the data are untouched):
  * markers only (no connecting line), so degrees with a zero count no longer
    produce vertical spikes down to the bottom of a logarithmic axis;
  * the y axis ends just below one researcher (1/N) instead of at 1e-8;
  * the legend sits in the empty upper-right corner and no longer covers data;
  * frame, grid and fonts match the other figures of the paper.
"""
import csv
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else "fig_initial_degrees.png"
lam = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0

deg, c_nom, c_ln = [], [], []
with open(src, newline="") as fh:
    for row in csv.DictReader(fh):
        deg.append(int(row["degree"]))
        c_nom.append(int(float(row["count_nomination"])))
        c_ln.append(int(float(row["count_lognormal"])))


def stats(counts):
    n = sum(counts)
    mean = sum(d * c for d, c in zip(deg, counts)) / n
    var = sum(c * (d - mean) ** 2 for d, c in zip(deg, counts)) / n
    return n, mean, var


n_nom, m_nom, v_nom = stats(c_nom)
n_ln, m_ln, v_ln = stats(c_ln)

fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=300)

# Poisson(2 lambda) reference, drawn first so that the data stay on top
mu = 2.0 * lam
kmax = max(d for d, c in zip(deg, c_nom) if c > 0) + 6
ks = list(range(0, kmax + 1))
pois = [math.exp(-mu + k * math.log(mu) - math.lgamma(k + 1)) for k in ks]
ax.plot(ks, pois, color="0.25", lw=1.3, ls="--", zorder=2,
        label=r"$\mathrm{Pois}(2\lambda_{\mathrm{friendship}})$")

x_ln = [d for d, c in zip(deg, c_ln) if c > 0]
y_ln = [c / n_ln for c in c_ln if c > 0]
ax.plot(x_ln, y_ln, ls="none", marker="s", ms=3.4, mfc="none", mec="#d62728", mew=0.9, zorder=3,
        label=f"Log-normal configuration model (mean {m_ln:.2f}, variance {v_ln:.2f})")

x_nom = [d for d, c in zip(deg, c_nom) if c > 0]
y_nom = [c / n_nom for c in c_nom if c > 0]
ax.plot(x_nom, y_nom, ls="none", marker="o", ms=4.2, color="#1f77b4", zorder=4,
        label=f"Nomination construction (mean {m_nom:.2f}, variance {v_nom:.2f})")

ax.set_yscale("log")
ax.set_ylim(0.5 / max(n_nom, n_ln), 0.6)
ax.set_xlim(-2, max(max(x_ln), max(x_nom)) + 4)
ax.set_xlabel("Initial degree")
ax.set_ylabel("Share of researchers")
ax.grid(True, which="major", ls="--", lw=0.6, alpha=0.35)
ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.95)
fig.tight_layout()
fig.savefig(dst, dpi=300)
print(f"wrote {dst}: nomination n={n_nom}, mean={m_nom:.2f}, var={v_nom:.2f}; "
      f"log-normal n={n_ln}, mean={m_ln:.2f}, var={v_ln:.2f}")
