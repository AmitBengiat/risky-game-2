"""Shared helpers for the revision figures/tables: loading run results, grouping, CI, plot style."""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aggregate import load, run_metrics, summarize_group  # noqa: E402

# Validated categorical slots (dataviz reference palette, light mode): fixed order, never cycled
STRATEGIC = "#2a78d6"     # slot 1 blue
GREEDY = "#eb6834"        # slot 2 orange
SLOT3 = "#1baf7a"         # aqua
SLOT4 = "#eda100"         # yellow
INK = "#2b2b2b"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.5, "lines.markersize": 4, "legend.frameon": False, "savefig.dpi": 300,
        "savefig.bbox": "tight", "figure.dpi": 110,
    })


def iter_results(pattern):
    for path in sorted(glob.glob(pattern, recursive=True)):
        if path.endswith(".tmp"):
            continue
        yield path, load(path)


def by_fraction(pattern, metrics_fn=run_metrics):
    """{fraction: [metrics per seed]} for all results matching the glob."""
    out = defaultdict(list)
    for _, res in iter_results(pattern):
        out[round(res["job"]["fraction"], 2)].append(metrics_fn(res))
    return dict(sorted(out.items()))


def mean_ci(values):
    v = np.array([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), 0.0
    from aggregate import _t975
    return float(v.mean()), float(_t975(len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def fmt(m, h, digits=3):
    if math.isnan(m):
        return "--"
    return f"{m:.{digits}f} $\\pm$ {h:.{digits}f}"
