"""
Per-run outcome metrics and their aggregation over seeds (mean, SD, 95% CI) — R1#7, R2#7, R2#19.

    python aggregate.py results/main --out results/main_summary.csv

Runs are grouped by every job field except seed/out (policy, fraction, checkpoint, config overrides).

Denominators (R2#19):
  *_per_paper        : divided by papers_started (all papers created during the run)
  completion_rate    : completed / (completed + terminated)  (papers that ended)
  destruction_rate   : terminated / (completed + terminated)
  papers_per_agent   : completed papers / n_agents
  authorships_per_author : completed authorships / agents with >= 1 completed paper (Lotka unit)
"""
import argparse
import csv
import glob
import gzip
import json
import math
import os
from collections import defaultdict

import numpy as np


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def _gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    if len(x) == 0 or x.sum() == 0:
        return float("nan")
    n = len(x)
    return float((2 * np.sum(np.arange(1, n + 1) * x)) / (n * x.sum()) - (n + 1) / n)


def run_metrics(res) -> dict:
    s = res["summary"]
    agents = res["agents"]
    ults = res["ultimatums"]
    started = max(1, s["papers_started"])
    finished = max(1, s["papers_completed"] + s["papers_terminated"])
    m = {
        "ultimatums_per_paper": s["ultimatums"] / started,
        "accepted_per_paper": s.get("ultimatums_accepted", 0) / started,
        "withdrawn_per_paper": s.get("ultimatums_withdrawn", 0) / started,
        "terminated_per_paper": s.get("ultimatums_terminated", 0) / started,
        "completion_rate": s["papers_completed"] / finished,
        "destruction_rate": s["papers_terminated"] / finished,
        "papers_per_agent": s["papers_completed"] / s["n_agents"],
        "phi_ge1_share": (s["phi_ge1"] / s["phi_updates"]) if s.get("phi_updates") else float("nan"),
    }
    authorships = [a["papers_completed"] for a in agents if a["papers_completed"] > 0]
    m["authorships_per_author"] = float(np.mean(authorships)) if authorships else 0.0
    groups = {"all": agents, "strategic": [a for a in agents if a["strategic"]],
              "greedy": [a for a in agents if not a["strategic"]]}
    for g, lst in groups.items():
        u = [a["utility"] for a in lst]
        m[f"utility_mean_{g}"] = float(np.mean(u)) if u else float("nan")
        m[f"utility_sd_{g}"] = float(np.std(u)) if u else float("nan")
        m[f"gini_{g}"] = _gini(u) if u else float("nan")
        for q in (10, 50, 90):
            m[f"utility_p{q}_{g}"] = float(np.percentile(u, q)) if u else float("nan")
    if groups["strategic"] and groups["greedy"]:
        m["premium_abs"] = m["utility_mean_strategic"] - m["utility_mean_greedy"]
        m["premium_rel"] = m["premium_abs"] / m["utility_mean_greedy"]
    # behaviour by initiator / responder type
    by_type = {"strategic": defaultdict(int), "greedy": defaultdict(int)}
    resp = {"strategic": [0, 0], "greedy": [0, 0]}         # [accepted, total]
    for u in ults:
        t = "strategic" if u["initiator_strategic"] else "greedy"
        by_type[t][u["outcome"]] += 1
        by_type[t]["raised"] += 1
        for _, acc, rs in u["responses"]:
            rt = "strategic" if rs else "greedy"
            resp[rt][0] += int(acc); resp[rt][1] += 1
    for t in ("strategic", "greedy"):
        c = by_type[t]
        failed = c["withdrawn"] + c["terminated"]
        n_auth = sum(a["papers_completed"] for a in groups[t]) or float("nan")
        m[f"raised_{t}"] = c["raised"]
        m[f"restraint_rate_{t}"] = c["withdrawn"] / failed if failed else float("nan")
        m[f"destruction_per_ultimatum_{t}"] = c["terminated"] / c["raised"] if c["raised"] else float("nan")
        m[f"acceptance_by_responder_{t}"] = resp[t][0] / resp[t][1] if resp[t][1] else float("nan")
        m[f"initiation_per_completed_authorship_{t}"] = c["raised"] / n_auth if groups[t] else float("nan")
    return m


def _t975(df):
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
             10: 2.228, 14: 2.145, 19: 2.093, 29: 2.045}
    if df in table:
        return table[df]
    keys = sorted(table)
    for k in keys:
        if k > df:
            return table[k]
    return 1.96


def summarize_group(rows):
    out = {}
    keys = sorted({k for r in rows for k in r})
    for k in keys:
        v = np.array([r[k] for r in rows if k in r and r[k] is not None and not
                      (isinstance(r[k], float) and math.isnan(r[k]))], dtype=float)
        if len(v) == 0:
            continue
        mean = float(v.mean())
        sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        half = _t975(len(v) - 1) * sd / math.sqrt(len(v)) if len(v) > 1 else float("nan")
        out[k] = {"mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half, "n": len(v)}
    return out


def group_key(job, config):
    j = {k: v for k, v in job.items() if k not in ("seed", "out")}
    c = {k: v for k, v in config.items() if k != "seed"}
    return json.dumps({"job": j, "config": c}, sort_keys=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--out", required=True, help="CSV with one row per (group, metric)")
    a = ap.parse_args(argv)
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(a.results_dir, "**", "*.json*"), recursive=True)):
        if path.endswith(".tmp"):
            continue
        res = load(path)
        groups[group_key(res["job"], res["config"])].append(run_metrics(res))
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "mean", "sd", "ci_low", "ci_high", "n_seeds"])
        for g, rows in groups.items():
            for k, st in summarize_group(rows).items():
                w.writerow([g, k, st["mean"], st["sd"], st["ci_low"], st["ci_high"], st["n"]])
    print(f"{len(groups)} groups -> {a.out}")


if __name__ == "__main__":
    main()
