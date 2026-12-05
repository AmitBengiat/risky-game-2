"""
One row per evaluation run, for the core experiment and every robustness setting.

    python analysis_revision/export_per_seed.py --summaries runs/out/summaries --out runs/out/paper/robustness_per_seed.csv

Columns: setting, group, training_run, eval_seed, strategic_share, n, and the per-run metrics reported in the tables.
`training_run` names the trained policy used by the strategic agents (empty for heuristic and pure-greedy runs).
Values are taken directly from the per-run summaries (run_summaries.py); nothing is aggregated.
"""
import argparse
import csv
import glob
import json
import os
import re

GROUP_POLICY = {"main": "main_s1", "train_seed_2": "main_s2", "train_seed_3": "main_s3",
                "generalization_n1000": "main_s1"}


def policy_of(group, name, share):
    if share == 0:
        return ""                                   # pure greedy: no policy
    if group in GROUP_POLICY:
        return GROUP_POLICY[group]
    if group == "benchmarks":
        return ""                                   # heuristic policy (named in `setting`)
    m = re.search(r"(_s\d)$", name)
    if group in ("ablations", "spillover") and m:
        return name                                 # e.g. abl_lambda0_s1, spill_theta5_s2
    if group == "sensitivity":
        retrained = ("gamma_low", "gamma_high", "theta_low", "theta_high", "rho0.01", "rho0.05")
        return f"sens_{name}_s1" if name in retrained else "main_s1"
    if group == "variants":
        return "credit_top2_s1" if name == "top2" else "main_s1"
    return ""


def setting_of(group, name):
    if group in ("main", "train_seed_2", "train_seed_3"):
        return "core"
    if group == "generalization_n1000":
        return "core_n1000"
    if group == "spillover":
        return re.sub(r"_s\d$", "", name)          # spill_theta5_s1/_s2 -> spill_theta5
    return name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", default="runs/out/summaries")
    ap.add_argument("--out", default="runs/out/paper/robustness_per_seed.csv")
    a = ap.parse_args(argv)
    cols = ["setting", "group", "training_run", "eval_seed", "strategic_share", "n",
            "completion_rate", "destruction_rate", "ultimatums_per_paper", "accepted_per_paper",
            "withdrawn_per_paper", "terminated_per_paper", "papers_per_agent", "authorships_per_author",
            "utility_mean_all", "utility_mean_strategic", "utility_mean_greedy", "premium_rel_pct",
            "gini_all", "utility_p10_all", "utility_p50_all", "utility_p90_all",
            "raised_strategic", "p_raise_strategic", "resp_acc_strategic", "resp_acc_greedy",
            "strategic_ult_accepted", "strategic_ult_withdrawn", "strategic_ult_terminated",
            "n_components_final", "giant_size_final"]
    rows = []
    for path in sorted(glob.glob(os.path.join(a.summaries, "**", "*.json"), recursive=True)):
        rel = os.path.relpath(path, a.summaries)
        group = rel.split(os.sep)[0]
        if group == "checkpoints" or "oldphi" in rel:   # old-phi runs are not reported in the manuscript
            continue
        base = os.path.basename(path)[:-5]
        m = re.match(r"(.+)_f(\d{3})_s(\d+)$", base)
        if not m:
            continue
        name, share, seed = m.group(1), int(m.group(2)), int(m.group(3))
        r = json.load(open(path, encoding="utf-8"))
        mt = r["metrics"]
        so = r["types"]["strategic"]["outcomes"]
        d = r.get("decisions") or {}
        nr = d.get("raise_0", 0) + d.get("raise_1", 0)
        ra = r["types"]["strategic"]
        ga = r["types"]["greedy"]
        fin = r.get("final_network") or {}
        rows.append({
            "setting": setting_of(group, name), "group": group, "training_run": policy_of(group, name, share),
            "eval_seed": seed, "strategic_share": share, "n": r["n_agents"],
            **{k: mt.get(k) for k in ("completion_rate", "destruction_rate", "ultimatums_per_paper",
                                      "accepted_per_paper", "withdrawn_per_paper", "terminated_per_paper",
                                      "papers_per_agent", "authorships_per_author", "utility_mean_all",
                                      "utility_mean_strategic", "utility_mean_greedy", "gini_all",
                                      "utility_p10_all", "utility_p50_all", "utility_p90_all", "raised_strategic")},
            "premium_rel_pct": (mt["premium_rel"] * 100) if mt.get("premium_rel") is not None else None,
            "p_raise_strategic": (d.get("raise_1", 0) / nr) if nr else None,
            "resp_acc_strategic": (ra["resp_accepted"] / ra["resp_total"]) if ra["resp_total"] else None,
            "resp_acc_greedy": (ga["resp_accepted"] / ga["resp_total"]) if ga["resp_total"] else None,
            "strategic_ult_accepted": so.get("accepted", 0), "strategic_ult_withdrawn": so.get("withdrawn", 0),
            "strategic_ult_terminated": so.get("terminated", 0),
            "n_components_final": fin.get("n_components"), "giant_size_final": fin.get("giant_size"),
        })
    rows.sort(key=lambda x: (x["setting"], x["training_run"], x["strategic_share"], x["eval_seed"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for x in rows:
            w.writerow({k: ("" if x.get(k) is None else x[k]) for k in cols})
    print(f"wrote {a.out}: {len(rows)} runs, {len({x['setting'] for x in rows})} settings")


if __name__ == "__main__":
    main()
