"""
Reduce every result file to a compact per-run summary used by the paper tables and figures.

    python analysis_revision/run_summaries.py --root runs --out runs/out/summaries --workers 12

For each runs/results/<group>/<name>.json(.gz) writes runs/out/summaries/<group>/<name>.json with:
  metrics      aggregate.run_metrics (the numbers of summary.md)
  types        per agent type (strategic/greedy): initiation rate per paper participated (mean over agents),
               outcome counts of the ultimatums it initiated, acceptance counts as responder
  gap          acceptance counts by demanded position gap
  timing       per initiator type and outcome, counts of ultimatums by week within the paper
  utilities    cumulative utility of every agent, per type (rounded)
  authorships  completed papers of every agent, per type
  decisions    DRL decision counts (raise/agree/pull x action)
  series, initial_network, final_network   copied from the result (Figure 2, network statistics)
  credit       (heterogeneous-credit runs only) outcomes by the credit types in the team (R1#12)
Nothing is transformed: every quantity is a count or a value taken directly from the simulation output.
Already summarized runs are skipped.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aggregate import load, run_metrics  # noqa: E402

TYPES = ("strategic", "greedy")


def summarize(res):
    agents = res["agents"]
    strat = {a["id"]: bool(a["strategic"]) for a in agents}
    tname = lambda aid: "strategic" if strat.get(aid) else "greedy"

    participated = defaultdict(int)
    for p in res["papers"]:
        for aid in p["author_ids"]:
            participated[aid] += 1

    types = {}
    for t in TYPES:
        rates = [a["ultimatums_raised"] / participated[a["id"]] for a in agents
                 if tname(a["id"]) == t and participated[a["id"]] > 0]
        types[t] = {"n_agents": sum(1 for a in agents if tname(a["id"]) == t),
                    "init_rate_mean": (sum(rates) / len(rates)) if rates else None,
                    "outcomes": defaultdict(int), "resp_accepted": 0, "resp_total": 0}

    gap = defaultdict(lambda: [0, 0])                      # gap -> [accepted, total]
    timing = {t: defaultdict(lambda: defaultdict(int)) for t in TYPES}   # type -> outcome -> week -> count
    for u in res["ultimatums"]:
        t = "strategic" if u["initiator_strategic"] else "greedy"
        types[t]["outcomes"][u["outcome"]] += 1
        timing[t][u["outcome"]][int(u["week"])] += 1
        g = u["current_position"] - u["desired_position"]
        gap[g][1] += 1
        gap[g][0] += int(u["outcome"] == "accepted")
        for _, acc, rs in u["responses"]:
            rt = "strategic" if rs else "greedy"
            types[rt]["resp_total"] += 1
            types[rt]["resp_accepted"] += int(acc)

    out = {
        "job": res.get("job"), "seed": res["config"]["seed"], "n_agents": res["config"]["n_agents"],
        "metrics": run_metrics(res),
        "types": {t: {**v, "outcomes": dict(v["outcomes"])} for t, v in types.items()},
        "gap": {str(k): v for k, v in sorted(gap.items())},
        "timing": {t: {o: {str(w): c for w, c in sorted(ws.items())} for o, ws in d.items()}
                   for t, d in timing.items()},
        "utilities": {t: [round(a["utility"], 1) for a in agents if tname(a["id"]) == t] for t in TYPES},
        "authorships": {t: [a["papers_completed"] for a in agents if tname(a["id"]) == t] for t in TYPES},
        "decisions": res.get("decision_counts"),
        "series": res.get("series"),
        "initial_network": res.get("initial_network"),
        "final_network": res.get("final_network"),
    }

    if any("credit_type" in a for a in agents):
        ctype = {a["id"]: a.get("credit_type") or "smooth" for a in agents}
        teams = defaultdict(lambda: defaultdict(int))     # composition -> status -> count
        for p in res["papers"]:
            ks = {ctype[a] for a in p["author_ids"]}
            comp = "mixed" if len(ks) > 1 else f"only_{next(iter(ks))}"
            teams[comp][p["status"]] += 1
        ult_by_credit = defaultdict(lambda: defaultdict(int))
        for u in res["ultimatums"]:
            ult_by_credit[ctype[u["initiator"]]][u["outcome"]] += 1
        part_by_credit = defaultdict(int)
        for aid, n in participated.items():
            part_by_credit[ctype[aid]] += n
        out["credit"] = {
            "teams": {k: dict(v) for k, v in teams.items()},
            "ultimatums": {k: dict(v) for k, v in ult_by_credit.items()},
            "participations": dict(part_by_credit),
            "utilities": {k: [round(a["utility"], 1) for a in agents if ctype[a["id"]] == k]
                          for k in sorted(set(ctype.values()))},
            "authorships": {k: [a["papers_completed"] for a in agents if ctype[a["id"]] == k]
                            for k in sorted(set(ctype.values()))},
        }
    return out


def work(args):
    src, dst = args
    if os.path.exists(dst):
        return dst, "skip"
    try:
        s = summarize(load(src))
    except Exception as e:  # report and continue
        return dst, f"ERROR {e!r}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f)
    os.replace(tmp, dst)
    return dst, "ok"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="runs/out/summaries")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--groups", nargs="*", default=None)
    a = ap.parse_args(argv)
    R = os.path.join(a.root, "results")
    tasks = []
    for src in sorted(glob.glob(os.path.join(R, "**", "*.json*"), recursive=True)):
        if src.endswith(".tmp"):
            continue
        rel = os.path.relpath(src, R)
        group = rel.split(os.sep)[0]
        if group == "history" or (a.groups and group not in a.groups):
            continue
        name = rel[:-len(".json.gz")] if rel.endswith(".json.gz") else rel[:-len(".json")]
        tasks.append((src, os.path.join(a.out, name + ".json")))
    # small runs first so problems surface early
    tasks.sort(key=lambda t: os.path.getsize(t[0]))
    print(f"{len(tasks)} runs", flush=True)
    done = 0
    with Pool(a.workers) as pool:
        for dst, status in pool.imap_unordered(work, tasks):
            done += 1
            if status != "skip":
                print(f"[{done}/{len(tasks)}] {status} {dst}", flush=True)


if __name__ == "__main__":
    main()
