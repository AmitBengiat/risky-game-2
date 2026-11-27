"""
Convert revision results to the file format read by the ORIGINAL figure scripts of the submitted manuscript,
so Figures 2, 4, 5 and 6 are produced by exactly the same plotting code (identical look).

    python analysis_revision/export_legacy.py --root runs --out runs/out/legacy [--seeds 1001]
    python evaluation_results_20260223_181936/Population_dynamic_over_time.py runs/out/legacy              # Fig 2
    python evaluation_results_20260223_181936/Ultimatum_behavior_by_agent_type.py runs/out/legacy          # Fig 4
    python evaluation_results_20260223_181936/Temporal_dynamics_of_ultimatums_within_paper_lifecycle.py runs/out/legacy  # Fig 5
    python evaluation_results_20260223_181936/generate_lotka_plot.py runs/out/legacy                       # Fig 6

Writes simulation_detailed_XXXpct_strategic.json (XXX = 000..100) with the fields the original scripts read:
config, summary, papers[{id, status, author_ids, num_authors, ultimatums[{agent_id, current_position,
desired_position, outcome, week, responses[[id, accepted]]}]}], agent_utilities{id: {utility, is_strategic}},
and, in the 0% file, history{population_stats, network_states, agent_utilities} for Figure 2.

Sources (make_jobs.py): results/main/greedy_f000_s<seed> and drl_fXXX_s<seed> (detailed runs),
results/history/greedy_f000_s<seed> (per-step history, as recorded by the submitted Simulator).
Default: one seed (1001), as in the submitted single-run figures. Several --seeds are pooled
(agent and paper ids offset per seed); this needs considerably more memory.
"""
import argparse
import glob
import gzip
import json
import os


def load(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return json.load(f)


def convert(results, with_history=None):
    papers, agents = [], {}
    n_agents, n_steps = 0, 0
    summary = {"papers_completed": 0, "papers_terminated": 0, "papers_active": 0}
    for k, res in enumerate(results):
        off = k * 1_000_000
        ults_by_paper = {}
        for u in res["ultimatums"]:
            ults_by_paper.setdefault(u["paper_id"], []).append({
                "agent_id": u["initiator"] + off, "current_position": u["current_position"],
                "desired_position": u["desired_position"], "outcome": u["outcome"], "week": u["week"],
                "responses": [[rid + off, acc] for rid, acc, _ in u["responses"]]})
        for p in res["papers"]:
            papers.append({"id": p["id"] + off, "status": p["status"] if p["status"] != "active" else "unknown",
                           "author_ids": [a + off for a in p["author_ids"]], "num_authors": p["num_authors"],
                           "step_created": p.get("step_created"), "step_completed": p.get("step_finished"),
                           "ultimatums": ults_by_paper.get(p["id"], [])})
        for a in res["agents"]:
            agents[str(a["id"] + off)] = {"utility": a["utility"], "is_strategic": a["strategic"]}
        n_agents += res["config"]["n_agents"]
        n_steps = res["config"]["n_steps"]
        s = res["summary"]
        summary["papers_completed"] += s["papers_completed"]
        summary["papers_terminated"] += s["papers_terminated"]
        summary["papers_active"] += s["papers_active_at_end"]
    out = {"config": {"n_agents": n_agents, "n_steps": n_steps,
                      "num_strategic": sum(v["is_strategic"] for v in agents.values()),
                      "num_greedy": sum(not v["is_strategic"] for v in agents.values()),
                      "source_seeds": [r["config"]["seed"] for r in results]},
           "summary": summary, "papers": papers, "agent_utilities": agents}
    if with_history is not None:
        h = with_history["history"]
        ids = with_history["agent_ids"]
        out["history"] = {
            "population_stats": h["population_stats"],
            "network_states": h["network_states"],
            "agent_utilities": [{"step": e["step"], "utilities": dict(zip(map(str, ids), e["utilities"]))}
                                for e in h["agent_utilities"]],
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="runs/out/legacy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1001])
    ap.add_argument("--history-seed", type=int, default=None, help="seed of the Figure 2 history (default: first --seeds)")
    a = ap.parse_args(argv)
    R = os.path.join(a.root, "results")
    os.makedirs(a.out, exist_ok=True)
    hseed = a.history_seed or a.seeds[0]
    for pct in range(0, 101, 10):
        name = "greedy" if pct == 0 else "drl"
        files = []
        for s in a.seeds:
            files += glob.glob(os.path.join(R, "main", f"{name}_f{pct:03d}_s{s}.json*"))
        if not files:
            print(f"{pct:3d}%: no results, skipped"); continue
        hist = None
        if pct == 0:
            hf = glob.glob(os.path.join(R, "history", f"greedy_f000_s{hseed}.json*"))
            hist = load(hf[0]) if hf else None
            if hist is None:
                print("  0%: no per-step history found (results/history/...); Figure 2 will lack time series")
        legacy = convert([load(f) for f in sorted(files)], hist)
        path = os.path.join(a.out, f"simulation_detailed_{pct:03d}pct_strategic.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(legacy, f)
        print(f"{pct:3d}%: {len(files)} run(s) -> {path}")


if __name__ == "__main__":
    main()
