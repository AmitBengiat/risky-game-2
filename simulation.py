"""
One code path for every experiment (R2#17): build a population from a SimConfig,
run it with a decision policy for the strategic agents, and summarize the run.

    cfg = SimConfig(n_agents=1000, n_steps=1565, seed=1)
    result = run_simulation(cfg, strategic_fraction=0.5, policy=some_policy)

The build order (seed -> network -> strategic sample -> agents -> population ->
initial cliques) is the one used by the evaluation of the submitted manuscript, so
SimConfig() defaults reproduce that code bit-for-bit for the same seed.
"""
import random
import time
from typing import Optional, Dict, List

import numpy as np
import networkx as nx

from sim_config import SimConfig, set_global_seed, apply_config
from network import Network
from agent import Agent
from population import Population


def build_population(cfg: SimConfig, strategic_fraction: float) -> Population:
    from agent_drl import StrategicAgent  # local import: torch only needed here

    apply_config(cfg)
    set_global_seed(cfg.seed)
    n = cfg.n_agents

    net = Network(n).configure(cfg)
    if cfg.topology == "nomination":
        net.initialize_friendship_network(lambda_degree=cfg.lambda_friendship,
                                          mu_weight=cfg.mu_weight, sigma_weight=cfg.sigma_weight)
    elif cfg.topology == "lognormal_config":
        # same mean degree as the nomination construction (~2*lambda, see R2#15)
        net.initialize_lognormal_configuration(mean_degree=2 * cfg.lambda_friendship, sigma=cfg.lognormal_sigma,
                                               mu_weight=cfg.mu_weight, sigma_weight=cfg.sigma_weight)
    else:
        raise ValueError(f"unknown topology {cfg.topology}")

    n_strategic = int(round(n * strategic_fraction))
    strategic_ids = set(random.sample(range(1, n + 1), min(n_strategic, n)))
    agents = []
    for agent_id in range(1, n + 1):
        if agent_id in strategic_ids:
            a = StrategicAgent.create_strategic_agent(id=agent_id, agent_count=n,
                                                      exploration_rate_mean=cfg.exploration_mean,
                                                      exploration_rate_std=cfg.exploration_std)
        else:
            a = Agent.random(id=agent_id, agent_count=n,
                             exploration_rate_mean=cfg.exploration_mean,
                             exploration_rate_std=cfg.exploration_std)
        agents.append(a)

    if cfg.het_top2_fraction > 0:
        # heterogeneous credit preferences (R1#12)
        for a in agents:
            a.credit_type = "top2" if np.random.random() < cfg.het_top2_fraction else "smooth"

    pop = Population(agents, net, cfg=cfg)
    pop.form_new_cliques(lambda_k=cfg.lambda_clique, max_clique_size=cfg.max_clique_size,
                         min_papers_per_round=0, max_papers_per_round=99999)
    return pop


def step_population(pop: Population, cfg: SimConfig, policy=None) -> Dict:
    """One week: advance papers, then form new teams (identical to the submitted evaluation loop)."""
    results = pop.step_all_papers(drl_integrator=policy)
    if sum(a.is_idle() for a in pop.agents) >= 1 and sum(a.can_join_new_paper() for a in pop.agents) >= 2:
        pop.form_new_cliques(lambda_k=cfg.lambda_clique, max_clique_size=cfg.max_clique_size,
                             min_papers_per_round=0, max_papers_per_round=99999)
    return results


def network_snapshot(pop: Population, with_paths: bool = False) -> Dict:
    g = pop.network.friendship_graph
    comps = list(nx.connected_components(g))
    giant = max(comps, key=len) if comps else set()
    degs = np.array([d for _, d in g.degree()])
    snap = {
        "step": pop.current_step,
        "n_edges": g.number_of_edges(),
        "density": nx.density(g),
        "mean_degree": float(degs.mean()) if len(degs) else 0.0,
        "n_components": len(comps),
        "giant_size": len(giant),
        "clustering": nx.transitivity(g),
        "n_isolated": int((degs == 0).sum()),
    }
    if with_paths and len(giant) > 1:
        # mean shortest path in the giant component, estimated from 200 sources
        sub = g.subgraph(giant)
        nodes = list(giant)
        rng = np.random.default_rng(0)               # separate RNG: does not disturb the simulation
        src = rng.choice(nodes, size=min(200, len(nodes)), replace=False)
        tot, cnt = 0, 0
        for s in src:
            lengths = nx.single_source_shortest_path_length(sub, s)
            tot += sum(lengths.values()); cnt += len(lengths) - 1
        snap["avg_path_giant"] = tot / cnt if cnt else float("nan")
    return snap


def degree_distribution(pop: Population) -> List[int]:
    return [d for _, d in sorted(pop.network.friendship_graph.degree())]


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.sum(np.arange(1, n + 1) * x)) / (n * x.sum()) - (n + 1) / n)


def run_simulation(cfg: SimConfig, strategic_fraction: float, policy=None,
                   snapshot_every: int = 0, detailed: bool = True, on_step=None,
                   record_history: bool = False) -> Dict:
    """
    Run one simulation and return a JSON-serializable result.

    policy: object with select_action(agent, paper, population, decision_type, **kw) used for
            strategic agents (a trained DRL policy or a heuristic, see policies.py); None = greedy.
    snapshot_every: record population/network time series every k steps (0 = off).
    on_step: optional callback(pop, step_results) after every step (used by training).
    record_history: record, after every step, the same quantities as the submitted Simulator._record_state
            (used by the original Figure 2 script): population statistics, network statistics
            (Network.get_network_stats) and every agent's cumulative utility. Does not affect the run.
    """
    t0 = time.time()
    pop = build_population(cfg, strategic_fraction)
    init_degrees = degree_distribution(pop)
    init_net = network_snapshot(pop)
    series = []
    history = {"population_stats": [], "network_states": [], "agent_utilities": []} if record_history else None
    for _ in range(cfg.n_steps):
        res = step_population(pop, cfg, policy)
        if on_step is not None:
            on_step(pop, res)
        if record_history:
            step = pop.current_step - 1          # Simulator recorded the step index before incrementing
            n_c, n_t = len(pop.completed_papers), len(pop.terminated_papers)
            history["population_stats"].append({
                "step": step, "n_active_papers": len(pop.active_papers), "n_completed_papers": n_c,
                "n_terminated_papers": n_t, "completion_rate": n_c / (n_c + n_t) if (n_c + n_t) else 0,
                "avg_agent_utility": float(np.mean([a.total_utility for a in pop.agents]))})
            history["network_states"].append({"step": step, **pop.network.get_network_stats()})
            history["agent_utilities"].append({"step": step,
                                               "utilities": [a.total_utility for a in pop.agents]})
        if snapshot_every and pop.current_step % snapshot_every == 0:
            utils = [a.total_utility for a in pop.agents]
            row = {"step": pop.current_step, "active": len(pop.active_papers),
                   "completed": len(pop.completed_papers), "terminated": len(pop.terminated_papers),
                   "mean_utility": float(np.mean(utils)), "std_utility": float(np.std(utils)),
                   "gini_utility": gini(utils)}
            row.update(network_snapshot(pop, with_paths=(pop.current_step % (snapshot_every * 10) == 0)))
            series.append(row)
    out = summarize(pop, cfg, strategic_fraction, detailed=detailed)
    out["initial_degrees"] = init_degrees
    out["initial_network"] = init_net
    out["final_network"] = network_snapshot(pop, with_paths=True)
    out["series"] = series
    if record_history:
        out["history"] = history
        out["agent_ids"] = [a.get_id() for a in pop.agents]
    out["runtime_sec"] = time.time() - t0
    return out


def summarize(pop: Population, cfg: SimConfig, strategic_fraction: float, detailed: bool = True) -> Dict:
    is_strat = {a.get_id(): bool(getattr(a, "is_strategic", False)) for a in pop.agents}
    papers_out, ult_out = [], []
    all_papers = ([("completed", p) for p in pop.completed_papers] +
                  [("terminated", p) for p in pop.terminated_papers] +
                  [("active", p) for p in pop.active_papers.values()])
    for status, p in all_papers:
        if detailed:
            papers_out.append({
                "id": p.paper_id, "status": status, "author_ids": sorted(p.author_ids),
                "num_authors": len(p.author_ids), "duration_weeks": p.duration_weeks,
                "weeks_run": p.current_week, "step_created": getattr(p, "step_created", None),
                "step_finished": getattr(p, "step_finished", None),
                "n_ultimatums": len(p.ultimatum_history),
            })
        for u in p.ultimatum_history:
            ult_out.append({
                "paper_id": p.paper_id, "week": u["week"], "duration_weeks": p.duration_weeks,
                "initiator": u["agent_id"], "initiator_strategic": is_strat[u["agent_id"]],
                "current_position": u["current_position"], "desired_position": u["desired_position"],
                "outcome": u["outcome"],
                "responses": [[rid, bool(acc), is_strat[rid]] for rid, acc in u.get("responses", [])],
                "paper_status": status, "num_authors": len(p.author_ids),
            })
    agents_out = [{
        "id": a.get_id(), "strategic": is_strat[a.get_id()], "utility": a.total_utility,
        "utility_undiscounted": getattr(a, "total_utility_undiscounted", a.total_utility),
        "papers_completed": getattr(a, "papers_completed", 0),
        "papers_destroyed": a.papers_destroyed, "ultimatums_raised": a.chicken_attempts,
        "ultimatums_destroyed": a.ultimatum_destructions,
    } for a in pop.agents]
    if cfg.het_top2_fraction > 0:              # heterogeneous credit preferences (R1#12): record each agent's type
        for row, a in zip(agents_out, pop.agents):
            row["credit_type"] = getattr(a, "credit_type", cfg.credit_regime)

    n_papers = len(all_papers)
    n_done = len(pop.completed_papers) + len(pop.terminated_papers)
    outcome_counts = {"accepted": 0, "withdrawn": 0, "terminated": 0}
    for u in ult_out:
        outcome_counts[u["outcome"]] = outcome_counts.get(u["outcome"], 0) + 1
    summary = {
        "n_agents": cfg.n_agents, "n_strategic": sum(is_strat.values()),
        "strategic_fraction": strategic_fraction,
        # denominators (R2#19): papers_started = all papers created; papers_finished = completed + terminated
        "papers_started": n_papers, "papers_finished": n_done,
        "papers_completed": len(pop.completed_papers), "papers_terminated": len(pop.terminated_papers),
        "papers_active_at_end": len(pop.active_papers),
        "ultimatums": len(ult_out), **{f"ultimatums_{k}": v for k, v in outcome_counts.items()},
        "phi_updates": pop.network.phi_count, "phi_ge1": pop.network.phi_ge1_count,
    }
    return {"config": cfg.to_dict(), "summary": summary, "agents": agents_out,
            "ultimatums": ult_out, "papers": papers_out}
