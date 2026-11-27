"""
Regression / equivalence tests for the revision (run: python -m unittest discover -s tests -v).

1. Equivalence with the code of the submitted manuscript (git commit ORIGINAL_COMMIT): with default
   SimConfig options and greedy agents, the new code path reproduces the original simulation
   bit-for-bit (network, papers, utilities, RNG state) for the same seed.
2. The fast reachability BFS equals the original networkx-based implementation.
3. GreedyPolicy for "strategic" agents reproduces greedy agents exactly.
4. Corrected DRL training updates all three heads.
"""
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
ORIGINAL_COMMIT = "2a18fc8"
ORIG_FILES = ["agent.py", "network.py", "paper.py", "population.py", "utils.py"]


def _h(x):
    return hashlib.sha256(json.dumps(x, default=repr).encode()).hexdigest()


def fingerprint(pop):
    g = pop.network.friendship_graph
    edges = sorted((min(u, v), max(u, v), repr(d.get("weight"))) for u, v, d in g.edges(data=True))
    papers = []
    for tag, lst in (("A", list(pop.active_papers.values())), ("C", pop.completed_papers),
                     ("T", pop.terminated_papers)):
        for p in lst:
            papers.append((tag, p.paper_id, sorted(p.author_ids), p.get_author_list(),
                           repr(sorted(p.contributions.items())), p.current_week, repr(p.ultimatum_history)))
    utils = [(a.get_id(), repr(a.total_utility)) for a in pop.agents]
    return {"edges": _h(edges), "papers": _h(papers), "utils": _h(utils),
            "rng_py": _h(repr(random.getstate())), "rng_np": _h(repr(np.random.get_state()))}


def run_original(n, steps, seed):
    """Run the original (submitted) greedy simulation extracted from git into a temp dir."""
    tmp = tempfile.mkdtemp()
    for f in ORIG_FILES:
        src = subprocess.run(["git", "show", f"{ORIGINAL_COMMIT}:{f}"], cwd=REPO, capture_output=True,
                             check=True).stdout
        with open(os.path.join(tmp, f), "wb") as fh:
            fh.write(src)
    code = f"""
import sys, json, random, numpy as np
sys.path.insert(0, {tmp!r})
sys.path.insert(0, {os.path.join(REPO, 'tests')!r})
from test_revision import fingerprint
from network import Network
from agent import Agent
from population import Population
random.seed({seed}); np.random.seed({seed})
net = Network({n}); net.initialize_friendship_network(lambda_degree=3.0)
random.sample(range(1, {n} + 1), 0)
agents = [Agent.random(id=i, agent_count={n}, exploration_rate_mean=0.05, exploration_rate_std=0.02) for i in range(1, {n} + 1)]
pop = Population(agents, net)
pop.form_new_cliques(lambda_k=3.0, max_clique_size=8, min_papers_per_round=0, max_papers_per_round=99999)
for _ in range({steps}):
    pop.step_all_papers()
    if sum(a.is_idle() for a in pop.agents) >= 1 and sum(a.can_join_new_paper() for a in pop.agents) >= 2:
        pop.form_new_cliques(lambda_k=3.0, max_clique_size=8, min_papers_per_round=0, max_papers_per_round=99999)
print(json.dumps(fingerprint(pop)))
"""
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=tmp)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout.strip().splitlines()[-1])


class TestEquivalenceWithSubmittedCode(unittest.TestCase):
    def test_greedy_bit_identical(self):
        from sim_config import SimConfig
        from simulation import build_population, step_population
        for n, steps, seed in [(400, 200, 3), (800, 120, 4)]:
            cfg = SimConfig(n_agents=n, n_steps=steps, seed=seed)
            pop = build_population(cfg, 0.0)
            for _ in range(steps):
                step_population(pop, cfg, None)
            self.assertEqual(fingerprint(pop), run_original(n, steps, seed), f"n={n} seed={seed}")


class TestReachability(unittest.TestCase):
    def test_bfs_equals_networkx_version(self):
        import networkx as nx
        from network import Network
        random.seed(1); np.random.seed(1)
        N = Network(600); N.initialize_friendship_network(lambda_degree=1.5)
        g = N.friendship_graph
        for u, v in list(g.edges())[::5]:
            g.remove_edge(u, v)
        for node in list(g.nodes())[::3]:
            ref = {}
            for other, path in nx.single_source_shortest_path(g, node).items():
                if other == node:
                    continue
                s = 1.0
                for a, b in zip(path, path[1:]):
                    s *= g[a][b].get("weight", 1.0)
                if s > 0:
                    ref[other] = s
            self.assertEqual(list(N.get_reachable_agents(node).items()), list(ref.items()))
            self.assertEqual(list(N.get_reachable_agents_prefix(node, 50).items()), list(ref.items())[:50])


class TestPolicies(unittest.TestCase):
    def test_greedy_policy_equals_greedy_agents(self):
        from sim_config import SimConfig
        from simulation import build_population, step_population
        from policies import GreedyPolicy
        fps = []
        for pol in (None, GreedyPolicy()):
            cfg = SimConfig(n_agents=500, n_steps=200, seed=7)
            pop = build_population(cfg, 0.5)
            for _ in range(200):
                step_population(pop, cfg, pol)
            fps.append(fingerprint(pop))
        self.assertEqual(fps[0], fps[1])

    def test_always_withdraw_never_destroys(self):
        from sim_config import SimConfig
        from simulation import run_simulation
        from policies import AlwaysWithdrawPolicy, NeverRaisePolicy
        r = run_simulation(SimConfig(n_agents=500, n_steps=200, seed=8), 1.0, policy=AlwaysWithdrawPolicy())
        self.assertEqual(r["summary"]["papers_terminated"], 0)
        self.assertGreater(r["summary"]["ultimatums_withdrawn"], 0)
        r = run_simulation(SimConfig(n_agents=500, n_steps=200, seed=8), 1.0, policy=NeverRaisePolicy())
        self.assertEqual(r["summary"]["ultimatums"], 0)


class TestTransitionTracker(unittest.TestCase):
    def test_semi_markov_transitions(self):
        from drl_v2 import TrainConfig, TransitionTracker
        t = TrainConfig(gamma_week=0.5, reward_scale=1.0)
        tr = TransitionTracker(t)
        tr.on_decision(1, "s0", "raise", 1, t=10)
        tr.reward(1, 8.0, t=12)                 # 8 * 0.5^2 = 2
        tr.reward(2, 100.0, t=12)               # agent 2 has no open decision: ignored
        tr.on_decision(1, "s1", "pull", 0, t=13)
        tr.reward(1, -4.0, t=14)                # -4 * 0.5 = -2
        tr.close_all(t=20)
        out = tr.pop_ready()
        self.assertEqual(out[0], ("s0", "raise", 1, 2.0, "s1", "pull", 3, False))
        self.assertEqual(out[1], ("s1", "pull", 0, -2.0, "s1", "pull", 7, True))


class TestTraining(unittest.TestCase):
    def test_all_heads_are_trained(self):
        import torch
        from sim_config import SimConfig
        from drl_v2 import TrainConfig, train
        out = tempfile.mkdtemp()
        t = TrainConfig(episodes=4, seed=1, target_fraction=0.5, target_episode=2, conversion_every=1,
                        start_all_greedy=False, epsilon_decay=0.6, checkpoint_every=1)
        train(SimConfig(n_agents=300, n_steps=250), t, out, log=lambda m: None)
        a = torch.load(os.path.join(out, "checkpoints", "checkpoint_episode_0001.pt"), weights_only=False)
        b = torch.load(os.path.join(out, "checkpoints", "checkpoint_episode_0004.pt"), weights_only=False)
        for head in ("raise_head", "agree_head", "pull_head"):
            self.assertFalse(torch.equal(a["model_state_dict"][f"{head}.weight"],
                                         b["model_state_dict"][f"{head}.weight"]), head)


if __name__ == "__main__":
    unittest.main()
