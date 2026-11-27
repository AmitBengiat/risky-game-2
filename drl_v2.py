"""
Corrected DRL policy and training (revision; R1#4-#6, R2#9-#11), following the Appendix of the manuscript
and the response letter.

Fixes relative to the submitted implementation (agent_drl.DRLIntegrator + train_drl.py):
  * every decision of all three heads (raise / agree / pull) is stored, including "do not raise";
    previously only raised ultimatums were stored, with a hard-coded action, so the agree and pull
    heads were never trained and Q(raise=0) was never fitted;
  * rewards are the realized outcomes, credited when they become known: publication utility
    u0*u1(j) when a paper is completed, the destruction penalty -lambda_destr*share*u0 for the author
    whose insistence destroyed the paper, and the withdrawal penalty -delta_withdraw*u0*u1(j) for an
    author who withdraws after a rejection; previously the reward was the utility change at the
    decision step (almost always 0) plus hand-crafted shaping terms, which are removed;
  * semi-Markov Double DQN: a transition runs from one decision of an agent to that agent's next
    decision. Its reward is the agent's rewards realized in between, each discounted by
    gamma_week ** (weeks since the decision), and the target bootstraps with
    gamma_week ** (weeks until the next decision) * Q_target(next state), so the consequences of a
    decision for later collaborations enter through the learned value of the next state;
  * gamma_week = (1 + rho)^-1 per week (single discount, R1#5);
  * minibatch updates are vectorized per head; the network is in eval mode when acting, so dropout
    is not applied at decision time (it was active in the submitted evaluation).
"""
import json
import math
import os
import random
import time
from collections import deque, defaultdict
from dataclasses import dataclass, asdict, fields
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from agent_drl import MultiHeadDQN, StateExtractor
from sim_config import SimConfig, set_global_seed

HEADS = ("raise", "agree", "pull")


@dataclass
class TrainConfig:
    episodes: int = 500
    seed: int = 0                          # training seed (episode e uses seed*100000 + e)
    target_fraction: float = 0.8           # strategic share reached at `target_episode` (Appendix)
    target_episode: int = 400
    conversion_every: int = 10             # convert k greedy agents every this many episodes
    start_all_greedy: bool = True
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.9825          # per episode
    learning_rate: float = 1e-4
    batch_size: int = 32
    buffer_size: int = 100000
    train_every: int = 4                   # gradient step every k stored transitions
    target_update_steps: int = 1000        # copy the online network to the target network every k simulation weeks
    gamma_week: float = 1 / 1.001          # (1 + rho)^-1 per week, rho = 0.001
    lambda_destr: float = 1.0              # destruction penalty factor (ablation: 0, 0.5, 1, 2)
    delta_withdraw: float = 0.05           # withdrawal penalty, as a share of the paper's value to the author
    reward_scale: float = 0.01             # u0/100 normalization (Table 1)
    checkpoint_every: int = 10

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"Unknown TrainConfig keys: {sorted(bad)}")
        return cls(**d)


def _to_tensors(states):
    p = torch.as_tensor(np.stack([s[0] for s in states]))
    a = torch.as_tensor(np.stack([s[1] for s in states]))
    n = torch.as_tensor(np.stack([s[2] for s in states]))
    return p, a, n


class DRLPolicy:
    """Multi-head DQN policy. In training mode: epsilon-greedy, and every decision is reported to `tracker`."""
    name = "drl"

    def __init__(self, model: Optional[MultiHeadDQN] = None, training: bool = False, epsilon: float = 0.0):
        self.model = model if model is not None else MultiHeadDQN()
        self.training = training
        self.epsilon = epsilon
        self.tracker = None
        self.decision_counts = defaultdict(int)

    @classmethod
    def from_checkpoint(cls, path: str) -> "DRLPolicy":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = MultiHeadDQN()
        m.load_state_dict(ck["model_state_dict"])
        return cls(m, training=False, epsilon=0.0)

    def state(self, agent, paper, population, **kw):
        author_list = kw.get("author_list", paper.get_author_list())
        return (StateExtractor.extract_paper_features(agent, paper, author_list, population,
                                                      kw.get("desired_position")),
                StateExtractor.extract_agent_features(agent, population),
                StateExtractor.extract_network_features(agent, population, paper=paper))

    def select_action(self, agent, paper, population, decision_type, **kw):
        s = self.state(agent, paper, population, **kw)
        if self.training and random.random() < self.epsilon:
            action = random.randint(0, 1)
        else:
            self.model.eval()
            with torch.no_grad():
                q = self.model(torch.as_tensor(s[0]).unsqueeze(0), torch.as_tensor(s[1]).unsqueeze(0),
                               torch.as_tensor(s[2]).unsqueeze(0), decision_type)
            action = int(q.argmax().item())
        self.decision_counts[(decision_type, action)] += 1
        if self.tracker is not None:
            self.tracker.on_decision(agent.get_id(), s, decision_type, action, population.current_step)
        return action


class TransitionTracker:
    """
    Per strategic agent, keeps the open transition (state, head, action, t, accumulated discounted reward).
    A new decision closes the previous one with next_state = the new state and dt = weeks in between.
    """

    def __init__(self, tcfg: TrainConfig):
        self.t = tcfg
        self.open: Dict[int, dict] = {}
        self.ready: List[tuple] = []

    def on_decision(self, aid, state, head, action, t):
        prev = self.open.get(aid)
        if prev is not None:
            self.ready.append((prev["s"], prev["head"], prev["a"], prev["r"], state, head, t - prev["t"], False))
        self.open[aid] = {"s": state, "head": head, "a": action, "t": t, "r": 0.0}

    def reward(self, aid, value, t):
        """A reward realized for agent `aid` at week t (in utility units)."""
        o = self.open.get(aid)
        if o is not None and value != 0.0:
            o["r"] += self.t.reward_scale * value * self.t.gamma_week ** (t - o["t"])

    def close_all(self, t):
        for o in self.open.values():
            self.ready.append((o["s"], o["head"], o["a"], o["r"], o["s"], o["head"], t - o["t"], True))
        self.open.clear()

    def pop_ready(self):
        out, self.ready = self.ready, []
        return out


def credit_step_rewards(pop, res, tracker: TransitionTracker, tcfg: TrainConfig):
    """Translate this week's paper outcomes into rewards for strategic agents."""
    t = pop.current_step                      # outcomes of the week that has just been simulated
    n_comp = sum(1 for r in res.values() if r.get("status") == "completed")
    n_term = sum(1 for r in res.values() if r.get("status") == "terminated")
    completed = pop.completed_papers[len(pop.completed_papers) - n_comp:] if n_comp else []
    terminated = pop.terminated_papers[len(pop.terminated_papers) - n_term:] if n_term else []
    for p in completed:
        for aid, info in p.get_final_results()["utilities"].items():
            if aid in tracker.open:
                tracker.reward(aid, info["utility"], t)
    for p in terminated:
        last = p.ultimatum_history[-1] if p.ultimatum_history else {}
        aid = last.get("terminating_agent")
        if aid in tracker.open and tcfg.lambda_destr:
            total = sum(p.contributions.values()) + sum(p.chicken_contributions.values())
            own = p.contributions.get(aid, 0.0) + p.chicken_contributions.get(aid, 0.0)
            share = own / total if total > 0 else 0.0
            tracker.reward(aid, -tcfg.lambda_destr * share * p.author_utilities[aid]["finish"], t)
    if tcfg.delta_withdraw:
        for pid, r in res.items():
            u = r.get("ultimatum")
            if u and u.get("outcome") == "withdrawn" and u["agent_id"] in tracker.open:
                p = pop.active_papers.get(pid)
                if p is None:
                    continue
                util = p.author_utilities[u["agent_id"]]
                value = util["finish"] * util["positions"][u["current_position"]]
                tracker.reward(u["agent_id"], -tcfg.delta_withdraw * value, t)


class Learner:
    def __init__(self, model: MultiHeadDQN, tcfg: TrainConfig):
        self.model = model
        self.target = MultiHeadDQN()
        self.target.load_state_dict(model.state_dict())
        self.target.eval()
        self.t = tcfg
        self.opt = torch.optim.Adam(model.parameters(), lr=tcfg.learning_rate)
        self.buffer = deque(maxlen=tcfg.buffer_size)
        self.since_update = 0
        self.updates = 0
        self.losses = []

    def add(self, transitions: List[tuple]):
        for tr in transitions:
            self.buffer.append(tr)
            self.since_update += 1
            if self.since_update >= self.t.train_every and len(self.buffer) >= self.t.batch_size:
                self.since_update = 0
                self.step()

    def sync_target(self):
        self.target.load_state_dict(self.model.state_dict())

    def step(self):
        batch = random.sample(self.buffer, self.t.batch_size)
        # Double-DQN bootstrap values, computed per head of the NEXT decision
        boot = torch.zeros(len(batch))
        idx_by_next = defaultdict(list)
        for i, b in enumerate(batch):
            if not b[7]:
                idx_by_next[b[5]].append(i)
        with torch.no_grad():
            self.model.eval()
            for head, idx in idx_by_next.items():
                p, a, n = _to_tensors([batch[i][4] for i in idx])
                best = self.model(p, a, n, head).argmax(1, keepdim=True)
                qn = self.target(p, a, n, head).gather(1, best).squeeze(1)
                disc = torch.as_tensor([self.t.gamma_week ** batch[i][6] for i in idx], dtype=torch.float32)
                boot[idx] = disc * qn
        self.model.train()
        loss_terms = []
        for head in HEADS:
            idx = [i for i, b in enumerate(batch) if b[1] == head]
            if not idx:
                continue
            p, a, n = _to_tensors([batch[i][0] for i in idx])
            q = self.model(p, a, n, head).gather(1, torch.as_tensor([batch[i][2] for i in idx]).unsqueeze(1)).squeeze(1)
            y = torch.as_tensor([batch[i][3] for i in idx], dtype=torch.float32) + boot[idx]
            loss_terms.append(F.mse_loss(q, y))
        loss = torch.stack(loss_terms).sum()      # sum of per-head mean losses (as in the submitted code)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.updates += 1
        self.losses.append(float(loss.item()))


def strategic_count(tcfg: TrainConfig, n_agents: int, episode: int) -> int:
    target = int(round(tcfg.target_fraction * n_agents))
    n_conv = max(1, tcfg.target_episode // tcfg.conversion_every)
    k = math.ceil(target / n_conv)
    steps_done = episode // tcfg.conversion_every + (0 if tcfg.start_all_greedy else 1)
    return min(target, steps_done * k)


def train(sim_cfg: SimConfig, tcfg: TrainConfig, out_dir: str, resume: Optional[str] = None,
          log=print) -> str:
    """Train a DRLPolicy; writes config, per-episode metrics and checkpoints to out_dir."""
    from simulation import build_population, step_population

    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"sim": sim_cfg.to_dict(), "train": tcfg.to_dict()}, f, indent=1)

    set_global_seed(tcfg.seed)
    model = MultiHeadDQN()
    policy = DRLPolicy(model, training=True, epsilon=tcfg.epsilon_start)
    learner = Learner(model, tcfg)
    start_ep = 0
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        learner.target.load_state_dict(ck.get("target_state_dict", ck["model_state_dict"]))
        learner.opt.load_state_dict(ck["optimizer_state_dict"])
        policy.epsilon = ck["epsilon"]
        start_ep = ck["episode"]

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    sim_steps = 0
    for ep in range(start_ep, tcfg.episodes):
        t0 = time.time()
        n_strat = strategic_count(tcfg, sim_cfg.n_agents, ep)
        cfg_ep = sim_cfg.replace(seed=tcfg.seed * 100000 + ep)
        pop = build_population(cfg_ep, n_strat / sim_cfg.n_agents)
        tracker = TransitionTracker(tcfg)
        policy.tracker = tracker
        policy.decision_counts.clear()
        n_completed = n_terminated = n_tr = 0
        for _ in range(sim_cfg.n_steps):
            res = step_population(pop, cfg_ep, policy if n_strat > 0 else None)
            n_completed += sum(1 for r in res.values() if r.get("status") == "completed")
            n_terminated += sum(1 for r in res.values() if r.get("status") == "terminated")
            credit_step_rewards(pop, res, tracker, tcfg)
            trs = tracker.pop_ready()
            n_tr += len(trs)
            learner.add(trs)
            sim_steps += 1
            if sim_steps % tcfg.target_update_steps == 0:
                learner.sync_target()
        tracker.close_all(pop.current_step)       # end of career: no bootstrap after the horizon
        trs = tracker.pop_ready()
        n_tr += len(trs)
        learner.add(trs)
        policy.tracker = None

        so = defaultdict(int)
        for p in pop.completed_papers + pop.terminated_papers + list(pop.active_papers.values()):
            for u in p.ultimatum_history:
                if getattr(pop.get_by_id(u["agent_id"]), "is_strategic", False):
                    so[u["outcome"]] += 1
        utils = [a.total_utility for a in pop.agents]
        row = {"episode": ep + 1, "n_strategic": n_strat, "epsilon": policy.epsilon,
               "completed": n_completed, "terminated": n_terminated,
               "completion_rate": n_completed / max(1, n_completed + n_terminated),
               "mean_utility": float(np.mean(utils)), "strategic_ultimatums": dict(so),
               "decisions": {f"{h}_{a}": c for (h, a), c in policy.decision_counts.items()},
               "transitions": n_tr, "buffer": len(learner.buffer), "updates": learner.updates,
               "mean_loss": float(np.mean(learner.losses[-500:])) if learner.losses else None,
               "sec": time.time() - t0}
        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"ep {ep + 1}/{tcfg.episodes} strat={n_strat} eps={policy.epsilon:.3f} "
            f"done={n_completed}/{n_terminated} tr={n_tr} upd={learner.updates} {row['sec']:.0f}s")

        policy.epsilon = max(tcfg.epsilon_end, policy.epsilon * tcfg.epsilon_decay)
        if (ep + 1) % tcfg.checkpoint_every == 0 or ep + 1 == tcfg.episodes:
            torch.save({"model_state_dict": model.state_dict(), "target_state_dict": learner.target.state_dict(),
                        "optimizer_state_dict": learner.opt.state_dict(),
                        "epsilon": policy.epsilon, "episode": ep + 1,
                        "sim_config": sim_cfg.to_dict(), "train_config": tcfg.to_dict()},
                       os.path.join(out_dir, "checkpoints", f"checkpoint_episode_{ep + 1:04d}.pt"))
    return out_dir
