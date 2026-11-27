"""
Corrected DRL policy and training (revision; R1#4-#6, R2#9-#11).

Fixes relative to the submitted implementation (agent_drl.DRLIntegrator + train_drl.py):
  * every decision of all three heads (raise / agree / pull) is stored, including "do not raise";
    previously only raised ultimatums were stored, with a hard-coded action, so the agree and
    pull heads were never trained and Q(raise=0) was never fitted;
  * deferred credit assignment: publication utility is realized only when a paper ends, often
    many weeks after the decision, so each decision is rewarded when the outcome of its paper is
    known (and optionally over a further window of W weeks, to credit reputational effects on
    later collaborations); previously the reward was the utility change at the decision step
    (almost always 0) plus hand-crafted shaping terms;
  * no shaping terms; the only reward components are publication utility and the destruction
    penalty lambda_destr * contribution for the author who insisted (both scaled by reward_scale);
  * discounting per week with gamma_week ** (weeks between decision and reward);
  * targets are the realized discounted returns (Monte-Carlo targets for Q(s, a)); each decision is
    a terminal transition, so no bootstrapping / target network is needed;
  * minibatch updates are vectorized per head; the network is put in eval mode for acting, so
    dropout is not applied at decision time (it was active in the submitted evaluation).

The state features (StateExtractor) and the multi-head architecture (MultiHeadDQN) are unchanged
apart from the feature bug fixes in agent_drl.py.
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
    target_fraction: float = 0.8           # strategic share reached at `target_episode`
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
    gamma_week: float = 0.99906            # weekly discount; (1.05)**(-1/52) = 5% per year  [decision #2]
    credit_mode: str = "paper"             # "paper" | "horizon"                              [decision #3]
    credit_window: int = 0                 # W weeks after the paper ends (credit_mode="horizon")
    lambda_destr: float = 1.0              # destruction penalty factor (ablation: 0, 0.5, 1, 2)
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
    """Multi-head DQN policy. training=True: epsilon-greedy and records decisions for credit assignment."""
    name = "drl"

    def __init__(self, model: Optional[MultiHeadDQN] = None, training: bool = False, epsilon: float = 0.0):
        self.model = model if model is not None else MultiHeadDQN()
        self.training = training
        self.epsilon = epsilon
        self.pending: Dict[int, List[dict]] = defaultdict(list)   # paper_id -> decisions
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
        if self.training:
            self.pending[paper.paper_id].append({
                "agent_id": agent.get_id(), "head": decision_type, "action": action, "state": s,
                "t": population.current_step})
        return action


class CreditAssigner:
    """
    Turns pending decisions into (state, head, action, return) transitions once their paper has ended
    (credit_mode="paper") or once the window after the end has elapsed (credit_mode="horizon").
    """

    def __init__(self, tcfg: TrainConfig):
        self.t = tcfg
        self.gains: Dict[int, List] = defaultdict(list)       # agent_id -> [(step, utility gain)]
        self.last_util: Dict[int, float] = {}
        self.waiting: List[dict] = []                         # horizon mode: decisions awaiting the window

    def track(self, pop):
        """Record per-agent utility gains of strategic agents at the current step (horizon mode)."""
        if self.t.credit_mode != "horizon":
            return
        for a in pop.agents:
            if getattr(a, "is_strategic", False):
                u = getattr(a, "total_utility_undiscounted", 0.0)
                prev = self.last_util.get(a.get_id(), 0.0)
                if u != prev:
                    self.gains[a.get_id()].append((pop.current_step, u - prev))
                    self.last_util[a.get_id()] = u

    def _paper_terms(self, d, paper, t_end):
        g = self.t.gamma_week
        aid = d["agent_id"]
        r = 0.0
        if paper.is_completed:
            util = paper.get_final_results()["utilities"].get(aid, {}).get("utility", 0.0)
            if self.t.credit_mode == "paper":
                r += util * g ** (t_end - d["t"])
        elif paper.is_terminated:
            last = paper.ultimatum_history[-1] if paper.ultimatum_history else {}
            if last.get("terminating_agent") == aid and d["head"] in ("raise", "pull"):
                contrib = paper.contributions.get(aid, 0.0) + paper.chicken_contributions.get(aid, 0.0)
                r -= self.t.lambda_destr * contrib * g ** (t_end - d["t"])
        return r

    def on_papers_finished(self, policy: DRLPolicy, finished: List, t_now: int) -> List[tuple]:
        out = []
        for paper in finished:
            for d in policy.pending.pop(paper.paper_id, []):
                r = self._paper_terms(d, paper, t_now)
                if self.t.credit_mode == "horizon":
                    d["r_paper"] = r
                    d["t_due"] = t_now + self.t.credit_window
                    self.waiting.append(d)
                else:
                    out.append((d["state"], d["head"], d["action"], r * self.t.reward_scale))
        return out

    def flush_due(self, t_now: int, force: bool = False) -> List[tuple]:
        """Horizon mode: finalize decisions whose window has elapsed (all of them if force)."""
        if self.t.credit_mode != "horizon":
            return []
        g = self.t.gamma_week
        out, keep = [], []
        for d in self.waiting:
            if force or d["t_due"] <= t_now:
                horizon_end = min(d["t_due"], t_now)
                ret = sum(gain * g ** (s - d["t"]) for s, gain in self.gains[d["agent_id"]]
                          if d["t"] < s <= horizon_end)
                out.append((d["state"], d["head"], d["action"], (ret + d["r_paper"]) * self.t.reward_scale))
            else:
                keep.append(d)
        self.waiting = keep
        return out


class Learner:
    def __init__(self, model: MultiHeadDQN, tcfg: TrainConfig):
        self.model = model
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

    def step(self):
        batch = random.sample(self.buffer, self.t.batch_size)
        self.model.train()
        loss_terms = []
        for head in HEADS:
            items = [b for b in batch if b[1] == head]
            if not items:
                continue
            p, a, n = _to_tensors([b[0] for b in items])
            q = self.model(p, a, n, head)
            acts = torch.as_tensor([b[2] for b in items]).unsqueeze(1)
            target = torch.as_tensor([b[3] for b in items], dtype=torch.float32)
            loss_terms.append(F.mse_loss(q.gather(1, acts).squeeze(1), target))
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
        learner.opt.load_state_dict(ck["optimizer_state_dict"])
        policy.epsilon = ck["epsilon"]
        start_ep = ck["episode"]

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    for ep in range(start_ep, tcfg.episodes):
        t0 = time.time()
        n_strat = strategic_count(tcfg, sim_cfg.n_agents, ep)
        cfg_ep = sim_cfg.replace(seed=tcfg.seed * 100000 + ep)
        pop = build_population(cfg_ep, n_strat / sim_cfg.n_agents)
        policy.pending.clear(); policy.decision_counts.clear()
        credit = CreditAssigner(tcfg)
        n_completed = n_terminated = 0
        n_tr = 0
        for _ in range(sim_cfg.n_steps):
            res = step_population(pop, cfg_ep, policy if n_strat > 0 else None)
            finished = [pop.completed_papers[-i] for i in range(1, 1 + sum(
                1 for r in res.values() if r.get("status") == "completed"))]
            finished += [pop.terminated_papers[-i] for i in range(1, 1 + sum(
                1 for r in res.values() if r.get("status") == "terminated"))]
            n_completed += sum(1 for r in res.values() if r.get("status") == "completed")
            n_terminated += sum(1 for r in res.values() if r.get("status") == "terminated")
            credit.track(pop)
            trs = credit.on_papers_finished(policy, finished, pop.current_step)
            trs += credit.flush_due(pop.current_step)
            n_tr += len(trs)
            learner.add(trs)
        trs = credit.flush_due(pop.current_step, force=True)   # truncated windows at the horizon
        n_tr += len(trs)
        learner.add(trs)
        policy.pending.clear()                                  # papers still running at T: no outcome

        # strategic-initiator outcomes
        so = defaultdict(int)
        for p in pop.completed_papers + pop.terminated_papers + list(pop.active_papers.values()):
            for u in p.ultimatum_history:
                if getattr(pop.get_by_id(u["agent_id"]), "is_strategic", False):
                    so[u["outcome"]] += 1
        utils = [a.total_utility for a in pop.agents]
        row = {"episode": ep + 1, "n_strategic": n_strat, "epsilon": policy.epsilon,
               "completed": n_completed, "terminated": n_terminated,
               "completion_rate": n_completed / max(1, n_completed + n_terminated),
               "mean_utility": float(np.mean(utils)),
               "strategic_ultimatums": dict(so),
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
            torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": learner.opt.state_dict(),
                        "epsilon": policy.epsilon, "episode": ep + 1,
                        "sim_config": sim_cfg.to_dict(), "train_config": tcfg.to_dict()},
                       os.path.join(out_dir, "checkpoints", f"checkpoint_episode_{ep + 1:04d}.pt"))
    return out_dir
