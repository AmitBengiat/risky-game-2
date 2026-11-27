"""
Single source of truth for all model / experiment parameters.

Defaults reproduce the behaviour of the code used for the submitted manuscript
(commit 2a18fc8), so that a run with SimConfig() is bit-identical to the old code
under the same seed. Options added for the revision are switched off by default;
their values are set per experiment (see revision plan).
"""
from dataclasses import dataclass, field, asdict, fields
from typing import Tuple, Optional
import json
import random

import numpy as np


@dataclass
class SimConfig:
    # ---- population / horizon -------------------------------------------------
    n_agents: int = 10000
    n_steps: int = 1565                      # weeks (~30 years)
    seed: int = 0

    # ---- friendship network ---------------------------------------------------
    topology: str = "nomination"             # "nomination" (paper) | "lognormal_config" (R2#15)
    lambda_friendship: float = 3.0
    mu_weight: float = 0.5
    sigma_weight: float = 0.2
    lognormal_sigma: float = 0.8             # only for topology="lognormal_config"

    # ---- recruitment ----------------------------------------------------------
    exploration_mean: float = 0.05
    exploration_std: float = 0.02
    lambda_clique: float = 3.0
    max_clique_size: int = 8
    path_mode: str = "hop"                   # "hop" (fewest-hop chain, paper) | "maxprod" (R2#3)
    eps_cross: float = 0.0                   # prob. of recruiting across components (R1#10)

    # ---- papers ---------------------------------------------------------------
    duration_min: int = 8
    duration_max: int = 88
    utility_factor: float = 5.0              # u0 ~ U[10, 100] * utility_factor
    u_finish_min_base: float = 10.0
    u_finish_max_base: float = 100.0
    position_factor: float = 4.0             # u1(j) = (a - r*0.25) / (j + r'*0.2)
    position_max_initial_reduce: float = 0.25
    position_max_reduce_factor: float = 0.2
    credit_regime: str = "smooth"            # "smooth" (code) | "paper" ((1-eta)/(j+xi), Sec. 3.1) | "top2" (R1#11)
    eta_min: float = 0.5                     # "paper" regime: eta ~ U[eta_min, eta_max] per author and paper (Table 1)
    eta_max: float = 0.8
    xi: float = 0.1                          # "paper" regime: xi (Table 1)
    key_roles: Tuple[float, float, float] = (1.0, 0.8, 0.1)   # top2: first, second, others (x position_factor)
    het_top2_fraction: float = 0.0           # share of agents with "top2" preferences (R1#12)

    # ---- agents (greedy rule) -------------------------------------------------
    contribution_factor: float = 2.0
    contribution_mean_base: float = 8.0
    contribution_std_base: float = 3.0
    min_relative_gain: float = 0.05
    prob_consider: float = 0.01
    greedy_contrib: str = "raw"              # contribution used by the greedy accept/withdraw rules: "raw" | "share" (Eq. 2)

    # ---- reputation / friendship dynamics -------------------------------------
    delta_success: float = 0.1
    delta_withdraw: float = 0.05
    gamma: float = 0.2
    theta: float = 0.3
    alpha: float = 2.0
    epsilon: float = 0.01
    spillover: bool = True                   # False: no reputation spillover (ablation, R1#4)
    apply_withdraw_penalty: bool = False     # True: weaken ties after a withdrawn ultimatum (decision #4)
    phi_contrib: str = "raw"                 # "raw" (code) | "share" (normalized as Eq. 2) (decision #1)
    clip_phi: bool = False                   # clip phi to [0, 1] (decision #1)

    # ---- utility discounting --------------------------------------------------
    rho_per_step: float = 0.0                # 0 = no discount (code); e.g. 1.05**(1/52)-1 for 5%/year

    def to_dict(self):
        d = asdict(self)
        d["key_roles"] = list(self.key_roles)
        return d

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown SimConfig keys: {sorted(unknown)}")
        d = dict(d)
        if "key_roles" in d:
            d["key_roles"] = tuple(d["key_roles"])
        return cls(**d)

    @classmethod
    def load(cls, path: str) -> "SimConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def replace(self, **kw) -> "SimConfig":
        d = self.to_dict()
        d.update(kw)
        return SimConfig.from_dict(d)


def set_global_seed(seed: int):
    """Seed every RNG the simulation uses (python, numpy, torch if available)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def apply_config(cfg: SimConfig):
    """
    Push module-level constants that agent.py / population.py read at call time.
    Network-level parameters are set on the Network instance (see build_population).
    """
    import agent as _agent
    import population as _pop
    _agent.CONTRIBUTION_FACTOR = cfg.contribution_factor
    _agent.CONTRIBUTION_MEAN_BASE = cfg.contribution_mean_base
    _agent.CONTRIBUTION_STD_BASE = cfg.contribution_std_base
    _agent.MIN_RELATIVE_GAIN_FOR_ULTIMATUM = cfg.min_relative_gain
    _agent.PROB_CONSIDER_ULTIMATUM_PER_WEEK = cfg.prob_consider
    _agent.GREEDY_CONTRIB_MODE = cfg.greedy_contrib
    _pop.UTILITY_FACTOR = cfg.utility_factor
    _pop.UTILITY_FINISH_MIN_BASE = cfg.u_finish_min_base
    _pop.UTILITY_FINISH_MAX_BASE = cfg.u_finish_max_base
    _pop.POSITION_UTILITY_FACTOR = cfg.position_factor
    _pop.POSITION_MAX_INITIAL_REDUCE = cfg.position_max_initial_reduce
    _pop.POSITION_MAX_REDUCE_FACTOR = cfg.position_max_reduce_factor
