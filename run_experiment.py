"""
Run ONE evaluation simulation and write its result as JSON (one code path for every experiment).

Examples
    python run_experiment.py --fraction 0.5 --policy drl --checkpoint runs/train_s1/checkpoints/checkpoint_episode_0500.pt \
                             --seed 3 --out results/main/drl_050_s3.json
    python run_experiment.py --fraction 1.0 --policy always_withdraw --seed 3 --set n_agents=1000 --out ...
    python run_experiment.py --config configs/base.json --set spillover=false --fraction 0 --policy greedy --out ...

--policy: greedy | always_withdraw | never_raise | drl   (drl requires --checkpoint)
--set key=value overrides SimConfig fields (bools: true/false; tuples: comma separated).
"""
import argparse
import gzip
import json
import os
import sys


def parse_value(v: str):
    lv = v.lower()
    if lv in ("true", "false"):
        return lv == "true"
    if "," in v:
        return [parse_value(x) for x in v.split(",")]
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def _json_default(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def make_policy(name: str, checkpoint: str = None):
    if name == "drl":
        from drl_v2 import DRLPolicy
        if not checkpoint:
            raise SystemExit("--policy drl requires --checkpoint")
        return DRLPolicy.from_checkpoint(checkpoint)
    from policies import HEURISTICS
    if name not in HEURISTICS:
        raise SystemExit(f"unknown policy {name}")
    return HEURISTICS[name]()


def run_job(job: dict) -> dict:
    """job: {config: {...}, fraction, policy, checkpoint, seed, out, snapshot_every, detailed}"""
    import torch
    torch.set_num_threads(1)
    from sim_config import SimConfig
    from simulation import run_simulation

    cfg = SimConfig.from_dict({**job.get("config", {}), "seed": job["seed"]})
    policy = make_policy(job.get("policy", "greedy"), job.get("checkpoint"))
    with torch.no_grad():
        res = run_simulation(cfg, job["fraction"], policy=policy if job["fraction"] > 0 else None,
                             snapshot_every=job.get("snapshot_every", 0), detailed=job.get("detailed", True),
                             record_history=job.get("record_history", False))
    res["job"] = {k: v for k, v in job.items() if k != "config"}
    if hasattr(policy, "decision_counts"):
        res["decision_counts"] = {f"{h}_{a}": c for (h, a), c in policy.decision_counts.items()}
    out = job["out"]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    opener = gzip.open if out.endswith(".gz") else open
    with opener(tmp, "wt") as f:
        json.dump(res, f, default=_json_default)
    os.replace(tmp, out)
    return res["summary"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="SimConfig JSON file (defaults: SimConfig())")
    ap.add_argument("--set", action="append", default=[], help="override key=value")
    ap.add_argument("--fraction", type=float, required=True, help="share of strategic agents")
    ap.add_argument("--policy", default="greedy")
    ap.add_argument("--checkpoint")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--snapshot-every", type=int, default=0)
    ap.add_argument("--no-detail", action="store_true", help="omit the per-paper list")
    ap.add_argument("--out", required=True, help=".json or .json.gz")
    a = ap.parse_args(argv)

    config = {}
    if a.config:
        with open(a.config) as f:
            config = json.load(f)
    for kv in a.set:
        k, v = kv.split("=", 1)
        config[k] = parse_value(v)
    job = {"config": config, "fraction": a.fraction, "policy": a.policy, "checkpoint": a.checkpoint,
           "seed": a.seed, "out": a.out, "snapshot_every": a.snapshot_every, "detailed": not a.no_detail}
    print(json.dumps(run_job(job)))


if __name__ == "__main__":
    main()
