"""
Train the corrected DRL policy (drl_v2).

    python train_cli.py --out runs/train_main_s1 --seed 1
    python train_cli.py --out runs/abl_lambda0_s1 --seed 1 --tset lambda_destr=0
    python train_cli.py --out runs/abl_nospill_s1 --seed 1 --set spillover=false
    python train_cli.py --out runs/x --resume runs/x/checkpoints/checkpoint_episode_0200.pt

--config / --set : SimConfig (environment); defaults n_agents=1000, n_steps=1565 (Appendix)
--tconfig / --tset: TrainConfig
"""
import argparse
import json

from run_experiment import parse_value


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--config"); ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--tconfig"); ap.add_argument("--tset", action="append", default=[])
    ap.add_argument("--resume")
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)
    from sim_config import SimConfig
    from drl_v2 import TrainConfig, train

    sim = {"n_agents": 1000, "n_steps": 1565}
    if a.config:
        sim.update(json.load(open(a.config)))
    for kv in a.set:
        k, v = kv.split("=", 1); sim[k] = parse_value(v)
    tr = {"seed": a.seed}
    if a.tconfig:
        tr.update(json.load(open(a.tconfig)))
    for kv in a.tset:
        k, v = kv.split("=", 1); tr[k] = parse_value(v)
    train(SimConfig.from_dict(sim), TrainConfig.from_dict(tr), a.out, resume=a.resume)


if __name__ == "__main__":
    main()
