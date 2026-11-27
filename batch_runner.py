"""
Run many jobs in parallel (one process per job, torch limited to 1 thread each).

    python batch_runner.py jobs.jsonl --workers 20

jobs.jsonl: one JSON object per line, in the format of run_experiment.run_job, e.g.
    {"config": {"n_agents": 10000}, "fraction": 0.5, "policy": "drl", "checkpoint": "...",
     "seed": 3, "out": "results/main/drl_050_s03.json.gz"}
or a training job:
    {"train": true, "sim": {...SimConfig...}, "train_cfg": {...TrainConfig...}, "out_dir": "runs/train_s1"}

Jobs whose output already exists are skipped, so an interrupted batch can simply be restarted.
A log line per finished job is appended to <jobs>.log.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback


def _worker(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    try:
        if job.get("train"):
            from sim_config import SimConfig
            from drl_v2 import TrainConfig, train
            import torch
            torch.set_num_threads(1)
            log_path = os.path.join(job["out_dir"], "train.log")
            os.makedirs(job["out_dir"], exist_ok=True)

            def log(msg):
                with open(log_path, "a") as f:
                    f.write(msg + "\n")
            resume = job.get("resume")
            train(SimConfig.from_dict(job.get("sim", {})), TrainConfig.from_dict(job.get("train_cfg", {})),
                  job["out_dir"], resume=resume, log=log)
            with open(os.path.join(job["out_dir"], "DONE"), "w") as f:
                f.write("ok")
            return job.get("out_dir"), "ok", time.time() - t0
        from run_experiment import run_job
        run_job(job)
        return job["out"], "ok", time.time() - t0
    except Exception:
        return job.get("out", job.get("out_dir")), "ERROR\n" + traceback.format_exc(), time.time() - t0


def _done(job):
    if job.get("train"):
        return os.path.exists(os.path.join(job["out_dir"], "DONE"))
    return os.path.exists(job["out"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2 - 2))
    a = ap.parse_args(argv)
    with open(a.jobs) as f:
        jobs = [json.loads(l) for l in f if l.strip()]
    todo = [j for j in jobs if not _done(j)]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, running {len(todo)} on {a.workers} workers",
          flush=True)
    log_path = a.jobs + ".log"
    ctx = mp.get_context("spawn")
    n_err = 0
    with ctx.Pool(a.workers, maxtasksperchild=1) as pool:
        for i, (out, status, sec) in enumerate(pool.imap_unordered(_worker, todo), 1):
            line = f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} {sec / 60:6.1f} min  {status.splitlines()[0]}  {out}"
            print(line, flush=True)
            with open(log_path, "a") as f:
                f.write(line + "\n")
                if status != "ok":
                    n_err += 1
                    f.write(status + "\n")
    print(f"finished; {n_err} errors (see {log_path})")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
