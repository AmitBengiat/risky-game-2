"""
Pooled histogram of initial degrees for Figure 10 (input of plot_fig10.py).

    python analysis_revision/initial_degree_hist.py --root runs --out runs/out/paper/initial_degree_hist.csv

Columns: degree,count_nomination,count_lognormal. Every degree from 0 to the maximum, zeros included.
Sources (n = 10,000, the 10 evaluation seeds 1001-1010):
  nomination construction       results/main/greedy_f000_s*.json.gz
  log-normal configuration model results/variants/lognormal_greedy_f000_s*.json.gz
"""
import argparse
import csv
import glob
import gzip
import json
import os
from collections import Counter


def degrees(pattern):
    c = Counter()
    files = sorted(glob.glob(pattern))
    for p in files:
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as fh:
            c.update(int(d) for d in json.load(fh)["initial_degrees"])
    return c, len(files)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="runs/out/paper/initial_degree_hist.csv")
    a = ap.parse_args(argv)
    R = os.path.join(a.root, "results")
    nom, k1 = degrees(os.path.join(R, "main", "greedy_f000_s*.json*"))
    ln, k2 = degrees(os.path.join(R, "variants", "lognormal_greedy_f000_s*.json*"))
    top = max(max(nom), max(ln))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["degree", "count_nomination", "count_lognormal"])
        for d in range(top + 1):
            w.writerow([d, nom.get(d, 0), ln.get(d, 0)])
    print(f"wrote {a.out}: nomination {k1} runs, {sum(nom.values())} researchers; "
          f"log-normal {k2} runs, {sum(ln.values())} researchers; degrees 0..{top}")


if __name__ == "__main__":
    main()
