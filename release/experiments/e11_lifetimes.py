"""E11 (part 1): lifetime of the consecutive chain C for every (sample, k) of the main sweep.

The main sweep (e5_sweep.py) stores whether each graph recovers C, but not how long C survives.
This script regenerates every main-sweep sample from its seed (same generator as e5_sweep.py:
numpy default_rng([2026, n, seed]), sorted uniform arc fractions, shared across the four shapes)
and, for every connected k of every valid sample, records

  bC, dC, lC = dC - bC          (chain C appears at bC and first bounds at dC; lC = 0 if k does not recover)
  diam                          diam(D_k)
  sup_u, sup_n                  the earliest birth among the H1 bars [u, v) with u <= bC and v = dC,
                                and how many bars die at dC (checks the lemma "a surviving chain
                                implies a long bar": if lC > 0 such a bar must exist)
  maxpers                       the longest H1 bar of D_k

and cross-checks recovery and the reference lifetime against the saved E5 records.

Output: ../results/e11/k_lifetimes.csv, ../results/e11/e11_lifetimes_log.json
Run time: about 25 minutes on 12 cores (n = 80 dominates).
"""
import csv, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", ".deps")]
from p2core import REL_TOL, b_C, chords, curve_points, d_C, dgm1, intrinsic, knn_order, orknn_metric, recovers  # noqa: E402

RES = os.path.join(HERE, "..", "results")
OUT = os.environ.get("E11_OUT", os.path.join(RES, "e11"))
AS = [0.0, 0.6, 0.8, 0.9]
NS = [10, 20, 40, 80]
SEEDS = range(int(os.environ.get("E5_SEEDS", 200)))


def task(args):
    n, seed = args
    f = np.sort(np.random.default_rng([2026, n, seed]).random(n))  # identical to e5_sweep.py
    rows, refs = [], []
    for a in AS:
        X, L = curve_points(a, f)
        C = chords(X)
        Ds = intrinsic(f, L)
        tol = REL_TOL * Ds.max()
        ref_rec = recovers(Ds, tol)
        refs.append({"n": n, "seed": seed, "a": a, "ref_recovers": int(ref_rec),
                     "Lstar": (d_C(Ds, tol) - b_C(Ds)) if ref_rec else 0.0})
        if not ref_rec:
            continue  # invalid sample: excluded from every analysis
        order = knn_order(C)
        for k in range(1, n):
            D = orknn_metric(C, order, k)
            if D is None:
                continue
            b = b_C(D)
            rec = recovers(D, tol)
            d = d_C(D, tol) if rec else b
            bars = dgm1(D, tol)
            at_d = bars[np.abs(bars[:, 1] - d) <= tol] if rec else bars[:0]
            sup = at_d[at_d[:, 0] <= b + tol]
            rows.append({"n": n, "seed": seed, "a": a, "k": k, "recovers": int(rec),
                         "bC": b, "dC": d, "lC": d - b, "diam": float(D.max()),
                         "sup_n": len(at_d), "sup_ok": int(len(sup) > 0) if rec else -1,
                         "sup_u": float(sup[:, 0].min()) if len(sup) else float("nan"),
                         "maxpers": float((bars[:, 1] - bars[:, 0]).max()) if len(bars) else 0.0})
    return rows, refs


def main():
    os.makedirs(OUT, exist_ok=True)
    tasks = [(n, s) for n in sorted(NS, reverse=True) for s in SEEDS]
    t0 = time.time()
    rows, refs = [], []
    with Pool(int(os.environ.get("E11_PROCS", os.cpu_count() or 1))) as pool:
        for r, q in pool.imap_unordered(task, tasks, chunksize=1):
            rows += r
            refs += q
    rows.sort(key=lambda r: (r["n"], r["seed"], r["a"], r["k"]))
    with open(os.path.join(OUT, "k_lifetimes.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # cross-checks against the saved main sweep
    K = pd.DataFrame(rows)
    old = pd.read_csv(os.path.join(RES, "e5", "k_records.csv"))
    m = K.merge(old[["n", "seed", "a", "k", "recovers"]], on=["n", "seed", "a", "k"], how="outer",
                suffixes=("", "_e5"), indicator=True)
    cl = pd.read_csv(os.path.join(RES, "e5", "clouds.csv"))
    Q = pd.DataFrame(refs).merge(cl[["n", "seed", "a", "ref_recovers", "Lstar"]], on=["n", "seed", "a"],
                                 suffixes=("", "_e5"))
    old_valid = old.merge(cl[cl.ref_recovers == 1][["n", "seed", "a"]], on=["n", "seed", "a"])
    log = {
        "seconds": round(time.time() - t0),
        "records": int(len(K)),
        "e5_valid_records": int(len(old_valid)),
        "records_missing_in_e5": int((m._merge == "left_only").sum()),
        "valid_e5_records_missing_here": int(len(old_valid) - (m._merge == "both").sum()),
        "recovery_disagreements": int((m[m._merge == "both"].recovers != m[m._merge == "both"].recovers_e5).sum()),
        "ref_recovery_disagreements": int((Q.ref_recovers != Q.ref_recovers_e5).sum()),
        "max_Lstar_abs_diff": float((Q.Lstar - Q.Lstar_e5).abs().max()),
        "lemma_recovering_pairs": int((K.recovers == 1).sum()),
        "lemma_violations": int(((K.recovers == 1) & (K.sup_ok != 1)).sum()),
    }
    json.dump(log, open(os.path.join(OUT, "e11_lifetimes_log.json"), "w"), indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
