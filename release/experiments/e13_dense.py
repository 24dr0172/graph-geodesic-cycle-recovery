"""E13: the main-sweep design at a denser sample size, n = 200, on the three peanut curves.

Same construction as E5 (e5_sweep.py): sorted uniform arc fractions from default_rng([2026, n, seed]), symmetric
kNN graphs for every connected k, GUDHI float64 diagrams, ties up to 1e-9 diam(D*) (original units) or 1e-9
(normalised). Besides the two losses of the paper it scores every graph by the mean absolute error (MAE) and the
mean squared error (MSE) of the distances over all pairs i < j, in both conventions.
Differences from E5, for speed only: one diagram per graph (the normalised diagram is the original one divided by
diam(D_k)), and the reference diagram is read off GUDHI (by Lemma "The reference diagram is one bar" it is the
single bar [b*, d*) when L* > 0; this is asserted against the recovery test of D*).

Outputs (../results/e13/): clouds.csv, k_records.csv, e13_log.json     (env E13_SEEDS, E13_PROCS, E13_OUT)
"""
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", ".deps")]
from p2core import (REL_TOL, bottleneck, chords, classify, closure_index, curve_points, dgm1, intrinsic, knn_order,  # noqa: E402
                    orknn_metric, polygon_metric, recovers)

N = 200
AS = [0.6, 0.8, 0.9]
SEEDS = range(int(os.environ.get("E13_SEEDS", 100)))
OUT = os.environ.get("E13_OUT", os.path.join(HERE, "..", "results", "e13"))
LOSSES = ["EM", "ED", "MAE", "MSE"]


def scores(Dk, R0, iu):
    diff = Dk - R0
    d = diff[iu]
    return {"EM": float(np.abs(diff).max()), "MAE": float(np.abs(d).mean()), "MSE": float((d * d).mean()),
            "eps_plus": float(max(diff.max(), 0.0)), "eps_minus": float(max((-diff).max(), 0.0))}


def task(args):
    a, seed = args
    f = np.sort(np.random.default_rng([2026, N, seed]).random(N))
    X, L = curve_points(a, f)
    C = chords(X)
    Ds = intrinsic(f, L)
    diam_s = float(Ds.max())
    tol_o = REL_TOL * diam_s
    ref = dgm1(Ds, tol_o)
    ref_rec = recovers(Ds, tol_o)
    assert (len(ref) == 1) == ref_rec and len(ref) <= 1, (a, seed, ref)
    Lstar = float(ref[0, 1] - ref[0, 0]) if len(ref) else 0.0
    refs = {"orig": (Ds, ref), "norm": (Ds / diam_s, ref / diam_s)}
    iu = np.triu_indices(N, 1)
    order = knn_order(C)
    kc = closure_index(order)
    recs = []
    for k in range(1, N):
        Dk = orknn_metric(C, order, k)
        if Dk is None:
            continue
        diam_k = float(Dk.max())
        bars = dgm1(Dk, tol_o)
        r = {"n": N, "seed": seed, "a": a, "k": k, "recovers": int(recovers(Dk, tol_o)), "diam": diam_k}
        for c, (R0, rb) in refs.items():
            M = Dk if c == "orig" else Dk / diam_k
            B = bars if c == "orig" else bars / diam_k
            s = scores(M, R0, iu)
            for key in ("EM", "MAE", "MSE", "eps_plus", "eps_minus"):
                r[f"{key}_{c}"] = s[key]
            r[f"ED_{c}"] = bottleneck(B, rb)
            r[f"nbars_{c}"] = len(B)
            r[f"maxpers_{c}"] = float((B[:, 1] - B[:, 0]).max()) if len(B) else 0.0
        recs.append(r)
    R = {r["k"] for r in recs if r["recovers"]}
    cl = {"n": N, "seed": seed, "a": a, "ref_recovers": int(ref_rec), "Lstar": Lstar, "diam_ref": diam_s,
          "Lstar_rel": Lstar / diam_s, "R_size": len(R), "n_connected": len(recs), "kclose": kc,
          "poly_recovers": int(recovers(polygon_metric(C), tol_o)),
          "ref_half_orig": Lstar / 2, "ref_half_norm": Lstar / diam_s / 2}
    for c in ("orig", "norm"):
        for loss in LOSSES:
            tol = (REL_TOL * diam_s if c == "orig" else REL_TOL) ** (2 if loss == "MSE" else 1)
            A, oc, _ = classify({r["k"]: r[f"{loss}_{c}"] for r in recs}, R, tol)
            cl[f"{loss}_{c}_out"] = oc
            cl[f"{loss}_{c}_argmin"] = " ".join(map(str, sorted(A)))
    return cl, recs


def main():
    os.makedirs(OUT, exist_ok=True)
    tasks = [(a, s) for s in SEEDS for a in AS]
    t0 = time.time()
    CL, K = [], []
    with Pool(int(os.environ.get("E13_PROCS", os.cpu_count() or 1))) as pool:
        for c, k in pool.imap_unordered(task, tasks, chunksize=1):
            CL.append(c)
            K += k
    CL.sort(key=lambda r: (r["a"], r["seed"]))
    K.sort(key=lambda r: (r["a"], r["seed"], r["k"]))
    for name, rows in (("clouds.csv", CL), ("k_records.csv", K)):
        with open(os.path.join(OUT, name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    log = {"seconds": round(time.time() - t0), "clouds": len(CL), "records": len(K)}
    json.dump(log, open(os.path.join(OUT, "e13_log.json"), "w"), indent=1)
    print(log)


if __name__ == "__main__":
    main()
