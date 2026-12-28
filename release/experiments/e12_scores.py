"""E12 (part 1): mean absolute and mean squared distance errors for every (sample, k) of the main sweep.

Regenerates every valid main-sweep sample from its seed exactly as e5_sweep.py does, rebuilds each connected
symmetric kNN graph, and scores D_k against the true distances by
    MAE(k) = mean_{i<j} |D_k(i,j) - D*(i,j)|,     MSE(k) = mean_{i<j} (D_k(i,j) - D*(i,j))^2,
in original units and after dividing each matrix by its own diameter. These are the scores of the calibration
studies cited in the introduction (Carreira-Perpinan and Zemel: mean error; He et al.: mean squared error).
The connected k and E_M are checked against ../results/e5/k_records.csv.

Output: ../results/e12/k_scores.csv, ../results/e12/e12_scores_log.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", ".deps")]
from p2core import chords, curve_points, intrinsic, knn_order, orknn_metric  # noqa: E402

RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "e12")


def task(args):
    n, seed, a = args
    f = np.sort(np.random.default_rng([2026, n, seed]).random(n))
    X, L = curve_points(a, f)
    C = chords(X)
    Ds = intrinsic(f, L)
    Dn = Ds / Ds.max()
    iu = np.triu_indices(n, 1)
    order = knn_order(C)
    rows = []
    for k in range(1, n):
        Dk = orknn_metric(C, order, k)
        if Dk is None:
            continue
        r = {"n": n, "seed": seed, "a": a, "k": k, "EM_orig_chk": float(np.abs(Dk - Ds).max())}
        for c, (M, R0) in {"orig": (Dk, Ds), "norm": (Dk / Dk.max(), Dn)}.items():
            d = (M - R0)[iu]
            r[f"MAE_{c}"] = float(np.abs(d).mean())
            r[f"MSE_{c}"] = float((d * d).mean())
        rows.append(r)
    return rows


def main():
    cl = pd.read_csv(os.path.join(RES, "e5", "clouds_with_kclose.csv"))
    v = cl[cl.ref_recovers == 1]
    tasks = [(int(r.n), int(r.seed), float(r.a)) for r in v.itertuples()]
    t0 = time.time()
    with Pool(int(os.environ.get("E12_PROCS", os.cpu_count() or 1))) as p:
        rows = [r for b in p.imap_unordered(task, tasks, chunksize=8) for r in b]
    df = pd.DataFrame(rows).sort_values(["n", "seed", "a", "k"]).reset_index(drop=True)
    kr = pd.read_csv(os.path.join(RES, "e5", "k_records.csv"))
    kr = kr.merge(v[["n", "seed", "a"]], on=["n", "seed", "a"])
    m = df.merge(kr[["n", "seed", "a", "k", "EM_orig"]], on=["n", "seed", "a", "k"], how="outer", indicator=True)
    log = {"seconds": round(time.time() - t0), "samples": len(tasks), "records": int(len(df)),
           "records_not_in_e5": int((m._merge == "left_only").sum()),
           "e5_records_missing_here": int((m._merge == "right_only").sum()),
           "max_EM_orig_diff": float((m.EM_orig_chk - m.EM_orig).abs().max())}
    os.makedirs(OUT, exist_ok=True)
    df.drop(columns="EM_orig_chk").to_csv(os.path.join(OUT, "k_scores.csv"), index=False)
    json.dump(log, open(os.path.join(OUT, "e12_scores_log.json"), "w"), indent=1)
    print(log)


if __name__ == "__main__":
    main()
