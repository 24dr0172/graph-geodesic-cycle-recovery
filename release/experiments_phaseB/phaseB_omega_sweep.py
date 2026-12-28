"""Shorter-arc parity and arc-support checks on the clean synthetic sweep.

1. Strict metric failures (full search, original units, eligible pinched samples): min_k E_M(k) / lstar and
   whether some metric near-minimiser carries a degree-one class with omega = 1 (src/p2omega.py).
2. Diagram error beyond closure: for every valid sample, which graphs with k >= K are arc-supported
   (definition in the paper); every pair (K, k), k > K, with both graphs arc-supported and l(K) <= lstar is tested
   for E_D(K) <= E_D(k); each strict post-closure E_D failure is checked for a graph without arc support.
Reads ../results/{e5,e11}; writes results/phaseB_omega_sweep.json.
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", ".deps")]
from p2core import REL_TOL, chords, closure_index, curve_points, knn_order, orknn_metric  # noqa: E402
from p2omega import arc_supported, consecutive_arcmax, omega_matrix, once_around_graph, orknn_adjacency, t_omega  # noqa: E402

RES = os.path.join(HERE, "..", "results")
ID = ["n", "seed", "a"]


def work(job):
    (n, seed, a), near = job
    f = np.sort(np.random.default_rng([2026, n, seed]).random(n))
    X, _ = curve_points(a, f)
    C = chords(X)
    order = knn_order(C)
    K = closure_index(order)
    G = consecutive_arcmax(C)
    W = omega_matrix(f)
    sup, once = {}, {}
    for k in range(K, n):
        D = orknn_metric(C, order, k)
        sup[k] = arc_supported(orknn_adjacency(order, k), C, D, G)
    for k in near:
        D = orknn_metric(C, order, k)
        once[k] = once_around_graph(D, f, REL_TOL * float(C.max()), W, t_omega(D, f))
    return (n, seed, a), K, sup, once


def main():
    cl = pd.read_csv(os.path.join(RES, "e5", "clouds_with_kclose.csv"))
    kr = pd.read_csv(os.path.join(RES, "e5", "k_records.csv"))
    lt = pd.read_csv(os.path.join(RES, "e11", "k_lifetimes.csv"))
    kr = kr.merge(lt[ID + ["k", "lC"]], on=ID + ["k"])
    v = cl[cl.ref_recovers == 1].copy()
    v["retained"] = (v.a == 0) | (v.Lstar_rel >= 0.10)
    v = v[v.retained]
    strict = v[(v.a > 0) & (v.R_size > 0) & (v.EM_orig_out == "strict")]
    near = {}
    for r in strict.itertuples():
        g = kr[(kr.n == r.n) & (kr.seed == r.seed) & (kr.a == r.a)]
        tol = REL_TOL * r.diam_ref
        near[(r.n, r.seed, r.a)] = g.k[g.EM_orig <= g.EM_orig.min() + tol].tolist()
    jobs = [((int(r.n), int(r.seed), float(r.a)), near.get((r.n, r.seed, r.a), [])) for r in v.itertuples()]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as p:
        res = p.map(work, jobs, chunksize=4)
    info = {key: (K, sup, once) for key, K, sup, once in res}

    out = {}
    # 1. strict metric failures
    ratios, once_n = [], 0
    for r in strict.itertuples():
        key = (int(r.n), int(r.seed), float(r.a))
        g = kr[(kr.n == r.n) & (kr.seed == r.seed) & (kr.a == r.a)]
        ratios.append(g.EM_orig.min() / r.Lstar)
        once_n += any(info[key][2].values())
    ratios = np.array(ratios)
    out["strict_metric"] = {"count": int(len(strict)), "min_ratio": float(ratios.min()),
                            "median_ratio": float(np.median(ratios)), "max_ratio": float(ratios.max()),
                            "once_around_near_minimiser": int(once_n),
                            "by_n": strict.groupby("n").size().to_dict()}
    # 2. arc support and diagram error beyond closure
    pairs = {"circle": 0, "pinched": 0}
    viol = 0
    sup_tot = {"circle": [0, 0], "pinched": [0, 0]}
    multi_bar_supported = 0
    fails = []
    for r in v.itertuples():
        key = (int(r.n), int(r.seed), float(r.a))
        K, sup, _ = info[key]
        assert K == r.kclose
        shape = "circle" if r.a == 0 else "pinched"
        sup_tot[shape][0] += sum(sup.values())
        sup_tot[shape][1] += len(sup)
        g = kr[(kr.n == r.n) & (kr.seed == r.seed) & (kr.a == r.a)].set_index("k")
        tol = REL_TOL * r.diam_ref
        multi_bar_supported += sum(1 for k, s in sup.items() if s and g.loc[k, "nbars_orig"] > 1)
        lK = g.loc[K, "lC"]
        if sup[K] and lK <= r.Lstar + tol:
            for k in range(K + 1, r.n):
                if sup[k]:
                    pairs[shape] += 1
                    viol += g.loc[K, "ED_orig"] > g.loc[k, "ED_orig"] + tol
        if shape == "pinched" and r.R_size > 0 and g.loc[K, "recovers"] == 1:
            post = g[g.index >= K]
            A = post.index[post.ED_orig <= post.ED_orig.min() + tol]
            if not post.loc[A, "recovers"].any():
                fails.append({"n": key[0], "seed": key[1], "a": key[2], "K": int(K), "argmin": [int(x) for x in A],
                              "K_supported": bool(sup[K]), "argmin_supported": [bool(sup[x]) for x in A],
                              "lK_le_lstar": bool(lK <= r.Lstar + tol)})
    out["diagram_beyond_closure"] = {
        "eligible_pairs": pairs, "violations": int(viol),
        "arc_supported_post_closure": {s: {"supported": a, "graphs": b, "share": a / b} for s, (a, b) in sup_tot.items()},
        "arc_supported_with_two_or_more_bars": int(multi_bar_supported),
        "strict_post_closure_ED_failures": fails,
        "failures_with_unsupported_graph": int(sum((not f["K_supported"]) or not all(f["argmin_supported"]) for f in fails)),
    }
    with open(os.path.join(HERE, "results", "phaseB_omega_sweep.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
