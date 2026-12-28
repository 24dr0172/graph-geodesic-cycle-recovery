"""Step 07 end-to-end unit test: reconstruct minimisers, R, outcome, overlap, and price from saved candidate rows."""
from __future__ import annotations

import os
import sys
import tempfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REL, "src"), os.path.join(REL, ".deps")]

from p2core import (  # noqa: E402
    REL_TOL,
    b_C,
    bottleneck,
    chords,
    curve_points,
    d_C,
    dgm1,
    evaluate_cloud,
    intrinsic,
    knn_order,
    orknn_metric,
)
from phaseB_common import analyse_sample, overlap_category, price_scale, tol_for  # noqa: E402
from phaseB_sweep import ID, load_main_sweep  # noqa: E402


KEYS = ("EM_orig", "ED_orig", "EM_norm", "ED_norm", "MAE_orig", "MSE_orig", "MAE_norm", "MSE_norm")


def compute_candidate_rows(n: int, seed: int, a: float) -> tuple[dict, list[dict]]:
    """Compute cloud metadata and full per-candidate rows from scratch."""
    frac = np.sort(np.random.default_rng([2026, n, seed]).random(n))
    ev = evaluate_cloud(frac, a, with_dC=True, keep_matrices=True)
    X, L = curve_points(a, frac)
    C = chords(X)
    order = knn_order(C)
    rank = np.empty((n, n), int)
    for i in range(n):
        rank[i, order[i]] = np.arange(1, n)
    kc = int(max(min(rank[i, (i + 1) % n], rank[(i + 1) % n, i]) for i in range(n)))
    Ds = intrinsic(frac, L)
    diam_ref = float(Ds.max())
    tol_orig = REL_TOL * diam_ref
    ref_rec = bool(ev["ref_recovers"])
    lstar = float(ev["Lstar"])
    Dn = Ds / diam_ref
    iu = np.triu_indices(n, 1)

    rows = []
    for rec in ev["records"]:
        k = int(rec["k"])
        Dk = ev["_mats"][k]
        diam = float(Dk.max())
        bC_val = float(b_C(Dk))
        rec_flag = int(rec["recovers"])
        dC_val = float(d_C(Dk, tol_orig)) if rec_flag else bC_val
        lC_val = max(0.0, dC_val - bC_val) if rec_flag else 0.0
        d_orig = (Dk - Ds)[iu]
        d_norm = (Dk / diam - Dn)[iu]
        rows.append(
            {
                "n": n,
                "seed": seed,
                "a": a,
                "k": k,
                "kclose": kc,
                "recovers": rec_flag,
                "bC": bC_val,
                "dC": dC_val,
                "lC": lC_val,
                "diam": diam,
                "EM_orig": float(rec["EM_orig"]),
                "ED_orig": float(rec["ED_orig"]),
                "EM_norm": float(rec["EM_norm"]),
                "ED_norm": float(rec["ED_norm"]),
                "MAE_orig": float(np.abs(d_orig).mean()),
                "MSE_orig": float((d_orig * d_orig).mean()),
                "MAE_norm": float(np.abs(d_norm).mean()),
                "MSE_norm": float((d_norm * d_norm).mean()),
                "maxpers_orig": float(rec["maxpers_orig"]),
            }
        )
    meta = {
        "n": n,
        "seed": seed,
        "a": a,
        "ref_recovers": int(ref_rec),
        "Lstar": lstar,
        "diam_ref": diam_ref,
        "kclose": kc,
        "ev": ev,
    }
    return meta, rows


def main():
    # Include clouds spanning all outcomes + pre/post closure + empty R cases
    sample_specs = [
        (10, 0, 0.0), (10, 0, 0.6), (10, 0, 0.9),
        (10, 1, 0.8), (10, 3, 0.9), (10, 7, 0.8),
        (20, 0, 0.6), (20, 5, 0.8), (20, 12, 0.9),
        (40, 2, 0.0), (40, 2, 0.6), (40, 15, 0.9),
    ]
    metas = {}
    all_rows = []
    for spec in sample_specs:
        meta, rows = compute_candidate_rows(*spec)
        if meta["ref_recovers"]:
            metas[spec] = meta
            all_rows.extend(rows)

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "cand_rows.csv")
        pd.DataFrame(all_rows).to_csv(csv_path, index=False)
        # Reload strictly from CSV on disk
        reloaded = pd.read_csv(csv_path)

    # Also cross-check against saved e5 + e11 + e12 tables
    kr = pd.read_csv(os.path.join(REL, "results", "e5", "k_records.csv"))
    lt = pd.read_csv(os.path.join(REL, "results", "e11", "k_lifetimes.csv"))
    sc = pd.read_csv(os.path.join(REL, "results", "e12", "k_scores.csv"))
    saved = kr.merge(lt[["n", "seed", "a", "k", "bC", "dC", "lC", "diam"]], on=["n", "seed", "a", "k"]).merge(
        sc, on=["n", "seed", "a", "k"]
    )

    out_map = {"strict": "failure", "tie": "tie", "safe": "success", "no_recovery": "none"}
    checked = 0
    for (n, seed, a), meta in metas.items():
        g = reloaded[(reloaded.n == n) & (reloaded.seed == seed) & (reloaded.a == a)].copy()
        res_full = analyse_sample(g, meta["diam_ref"], meta["Lstar"], KEYS, tau=0.0)
        ev = meta["ev"]
        assert sorted(res_full["R"]) == ev["R"], (n, seed, a)
        for key in ("EM_orig", "ED_orig", "EM_norm", "ED_norm"):
            got_A = sorted(res_full["per_key"][key]["A"])
            exp_A = ev[key]["argmin"]
            assert got_A == exp_A, (n, seed, a, key, got_A, exp_A)
            assert res_full["per_key"][key]["outcome"] == out_map[ev[key]["outcome"]], (n, seed, a, key)

        # Verify against saved release CSVs
        gs = saved[(saved.n == n) & (saved.seed == seed) & (saved.a == a)].sort_values("k").reset_index(drop=True)
        g_sorted = g.sort_values("k").reset_index(drop=True)
        assert len(gs) == len(g_sorted)
        for col in ("recovers", "EM_orig", "ED_orig", "EM_norm", "ED_norm", "MAE_orig", "MSE_orig", "bC", "lC", "diam"):
            assert np.allclose(g_sorted[col].to_numpy(), gs[col].to_numpy(), atol=1e-12, rtol=0), (n, seed, a, col)

        # Verify restricted subsets S<=K and S>=K and relative thresholds tau
        for tau in (0.0, 0.05, 0.10):
            for sname, sub in (
                ("full", g),
                ("le_K", g[g.k <= meta["kclose"]]),
                ("ge_K", g[g.k >= meta["kclose"]]),
            ):
                rsub = analyse_sample(sub, meta["diam_ref"], meta["Lstar"], KEYS, tau=tau)
                cat, is_mix = overlap_category(rsub["per_key"]["EM_orig"]["A"], rsub["per_key"]["ED_orig"]["A"], rsub["R"])
                assert cat in ("infeasible", "disjoint", "agree_recover", "agree_lose", "agree_mixed")
                expected_R = {int(row.k) for row in sub.itertuples()
                              if row.recovers and row.lC / row.diam >= tau - 1e-12}
                assert rsub["R"] == expected_R, ((n, seed, a), sname, tau)
                for key in KEYS:
                    scale = meta["diam_ref"] if key.endswith("_orig") else 1.0
                    eps = (scale * 1e-9) ** (2 if key.startswith("MSE_") else 1)
                    limit = min(sub[key]) + eps
                    expected_A = {int(k) for k, v in zip(sub.k, sub[key]) if v <= limit}
                    assert rsub["per_key"][key]["A"] == expected_A, ((n, seed, a), sname, tau, key)
                if tau == 0.0 and sname == "ge_K":
                    assert meta["kclose"] in rsub["per_key"]["EM_orig"]["A"], (n, seed, a)
        checked += 1

    print(f"TEST PHASE B PROTOCOL: PASS ({checked} clouds, full + S<=K + S>=K + saved CSV cross-check matched to 1e-12)")


def check_mse_tolerance_sensitivity() -> None:
    """Check MSE near-minimiser sets on the eligible retained pinched sweep."""
    _, candidates = load_main_sweep()
    retained = candidates[(candidates.a > 0) & (candidates.Lstar_rel >= 0.10)]
    checked = 0
    for sample_id, graphs in retained.groupby(ID, sort=False):
        first = graphs.iloc[0]
        for subset in (graphs, graphs[graphs.k <= first.kclose], graphs[graphs.k >= first.kclose]):
            if not subset.recovers.any():
                continue
            for key in ("MSE_orig", "MSE_norm"):
                scores = subset[key].to_numpy()
                minimum = scores.min()
                baseline = scores <= minimum + tol_for(key, first.diam_ref)
                scale = price_scale(key, first.diam_ref, first.Lstar)
                for relative_tolerance in (1e-12, 1e-9):
                    wider = scores <= minimum + relative_tolerance * scale
                    assert np.array_equal(baseline, wider), (sample_id, key, relative_tolerance)
                checked += 1
    assert checked > 0
    print(f"MSE TOLERANCE CHECK: PASS ({checked} loss and candidate-set comparisons)")


if __name__ == "__main__":
    main()
    check_mse_tolerance_sensitivity()
