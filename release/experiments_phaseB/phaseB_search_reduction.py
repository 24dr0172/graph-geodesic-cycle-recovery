"""Reconstruct candidate counts and audit the paired coastline references.

Run from release/ with python3 experiments_phaseB/phaseB_search_reduction.py
to write the summary, or append --check to compare with the shipped summary.
Timing is a separate experiment. Both searches count connected graphs only.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "phaseB_search_reduction.json"
E5 = HERE.parent / "results" / "e5"
KEY = ["n", "a", "seed"]


def counts(full, restricted, eligible):
    assert ((restricted >= 1) & (restricted <= full)).all()
    return {
        "draws": len(full),
        "eligible": int(eligible.sum()),
        "full": int(full.sum()),
        "restricted": int(restricted.sum()),
        "median_full": float(full.median()),
        "median_restricted": float(restricted.median()),
        "fraction_saved": float(1 - restricted.sum() / full.sum()),
    }


def pinched():
    clouds = pd.read_csv(E5 / "clouds_with_kclose.csv", float_precision="round_trip")
    retained = clouds.query("a > 0 and ref_recovers == 1 and Lstar_rel >= 0.1").set_index(KEY)
    assert retained.index.is_unique and retained.poly_recovers.eq(1).all()
    records = pd.read_csv(E5 / "k_records.csv", float_precision="round_trip")
    full = records.join(retained[["kclose"]], on=KEY, how="inner", validate="m:1")
    assert not full.duplicated(KEY + ["k"]).any()
    assert full.recovers.isin([0, 1]).all() and np.isfinite(full.EM_orig).all()
    short = full[full.k <= full.kclose]
    a = full.groupby(KEY).k.agg(["size", "min", "max"]).reindex(retained.index)
    b = short.groupby(KEY).size().reindex(retained.index)
    assert a["size"].eq(retained.n_connected).all()
    n = retained.index.get_level_values("n")
    assert a["min"].eq(n - a["size"]).all() and a["max"].eq(n - 1).all()
    assert b.eq(retained.kclose - a["min"] + 1).all()
    assert full.groupby(KEY).recovers.sum().reindex(retained.index).eq(retained.R_size).all()

    def optima(frame):
        # Smallest k among exact minimisers of raw error on recovering graphs.
        return (frame.loc[frame.recovers == 1].sort_values(["EM_orig", "k"])
                .drop_duplicates(KEY).set_index(KEY)[["k", "EM_orig"]].sort_index())

    best = optima(full)
    assert best.equals(optima(short))
    assert best.index.equals(retained[retained.R_size > 0].sort_index().index)
    return dict(counts(a["size"], b, retained.R_size > 0),
                identical_constrained_minimum_and_smallest_k=len(best))


def cyclic_lifetime(weights):
    """Independent weighted-cycle check via the reference-interval formula."""
    positions = np.r_[0.0, np.cumsum(weights)]
    L, g = positions[-1], max(weights)
    if g >= L / 2:
        return 0.0
    rho = min(max(y - x, z - y, L - (z - x))
              for x, y, z in combinations(positions[:-1], 3))
    return max(0.0, min(L / 2, rho) - g)


def rebuild_exception(row):
    from phaseB_coastlines import eval_island_task, sample_island

    key = (row.island_id, row.n, row.seed)
    fresh = eval_island_task(key)
    _, X, t, L, _ = sample_island(key)
    gaps = np.diff(np.r_[t, t[0] + L])
    sides = np.linalg.norm(np.roll(X, -1, axis=0) - X, axis=1)
    for ref, weights in (("coast", gaps), ("poly", sides)):
        field = "lstar_" + ref
        assert fresh["ref_rec_" + ref] == getattr(row, "ref_rec_" + ref)
        assert fresh[ref + "_full_hasR"] == getattr(row, ref + "_full_hasR")
        tol = 1e-9 * fresh["diam_" + ref]
        assert abs(fresh[field] - getattr(row, field)) <= tol
        assert abs(cyclic_lifetime(weights) - fresh[field]) <= tol
    return {key: getattr(row, key) for key in
            ("island_id", "island", "n", "seed", "sample_poly_simple",
             "lstar_coast", "lstar_poly", "coast_full_hasR", "poly_full_hasR")}


def coastline():
    frame = pd.read_csv(HERE / "results" / "phaseB_coastlines_samples.csv",
                        float_precision="round_trip")
    grid = pd.MultiIndex.from_product([range(29), (20, 40, 80), range(50)],
                                      names=["island_id", "n", "seed"])
    assert frame.set_index(grid.names).sort_index().index.equals(grid)
    for ref in ("coast", "poly"):
        valid = frame["lstar_" + ref] > 1e-9 * frame["diam_" + ref]
        assert frame["ref_rec_" + ref].eq(valid).all()
    assert frame[["eps_zero_c", "eps_zero_p", "em_opt_c", "em_opt_p",
                  "mono_lost_c"]].eq(1).all().all()
    valid = frame.loc[frame.ref_rec_coast == 1]
    eligible = valid.coast_full_hasR.eq(1)
    assert valid.coast_full_hasR.eq(valid.coast_leK_hasR).all()
    assert valid.coast_full_hasR.eq(valid.poly_full_hasR).all()
    assert valid.loc[eligible, "ref_rec_poly"].eq(1).all()

    # Nested OR-kNN graphs are connected on [n - n_connected, n - 1].
    first = valid.n - valid.n_connected
    assert first.ge(1).all()
    restricted = valid.kclose - first + 1
    summary = counts(valid.n_connected, restricted, eligible)
    # Coastline records store constrained-minus-unconstrained error divided by
    # reference diameter, not individual graph scores. Compare these prices.
    prices = valid.loc[eligible, ["coast_full_EM_d", "coast_leK_EM_d"]]
    assert np.isfinite(prices.to_numpy()).all()
    delta = (prices.coast_full_EM_d - prices.coast_leK_EM_d).abs()
    assert delta.max() <= 1e-12
    summary["max_abs_normalised_price_difference"] = float(delta.max())
    exceptions = valid[valid.ref_rec_poly == 0].sort_values(["island_id", "n", "seed"])
    references = {
        "planned": len(frame),
        "valid_coastline": len(valid),
        "valid_polygon": int(frame.ref_rec_poly.sum()),
        "valid_both": int(valid.ref_rec_poly.sum()),
        "exceptions": [rebuild_exception(row) for row in exceptions.itertuples()],
    }
    return summary, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without writing")
    args = parser.parse_args()
    coast, refs = coastline()
    result = {"pinched": pinched(), "coastline": coast, "references": refs}
    if args.check:
        if result != json.loads(OUTPUT.read_text()):
            raise SystemExit(f"Recomputed values differ from {OUTPUT}")
    else:
        OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
