"""Verify the reference filter, tie mechanism, constrained optima and coastline results.

Run checks/check_coast_gains.py separately to verify the underlying coast JSON.
This command verifies the manuscript's focus.tex by default. Add --write to
regenerate it or --write --output proposed.tex to inspect a candidate file.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments_phaseB" / "results"
DEFAULT = ROOT.parent / "main-paper" / "focus.tex"
ID = ["n", "a", "seed"]
REL = 1e-9


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def num(v):
    return f"{int(v):,}".replace(",", "{,}")


def pct(value, decimals=1):
    return f"{value:.{decimals}f}" + r"\%"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def geometry(n, a, seed):
    """Reconstruct the simulation by quadrature and root finding, without its grid."""
    f = np.sort(np.random.default_rng([2026, n, seed]).random(n))

    def speed(t):
        return np.hypot(1 + a * np.cos(2 * t), 2 * a * np.sin(2 * t))

    def arc(t):
        return quad(speed, 0, t, epsabs=3e-12, epsrel=3e-12)[0]

    length = arc(2 * np.pi)
    t = np.array([brentq(lambda x: arc(x) - u * length, 0, 2 * np.pi, xtol=5e-14) for u in f])
    points = (1 + a * np.cos(2 * t))[:, None] * np.column_stack((np.cos(t), np.sin(t)))
    gaps = np.abs(f[:, None] - f[None, :])
    return cdist(points, points), length * np.minimum(gaps, 1 - gaps)


def reduce_chain(chain, basis):
    while chain and chain.bit_length() in basis:
        chain ^= basis[chain.bit_length()]
    return chain


def persistence(d, tol):
    """Reduce triangle boundaries over F2 and test C at its entry plus tolerance."""
    n = len(d)
    edges = sorted(combinations(range(n), 2), key=lambda e: d[e])
    labels = {e: 1 << i for i, e in enumerate(edges)}
    cycle = [(i, i + 1) for i in range(n - 1)] + [(0, n - 1)]
    entry = max(d[e] for e in cycle)
    chain = sum(labels[e] for e in cycle)
    triangles = []
    for i, j, k in combinations(range(n), 3):
        w = max(d[i, j], d[i, k], d[j, k])
        triangles.append((w, labels[i, j] ^ labels[j, k] ^ labels[i, k]))
    basis, bars = {}, []
    survives = None
    for death, boundary in sorted(triangles):
        if survives is None and death > entry + tol:
            survives = bool(reduce_chain(chain, basis))
        column = reduce_chain(boundary, basis)
        if column:
            pivot = column.bit_length()
            basis[pivot] = column
            birth = d[edges[pivot - 1]]
            if death - birth > tol:
                bars.append((birth, death))
    if survives is None:
        survives = bool(reduce_chain(chain, basis))
    return bars, survives


def bottleneck(reference, bars):
    """Enumerate every possible match for the one reference bar."""
    b, d = reference
    deletions = [(v - u) / 2 for u, v in bars]
    delete_all = max([(d - b) / 2] + deletions)
    optimum = delete_all
    for j, (u, v) in enumerate(bars):
        cost = max([abs(u - b), abs(v - d)] + deletions[:j] + deletions[j + 1:])
        optimum = min(optimum, cost)
    return optimum, delete_all


def reconstruct(key, rows, strict):
    """Recompute every connected count on this draw independently of the study library."""
    n, a, seed = key
    chord, ref = geometry(n, a, seed)
    tol = REL * ref.max()
    interval, positive = persistence(ref, tol)
    require(positive and len(interval) == 1, (key, "reference"))
    require(abs(ref.max() - rows.diam_ref.iloc[0]) < tol, (key, "reference diameter"))
    birth, death = interval[0]
    require(abs(death - birth - rows.Lstar.iloc[0]) < tol, (key, "reference lifetime"))
    ranks = np.argsort(np.argsort(chord, axis=1, kind="stable"), axis=1, kind="stable")
    rank = np.minimum(ranks, ranks.T)
    closure = rank[np.arange(n), (np.arange(n) + 1) % n].max()
    require(rows.kclose.eq(closure).all(), (key, "closure"))
    scores, deletions = {}, []
    for k in range(1, n):
        d = np.where(rank <= k, chord, np.inf)
        for j in range(n):
            d = np.minimum(d, d[:, [j]] + d[[j], :])
        if np.isinf(d).any():
            continue
        bars, live = persistence(d, tol)
        loss, delete_all = bottleneck(interval[0], bars)
        scores[k] = (np.abs(d - ref).max(), loss, int(live))
        deletions.append(delete_all)
    require(list(scores) == list(rows.k), (key, "connected counts"))
    computed = np.asarray(list(scores.values()))
    original = rows[["EM_orig", "ED_orig", "recovers"]].to_numpy()
    diff = np.abs(computed - original).max()
    require(diff < tol, (key, "score or survival", diff))
    for j in [0, 1]:
        x, y = computed[:, j], original[:, j]
        require(np.array_equal(x <= x.min() + tol, y <= y.min() + tol), (key, "tie", j))
    if strict:
        d = computed[:, 1]
        near = d <= d.min() + tol
        require(np.all(np.abs(np.asarray(deletions) - d)[near] <= tol), (key, "deletions"))
        require(not computed[near, 2].any(), (key, "strict failure"))
    return len(computed), diff


def clusters(frame):
    return len(frame.index.droplevel("a").unique())


def synthetic(out):
    path = ROOT / "results" / "e5"
    clouds = read(path / "clouds_with_kclose.csv")
    eligible = clouds.query("a > 0 and ref_recovers == 1 and R_size > 0")
    fields = ["kclose", "Lstar_rel", "Lstar", "diam_ref", "R_size", "n_connected"]
    graphs = read(path / "k_records.csv").merge(
        eligible[ID + fields], on=ID, validate="many_to_one"
    ).sort_values(ID + ["k"])
    groups = graphs.groupby(ID)
    summary = groups[fields].first()
    require(len(summary) == len(eligible), "Missing eligible draws")
    require(groups.size().eq(summary.n_connected).all() and
            not graphs.duplicated(ID + ["k"]).any(), "Missing or repeated counts")
    require(groups.recovers.sum().eq(summary.R_size).all(), "Recovery totals")
    require(np.allclose(summary.Lstar / summary.diam_ref, summary.Lstar_rel,
                        rtol=1e-12, atol=1e-15), "Incorrect reference lifetime ratios")
    tol = REL * graphs.diam_ref
    rec = graphs[graphs.recovers == 1]
    through = rec[rec.k <= rec.kclose]
    require(through.groupby(ID).ngroups == len(summary), "No recoverer through closure")
    for code in ["EM", "ED"]:
        score = code + "_orig"
        near = graphs[graphs[score] <= groups[score].transform("min") + tol]
        tied = near.groupby(ID)
        summary[code + "_fails"] = tied.recovers.max().eq(0)
        summary[code + "_mixed"] = tied.recovers.min().ne(tied.recovers.max())
        summary[code + "_size"] = tied.size()
        summary[code + "_improved"] = (
            through.groupby(ID)[score].min() - rec.groupby(ID)[score].min()
        ) > REL * summary.diam_ref
    plateau = (graphs.ED_orig - graphs.Lstar / 2).abs() <= tol
    summary["plateau"] = graphs.assign(on_plateau=plateau).groupby(ID).on_plateau.all()
    short = summary[summary.Lstar_rel < .10]
    kept = summary[summary.Lstar_rel >= .10]
    require(len(short) == 26 and clusters(short) == 11, "Short references")
    require(short.ED_fails.sum() == 12 and clusters(short[short.ED_fails]) == 6,
            "Short-reference diagram failures")
    require((len(kept), kept.EM_fails.sum(), kept.ED_fails.sum()) == (1875, 154, 11),
            "Retained cohort")
    require(not kept.EM_improved.any(), "Constrained metric error improves above K")
    improved = kept[kept.ED_improved]
    example = (10, .6, 157)
    require(len(improved) == 13 and example in improved.index, "Constrained diagram error")
    eg = groups.get_group(example).set_index("k")
    require(eg.kclose.eq(4).all() and eg.loc[[4, 5]].recovers.eq(1).all()
            and np.allclose(eg.loc[[4, 5]].ED_orig, [.51808, .21721], rtol=0, atol=5e-6),
            "Seed 157 example")
    strict = kept[kept.ED_fails]
    require(strict.ED_size.gt(1).all(), "Singleton diagram failure")
    mixed = kept[kept.plateau & kept.ED_mixed]
    require(mixed.ED_size.eq(mixed.n_connected).all(), "Incomplete plateau")
    require((strict.ED_size.sum(), len(mixed), kept.ED_mixed.sum()) == (105, 1014, 1028),
            "Deletion and plateau counts")
    for name, frame in [("Short", short), ("All", summary)]:
        out[name + "Elig"] = num(len(frame))
        for label, col in [("Metric", "EM_fails"), ("Diagram", "ED_fails")]:
            out[name + label + "Fails"] = num(frame[col].sum())
            out[name + label + "Pct"] = pct(100 * frame[col].mean())
    out.update(DeletionGraphs=num(strict.ED_size.sum()), PlateauMixed=num(len(mixed)),
               ImprovedAbove=num(len(improved)))
    # These three groups overlap. Reconstruct each sample only once.
    selected = set(short.index) | set(strict.index) | set(improved.index)
    checks = [reconstruct(key, groups.get_group(key), key in strict.index)
              for key in sorted(selected)]
    total = sum(n for n, _ in checks)
    require((len(checks), total) == (48, 546), "Reconstruction coverage")
    print(f"Rebuilt {total} graphs on {len(checks)} draws. Maximum discrepancy "
          f"{max(d for _, d in checks):.3g}.")


def coast(out):
    study = json.loads((RESULTS / "coast_gains.json").read_text())
    records = read(RESULTS / "phaseB_coastlines_samples.csv")
    eligible = records.query("ref_rec_coast == 1 and coast_full_hasR == 1")
    pooled = study["pooled"]
    require(study["relative_tolerance"] == REL, "Coastline tolerance")
    require((pooled["eligible"], pooled["closure_recovers"]) ==
            (len(eligible), eligible.K_recovers_coast.sum()), "Coastline denominator")
    require((pooled["closure_recovers"], pooled["closure_fails"], pooled["improved"]) ==
            (3042, 139, 1364), "Coastline results")
    for field in ["eligible", "closure_recovers", "closure_fails", "improved"]:
        require(sum(s[field] for s in study["by_size"].values()) == pooled[field], field)
    require(abs(100 * pooled["improved"] / pooled["closure_recovers"]
                - pooled["improved_pct"]) < 1e-7, "Coastline percentage")
    polygon = pooled["polygon_advantage_pct_reference_diameter"]
    require(pooled["graphs_through_closure"] == 16208 and
            pooled["polygon_wins"] == len(eligible) == 3181 and
            pooled["simple_polygon_wins"] == pooled["simple_eligible"] ==
            eligible.sample_poly_simple.sum() == 2483, "Polygon comparator")
    require(polygon["min"] > 100 * REL and
            polygon["min"] <= polygon["q1"] <= polygon["median"] <= polygon["q3"],
            "Fixed-target gap order or tolerance")
    out.update(CoastPolyWins=num(pooled["polygon_wins"]),
               CoastPolyMedian=pct(polygon["median"], 2),
               CoastPolyLower=pct(polygon["q1"], 2),
               CoastPolyUpper=pct(polygon["q3"], 2))
    gains = pooled["gain_pct_reference_diameter"]
    out.update(CoastBetter=num(pooled["improved"]), CoastKRec=num(pooled["closure_recovers"]),
               CoastKGainPct=pct(pooled["improved_pct"]), CoastKGainMed=pct(gains["median"], 2),
               CoastKGainQOne=pct(gains["q1"], 2), CoastKGainQThree=pct(gains["q3"], 2),
               CoastBetterIslands=num(pooled["improving_islands"]),
               CoastKFail=num(pooled["closure_fails"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    values = {}
    synthetic(values)
    coast(values)
    text = "% Generated by release/checks/focus_numbers.py --write\n"
    text += "".join("\\newcommand{\\" + k + "}{" + v + "}\n" for k, v in values.items())
    if args.write:
        args.output.write_text(text)
    elif args.output.read_text() != text:
        raise ValueError(f"Generated macros differ from {args.output}")
    print(f"PASS. Verified {len(values)} focus macros.")


if __name__ == "__main__":
    main()
