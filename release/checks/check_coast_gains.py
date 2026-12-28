"""Compare closure, the best recovering graph and the ordered polygon at a fixed coastline target.

Use Python 3 with the release dependencies. Run this script with no arguments
to verify the saved JSON or with --write to regenerate it. The calculation
rebuilds the eligible samples from their island identifiers, sizes and seeds.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments_phaseB" / "results"
DEFAULT = RESULTS / "coast_gains.json"
sys.path[:0] = [str(ROOT / folder) for folder in ("experiments_phaseB", "src", ".deps")]
from phaseB_coastlines import sample_island
from p2core import REL_TOL, chords, closure_index, knn_order, orknn_metric, recovers, polygon_metric


def eligible_rows():
    with (RESULTS / "phaseB_coastlines_samples.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if int(row["ref_rec_coast"]) and int(row["coast_full_hasR"]):
                yield (
                    int(row["island_id"]), int(row["n"]), int(row["seed"]),
                    int(row["kclose"]), int(row["n_connected"]),
                    bool(int(row["K_recovers_coast"])), float(row["coast_full_EM_d"]),
                    bool(int(row["sample_poly_simple"])),
                )


def evaluate(row):
    island, n, seed, old_k, connected, old_survival, old_price, simple = row
    _, points, t, length, _ = sample_island((island, n, seed))
    d = np.abs(t[:, None] - t[None, :])
    reference = np.minimum(d, length - d)
    diameter = float(reference.max())
    chord = chords(points)
    # The polygon is now a candidate. Keep both the target and the entry
    # tolerance at the full coastline values, even for self-crossing drawings.
    polygon = polygon_metric(chord)
    if not recovers(polygon, REL_TOL * diameter):
        raise ValueError(("Polygon fails at coastline tolerance", row))
    polygon_loss = float(np.abs(polygon - reference).max())
    order = knn_order(chord)
    closure = closure_index(order)
    if closure != old_k:
        raise ValueError(("Closure count disagrees", row, closure))

    # Score every connected count through closure. Nesting makes all counts
    # above closure connected. The candidate list is ordered by k here.
    candidates = []
    for k in range(1, closure + 1):
        graph = orknn_metric(chord, order, k)
        if graph is not None:
            candidates.append((float(np.max(np.abs(graph - reference))), k, graph))
    if len(candidates) + (n - 1 - closure) != connected:
        raise ValueError(("Connected count disagrees", row))
    closure_loss, last_k, closure_graph = candidates[-1]
    closure_ok = bool(recovers(closure_graph, REL_TOL * diameter))
    if last_k != closure or closure_ok != old_survival:
        raise ValueError(("Closure recovery disagrees", row, closure_ok))

    # In score order, the first recoverer is optimal. Compare with the
    # original full-search price only after finding the optimum directly.
    candidates.sort(key=lambda item: (item[0], item[1]))
    for loss, k, graph in candidates:
        survives = closure_ok if k == closure else recovers(graph, REL_TOL * diameter)
        if survives:
            price = (loss - candidates[0][0]) / diameter
            if not math.isclose(price, old_price, rel_tol=0, abs_tol=REL_TOL):
                raise ValueError(("Recovery price disagrees", row, price))
            gain = (closure_loss - loss) / diameter if closure_ok else None
            if (not closure_ok or gain > REL_TOL) and k >= closure:
                raise ValueError(("Expected smaller recovering count", row, k))
            gap = (loss - polygon_loss) / diameter
            return n, island, gain, len(candidates), simple, gap
    raise ValueError(("No feasible graph through closure", row))


def summary(data):
    # Fractions use draws where K recovers as denominator. Quantiles use
    # improving draws only. Round percentages well beyond displayed precision.
    good = [(i, gain) for _, i, gain, *_ in data if gain is not None]
    gap = np.array([row[-1] for row in data])
    simple = np.array([row[-2] for row in data])
    pct = np.percentile(gap, [0, 25, 50, 75]) * 100
    gains = [gain for _, gain in good if gain > REL_TOL]
    q1, med, q3 = np.percentile(gains, [25, 50, 75]) * 100
    return dict(
        eligible=len(data),
        graphs_through_closure=sum(row[3] for row in data),
        polygon_wins=int((gap > REL_TOL).sum()),
        simple_eligible=int(simple.sum()),
        simple_polygon_wins=int((gap[simple] > REL_TOL).sum()),
        polygon_advantage_pct_reference_diameter={
            name: round(float(value), 8)
            for name, value in zip(("min", "q1", "median", "q3"), pct)
        },
        closure_recovers=len(good),
        closure_fails=len(data) - len(good),
        improved=len(gains),
        improved_pct=round(100 * len(gains) / len(good), 8),
        improving_islands=len({i for i, g in good if g > REL_TOL}),
        gain_pct_reference_diameter=dict(
            q1=round(float(q1), 8), median=round(float(med), 8), q3=round(float(q3), 8)
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--write", action="store_true", help="regenerate the comparison JSON")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    rows = list(eligible_rows())
    if len(rows) != len({row[:3] for row in rows}):
        raise ValueError("Duplicate coastline draw")
    print(f"Checking {len(rows)} coastline draws with {args.workers} worker(s).", flush=True)
    if args.workers == 1:
        data = list(map(evaluate, rows))
    else:
        with mp.Pool(args.workers) as pool:
            data = pool.map(evaluate, rows, chunksize=5)
    by_size = {str(n): summary([row for row in data if row[0] == n])
               for n in sorted({row[0] for row in data})}
    result = dict(relative_tolerance=REL_TOL, by_size=by_size, pooled=summary(data))
    if not (result["pooled"]["polygon_wins"] == len(rows) == 3181
            and result["pooled"]["simple_polygon_wins"] == 2483):
        raise ValueError("Unexpected fixed-target polygon comparison")
    if args.write:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    elif result != json.loads(args.output.read_text()):
        raise ValueError(f"Coastline comparison differs from {args.output}")
    print(json.dumps(result, indent=2))
    print("PASS. All computed recovery prices agree with full search to tolerance.")


if __name__ == "__main__":
    main()
