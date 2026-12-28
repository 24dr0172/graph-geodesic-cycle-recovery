"""Compare W1 and W2 with L-infinity ground costs on the exact star example."""

import argparse
import json
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path

from verify_star import K, S, Length, metric, n, persistence, require, root, zero

DEFAULT_OUTPUT = (Path(__file__).resolve().parent.parent / "experiments_phaseB"
                  / "results" / "star_wasserstein.json")


def square(length):
    terms = Counter()
    for left, lhs in length.a.items():
        for right, rhs in length.a.items():
            for radicand, coefficient in root(left * right).a.items():
                terms[radicand] += lhs * rhs * coefficient
    return Length(terms)


def assignment_costs(bars, reference):
    """Return each assignment as a list of twice its individual edge costs."""
    ref_birth, ref_death = reference
    delete = [death - birth for birth, death in bars]
    options = {"delete_reference": [ref_death - ref_birth, *delete]}
    for index, (birth, death) in enumerate(bars):
        endpoint = max(abs(birth - ref_birth), abs(death - ref_death))
        options[index] = [endpoint + endpoint, *delete[:index], *delete[index + 1:]]
    return options


def display(total, order):
    with localcontext() as ctx:
        ctx.prec = 32
        value = Decimal(total.lo + total.hi) / (2 * S)
        if order == 2:
            value = value.sqrt()
        return float(value / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    reference_bars, _, _ = persistence(metric(0))
    require(len(reference_bars) == 1, "one reference bar")
    reference = reference_bars[0]
    exact_scores = {1: {}, 2: {}}
    rows = []
    for k in range(1, n):
        distances = metric(k)
        if distances is None:
            continue
        bars, entry, filling = persistence(distances)
        costs = assignment_costs(bars, reference)
        row = {
            "k": k, "recovers": entry < filling,
            "ordered_entry": float(entry.display()), "ordered_filling": float(filling.display()),
            "bars": [[float(birth.display()), float(death.display())] for birth, death in bars],
        }
        for order in (1, 2):
            totals = {
                assignment: sum((cost if order == 1 else square(cost) for cost in edges), zero)
                for assignment, edges in costs.items()
            }
            optimum = min(totals.values())
            matches = [assignment for assignment, total in totals.items() if total == optimum]
            exact_scores[order][k] = optimum
            row[f"W{order}"] = display(optimum, order)
            row[f"W{order}_reference_matches"] = matches
            if k == 5:
                require(len(matches) == 1 and isinstance(matches[0], int), "unique off-diagonal match")
                require(bars[matches[0]][0] > filling, "matched bar starts after the ordered filling")
        rows.append(row)

    require([row["k"] for row in rows if row["recovers"]] == [K], "closure alone recovers")
    comparisons = {}
    for order, scores in exact_scores.items():
        for search, candidates in (("full", list(scores)), ("post_closure", [k for k in scores if k >= K])):
            ranked = sorted(candidates, key=scores.__getitem__)
            winner, runner_up = ranked[:2]
            require(winner == 5 and scores[winner] < scores[runner_up], "strict separation")
            comparisons[f"W{order}_{search}"] = {
                "unique_minimiser": winner,
                "next_best_k": [k for k in ranked[1:] if scores[k] == scores[runner_up]],
                "gap": display(scores[runner_up], order) - display(scores[winner], order),
            }
    report = {
        "ground_metric": "L_infinity", "orders": [1, 2], "closure_k": K,
        "reference_bar": [float(endpoint.display()) for endpoint in reference],
        "candidate_rows": rows, "comparisons": comparisons,
        "verification": "Exact radical comparisons of W1 and squared W2; displayed values are rounded.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
