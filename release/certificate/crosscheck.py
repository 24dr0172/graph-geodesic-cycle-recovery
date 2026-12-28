"""Regenerate the fixed-point ten-point geometry and cross-check the floating diagrams."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent / ".deps")]
from p2core import evaluate_cloud, dgm1, dgm1_reduction
import ripser


def check_bars(left, right, tol):
    if len(left) != len(right):
        raise ValueError(f"bar counts differ: {len(left)} and {len(right)}")
    if len(left):
        cost = np.abs(left[:, None, :] - right[None, :, :]).max(axis=2)
        matches = maximum_bipartite_matching(csr_matrix(cost <= tol), perm_type="column")
        if np.any(matches < 0):
            raise ValueError(f"no bijection of bars within endpoint tolerance {tol:g}")


def main():
    ten = json.loads((HERE / "certificate_10pt.json").read_text())
    fixed = json.loads(subprocess.check_output(["node", HERE / "ten_point_chords.js"]))
    if fixed["frac_ppm"] != ten["frac_ppm"] or len(fixed["chords"]) != len(ten["chords"]) or len(ten["chords"]) != 45:
        raise ValueError("ten-point input or chord count mismatch")
    diff = max(abs(c / 1e15 - w / 1e9) for c, w in zip(ten["chords"], fixed["chords"]))
    if diff >= 5e-6:
        raise ValueError(f"ten-point chord discrepancy {diff:g}")
    print(f"45 regenerated chords agree within {diff:.3e}")

    for filename in ("certificate_10pt.json", "certificate_7pt_orig.json"):
        cert = json.loads((HERE / filename).read_text())
        sample = evaluate_cloud(np.array(cert["frac_ppm"]) / 1e6, float(cert["a"]), keep_matrices=True)
        for k, metric in sample["_mats"].items():
            gudhi_bars = dgm1(metric, 1e-9)
            own = dgm1_reduction(metric, 1e-9)
            single = ripser.ripser(metric, distance_matrix=True, maxdim=1)["dgms"][1]
            single = single[(single[:, 1] - single[:, 0]) > 1e-6]
            try:
                check_bars(gudhi_bars, own, 1e-9)
                check_bars(gudhi_bars, single, 1e-6)
            except ValueError as error:
                raise ValueError(f"{filename}, k={k}: {error}") from error
        print(f"{filename}: three diagram implementations agree for every connected k")


if __name__ == "__main__":
    main()
