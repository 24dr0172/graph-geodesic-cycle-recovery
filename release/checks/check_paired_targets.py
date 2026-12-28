"""Reconstruct the effect of switching the target on eligible coastline draws.

Check the entry complexes at both numerical tolerances on every candidate.
For every strict polygon-target diagram failure, also recompute full Rips
diagrams without edge collapse and check the two near-minimiser sets.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments_phaseB"
sys.path[:0] = [str(STUDY), str(ROOT / "src"), str(ROOT / ".deps")]
from phaseB_coastlines import sample_island
from p2core import b_C, bottleneck, dgm1, recovers, REL_TOL


def cycle_metric(t, length):
    arc = np.abs(t[:, None]-t[None, :])
    return np.minimum(arc, length-arc)


def positive(bars, tol):
    return bars[bars[:, 1]-bars[:, 0] > tol]


def check(row):
    n = row['n']
    key = (row['island_id'], n, row['seed'])
    _, X, t, length, _ = sample_island(key)
    C = cdist(X, X)
    i = np.arange(n)
    path = np.r_[0, np.cumsum(C[i, (i+1) % n])]
    targets = {'coast': cycle_metric(t, length), 'poly': cycle_metric(path[:-1], path[-1])}
    tolerances = {tag: REL_TOL*ref.max() for tag, ref in targets.items()}
    for tag, ref in targets.items():
        if abs(ref.max()-row['diam_'+tag]) > tolerances[tag]:
            raise ValueError((key, tag, 'diameter'))
    low, high = sorted(tolerances.values())
    ranks = C.argsort(kind='stable', axis=1).argsort(kind='stable', axis=1)
    ranks = np.minimum(ranks, ranks.T)
    exceptional = row['poly_full_ED_oc'] == 'failure'
    reference_bars = {tag: dgm1(ref, 0) for tag, ref in targets.items()} if exceptional else {}
    candidates = []
    first = n-row['n_connected']
    # Adding neighbours preserves connectivity.
    for k in range(max(1, first-1), n):
        D = shortest_path(np.where(ranks <= k, C, np.inf), method='FW', directed=False)
        connected = np.isfinite(D).all()
        if connected != (k >= first):
            raise ValueError((key, k, 'connectivity'))
        if not connected:
            continue
        entry = b_C(D)
        # Equal edge sets give equal flag complexes at the two entry tests.
        if np.any((entry+low < D) & (D <= entry+high)):
            raise ValueError((key, k, 'entry complexes differ'))
        if exceptional:
            candidates.append((k, recovers(D, low), dgm1(D, 0)))
    if exceptional:
        for tag, expected in [('coast', 'tie'), ('poly', 'failure')]:
            if row[tag+'_full_ED_oc'] != expected:
                raise ValueError((key, tag, 'incorrect transition'))
            # Also keep the tolerance common across the two targets in turn.
            for tol in (low, high):
                ref = positive(reference_bars[tag], tol)
                costs = [bottleneck(positive(bars, tol), ref) for _, _, bars in candidates]
                near = [ok for (_, ok, _), v in zip(candidates, costs) if v <= min(costs)+tol]
                if not near or any(near) != (tag == 'coast') or all(near):
                    raise ValueError((key, tag, tol, 'diagram classification'))
                if tol == tolerances[tag]:
                    for rule, flag in [('sm', near[0]), ('lg', near[-1])]:
                        if int(not flag) != row[tag+'_full_ED_'+rule]:
                            raise ValueError((key, tag, rule, 'extreme choice'))
    return n-first, int(exceptional), len(candidates)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Use a positive number of workers.')
    df = pd.read_csv(STUDY/'results/phaseB_coastlines_samples.csv', float_precision='round_trip')
    rows = df.query('ref_rec_coast==1 and coast_full_hasR==1').to_dict('records')
    with Pool(args.workers) as pool:
        totals = tuple(np.sum(pool.map(check, rows, chunksize=8), axis=0))
    if (len(rows), *totals) != (3181, 152833, 15, 469):
        raise ValueError(('Coverage', len(rows), totals))
    print(f'PASS. Identical entry complexes on {totals[0]} candidates. Rechecked {totals[2]} '
          f'diagrams on {totals[1]} mixed-to-strict transitions.')
