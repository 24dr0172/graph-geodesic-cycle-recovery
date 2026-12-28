"""Check all simple polygons and reconstruct the paired comparison through K.

Segment orientation is exact for the binary coordinates. Shorter-arc matrices
and Floyd-Warshall distances are rebuilt independently. The sampling routine
and the binary boundary test are shared with the study.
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
STUDY = ROOT / 'experiments_phaseB'
sys.path[:0] = [str(STUDY), str(ROOT/'src'), str(ROOT/'.deps')]
from phaseB_coastlines import sample_island
from p2core import recovers


def simple_polygon(x):
    # All denominators are powers of two. Use the largest as a common denominator.
    fractions = [float(v).as_integer_ratio() for v in x.ravel()]
    scale = max(b for _, b in fractions)
    coords = [a*(scale//b) for a, b in fractions]
    start = list(zip(coords[::2], coords[1::2]))
    end = start[1:] + start[:1]
    if len(set(start)) < len(start):
        return False

    def orient(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

    # Check non-adjacent pairs with overlapping bounding boxes. Include touches.
    lo = np.minimum(x, np.roll(x, -1, axis=0))
    hi = np.maximum(x, np.roll(x, -1, axis=0))
    mask = np.all(lo[:, None, :] <= hi[None, :, :], axis=2)
    for i, j in zip(*np.where(np.triu(mask & mask.T, k=2))):
        if i == 0 and j == len(x)-1:
            continue
        a, b, c, d = start[i], end[i], start[j], end[j]
        if orient(a,b,c)*orient(a,b,d) <= 0 and orient(c,d,a)*orient(c,d,b) <= 0:
            return False
    for i, b in enumerate(start):
        a, c = start[i-1], end[i]
        if not orient(a,b,c) and sum((m-q)*(p-q) for m,q,p in zip(a,b,c)) > 0:
            return False  # adjacent backtracking
    return True


def arcs(t, length):
    d = np.abs(t[:, None]-t[None, :])
    return np.minimum(d, length-d)


def reconstruct(row):
    n = row['n']
    key = row['island_id'], n, row['seed']
    _, x, t, length, _ = sample_island(key)
    simple = simple_polygon(x)
    if simple != row['sample_poly_simple']:
        raise ValueError((key, 'simplicity'))
    if not simple:
        return 0
    chord = cdist(x, x)
    i = np.arange(n)
    path = np.r_[0, np.cumsum(chord[i, (i+1) % n])]
    refs = {'coast': arcs(t, length), 'poly': arcs(path[:-1], path[-1])}
    for tag, ref in refs.items():
        if recovers(ref, 1e-9*ref.max()) != row['ref_rec_'+tag]:
            raise ValueError((key, tag, 'reference validity'))
    if not row['ref_rec_coast']:
        return 0

    ranks = np.argsort(np.argsort(chord, axis=1, kind='stable'), axis=1, kind='stable')
    sym = np.minimum(ranks, ranks.T)
    closure = sym[i, (i+1) % n].max()
    if closure != row['kclose']:
        raise ValueError((key, 'closure index'))
    candidates = []
    for k in range(1, closure+1):
        d = shortest_path(np.where(sym <= k, chord, np.inf), method='FW', directed=False)
        if np.isfinite(d).all():
            candidates.append(d)
    # Theorem 1 and Proposition 4 preserve both minima through closure.
    for tag, ref in refs.items():
        errors = np.abs(np.asarray(candidates)-ref).max(axis=(1, 2))
        winner = next((j for j in np.argsort(errors) if recovers(candidates[j], 1e-9*ref.max())), None)
        if (winner is not None) != bool(row[tag+'_full_hasR']):
            raise ValueError((key, tag, 'feasibility'))
        if winner is None:
            continue
        price = (errors[winner]-errors.min()) / ref.max()
        if not abs(row[tag+'_full_EM_d']-price) <= 1e-9:
            raise ValueError((key, tag, 'price'))
        if (price > 1e-9) != (row[tag+'_full_EM_oc'] == 'failure'):
            raise ValueError((key, tag, 'strict failure'))
    return len(candidates)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Use a positive number of workers.')
    rows = pd.read_csv(STUDY/'results/phaseB_coastlines_samples.csv',
                       float_precision='round_trip').to_dict('records')
    with Pool(args.workers) as pool:
        total = sum(pool.imap_unordered(reconstruct, rows, chunksize=16))
    if (len(rows), total) != (4350, 19413):
        raise ValueError(('Coverage', len(rows), total))
    print(f'PASS. {len(rows)} polygons and {total} connected graphs through closure.')
