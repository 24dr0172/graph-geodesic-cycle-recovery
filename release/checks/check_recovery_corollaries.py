"""Recompute the post-closure endpoint test and the sufficient diagram margin.

Run from release/ with python3 checks/check_recovery_corollaries.py.
Use --write to replace experiments_phaseB/results/recovery_corollaries.json.
The supplied E5 scores fix the near-minimisers. E11 provides lifetime traces.
On every graph relevant to the support test we reconstruct the geometry,
test arc support directly in both directions, and solve the independent
dual equations over F2 at entry. These are numerical checks of the finite
study, not a substitute for the proofs.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'experiments_phaseB/results/recovery_corollaries.json'
sys.path.insert(0, str(ROOT / 'src'))
from p2core import curve_points
from p2omega import arc_supported

ID = ['n', 'a', 'seed']
KEY = ID + ['k']
REL = 1e-9
ALT = [1e-12, 1e-6]


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def load_rows():
    def read(name):
        return pd.read_csv(ROOT / 'results' / name, float_precision='round_trip')
    c = read('e5/clouds_with_kclose.csv')
    c = c[(c.a > 0) & (c.ref_recovers == 1) & (c.Lstar_rel >= .1)]
    e5 = read('e5/k_records.csv')
    e11 = read('e11/k_lifetimes.csv')
    g = e5.merge(c[ID + ['diam_ref', 'Lstar', 'kclose', 'n_connected', 'R_size']],
                 on=ID, validate='many_to_one')
    g = g.merge(e11[KEY + ['recovers', 'bC', 'dC', 'lC']], on=KEY, how='left',
                suffixes=('', '_e11'), validate='one_to_one').sort_values(KEY)
    require(len(g) == c.n_connected.sum(), 'Missing E5 graphs')
    require(np.isfinite(g[['EM_orig', 'ED_orig', 'bC', 'dC', 'lC']]).all().all(),
            'Non-finite score or missing E11 lifetime')
    require(g.recovers.isin([0, 1]).all() and g.recovers.eq(g.recovers_e11).all(),
            'E5/E11 recovery mismatch')
    require(((g.dC - g.bC - g.lC).abs() <= REL*g.diam_ref).all(), 'Lifetime mismatch')
    for rel in [REL] + ALT:
        require(g.recovers.eq(g.lC > rel*g.diam_ref).all(), f'Unstable survival label at {rel}')
    t = g.groupby(ID)
    require(t.ngroups == len(c) and t.size().eq(t.n_connected.first()).all()
            and t.recovers.sum().eq(t.R_size.first()).all(), 'Incomplete sample group')
    require(g.k.ge(g.n - g.n_connected).all() and g.k.lt(g.n).all(), 'Wrong connected range')
    return c, g


def near(g, loss):
    m = g.groupby(ID)[loss].transform('min')
    chosen = g[loss] <= m + REL*g.diam_ref
    for rel in ALT:
        other = g[loss] <= m + rel*g.diam_ref
        if loss == 'ED_orig':
            require(chosen.eq(other).all(), f'Bottleneck near-minimiser set changed at {rel}')
        else:
            # With the wider metric tolerance seven counts join one tie.
            # Check each classification, without asserting identical sets.
            original = g.loc[chosen].groupby(ID).recovers.agg(['min', 'max'])
            varied = g.loc[other].groupby(ID).recovers.agg(['min', 'max'])
            require(original.equals(varied), f'Metric classification changed at {rel}')
    return g.loc[chosen]


def endpoints(g, n_samples):
    post = g[g.k >= g.kclose]
    group = post.groupby(ID)
    require(group.ngroups == n_samples and group.k.min().eq(group.kclose.first()).all(),
            'Closure absent in some sample')
    require((group.lC.diff().fillna(0) <= REL*post.diam_ref).all()
            and (group.recovers.diff().fillna(0) <= 0).all(), 'Loss followed by recovery')
    feasible = group.recovers.max().astype(bool)
    require(feasible.eq(group.recovers.first()).all(), 'Closure disagrees with feasibility')
    out = dict(graphs=len(post), feasible=int(feasible.sum()), infeasible=int((~feasible).sum()))
    for name, loss in [('metric', 'EM_orig'), ('diagram', 'ED_orig')]:
        tied = near(post, loss).groupby(ID).recovers
        # Test both equivalences on all samples, including infeasible searches.
        require(tied.first().equals(tied.max()) and tied.last().equals(tied.min()),
                f'Endpoint test failed for {loss}')
        lo, hi = tied.first().astype(bool), tied.last().astype(bool)
        out[name] = {'all': int(hi.sum()), 'mixed': int((lo & ~hi).sum()),
                     'none': int((feasible & ~lo).sum())}
        require(sum(out[name].values()) == out['feasible'], 'Classification mismatch')
    return out


@lru_cache(maxsize=4)
def triples(n):
    i, j, h = np.ogrid[:n, :n, :n]
    return np.nonzero((i < j) & (j < h))


def reference_bar(f, length):
    """Compute the sole positive reference interval from the circular gaps."""
    i, j, h = triples(len(f))
    birth = np.diff(np.r_[f, f[0]+1]).max()
    death = min(.5, np.maximum.reduce([f[j]-f[i], f[h]-f[j], 1-(f[h]-f[i])]).min())
    require(birth < death, 'Nonpositive reference interval')
    return birth*length, death*length


def graph_geometry(n, a, seed):
    f = np.sort(np.random.default_rng([2026, n, seed]).random(n))
    X, length = curve_points(a, f)
    C = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    # A stable double argsort gives one-based non-self ranks since self ranks zero.
    ranks = np.argsort(np.argsort(C, axis=1, kind='stable'), axis=1, kind='stable')
    return C, np.minimum(ranks, ranks.T), reference_bar(f, length)


def distances(C, A):
    """Dense Floyd-Warshall update independent of the study's sparse solver."""
    d = np.where(A, C, np.inf)
    np.fill_diagonal(d, 0.)
    for v in range(len(C)):
        d = np.minimum(d, d[:, v, None]+d[None, v, :])
    return d


def required_slack(A, C, D):
    """Largest relative excess after optimising the support arc for each edge.

    For fixed endpoints u,v and an arc, both the largest step on the arc and
    the lesser of the two endpoint eccentricities must be <= the chord.
    Including the chord itself in the maximum gives nonnegative required slack.
    """
    n = len(A)
    biggest = 0.
    for u, v in zip(*np.triu(A, 1).nonzero()):
        if v == u+1 or (u == 0 and v == n-1):
            continue  # The one-step arc itself works.
        limit = C[u, v]
        best = np.inf
        for step in (1, -1):
            p = u
            longest = from_u = from_v = 0.
            while p != v:
                q = (p+step) % n
                longest = max(longest, C[p, q])
                from_u = max(from_u, D[u, q])
                from_v = max(from_v, D[v, p])
                p = q
            best = min(best, max(longest, min(from_u, from_v)))
            if best <= limit:
                break
        biggest = max(biggest, best/limit - 1)
    return biggest


def survives_at_entry(D, tol):
    """Solve for a binary edge cochain evaluating to 1 on C and 0 on triangles.

    Such a cochain exists iff C is outside the span of triangle boundaries.
    This tests dual feasibility with little-end pivots, independently of the
    primal triangle-boundary reduction used to create the original labels.
    """
    n = len(D)
    i = np.arange(n)
    b = D[i, (i+1) % n].max()
    edges = D <= b+tol
    np.fill_diagonal(edges, False)
    bit, basis = {}, {}
    for j, (u, v) in enumerate(zip(*np.triu(edges, 1).nonzero())):
        bit[u, v] = bit[v, u] = 1 << j
    c = sum(bit[u, (u+1) % n] for u in range(n))
    for u in range(n):
        for v in np.flatnonzero(edges[u, u+1:]) + u+1:
            for w in np.flatnonzero(edges[u, v+1:] & edges[v, v+1:]) + v+1:
                row = bit[u, v] ^ bit[v, w] ^ bit[u, w]
                while row:
                    pivot = row & -row
                    if pivot not in basis:
                        basis[pivot] = row
                        break
                    row ^= basis[pivot]
    # All previous equations have right-hand side zero. The final equation
    # evaluates C to 1. Its reduction to 0 = 1 is the only inconsistency.
    while c:
        pivot = c & -c
        if pivot not in basis:
            return b, True
        c ^= basis[pivot]
    return b, False


def diagram_margin(g):
    ties = near(g, 'ED_orig')
    h = ties.groupby(ID)
    error, diameter, lifetime = h.ED_orig.min(), h.diam_ref.first(), h.Lstar.first()
    margin = error + REL*diameter < lifetime/2
    for rel in ALT:
        require(margin.eq(error + rel*diameter < lifetime/2).all(), 'Unstable diagram margin')
    require((h.R_size.first()[margin] > 0).all(), 'Some margin passes are infeasible')
    # Arc support requires every consecutive edge. Reject any group containing
    # a pre-closure near-minimiser before doing the direct geometric checks.
    possible = margin & (h.k.min() >= h.kclose.first())
    out = dict(strict_successes=int(h.recovers.min().sum()), margin=int(margin.sum()),
               all_at_or_after_closure=int(possible.sum()), checked_graphs=0,
               certified=0, certified_graphs=0, lifetime_bound_violations=0)
    for key, candidates in h:
        if not possible.loc[key]:
            continue
        C, ranks, (birth, death) = graph_geometry(*key)
        n = len(C)
        i = np.arange(n)
        require(ranks[i, (i+1) % n].max() == candidates.kclose.iloc[0], (key, 'closure'))
        tol = REL * diameter.loc[key]
        require(abs(death-birth-lifetime.loc[key]) <= tol, (key, 'reference'))
        passes = []
        for row in candidates.itertuples():
            A = (ranks > 0) & (ranks <= row.k)
            D = distances(C, A)
            b, survives = survives_at_entry(D, tol)
            require(survives == row.recovers and abs(b-row.bC) <= tol, (key, row.k, 'boundary'))
            slack = required_slack(A, C, D)
            supported = slack <= 1e-12
            for rel in [0., 1e-12, 1e-10]:
                require(supported == arc_supported(A, C, D, rel=rel),
                        (key, row.k, 'support definition', rel))
            require((slack <= 0) == (slack <= 1e-10), (key, row.k, 'support sensitivity'))
            passes.append(supported)
            out['checked_graphs'] += 1
            if supported:
                require(survives and row.nbars_orig == 1, (key, row.k, 'one-bar recovery'))
                score = max(abs(birth-row.bC), abs(death-row.dC))
                require(abs(score-row.ED_orig) <= tol, (key, row.k, 'endpoint cost'))
                if row.lC + tol < row.Lstar - 2*row.ED_orig:
                    out['lifetime_bound_violations'] += 1
        if all(passes):
            out['certified'] += 1
            out['certified_graphs'] += len(passes)
    require(out['lifetime_bound_violations'] == 0, 'Quantitative lifetime bound failed')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='update the saved JSON')
    args = parser.parse_args()
    c, g = load_rows()
    out = dict(retained=len(c), eligible=int((c.R_size>0).sum()),
               post_closure=endpoints(g, len(c)), diagram_margin=diagram_margin(g),
               protocol=dict(relative_tolerance=REL, score_sensitivity=ALT,
                             arc_support_relative_slack=1e-12, arc_slack_range=[0, 1e-10]))
    data = json.dumps(out, indent=2, allow_nan=False)
    if args.write:
        OUTPUT.write_text(data + '\n')
    else:
        require(out == json.loads(OUTPUT.read_text()), f'Counts disagree with {OUTPUT}')
    print(data)
    print('PASS. Endpoints, post-closure survival, arc support, boundary equations and lifetime bound.')


if __name__ == '__main__':
    main()
