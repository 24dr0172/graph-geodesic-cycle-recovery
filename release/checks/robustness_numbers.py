"""Recount simple-polygon pairs, circle ties, dense failures and relative lifetime.

Read the individual records, including the scores of all connected counts.
Compare robustness.tex by default. Use --write for deliberate regeneration.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ['n', 'a', 'seed']
REL = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    return pd.read_csv(ROOT / name, float_precision='round_trip')


def num(x):
    return f'{int(x):,}'.replace(',', '{,}')


def classify(frame, col):
    grouped = frame.groupby(KEY)
    feasible = grouped.ok.any()
    best = grouped[col].transform('min')
    near = frame.loc[frame[col] <= best + REL * frame.diam_ref].groupby(KEY).ok
    some, every = near.any(), near.all()
    require(feasible.index.equals(every.index), 'Missing near-minimiser')
    return (int(every.sum()), int((some & ~every).sum()), int((feasible & ~some).sum()))


def candidates(draws, records):
    cols = KEY + ['kclose', 'diam_ref', 'n_connected', 'R_size']
    g = records.merge(draws[cols], on=KEY, validate='many_to_one')
    require(not g.duplicated(KEY + ['k']).any(), 'Duplicate count')
    groups = g.groupby(KEY)
    require(groups.ngroups == len(draws), 'Missing draw')
    sizes = groups.size()
    require(sizes.eq(groups.n_connected.first()).all(), 'Incomplete connected set')
    require(groups.k.min().eq(groups.n.first()-sizes).all() and
            groups.k.max().eq(groups.n.first()-1).all(), 'Count outside connected set')
    require(g.recovers.isin([0, 1]).all() and
            groups.recovers.sum().eq(groups.R_size.first()).all(), 'Bad recovery flags')
    require(np.isfinite(g[['EM_orig', 'ED_orig', 'diam_ref']]).all().all(), 'Nonfinite scores')
    g['ok'] = g.recovers == 1
    return g


def circle_mechanism(rows, circles, life):
    # Identify the failures from the truncated search before inspecting K.
    df = rows.merge(circles[KEY+['Lstar']], on=KEY, validate='many_to_one')
    df = df.merge(life[KEY+['k','lC','recovers']], on=KEY+['k'], how='left',
                  validate='one_to_one', suffixes=('', '_life'))
    require(df.recovers.eq(df.recovers_life).all() and np.isfinite(df.lC).all(), 'Circle alignment')
    require(df.loc[df.k==df.kclose,'ok'].all(), 'Closure does not recover on a valid circle')
    failed = 0
    for key, group in df.groupby(KEY):
        K = group.kclose.iloc[0]
        tol = REL*group.diam_ref.iloc[0]
        length = group.Lstar.iloc[0]
        cut = group[group.k <= K]
        near = cut[cut.ED_orig <= cut.ED_orig.min()+tol]
        if near.ok.any():
            continue
        failed += 1
        at_k = cut[cut.k==K].iloc[0]
        require(at_k.lC > length+tol and at_k.ED_orig > length/2+tol, (key, 'closure'))
        full = group[group.ED_orig <= group.ED_orig.min()+tol]
        require((full.ok & (full.k>K)).any() and
                ((~full.ok) & (full.k<K) & full.k.isin(near.k)).any(), (key, 'tie'))
        require(((full.ED_orig-length/2).abs() <= tol).all() and
                (full.maxpers_orig <= length+2*tol).all(), (key, 'deletion cost'))
    require(failed==30, 'Unexpected count of truncated failures')


def score_slack(draws, records):
    # Vary only the near-minimum tolerance. Hold survival and diagrams fixed.
    g = candidates(draws[draws.R_size>0], records).sort_values(KEY+['k'])
    for col in ['EM_orig','ED_orig']:
        minimum = g.groupby(KEY)[col].transform('min')
        baseline = None
        for slack in [0, 1e-12, REL, 1e-6]:
            near = g[g[col] <= minimum + slack*g.diam_ref]
            outcomes = near.groupby(KEY).ok.agg(['all','any','first','last'])
            if baseline is None:
                baseline = outcomes
            require(len(outcomes)==1875 and baseline.equals(outcomes), (col, slack, 'tie sensitivity'))


def synthetic(out):
    clouds = read('results/e5/clouds_with_kclose.csv')
    graphs = read('results/e5/k_records.csv')
    circles = clouds.query('a == 0 and ref_recovers == 1')
    g = candidates(circles, graphs)
    full = classify(g, 'ED_orig')
    through = classify(g[g.k <= g.kclose], 'ED_orig')
    require(full == (717, 38, 0) and through == (717, 8, 30), 'Circle outcomes')
    require(len(circles) == sum(full) == sum(through) == 755, 'Circle denominators')
    life = read('results/e11/k_lifetimes.csv')
    circle_mechanism(g, circles, life)
    out.update(CircleMixed=num(full[1]), CircleThroughFail=num(through[2]))

    dense = read('results/e13/clouds.csv')
    require(len(dense) == 300 and dense.n.eq(200).all() and
            set(dense.a) == {0.6, 0.8, 0.9} and set(dense.seed) == set(range(100)) and
            dense.ref_recovers.eq(1).all() and dense.Lstar_rel.ge(.10).all(),
            'Dense design or filter')
    g = candidates(dense, read('results/e13/k_records.csv'))
    em, ed = [classify(g, col) for col in ['EM_orig', 'ED_orig']]
    require((em, ed) == ((282, 14, 4), (269, 31, 0)), 'Dense full outcomes')
    for col in ['EM_orig', 'ED_orig']:
        require(classify(g[g.k >= g.kclose], col) == (300, 0, 0), 'Dense post-closure outcomes')
    out.update(DenseDraws=num(len(dense)), DenseMetricFails=num(em[2]))
    print(f'Dense: {len(g)} graphs. Full EM {em}, ED {ed}. Circles: ED {full}, through K {through}.')

    retained = clouds.query('a > 0 and ref_recovers == 1 and Lstar_rel >= .10')
    score_slack(retained, graphs)
    keys = KEY + ['k']
    joined = graphs.merge(life[keys+['lC', 'diam', 'recovers']], on=keys,
                          validate='one_to_one', suffixes=('', '_life'))
    g = candidates(retained, joined)
    require(g.recovers.eq(g.recovers_life).all() and (g.diam > 0).all(), 'Lifetime alignment')
    g['ok'] &= g.lC / g.diam >= .10 - 1e-12
    feasible = g.groupby(KEY).ok.any()
    restricted = g[g.k <= g.kclose].groupby(KEY).ok.any()
    require(feasible.index.equals(restricted.index), 'Missing search through closure')
    lost = feasible & ~restricted
    require((len(feasible), feasible.sum(), restricted.sum(), lost.sum()) ==
            (2184, 1616, 1613, 3), 'Relative lifetime test')
    out.update(RelFeasible=num(feasible.sum()), RelLost=num(lost.sum()))
    print(f'Relative threshold: {feasible.sum()} feasible, {lost.sum()} lost through closure.')


def coast(out):
    c = read('experiments_phaseB/results/phaseB_coastlines_samples.csv')
    keys = ['island_id', 'n', 'seed']
    require(len(c) == 4350 and not c.duplicated(keys).any(), 'Coastline design')
    simple = c[c.sample_poly_simple == 1]
    eligible = simple.query('ref_rec_coast == 1 and coast_full_hasR == 1')
    require(eligible.ref_rec_poly.eq(1).all() and eligible.poly_full_hasR.eq(1).all(),
            'Paired reference validity or feasibility')
    rows = []
    for n, g in eligible.groupby('n'):
        failures = []
        for ref in ('coast', 'poly'):
            label = g[ref+'_full_EM_oc'] == 'failure'
            price = g[ref+'_full_EM_d']
            require(np.isfinite(price).all() and (price > REL).eq(label).all(),
                    f'{n} {ref} incompatible normalised price')
            failures.append(int(label.sum()))
        rows.append([int(n), len(g), *failures])
    require(rows == [[20, 651, 296, 84], [40, 906, 364, 190], [80, 926, 320, 182]],
            'Simple paired coastline counts')
    out.update(SimplePaired=num(len(eligible)))
    out['SimpleFailureRows'] = '\n'.join(' & '.join(map(str, row)) + r' \\' for row in rows)
    print('Simple coastline pairs (size, eligible, coastline failures, polygon failures):', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT.parent/'main-paper/robustness.tex')
    args = parser.parse_args()
    out = {}
    synthetic(out)
    coast(out)
    text = '% Generated by release/checks/robustness_numbers.py --write\n'
    text += ''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k, v in out.items())
    if args.write:
        args.output.write_text(text)
    require(args.output.read_text() == text, f'Incorrect numbers in {args.output}')
    print(f'PASS. {len(out)} robustness macros verified.')
