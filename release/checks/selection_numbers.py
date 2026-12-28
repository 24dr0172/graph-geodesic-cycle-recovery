"""Verify selection.tex, including the full Figure 1 search and paired controls.

Run from release with assertions enabled. Use --write to generate this file.
Run the corollary check before this script. See README.md.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments_phaseB'
STUDIES = EXP / 'results'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / '.deps'), str(EXP)]
from p2core import (chords, knn_order, closure_index, orknn_metric, b_C, d_C,
                    dgm1, dgm1_reduction, recovers, bottleneck, REL_TOL)


def raw(name):
    return pd.read_csv(name, float_precision='round_trip')


def num(n):
    return f'{int(n):,}'.replace(',', '{,}')


def row(*entries):
    return ' & '.join(map(str, entries)) + r' \\'


def rate(a, n):
    return f'{100*a/n:.1f}' + r'\%'


def fig_one(out):
    from phaseB_coastlines import sample_island
    island, X, t, perimeter, _ = sample_island((5, 40, 44))
    assert island['name'] == 'Great Britain'
    d = np.abs(t[:, None]-t[None, :])
    ref = np.minimum(d, perimeter-d)
    tol = REL_TOL*ref.max()
    base = dgm1(ref, tol)
    assert len(base) == 1
    C = chords(X)
    order = knn_order(C)
    assert closure_index(order) == 6
    rows = []
    for k in range(1, len(X)):
        D = orknn_metric(C, order, k)
        if D is None:
            continue
        bars = dgm1(D, tol)
        direct = dgm1_reduction(D, tol)
        assert direct.shape == bars.shape
        assert np.allclose(direct, sorted(bars.tolist()), rtol=0, atol=tol) if len(bars) else not len(direct)
        rows.append((k, np.abs(D-ref).max(), bottleneck(bars, base), recovers(D, tol)))
        if k in (5, 6):
            assert len(bars) > 0
            u, v = max(bars, key=lambda pair: pair[1]-pair[0])
            assert (round(u, 2), round(v, 2)) == (189.94, 361.41)
            assert abs((d_C(D, tol)-b_C(D)) - (0 if k == 5 else 123.15)) < .005
    df = pd.DataFrame(rows, columns=['k','em','ed','yes'])
    assert df.k.tolist() == list(range(3, 40))
    assert df.k[df.yes].tolist() == list(range(6, 40))
    assert df.k[df.em <= df.em.min()+tol].tolist() == [3, 4]
    assert df.ed.max()-df.ed.min() <= tol and abs(df.ed.min()-878.78) < .005
    best = df.em[df.yes].min()
    assert df.k[(df.em == best) & df.yes].min() == 6
    assert df.em.iloc[0] == df.em.iloc[1] == df.em.min()
    assert df.ed[df.yes].min() == df.ed.min()
    assert np.allclose([b_C(orknn_metric(C, order, k)) for k in (5, 6)],
                       [389.86, 238.26], atol=.005, rtol=0)
    out.update(GBConnected=num(len(df)), GBMetric=f'{df.em.min():,.2f}'.replace(',', '{,}'),
               GBRecover=f'{best:,.2f}'.replace(',','{,}'), GBPrice=f'{best-df.em.min():.2f}')


def synthetic(out):
    ids = ['n','a','seed']
    c = raw(ROOT/'results/e5/clouds_with_kclose.csv').query(
        'a>0 and ref_recovers==1 and Lstar_rel>=0.1')
    assert c.poly_recovers.eq(1).all()
    e = c[c.R_size>0]
    g = raw(ROOT/'results/e5/k_records.csv').merge(e, on=ids, validate='many_to_one')
    g = g.sort_values(ids+['k'])
    g['diagram'] = g.ED_orig <= g.groupby(ids).ED_orig.transform('min') + REL_TOL*g.diam_ref
    g['metric'] = g.EM_orig <= g.groupby(ids).EM_orig.transform('min') + REL_TOL*g.diam_ref
    d = g[g.diagram].groupby(ids).recovers
    m = g[g.metric].groupby(ids).recovers
    assert len(d.max()) == len(m.max()) == len(e)
    out.update(AbsMetric=rate(m.max().eq(0).sum(),len(e)),
               AbsDiagram=rate(d.max().eq(0).sum(),len(e)),
               StrictDiagramFull=num(d.max().eq(0).sum()))
    allk = g[g.k==g.n-1].set_index(ids).recovers
    assert allk.index.equals(d.first().index)
    assert (d.last()>=allk).all()
    out['PinRuleRow'] = row('Pinched curves',num(len(e)),num((1-d.first()).sum()),
                            num((1-d.last()).sum()),num((1-allk).sum()),num((d.last()-allk).sum()))
    complete = g[g.recovers==1].groupby(ids).EM_orig.min()
    e = e.set_index(ids).sort_index()
    delta = (complete - e.poly_EM_orig) / e.diam_ref
    assert len(delta)==len(e) and (delta >= -REL_TOL).all()
    k = g[(g.k==g.kclose) & g.recovers.eq(1)].set_index(ids)
    saved = (k.EM_orig-complete.loc[k.index])/k.diam_ref
    assert (saved>=-REL_TOL).all()
    out.update(PolyTies=num((delta.abs()<=REL_TOL).sum()), PolyBetter=num((delta>REL_TOL).sum()),
               BetterThanClosure=num((saved>REL_TOL).sum()))
    result = json.loads((STUDIES/'recovery_corollaries.json').read_text())
    post = result['post_closure']
    assert post['feasible']==len(k) and post['infeasible']==len(c)-len(k)
    for col, label in [('EM_orig','metric'),('ED_orig','diagram')]:
        a = g[g.k>=g.kclose].merge(k.reset_index()[ids], on=ids, validate='many_to_one')
        b = a[a[col] <= a.groupby(ids)[col].transform('min')+REL_TOL*a.diam_ref].groupby(ids).recovers
        assert (b.min()==b.last()).all() and (b.max()==b.first()).all()
        check = post[label]
        assert (b.min().sum(),(b.max()!=b.min()).sum(),(1-b.max()).sum()) == tuple(
            check[key] for key in ['all','mixed','none'])
    margin = result['diagram_margin']
    assert margin['strict_successes']==d.min().sum() and not margin['lifetime_bound_violations']
    out.update(DiagramAll=num(d.min().sum()), DiagramCertified=num(margin['certified']),
               DiagramMarginOnly=num(margin['margin']),DiagramAfterK=num(margin['all_at_or_after_closure']))


def measured(out):
    keys = ['island_id','n','seed']
    c = raw(STUDIES/'phaseB_coastlines_samples.csv')
    rv = raw(STUDIES/'complete_coastlines.csv')
    assert (rv.largest_k == rv.n-1).all()
    v = c.query('ref_rec_coast==1 and coast_full_hasR==1')
    w = v.merge(rv[keys+['largest_recovers']],on=keys,validate='one_to_one')
    assert len(w)==len(v)==3181 and w.ref_rec_poly.eq(1).all()
    a, b = w.coast_full_EM_oc.eq('failure'), w.poly_full_EM_oc.eq('failure')
    assert w.loc[~a & b,'coast_full_EM_oc'].eq('tie').all()
    assert not w.coast_full_ED_oc.eq('failure').any()
    sm, lg = w.coast_full_ED_sm, w.coast_full_ED_lg
    full = 1-w.largest_recovers.astype(int)
    assert (lg<=full).all()
    out.update(CoastResolved=num((a&~b).sum()), CoastNew=num((~a&b).sum()),
               CoastPersistent=num((a&b).sum()), CoastChoiceSaved=num((sm>lg).sum()),
               CoastChoiceNew=num((sm<lg).sum()),
               CoastRuleRow=row('Coastlines',num(len(w)),num(sm.sum()),num(lg.sum()),
                                num(full.sum()),num((full-lg).sum())))


def main():
    if not __debug__:
        raise SystemExit('Use Python without -O to enable checks.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write', action='store_true')
    p.add_argument('--output',type=Path,default=ROOT.parent/'main-paper/selection.tex')
    args=p.parse_args()
    out={}
    for func in [fig_one,measured,synthetic]:
        func(out)
    text='% Generated by release/checks/selection_numbers.py --write\n'
    text+=''.join('\\newcommand{\\'+key+'}{'+val+'}\n' for key,val in out.items())
    if args.write:
        args.output.write_text(text)
    elif args.output.read_text()!=text:
        raise SystemExit(f'Difference in {args.output}')
    print(f'PASS. {len(out)} selection macros matched. Figure 1 rebuilt for every connected count.')


if __name__=='__main__':
    main()
