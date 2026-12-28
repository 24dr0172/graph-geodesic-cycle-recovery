"""Verify the practical tables and new counts from the released records."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'experiments_phaseB'
RESULTS = HERE / 'results'
sys.path.insert(0, str(HERE))
from phaseB_runtime import cases, N_PER_CELL, REPEATS, SEED

def number(x):
    return f'{int(x):,}'.replace(',', '{,}')

def counts(out):
    summary = json.loads((RESULTS/'phaseB_search_reduction.json').read_text())
    ref = summary['references']
    assert ref['valid_coastline'] - ref['valid_both'] == len(ref['exceptions'])
    assert [(x['island'], x['n'], x['seed']) for x in ref['exceptions']] == [
        ('Honshu', 20, 32), ('Vancouver Island', 20, 20)]
    assert all(not x['coast_full_hasR'] and x['lstar_poly'] == 0 for x in ref['exceptions'])
    out['CoastBothValid'] = number(ref['valid_both'])
    for family, label in [('pinched','Pin'), ('coastline','Coast')]:
        x = summary[family]
        assert 0 < x['eligible'] <= x['draws']
        assert x['fraction_saved'] == 1 - x['restricted'] / x['full']
        out[label+'AllGraphs'] = number(x['full'])
        out[label+'ShortGraphs'] = number(x['restricted'])
        out[label+'SavedPct'] = f"{100*x['fraction_saved']:.1f}" + r'\%'
    assert summary['coastline']['draws'] == ref['valid_coastline']
    out['CoastBothEligible'] = number(summary['coastline']['eligible'])
    return {'CoastValidCoastAll': ref['valid_coastline'], 'CoastValidPolyAll': ref['valid_polygon'],
            'CoastPlanned': ref['planned'], 'FunnelPeanutRetained': summary['pinched']['draws'],
            'FunnelPeanutElig': summary['pinched']['eligible']}

def runtime(out, directory):
    meta = json.loads((directory/'phaseB_runtime.json').read_text())
    df = pd.read_csv(directory/'phaseB_runtime.csv', dtype={'shape':str})
    sample = pd.DataFrame(cases())
    keys = ['family','shape','n','seed']
    if directory == RESULTS:
        assert 'Ryzen 7 7445HS' in meta['cpu']
    assert meta['pairs_per_draw'] == REPEATS == 5
    assert meta['warmups_per_method'] == 1 and meta['pinched_per_cell'] == N_PER_CELL == 10
    assert meta['selection_seed'] == SEED and meta['order_seed'] == SEED+1
    assert meta['draws'] == len(sample) == 207 and set(meta['thread_limits'].values()) == {'1'}
    expected = sample.loc[sample.index.repeat(REPEATS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected,df[sample.columns],check_exact=True)
    assert np.array_equal(df.rep, np.tile(np.arange(1, REPEATS+1), len(sample)))
    # Confirm the recorded starting method for each draw as well as alternation.
    initial = np.random.default_rng(SEED + 1).integers(2, size=len(sample))
    assert np.array_equal(df.loc[df.rep == 1, 'first'].eq('full'), initial == 0)
    assert df['first'].isin(['restricted','full']).all()
    assert ((df['first']!=df['first'].shift()) | (df.rep==1)).all()
    assert (df.restricted_connected == df.connected - (df.n-1-df.K)).all()
    assert (df.restricted_connected >= 1).all()
    yes = df.feasible==1
    assert df.best_k.notna().equals(yes) and df.best_error.notna().equals(yes)
    assert (df.loc[yes,'best_k']<=df.K[yes]).all()
    assert (df.loc[yes,'best_k']>=(df.n-df.connected)[yes]).all()
    assert df.groupby(keys)[['best_k','best_error']].nunique(dropna=False).eq(1).all().all()
    # Verify feasibility, optimum and smallest exact minimiser on the timed E5 draws.
    g = pd.read_csv(ROOT/'results/e5/k_records.csv',float_precision='round_trip')
    best = (g[g.recovers==1].sort_values(['EM_orig','k']).drop_duplicates(['n','a','seed'])
            .set_index(['n','a','seed']))
    q = df[(df.family=='pinched') & (df.rep==1) & yes].copy()
    q['a'] = q['shape'].astype(float)
    q = q.join(best[['EM_orig','k']],on=['n','a','seed'])
    assert q.best_k.eq(q.k).all() and np.allclose(q.best_error,q.EM_orig,rtol=1e-12,atol=1e-12)
    times = ['full_ns','restricted_ns']
    assert df[times].gt(0).all().all() and np.isfinite(df[times]).all().all()
    per = df.groupby(keys)[times].median().reset_index()
    per['ratio'] = per.full_ns / per.restricted_ns
    out['TimingDraws'] = number(len(per))
    out['TimingPairs'] = number(len(df))
    out['TimingFeasible'] = number(sample.feasible.sum())
    for label, name in [('pinched','Pinched'),('coastline','Coastline')]:
        g = per[per.family==label]
        out[name+'Timed'] = number(len(g))
        out[name+'Ratio'] = f'{g.ratio.median():.2f}'
    print(f'{len(per)} draws, {len(df)} pairs. Restricted median faster on {(per.ratio>1).sum()} draws.')

def main():
    if not __debug__:
        raise SystemExit('Run without -O to enable checks.')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT.parent/'main-paper/practical.tex')
    p.add_argument('--runtime-dir',type=Path,default=RESULTS)
    args = p.parse_args()
    out = {}
    controls = counts(out)
    runtime(out, args.runtime_dir)
    source = ROOT.parent/'main-paper'
    existing = (source/'numbers.tex').read_text() + (source/'audit.tex').read_text()
    for key,value in controls.items():
        assert '\\newcommand{\\'+key+'}{'+number(value)+'}' in existing, key
    text = '% Generated by release/checks/practical_numbers.py from the saved measurements.\n'
    text += ''.join('\\newcommand{\\'+key+'}{'+val+'}\n' for key,val in out.items())
    if args.write:
        args.output.write_text(text)
    elif text != args.output.read_text():
        raise SystemExit('Mismatch in '+str(args.output))
    print('Verified search reduction, paired timings and coastline reference counts.')

if __name__ == '__main__':
    main()
