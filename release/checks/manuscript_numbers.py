"""Build or verify audit.tex from saved study rows and summary files.

The --write option updates this file. By default check it without writing.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results'
STUDIES = ROOT / 'experiments_phaseB' / 'results'
KEY = ['a','n','seed']


def count(n):
    return f'{int(n):,}'.replace(',', '{,}')


def pct(x):
    return f'{100*x:.1f}'


def row(*cells):
    return ' & '.join(map(str,cells)) + r' \\'


def interval(x, ci, places=1):
    mid, lo, hi = [f'{100*t:.{places}f}' for t in (x, *ci)]
    return f'{mid} [{lo}, {hi}]'


def paired(x, places=2):
    # Preserve all eligible shapes in each sampled (n, seed) cluster.
    # Use the same lexical order and random draws as phaseB_common.cluster_rate_ci.
    keys = [f'{n}-{seed}' for n, seed in zip(x.index.get_level_values('n'),x.index.get_level_values('seed'))]
    g = x.groupby(keys, sort=True).agg(['sum','size'])
    take = np.random.default_rng(0).integers(len(g), size=(4000,len(g)))
    sims = g['sum'].to_numpy()[take].sum(1)/g['size'].to_numpy()[take].sum(1)
    return interval(x.mean(), np.quantile(sims, [.025,.975]), places)


def synthetic(out):
    summary = json.loads((STUDIES/'phaseB_sweep_summary.json').read_text())
    s = summary['cohorts']['peanut_long']['0.00']
    c = pd.read_csv(DATA/'e5/clouds_with_kclose.csv')
    ret = c.query('a>0 and ref_recovers==1 and Lstar_rel>=0.10')
    elig = ret[ret.R_size>0]
    r = pd.read_csv(DATA/'e5/k_records.csv')
    l = pd.read_csv(DATA/'e11/k_lifetimes.csv')
    full = r.merge(l[KEY+['k','bC','dC','lC']], on=KEY+['k'],validate='1:1').merge(
        c[KEY+['diam_ref','Lstar','kclose']],on=KEY,validate='m:1').sort_values(KEY+['k'])
    assert len(full)==len(l)==c.loc[c.ref_recovers==1,'n_connected'].sum()
    assert len(r)==c.n_connected.sum()
    post = full[full.k>=full.kclose]
    for col,sign in [('bC',0),('dC',1),('lC',1),('EM_orig',-1)]:
        delta = post.groupby(KEY)[col].diff()/post.diam_ref
        assert (delta.abs() if sign==0 else sign*delta).max() <= 1e-9
    assert ((full.lC-full.Lstar).abs() <= full.eps_plus_orig+full.eps_minus_orig+1e-9*full.diam_ref).all()
    small = ret[ret.n==10]
    out.update(FunnelPeanutElig=len(elig), FunnelPeanutRetained=len(ret),
               SweepValidClouds=c.ref_recovers.sum(), SweepConnGraphs=len(full),
               SweepPostGraphs=len(post), SmallRetained=len(small), SmallInfeasible=(small.R_size==0).sum())
    g = full.merge(elig[KEY], on=KEY, validate='m:1').sort_values(KEY+['k'])
    complete = 1-g[g.k==g.n-1].set_index(KEY).recovers
    out['RVSweepMiss'] = complete.sum()
    for name, col in [('Metric','EM_orig'),('Diagram','ED_orig')]:
        g[name] = g[col] <= g.groupby(KEY)[col].transform('min') + 1e-9*g.diam_ref
        a = g[g[name]]
        h = a.groupby(KEY)
        sm,lg = 1-h.recovers.first(),1-h.recovers.last()
        counts = s['full']['losses'][col]['counts']
        assert counts['failure']==(h.recovers.max()==0).sum()
        assert counts['tie']==(h.recovers.max()!=h.recovers.min()).sum()
        out[name+'Saved'] = (sm>lg).sum()
        out[name+'New'] = (sm<lg).sum()
        out[name+'Drop'] = paired(sm-lg)
        out[name+'SmallPct'] = pct(sm.mean())+r'\%'
        out[name+'LargePct'] = pct(lg.mean())+r'\%'
        if name=='Metric':
            failed = (h.EM_orig.min()/h.Lstar.first())[h.recovers.max()==0]
            out['FailureRatioMin'] = f'{failed.min():.5f}'
            out['StrictEMRatioMed'] = f'{failed.median():.2f}'
            out['MetricStrictGood'] = (h.recovers.min()==1).sum()
            out['StrictMetricFull'] = len(failed)
            out['UniformCovered'] = (h.EM_orig.min()+1e-9*h.diam_ref.first()<h.Lstar.first()/2).sum()
            ok = a.eps_plus_orig+a.eps_minus_orig+1e-9*a.diam_ref<a.Lstar
            out['SignedCovered'] = a.assign(ok=ok).groupby(KEY).ok.all().sum()
        else:
            out['DiagramComplete'] = (h.k.last()==h.n.first()-1).sum()
            out['DiagramVsComplete'] = (complete>lg).sum()
            assert not (complete<lg).any()
    omega = json.loads((STUDIES/'phaseB_omega_sweep.json').read_text())
    fail = omega['diagram_beyond_closure']['strict_post_closure_ED_failures']
    assert len({(i['n'],i['seed']) for i in fail})==5 and max(i['n'] for i in fail)==20
    assert sum(not i['lK_le_lstar'] for i in fail)==1
    assert not any(i['K_supported'] for i in fail)
    assert (min(len(i['argmin']) for i in fail),max(len(i['argmin']) for i in fail))==(5,12)
    g['both'] = g.Metric & g.Diagram
    g['wins'] = g.both & g.recovers.astype(bool)
    g['plateau'] = (g.ED_orig-g.Lstar/2).abs()<=1e-9*g.diam_ref
    q = g.groupby(KEY)[['Metric','Diagram','both','wins']].sum()
    singleton = q[q.both==1]
    both = singleton.query('Metric==1 and Diagram==1')
    assert both.wins.all()
    on_plateau = g.groupby(KEY).plateau.all().reindex(singleton.index)
    out.update(SharedSingle=len(singleton), SharedGood=singleton.wins.sum(),
               SharedBad=len(singleton)-singleton.wins.sum(), BothSingle=len(both),
               SharedPlateauBad=(on_plateau & (singleton.wins==0)).sum())
    overlap = summary['overlap_by_full_plateau']
    for k,v in [('SharedSingle','singleton_intersection'), ('SharedGood','singleton_intersection_recovers'),
                ('SharedPlateauBad','singleton_intersection_plateau_misses'),('BothSingle','unique_shared')]:
        assert out[k]==overlap[v]
    e = g.query('a==0.6 and n==10 and seed==70')
    assert list(e[e.Metric].k)==[2] and e.Diagram.all() and list(e[e.recovers==1].k)==[3]
    out['NormPostFail'] = s['full']['losses']['EM_norm']['fail_location']['post']
    assert summary['cohorts']['peanut_long']['0.10']['ge_K']['losses']['EM_orig']['tie_rules_given_R']['smallest_count']==3
    spread = g.groupby(KEY).ED_orig.agg(['min','max'])
    scale = g.groupby(KEY).diam_ref.first()
    # The full diagram tie has the same membership at both endpoints.
    for factor in (1e-12, 1e-6):
        assert ((spread['max']-spread['min']<=factor*scale)==g.groupby(KEY).plateau.all()).all()
    post = s['ge_K']
    out.update(GeKEligR=post['with_R'],GeKLostR=len(elig)-post['with_R'],
               GeKEDFail=post['losses']['ED_orig']['counts']['failure'],
               GeKEDTie=post['losses']['ED_orig']['counts']['tie'],
               GeKEMTie=post['losses']['EM_orig']['counts']['tie'],
               LeKEMTie=s['le_K']['losses']['EM_orig']['counts']['tie'])
    assert out['GeKEDFail']==len(fail)
    selection,prices=[],[]
    for name,label in [('full',r'Full $\mathcal N$'),('le_K',r'$S_{\le K}$'),('ge_K',r'$S_{\ge K}$')]:
        if selection:
            selection.append(r'\midrule')
            prices.append(r'\midrule')
        for key,tag in [('EM_orig','$E_M$'),('ED_orig','$E_D$')]:
            loss = s[name]['losses'][key]
            cts = ' / '.join(count(loss['counts'][n]) for n in ('success','tie','failure'))
            frac = interval(loss['failure_rate_given_R'], loss['failure_ci_given_R'])
            ties = [pct(loss['tie_rules_given_R'][n+'_rate']) for n in ('smallest','largest','uniform')]
            if name=='ge_K' and key=='EM_orig':
                assert not loss['counts']['failure'] and not loss['tie_rules_given_R']['smallest_count']
                frac = ties[0] = r'$0.0^\dagger$'
            selection.append(row(label,tag,cts,frac,' / '.join(ties)))
            p = loss['price']
            f = p['strict_failures']
            price = interval(f['median'],(f['q25'],f['q75']),2) if loss['counts']['failure'] else '---'
            prices.append(row(label,tag,count(p['avoidable_tie_losses_given_delta_zero']['smallest'])+' / '+
                              count(p['zero_count_given_R']), price))
            label=''
    # This is a fixed-rule miss rate on eligible draws, not a singleton search failure.
    out['CompleteRuleCI']=paired(complete,1).split('[',1)[1].rstrip(']').replace(', ',r'\% to ')+r'\%'
    out['MainSelectionRows']='\n'.join(selection)
    out['MainPriceRows']='\n'.join(prices)


def coasts(out):
    df = pd.read_csv(STUDIES/'phaseB_coastlines_samples.csv', float_precision='round_trip')
    assert len(df)==4350 and not df.duplicated(['island_id','n','seed']).any()
    valid = df[df.ref_rec_coast.eq(1)]
    eligible = valid[valid.coast_full_hasR.eq(1)]
    assert len(valid)==4339 and len(eligible)==3181
    assert eligible.ref_rec_poly.eq(1).all() and eligible.poly_full_hasR.eq(1).all()
    summary = json.loads((STUDIES/'phaseB_coastlines_summary.json').read_text())['by_n']
    outcomes, by_size = [], []
    for tag, target in [('coast','Coastline'),('poly','Polygon')]:
        for code in ['M','D']:
            pref = tag + '_full_E' + code
            label = eligible[pref+'_oc']
            sm, lg = (eligible[pref+suffix] for suffix in ('_sm','_lg'))
            assert sm.isin([0,1]).all() and lg.isin([0,1]).all()
            assert (sm[label=='success'].eq(0) & lg[label=='success'].eq(0)).all()
            assert (sm[label=='failure'].eq(1) & lg[label=='failure'].eq(1)).all()
            # Recovery prices use diameter for metric error and lifetime for
            # diagram error. Restore original units before comparing with s.
            diameter = eligible['diam_'+tag]
            scale = diameter if code=='M' else eligible['lstar_'+tag]
            price = eligible[pref+'_d']*scale
            assert np.isfinite(price).all() and (price>=0).all()
            assert (price > 1e-9*diameter).equals(label=='failure')
            counts = [label.eq(name).sum() for name in ['success','tie','failure']]
            assert sum(counts)==len(eligible)
            outcomes.append(row(target,'$E_'+code+'$',*map(count,counts),count(sm.sum()),count(lg.sum())))
    changed = eligible[eligible.poly_full_ED_oc.eq('failure')]
    assert eligible.coast_full_ED_oc.ne('failure').all()
    assert changed.coast_full_ED_oc.eq('tie').all()
    assert changed.groupby('n').size().to_dict()=={20:8,40:5,80:2}
    out['CoastDiagramNew'] = len(changed)
    out['CoastDiagramIslands'] = changed.island_id.nunique()
    for n,v in valid.groupby('n'):
        e=v.query('coast_full_hasR==1')
        assert (v.coast_full_hasR==v.poly_full_hasR).all()
        coast=e.coast_full_EM_oc=='failure'
        poly=e.poly_full_EM_oc=='failure'
        delta=coast.astype(int)-poly.astype(int)
        pair=summary[str(n)]['paired_identical_both_R']
        assert [len(e),coast.sum(),poly.sum()]==[pair[k] for k in ('N_paired','EM_fail_coast','EM_fail_poly')]
        assert (e.coast_geK_hasR==e.K_recovers_coast).all()
        by_size.append(row(n,count(len(v)),count(len(e)),pct(coast.mean()),pct(poly.mean()),
                           interval(delta.mean(),pair['EM_fail_diff_ci']),
                           count(e.K_recovers_coast.eq(0).sum())))
    out['CoastScorePanel']='\n'.join(outcomes)
    out['CoastSizePanel']='\n'.join(by_size)


def main():
    if not __debug__:
        raise SystemExit('Run without -O to enable checks.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT.parent/'main-paper'/'audit.tex')
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    values={}
    for compute in (synthetic,coasts):
        compute(values)
    text = '% Generated by release/checks/manuscript_numbers.py --write\n'
    for k,x in values.items():
        value = x if isinstance(x,str) else count(x)
        text += '\\newcommand{\\'+k+'}{'+value+'}\n'
    if args.write:
        args.output.write_text(text)
    elif args.output.read_text()!=text:
        raise SystemExit('Manuscript values differ. Regenerate to a temporary file and compare.')
    print(f'PASS. {len(values)} macros reconciled.')


if __name__=='__main__':
    main()
