"""Cross-check every table macro in numbers.tex against the study and certificate inputs.

Use the exact certificate programs for mathematical assertions. The midpoint
calculations below check rounding and transcription of displayed quantities.
"""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / 'experiments_phaseB' / 'results'
sys.path[:0] = [str(ROOT / d) for d in ('src', '.deps')]
from p2core import intrinsic, knn_order, orknn_metric, dgm1, bottleneck, b_C, d_C
from verify_star import P, metric, persistence, twice_loss, S, E

source = (ROOT.parent / 'main-paper' / 'numbers.tex').read_text()
tables = dict(re.findall(r'\\newcommand\{\\(\w+Rows)\}\{(.*?)\}\s*(?=\\newcommand|\Z)', source, re.S))
checked = set()


def check(name, expected, skip=0):
    raw = tables[name].replace(r'\midrule', '').replace('{,}', '')
    rows = [line.strip().split('&')[skip:] for line in raw.split(r'\\') if line.strip()]
    if len(rows) != len(expected):
        raise ValueError((name, len(rows), len(expected)))
    for i, (cells, values) in enumerate(zip(rows, expected), 1):
        nums = re.findall(r'\d+(?:\.\d+)?', ' '.join(cells))
        if len(nums) != len(values):
            raise ValueError((name, i, nums, values))
        for printed, target in zip(nums, values):
            places = len(printed.partition('.')[2])
            if not abs(float(printed)-target) <= 0.5*10**(-places)+1e-10:
                raise ValueError((name, i, printed, target))
    checked.add(name)
    print(f'  {name} ({len(rows)} rows)')


def finite():
    for sample, name in [('7pt_empty','SevenERows'), ('7pt','SevenRows'), ('10pt','TenRows')]:
        cfg = json.loads((ROOT / 'certificate' / f'certificate_{sample}_bounds.json').read_text())
        mid = {key: float(sum(map(Fraction, bounds))/2) for key, bounds in cfg['atoms'].items()}
        n = cfg['n']
        c = np.zeros((n,n))
        for i,j in combinations(range(n),2):
            c[i,j] = c[j,i] = mid[f'c_{i}_{j}']
        ref = intrinsic(np.array(list(map(float,map(Fraction,cfg['reference']['frac'])))), mid['L'])
        tol = 1e-9*ref.max()
        h = dgm1(ref,tol)
        rows = []
        rec = []
        for k in range(1,n):
            d = orknn_metric(c,knn_order(c),k)
            if d is None:
                continue
            b = b_C(d)
            life = d_C(d,tol)-b
            rec.append('yes' if life>tol else 'no')
            bars = dgm1(d,tol)
            costs = [np.max(np.abs(d-ref)),bottleneck(bars,h),
                     np.max(np.abs(d/d.max()-ref/ref.max())),bottleneck(bars/d.max(),h/ref.max())]
            if sample=='7pt_empty':
                row = [k,b,life,d.max(),life/d.max(),*costs[:2],*bars.flatten()]
            elif sample=='7pt':
                row = [k,*costs]
            else:
                row = [k,b,*costs,*bars.flatten()]
            rows.append(row)
        assert re.findall(r'\b(?:yes|no)\b',tables[name])==rec
        check(name,rows)
    data = json.loads((STUDIES / 'star_wasserstein.json').read_text())
    ref = metric(0)
    _, b, d = persistence(ref)
    rows = []
    rec = []
    for x in data['candidate_rows']:
        k = x['k']
        m = metric(k)
        bars, birth, death = persistence(m)
        em = max(abs(m[i][j]-ref[i][j]) for i,j in E)
        ed = twice_loss(bars,b,d)
        parts = [em.lo/S,ed.lo/(2*S),x['W1'],x['W2'],*np.ravel(x['bars'])]
        assert (death>birth)==x['recovers']
        if k>6:
            assert parts==rows[-1][2:] and birth==death
            continue
        rec.append('yes' if death>birth else 'no')
        rows.append(([k] if k<6 else [6,10])+parts)
    assert re.findall(r'\b(?:yes|no)\b',tables['StarRows'])==rec
    check('StarRows',rows)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable checks.')
    finite()
    assert checked==set(tables), set(tables)-checked
    print(f'PASS. Checked numeric entries in {len(checked)} supporting table macros.')
