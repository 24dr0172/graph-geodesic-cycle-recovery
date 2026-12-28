"""Time two exhaustive implementations of the positive-lifetime metric search.

The CSV preserves all paired wall times. By default write to a separate directory
so a local reproduction does not replace the timings quoted in the manuscript.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

THREADS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
           'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
for name in THREADS:
    os.environ[name] = '1'

import numpy as np
import pandas as pd
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / '.deps'), str(HERE)]
from p2core import (REL_TOL, chords, closure_index, curve_points, intrinsic,
                    knn_order, orknn_metric, recovers)

SEED = 20261228
REPEATS = 5
N_PER_CELL = 10


def cases():
    """Stratify by shape/island and size, sampling before checking feasibility."""
    rng = np.random.default_rng(SEED)
    pin = pd.read_csv(ROOT / 'results/e5/clouds_with_kclose.csv')
    coast = pd.read_csv(HERE / 'results/phaseB_coastlines_samples.csv')
    pin = pin[(pin.a > 0) & (pin.ref_recovers == 1) & (pin.Lstar_rel >= 0.1)]
    coast = coast[coast.ref_rec_coast == 1]
    data = []
    for family, df, shape, m in [('pinched', pin, 'a', N_PER_CELL),
                                  ('coastline', coast, 'island_id', 1)]:
        for (n, target), g in df.groupby(['n', shape], sort=True):
            seeds = rng.choice(sorted(g.seed), size=m, replace=False)
            for seed in seeds:
                row = g[g.seed == seed].iloc[0]
                yes = row.R_size > 0 if family == 'pinched' else row.coast_full_hasR
                data.append(dict(family=family, shape=str(target), n=int(n), seed=int(seed),
                                 K=int(row.kclose), connected=int(row.n_connected),
                                 feasible=int(yes)))
    rng.shuffle(data)
    return data


def geometry(row):
    n, seed = row['n'], row['seed']
    if row['family'] == 'pinched':
        f = np.sort(np.random.default_rng([2026, n, seed]).random(n))
        X, L = curve_points(float(row['shape']), f)
        return X, intrinsic(f, L)
    from phaseB_coastlines import sample_island
    _, X, t, L, _ = sample_island((int(row['shape']), n, seed))
    d = np.abs(t[:, None] - t[None, :])
    return X, np.minimum(d, L - d)


def search(X, reference, restricted):
    """Recompute everything from the input points and reference in each call."""
    C = chords(X)
    order = knn_order(C)
    stop = closure_index(order) if restricted else len(C) - 1
    tol = REL_TOL * float(reference.max())
    connected = 0
    best = (float('inf'), 0)
    for k in range(1, stop + 1):
        D = orknn_metric(C, order, k)
        if D is None:
            continue
        connected += 1
        loss = float(np.max(np.abs(D - reference)))
        if recovers(D, tol):
            best = min(best, (loss, k))
    return stop, connected, best


def verify(row, full, limited):
    n, K, count = row['n'], row['K'], row['connected']
    if (full[:2] != (n-1, count) or limited[:2] != (K, count - (n-1-K))
            or bool(full[2][1]) != bool(row['feasible']) or full[2] != limited[2]):
        raise AssertionError((row, full, limited))


def cpu_name():
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    return platform.processor()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'runtime-rerun')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    draws = cases()
    rng = np.random.default_rng(SEED + 1)
    with (args.out / 'phaseB_runtime.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(draws[0]) + [
            'restricted_connected', 'best_k', 'best_error', 'rep', 'first',
            'full_ns', 'restricted_ns'])
        writer.writeheader()
        for i, row in enumerate(draws, 1):
            X, reference = geometry(row)
            # One untimed warm-up of each method for each draw.
            baseline = search(X, reference, False)
            verify(row, baseline, search(X, reference, True))
            loss, k = baseline[2]
            first = int(rng.integers(2))
            for rep in range(REPEATS):
                first_restricted = (first + rep) % 2
                elapsed, result = {}, {}
                for short in [first_restricted, 1 - first_restricted]:
                    start = perf_counter_ns()
                    value = search(X, reference, short)
                    elapsed[short] = perf_counter_ns() - start
                    result[short] = value
                verify(row, result[0], result[1])
                if result[0] != baseline:
                    raise AssertionError(('nonrepeatable', row))
                writer.writerow(dict(row, restricted_connected=result[1][1],
                                     best_k=k or '', best_error=loss if k else '',
                                     rep=rep + 1, first='restricted' if first_restricted else 'full',
                                     full_ns=elapsed[0], restricted_ns=elapsed[1]))
            if i % 10 == 0 or i == len(draws):
                print(f'checked and timed {i}/{len(draws)}', flush=True)
                f.flush()
    meta = dict(cpu=cpu_name(), system=platform.system(), arch=platform.machine(),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, thread_limits={key: os.environ[key] for key in THREADS},
                clock='perf_counter_ns', selection_seed=SEED, order_seed=SEED+1,
                warmups_per_method=1, pairs_per_draw=REPEATS, draws=len(draws),
                pinched_per_cell=N_PER_CELL, coast_per_island_size=1)
    (args.out / 'phaseB_runtime.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
