"""Regenerate the fixed complete-graph control directly from coastline samples."""
from argparse import ArgumentParser
from multiprocessing import Pool
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments_phaseB'
RESULTS = EXP / 'results'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / '.deps'), str(EXP)]
from phaseB_coastlines import sample_island
from p2core import REL_TOL, chords, recovers

KEY = ['island_id', 'n', 'seed']


def evaluate(item):
    island, n, seed, diameter = item
    _, points, _, _, _ = sample_island((island, n, seed))
    # With every edge present the chord metric is already a shortest-path metric.
    return island, n, seed, n-1, bool(recovers(chords(points), REL_TOL*diameter))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--output', type=Path, default=RESULTS/'complete_coastlines.csv')
    args = parser.parse_args()
    c = pd.read_csv(RESULTS/'phaseB_coastlines_samples.csv', float_precision='round_trip')
    tasks = c[KEY+['diam_coast']].itertuples(index=False, name=None)
    with Pool(args.workers) as pool:
        values = list(pool.imap(evaluate, tasks, chunksize=20))
    r = pd.DataFrame(values, columns=KEY+['largest_k', 'largest_recovers'])
    if len(r) != 4350 or r.duplicated(KEY).any():
        raise ValueError('Incomplete coastline schedule')
    if args.write:
        r.to_csv(args.output, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(args.output), r, check_exact=True)
    print(f'PASS. Verified {len(r)} complete graphs.')
