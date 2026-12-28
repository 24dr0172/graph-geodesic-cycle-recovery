"""Verify the archived optimal choices by running both searches without a timer."""
import csv
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1] / 'experiments_phaseB'
sys.path.insert(0, str(STUDY))
import phaseB_runtime as timer


def main():
    with (STUDY / 'results/phaseB_runtime.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    cases = timer.cases()
    reps = timer.REPEATS
    if len(cases) != 207 or len(rows) != reps * len(cases):
        raise ValueError('Incomplete timing design')
    for i, case in enumerate(cases):
        x, ref = timer.geometry(case)
        full = timer.search(x, ref, False)
        short = timer.search(x, ref, True)
        timer.verify(case, full, short)
        for row in rows[i*reps:(i+1)*reps]:
            if any(row[k] != str(v) for k, v in case.items()) or int(row['restricted_connected']) != short[1]:
                raise ValueError((case, 'design or count'))
            if case['feasible']:
                err, k = full[2]
                if k != int(row['best_k']) or not abs(err-float(row['best_error'])) <= 1e-9*ref.max():
                    raise ValueError((case, 'minimum or smallest minimiser'))
            elif row['best_error'] or row['best_k']:
                raise ValueError((case, 'unexpected recorded optimum'))
    print(f'PASS. Both scans reproduced the outcomes on {len(cases)} timed draws.')


if __name__ == '__main__':
    main()
