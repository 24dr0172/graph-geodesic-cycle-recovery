#!/bin/sh
set -eu
cd "$(dirname "$0")/release"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -c 'import sys; sys.exit(0 if __debug__ else "Disable Python optimisation to run the checks.")'
for name in certificate/certificate_*pt*_bounds.json; do
    python3 certificate/interval_verify.py "$name"
done
for script in certificate/check_seven.py checks/verify_star.py checks/check_star_wasserstein.py \
    checks/check_all_orders.py checks/check_star_decimal.py experiments_phaseB/test_phaseB_protocol.py \
    checks/check_tables.py checks/manuscript_numbers.py checks/check_recovery_corollaries.py \
    checks/selection_numbers.py checks/robustness_numbers.py; do
    echo "$script"
    python3 "$script"
done
python3 experiments_phaseB/phaseB_search_reduction.py --check
python3 checks/practical_numbers.py
python3 checks/check_timed_searches.py
python3 checks/check_complete_graph.py --workers "${WORKERS:-4}"
python3 checks/check_coast_gains.py --workers "${WORKERS:-4}"
python3 checks/check_simple_coasts.py --workers "${WORKERS:-4}"
python3 checks/check_paired_targets.py --workers "${WORKERS:-4}"
python3 checks/focus_numbers.py
echo "All standalone article checks passed."
