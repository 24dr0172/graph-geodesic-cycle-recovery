# Metric Accuracy, Persistence Diagrams, and Cycle Recovery in Graph-Geodesic Persistence

## Scope and setup

The six LaTeX fragments in `../main-paper/` contain values used in the article. For installation and full verification follow the [repository instructions](../README.md). All commands below start in `release/`. Keep Python assertions enabled.

## Verification map

| Evidence | Files and scripts |
| --- | --- |
| Seven-, six- and ten-point examples | `certificate/interval_verify.py` on the four `certificate_*pt*_bounds.json` inputs, plus `certificate/check_seven.py` |
| Polygon separation | `checks/verify_star.py`, `check_star_wasserstein.py` and `check_all_orders.py` for radical arithmetic, assignment and uniform bounds |
| Independent decimal checks | `checks/check_star_decimal.py` for the base coordinates, margins and 200 small perturbations |
| Finite tables | `checks/check_tables.py` checks displayed rounding independently of the strict certificates |
| Synthetic selection | `experiments_phaseB/test_phaseB_protocol.py` and `checks/manuscript_numbers.py` |
| Endpoint and bottleneck corollaries | `checks/check_recovery_corollaries.py` and `checks/selection_numbers.py` |
| Reference cutoff, deletion, constrained search and the fixed-target polygon comparison | `checks/focus_numbers.py` and `checks/check_coast_gains.py` |
| Matched coastline outcomes and changes in the bottleneck ties | `checks/manuscript_numbers.py` and `checks/check_paired_targets.py` |
| Dense samples, circle exceptions, score tolerance, relative thresholds and simple polygons | `checks/robustness_numbers.py` and `checks/check_simple_coasts.py` |
| Costs and constrained optima | `experiments_phaseB/phaseB_search_reduction.py --check`, `checks/practical_numbers.py` and `checks/check_timed_searches.py` |

The independent decimal check is a diagnostic. Exact certifications use the interval and radical routines. The full numerical protocol, tolerance conventions and denominators are in [checks/PRACTICAL.md](checks/PRACTICAL.md).

## Certificate checks

The default run checks the supplied geometry bounds using rational interval arithmetic. To regenerate those bounds first, run the following in a separate working copy.

```sh
for name in 7pt_empty 7pt 10pt 6pt_gap; do
    python3 certificate/geom_bounds.py "$name"
    python3 certificate/interval_verify.py "certificate/certificate_${name}_bounds.json"
done
```

With Node.js 18 and the Python dependencies installed, `python3 certificate/crosscheck.py` also checks the ten-point chords and compares three diagram implementations on the ten-point and original seven-point samples. This optional floating-point comparison is separate from the interval proofs.

## Optional regeneration

Use a working copy for regeneration. These commands can replace saved inputs. The default verification does not require a full simulation. The projected boundaries use Natural Earth 1:10m Land v5.1.1. The names use Geography Regions v5.0.0. Both archives are in `data_natural_earth/`. See [Natural Earth Land](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-land/).

- Synthetic records in `results/` come from `experiments/e5_sweep.py`, `e5b_closure_split.py`, `e11_lifetimes.py`, `e12_scores.py` and `e13_dense.py`, run in that order. E5 supplies scores and recovery, E11 supplies lifetimes, E12 supplies auxiliary losses required by the sweep and E13 supplies the dense design.
- `experiments_phaseB/phaseB_sweep.py` and `phaseB_omega_sweep.py` rebuild the aggregate sweep and arc-support summaries.
- `experiments_phaseB/phaseB_coastlines.py` rebuilds the coastline draws. Run `coastline_comparisons.py` afterwards. The complete-graph comparison is computed directly from chord distances. Run `python3 checks/check_complete_graph.py --write` to regenerate `complete_coastlines.csv`.
- `python3 make_figures.py --format pdf --output-dir regenerated-figures` redraws the three vector figures. Compare them with the supplied originals in `figures/`.
- The recorded runtime pairs are preserved. To measure the two exhaustive implementations on new hardware run `python3 experiments_phaseB/phaseB_runtime.py --out runtime-rerun`. The protocol explains how to compare a new run.

For deliberate updates to the study summaries run the following in order.

    python3 experiments_phaseB/phaseB_search_reduction.py
    python3 checks/check_recovery_corollaries.py --write
    python3 checks/check_coast_gains.py --write

The five generators in `checks/` accept `--write --output proposed.tex` to generate a separate file for comparison. Without `--output`, `--write` updates the matching article input. Use `manuscript_numbers.py` for audit.tex, `selection_numbers.py` for selection.tex, `focus_numbers.py` for focus.tex, `practical_numbers.py` for practical.tex and `robustness_numbers.py` for robustness.tex. The remaining finite table input, numbers.tex, is checked by check_tables.py. Rerun the verification after any numerical change.
