# Numerical protocol for the standalone article

## Definitions and scope

Use original units and a score tolerance of 1e-9 times the diameter of each reference. Recovery requires the ordered chain to survive entry plus that tolerance. For the relative threshold check also require lifetime divided by the candidate diameter to be at least 0.10 minus 1e-12. A strict failure is possible only on a feasible draw. All candidates within tolerance of the best score must lose the cycle. A mixed tie has both recovering and losing counts.

The synthetic study shares arc fractions across shapes at each size and seed. Bootstrap intervals use 4,000 resamples of size–seed clusters with seed zero and the same lexical group ordering as the sweep. The coastline comparison keeps the sample and neighbourhood graphs fixed and changes the reference. Its confidence intervals resample islands.

## Article Section 7

- Of the 1,901 feasible pinched draws with positive reference lifetime, 1,875 have relative reference lifetime at least 0.10. The 26 shorter references come from 11 size–seed groups. The filter omits 12 of 23 strict bottleneck failures. The groups are dependent across shapes. These are descriptive counts.
- The endpoint check uses 1,873 feasible post-closure searches for each score. The diagram certificate starts with 836 strict successes. Among the samples passing the strict deletion margin, 614 have all near-minimisers at or beyond closure. Reconstructing the graphs and testing both arcs and both possible endpoints certifies 570 draws. The check repeats the arc comparisons at relative slack zero, 1e-12 and 1e-10.
- The independent quadrature, root inversion, shortest-path and binary boundary checks in focus_numbers.py cover 546 connected graphs on 48 distinct samples. This is the union of short references, retained strict bottleneck failures and retained constrained bottleneck improvements above closure. For the 11 retained failures the cost of deleting all bars agrees with the optimum within tolerance on all 105 near-minimising counts. Other optimal assignments may coexist.
- For the 755 valid circles, full-search bottleneck outcomes are 717 strict successes, 38 mixed ties and zero strict failures. Through closure the corresponding counts are 717, 8 and 30. At n = 200 the three shapes share 100 seeds. For the 300 draws the full metric counts are 282, 14 and 4, and the diagram counts are 269, 31 and 0. All post-closure choices within tolerance recover for both scores. With a relative lifetime requirement at 10% in the original size range, 1,616 retained draws have a qualifying count and 1,613 remain feasible through closure. The script robustness_numbers.py recomputes these results from individual graph records.

## Article Section 8

The 4,350 coastline draws include 4,339 with valid coastline lifetime. In all, 3,181 admit recovery and have both references valid. A count below closure is necessary for recovery on 139. Among the other 3,042 draws a smaller recovering count improves the metric score on 1,364 by more than 1e-9 times the coastline reference diameter. The median gain of 2.03% and interquartile range of 0.62% to 5.46% condition on this improvement. The check_coast_gains.py script regenerates every eligible sample from its island, size and seed.

For the complete-graph control in Tables 6 and 8, check_complete_graph.py regenerates all 4,350 sets of chords and applies the entry test with the coastline diameter tolerance. The complete graph has the Euclidean chord metric by the triangle inequality.

Table 7 uses the 2,483 eligible draws whose sample polygons are simple. The script check_simple_coasts.py recomputes simplicity on all 4,350 draws, using integer orientation predicates on the exact binary coordinate values. It checks non-adjacent intersections including touches, repeated points and adjacent backtracking. On simple draws with valid coastline reference it rebuilds both references, independently recomputes 19,413 connected shortest-path matrices through closure, and compares feasibility and optimum prices with the full-search records. The sampling routine and binary boundary test are shared with the original study. Through-closure and full minima agree by Theorem 1 and Proposition 4. Table counts are independently recomputed from the outcome columns and checked against the normalised recovery prices.

## Article Section 9

Candidate totals include infeasible searches. On the 2,184 retained pinched draws the connected count falls from 79,708 to 5,946. On 4,339 valid coastline draws it falls from 184,589 to 25,624. Each reduction uses the ratio of totals within the family.

Timings use 120 pinched and 87 coastline draws, with 159 feasible searches in total. The sample seed is 20261228 and the order seed is 20261229. Each draw has a warm-up per method and five paired observations. Initial method order is randomised per draw and alternates across repetitions. Both searches rebuild the graphs and scan exhaustively over their own range. Only the restricted search computes closure. Input generation and reference construction are excluded. The measurements use a single process, single-threaded numerical libraries, an AMD Ryzen 7 7445HS and a nanosecond wall clock. The timing CSV and machine metadata are in experiments_phaseB/results/.

For each draw divide the median of the five full times by the median of the five restricted times. Take the median of the resulting ratios in each family. The resulting speedups are 2.84 and 2.58. Stopping at the first recovering count after ordering scores is a different implementation and was not timed. The verification repeats both searches without measuring new times and checks all recorded outcomes. Fresh timings depend on hardware and workload.

After a new run in runtime-rerun, from release/ use the following command to generate a comparison file without overwriting the reported measurements.

    python3 checks/practical_numbers.py --runtime-dir runtime-rerun --write --output runtime-rerun/proposed.tex
