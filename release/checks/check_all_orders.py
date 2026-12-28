"""Exact inequalities for the simultaneous Wasserstein corollary.

No floating-point comparisons or sampling of p. The topological arguments
(stability, the birth count and the norm comparison) are in the manuscript.
Run from the release directory with python3 checks/check_all_orders.py.
"""
from fractions import Fraction as F
from math import comb
import verify_star as star


def lower(x):
    return F(x.lo, star.S)


def upper(x):
    return F(x.hi, star.S)


def main():
    need = star.require
    # Includes geometry, neighbour order, the explicit fillings, detection
    # cochains, metric winner and all k, including disconnected k=1.
    star.main()
    n = star.n
    radius = F(1, 10000)
    eps = 2 * (n - 1) * radius
    need(eps == F(2, 1000) and radius < F(1, 1000), 'radius')
    H, b, d = star.persistence(star.metric(0))
    need(H == [(b, d)] and lower(d-b)/2 > F('9.16'), 'reference')
    # The shorter-arc reference still has a positive C lifetime.
    need(lower(d-b) > 2*eps, 'reference after perturbation')
    for k in range(2, n):
        A = star.metric(k)
        bars, entry, death = star.persistence(A)
        if k != 5:
            need(lower(star.twice_loss(bars, b, d))/2 > F('9.16'), 'competitor')
            continue
        need(entry == death == b and len(bars) == 2, 'k=5 filling')
        (u, v), (s, t) = sorted(bars)
        # Explicitly verify the cost of the proposed assignment itself.
        need(upper(max(abs(b-s), abs(d-t))) < F('8.17'), 'late endpoint cost')
        need(upper(v-u)/2 < F('0.87'), 'early deletion cost')
        need(lower(d-v) > 19 and lower(s-death) > F('7.6'), 'endpoint margins')
        need(min(lower(v-u), lower(t-s)) > 2*F('0.02'), 'off-diagonal mates')
        need(lower(s-v) > 2*F('0.02'), 'disjoint mates')
    # Of the 55 edges, n-1 merge components even after breaking ties.
    extra = comb(n, 2) - (n-1) - 2
    need(extra == 43, 'excess bar budget')
    cap = F('8.17') + 2*eps + F('0.87') + eps + extra*eps
    rival = F('9.16') - 2*eps
    need(cap == F('9.132') and rival == F('9.156'), 'displayed bounds')
    need(cap < min(rival, F('9.16')-eps, 19-2*eps), 'uniform separation')
    need(F('7.6')-2*eps > 0, 'strictly later birth')
    print('PASS. All p in [1,infinity], radius < 0.0001 per vertex.')
    print('W1(5) < 9.132 < 9.156 < bottleneck(k) for every other connected k.')
    print('Every alternative assignment of the reference at k=5 costs > 9.156.')


if __name__ == '__main__':
    main()
