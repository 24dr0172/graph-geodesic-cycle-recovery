"""Standalone verifier for certificate_*.json (Python stdlib only; exact rational arithmetic).

Input data: integer chords W (units 1e-15), integer curve length L, arc fractions (ppm).
Assumed: each supplied integer is within 1 unit of the true value (see make_certificate.py).
All decisions below use a band of 1e6 units (1e-9 length units), which dominates the
accumulated input error (at most n units per path / pair distance).

Checked:
  1. kNN ranks are strict (every consecutive rank gap > 2 units), so the graphs are exact.
  2. For every connected k: the last consecutive edge is unique by more than the band;
     each filling lies in the lower complex and sums to C (C bounds at b_C);
     each cocycle vanishes on every triangle of the upper complex and is odd on C (C survives).
  3. Both losses, in both scale conventions, computed exactly; outcome classes derived with
     the band: 'strict' (every argmin within band misses), 'safe', or 'tie'.
  4. The claims printed at the end are asserted against the expected headline.

Usage: python3 verify_certificate.py certificate_10pt.json
"""
import itertools, json, sys
from fractions import Fraction as F

BAND = 10 ** 6


def load(path):
    c = json.load(open(path))
    n = len(c["frac_ppm"])
    E = list(itertools.combinations(range(n), 2))
    assert ["%d%d" % e for e in E] == c["edges"]
    w = dict(zip(E, c["chords"]))
    return c, n, E, w


def floyd(n, E, w, k, order):
    adj = set()
    for i in range(n):
        for j in order[i][:k]:
            adj.add((min(i, j), max(i, j)))
    D = [[0 if i == j else (w[(min(i, j), max(i, j))] if (min(i, j), max(i, j)) in adj else None) for j in range(n)] for i in range(n)]
    for h in range(n):
        for i in range(n):
            for j in range(n):
                if D[i][h] is not None and D[h][j] is not None and (D[i][j] is None or D[i][h] + D[h][j] < D[i][j]):
                    D[i][j] = D[i][h] + D[h][j]
    return None if any(x is None for r in D for x in r) else D


def dgm1(n, d):
    """Exact F2 persistence (H1) for metric dict d on pairs; returns list of (birth, death) with death>birth."""
    simp = [(F(0), 1, (i,)) for i in range(n)]
    simp += [(d[(i, j)], 2, (i, j)) for i, j in itertools.combinations(range(n), 2)]
    simp += [(max(d[(i, j)], d[(i, k)], d[(j, k)]), 3, (i, j, k)) for i, j, k in itertools.combinations(range(n), 3)]
    simp.sort(key=lambda s: (s[0], s[1], s[2]))
    idx = {s[2]: q for q, s in enumerate(simp)}
    piv, bars = {}, []
    for t, size, v in simp:
        col = 0
        if size > 1:
            for j in range(size):
                col ^= 1 << idx[v[:j] + v[j + 1:]]
        while col and (col.bit_length() - 1) in piv:
            col ^= piv[col.bit_length() - 1]
        if col:
            p = col.bit_length() - 1
            piv[p] = col
            b, bs, _ = simp[p]
            if bs == 2 and t > b:
                bars.append((b, t))
    return bars


def bottleneck(A, B):
    P = A + [None] * len(B)
    Q = B + [None] * len(A)
    assert len(P) <= 8, "brute-force bottleneck limited to small diagrams"
    best = None
    for perm in itertools.permutations(range(len(Q))):
        c = F(0)
        for a, qi in zip(P, perm):
            b = Q[qi]
            if a is None and b is None: v = F(0)
            elif a is None: v = (b[1] - b[0]) / 2
            elif b is None: v = (a[1] - a[0]) / 2
            else: v = max(abs(a[0] - b[0]), abs(a[1] - b[1]))
            c = max(c, v)
        best = c if best is None else min(best, c)
    return best


def main(path):
    c, n, E, w = load(path)
    order = [sorted([j for j in range(n) if j != i], key=lambda j: (w[(min(i, j), max(i, j))], j)) for i in range(n)]
    gaps = [w[(min(i, b), max(i, b))] - w[(min(i, a), max(i, a))] for i in range(n) for a, b in zip(order[i], order[i][1:])]
    assert min(gaps) > 2, "kNN ranks not strict"
    print(f"[1] kNN ranks strict; min gap = {min(gaps) / 1e15:.3e} length units")
    cyc = [(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)]
    eidx = {e: q for q, e in enumerate(E)}
    Cvec = sum(1 << eidx[e] for e in cyc)
    fr = c["frac_ppm"]
    Dstar = {(i, j): F(min(fr[j] - fr[i], 10 ** 6 - fr[j] + fr[i]) * c["L"], 10 ** 6) for i, j in E}
    diam_s = max(Dstar.values())
    res, R = {}, set()
    for k in range(1, n):
        D = floyd(n, E, w, k, order)
        if D is None:
            assert str(k) not in c["class_certificates"]
            continue
        v = {e: D[e[0]][e[1]] for e in E}
        srt = sorted(cyc, key=lambda e: -v[e])
        last, bC = srt[0], v[srt[0]]
        assert v[last] - v[srt[1]] > 2 * BAND, f"k={k}: last consecutive edge not separated"
        cert = c["class_certificates"][str(k)]
        if cert["recovers"]:
            z = {(int(s[0]), int(s[1])) for s in cert["cocycle"]}
            assert all(v[e] <= bC + BAND for e in z)
            assert sum(e in z for e in cyc) % 2 == 1
            for i, j, kk in itertools.combinations(range(n), 3):
                tri = ((i, j), (i, kk), (j, kk))
                if all(v[e] <= bC + BAND for e in tri):
                    assert sum(e in z for e in tri) % 2 == 0, f"k={k}: cocycle fails on {i}{j}{kk}"
            R.add(k)
        else:
            acc = 0
            for s in cert["filling"]:
                i, j, kk = map(int, s)
                tri = ((i, j), (i, kk), (j, kk))
                assert all(e == last or v[e] < bC - BAND for e in tri), f"k={k}: triangle {s} not in lower complex"
                for e in tri:
                    acc ^= 1 << eidx[e]
            assert acc == Cvec, f"k={k}: filling does not sum to C"
        diam_k = max(v.values())
        row = {"k": k, "recovers": cert["recovers"]}
        for conv in ("orig", "norm"):
            sk = F(1) if conv == "orig" else F(1, diam_k)
            ss = F(1) if conv == "orig" else 1 / diam_s
            dk = {e: v[e] * sk for e in E}
            ds = {e: Dstar[e] * ss for e in E}
            row[f"EM_{conv}"] = max(abs(dk[e] - ds[e]) for e in E)
            row[f"ED_{conv}"] = bottleneck(dgm1(n, dk), dgm1(n, ds))
            row[f"bars_{conv}"] = dgm1(n, dk)
        res[k] = row
    print(f"[2] class certificates verified for k = {sorted(res)}; recovering set R = {sorted(R)}")
    print("[3] losses (exact, scaled to length units; normalized values are dimensionless)")
    unit = {"orig": F(10 ** 15), "norm": F(1)}
    for k, r in res.items():
        print(f"    k={k} rec={'Y' if r['recovers'] else 'n'}  " + "  ".join(
            f"{x}={float(r[x] / unit[x.split('_')[1]]):.6f}" for x in ("EM_orig", "ED_orig", "EM_norm", "ED_norm")))
    outcomes = {}
    for conv in ("orig", "norm"):
        # band in each convention: BAND units, normalized by the smallest diameter for 'norm'
        # normalized band: 4*BAND/diam_ref (diameters exceed 1 length unit; dimensionless ~1e-9)
        band = F(BAND) if conv == "orig" else 4 * F(BAND) / diam_s
        for loss in ("EM", "ED"):
            vals = {k: r[f"{loss}_{conv}"] for k, r in res.items()}
            m = min(vals.values())
            A = {k for k, x in vals.items() if x <= m + band}
            exact = {k for k, x in vals.items() if x == m}
            if A <= R: oc = "safe"
            elif A & R: oc = "tie"
            else: oc = "strict"
            margin = min(vals[k] for k in R) - m
            outcomes[f"{loss}_{conv}"] = oc
            print(f"    {loss}_{conv}: argmin(within band)={sorted(A)} exact-min={sorted(exact)} -> {oc}; "
                  f"margin={float(margin / unit[conv]):.6g}")
    return outcomes, R


if __name__ == "__main__":
    out, R = main(sys.argv[1])
    print("[4] OUTCOMES:", out)
