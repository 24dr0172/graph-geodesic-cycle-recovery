"""E1: build an exact-data certificate for a witness (default: the 10-point peanut, a = 0.6).

Geometry is recomputed with mpmath at 50 digits (independent of the JS fixed-point code and of
the float pipeline). Chords and curve length are rounded to integers in units of 1e-15.
Fillings (for misses) and F2 cocycles (for hits) are derived here and exported; the standalone
verifier `verify_certificate.py` rechecks everything from the JSON using only the stdlib.

Usage: python3 make_certificate.py [10pt|7pt_orig]
7pt_orig is the earlier seven-point sample (strict miss for both losses in original units).
"""
import itertools, json, os, sys
import mpmath as mp

mp.mp.dps = 50
UNIT = 10 ** 15
WITNESSES = {
    "10pt": {"a": "0.6", "frac_ppm": [0, 164505, 189813, 331883, 575031, 633687, 693281, 728317, 828480, 900962]},
    "7pt_orig": {"a": "0.4", "frac_ppm": [4844, 122298, 214496, 389557, 578681, 757500, 789044]},
}


def geometry(a, frac_ppm):
    a = mp.mpf(a)
    r = lambda t: 1 + a * mp.cos(2 * t)
    speed = lambda t: mp.sqrt(r(t) ** 2 + (2 * a * mp.sin(2 * t)) ** 2)
    S = lambda t: mp.quad(speed, mp.linspace(0, t, 9)) if t > 0 else mp.mpf(0)
    L = mp.quad(speed, mp.linspace(0, 2 * mp.pi, 17))
    pts = []
    for f in frac_ppm:
        target = mp.mpf(f) / 10 ** 6 * L
        t = mp.findroot(lambda t: S(t) - target, 2 * mp.pi * mp.mpf(f) / 10 ** 6) if f else mp.mpf(0)
        pts.append((r(t) * mp.cos(t), r(t) * mp.sin(t)))
    return L, pts


def f2_solve_filling(boundaries, target):
    """Find a subset of boundaries (bitmasks) summing to target; returns index list or None."""
    piv = {}
    for idx, v in enumerate(boundaries):
        comb = 1 << idx
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p][0]; comb ^= piv[p][1]
            else:
                piv[p] = (v, comb); break
    v, comb = target, 0
    while v:
        p = v.bit_length() - 1
        if p not in piv:
            return None
        v ^= piv[p][0]; comb ^= piv[p][1]
    return [i for i in range(len(boundaries)) if comb >> i & 1]


def f2_cocycle(boundaries, nedges, cvec, allowed):
    """Cochain z on `allowed` edges with z(dT)=0 for all T and z(C)=1, sparsest basis element."""
    cols = sorted(allowed)
    rows = [[(b >> e) & 1 for e in cols] for b in boundaries]
    # row-reduce to get nullspace basis
    m = len(cols); R = [r[:] for r in rows]; pivcols = []; ri = 0
    for c in range(m):
        pr = next((i for i in range(ri, len(R)) if R[i][c]), None)
        if pr is None:
            continue
        R[ri], R[pr] = R[pr], R[ri]
        for i in range(len(R)):
            if i != ri and R[i][c]:
                R[i] = [x ^ y for x, y in zip(R[i], R[ri])]
        pivcols.append(c); ri += 1
    free = [c for c in range(m) if c not in pivcols]
    basis = []
    for fcol in free:
        z = [0] * m; z[fcol] = 1
        for i, pc in enumerate(pivcols):
            z[pc] = R[i][fcol]
        basis.append(z)
    good = [z for z in basis if sum(z[i] for i, e in enumerate(cols) if cvec >> e & 1) % 2 == 1]
    if not good:
        return None
    z = min(good, key=sum)
    return [cols[i] for i in range(m) if z[i]]


def main(which):
    W = WITNESSES[which]
    n = len(W["frac_ppm"])
    L, pts = geometry(W["a"], W["frac_ppm"])
    E = list(itertools.combinations(range(n), 2))
    chord = {e: mp.sqrt((pts[e[0]][0] - pts[e[1]][0]) ** 2 + (pts[e[0]][1] - pts[e[1]][1]) ** 2) for e in E}
    Wint = [int(mp.nint(chord[e] * UNIT)) for e in E]
    Lint = int(mp.nint(L * UNIT))
    # integer pipeline (mirrors the verifier) to derive fillings / cocycles
    w = {e: Wint[q] for q, e in enumerate(E)}
    d = lambda i, j: 0 if i == j else w[(min(i, j), max(i, j))]
    order = [sorted([j for j in range(n) if j != i], key=lambda j: (d(i, j), j)) for i in range(n)]
    cyc = [(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)]
    eidx = {e: q for q, e in enumerate(E)}
    cvec = sum(1 << eidx[e] for e in cyc)
    tris = list(itertools.combinations(range(n), 3))
    tb = [(1 << eidx[(i, j)]) | (1 << eidx[(i, k)]) | (1 << eidx[(j, k)]) for i, j, k in tris]
    band = 10 ** 6  # 1e-9 in length units: >> accumulated rounding error (<= n units)
    per_k = {}
    for k in range(1, n):
        adj = {e: False for e in E}
        for i in range(n):
            for j in order[i][:k]:
                adj[(min(i, j), max(i, j))] = True
        INF = None
        D = [[0 if i == j else (d(i, j) if adj[(min(i, j), max(i, j))] else INF) for j in range(n)] for i in range(n)]
        for h in range(n):
            for i in range(n):
                for j in range(n):
                    if D[i][h] is not None and D[h][j] is not None and (D[i][j] is None or D[i][h] + D[h][j] < D[i][j]):
                        D[i][j] = D[i][h] + D[h][j]
        if any(x is None for row in D for x in row):
            continue
        v = {e: D[e[0]][e[1]] for e in E}
        last = max(cyc, key=lambda e: v[e]); bC = v[last]
        lower = [q for q, (i, j, kk) in enumerate(tris)
                 if all(e == last or v[e] < bC - band for e in ((i, j), (i, kk), (j, kk)))]
        upper = [q for q, (i, j, kk) in enumerate(tris) if all(v[e] <= bC + band for e in ((i, j), (i, kk), (j, kk)))]
        fill = f2_solve_filling([tb[q] for q in lower], cvec)
        if fill is not None:
            per_k[k] = {"recovers": False, "filling": ["".join(map(str, tris[lower[q]])) for q in fill]}
        else:
            allowed = [eidx[e] for e in E if v[e] <= bC + band]
            z = f2_cocycle([tb[q] for q in upper], len(E), cvec, allowed)
            per_k[k] = {"recovers": True, "cocycle": ["%d%d" % E[q] for q in z]}
    cert = {
        "witness": which, "curve": "r(theta)=1+a*cos(2*theta), ccw, arc zero at theta=0", "a": W["a"],
        "frac_ppm": W["frac_ppm"], "unit": "1e-15 length units", "L": Lint,
        "edges": ["%d%d" % e for e in E], "chords": Wint,
        "rounding_error_bound_units": 1,
        "geometry_source": "mpmath 50 digits: adaptive quad + findroot; not interval arithmetic",
        "class_certificates": {str(k): x for k, x in per_k.items()},
    }
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, f"certificate_{which}.json"), "w") as fh:
        json.dump(cert, fh, indent=1)
    print(which, "L =", mp.nstr(L, 20), "classes:", {k: x["recovers"] for k, x in per_k.items()})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "10pt")
