"""Rigorous verifier for small samples, using only the Python standard library.

Every distance is kept in two forms at once:
  * symbolically, as an exact linear combination of 'atoms' (chord lengths c_i_j and, for a
    smooth curve, the curve length L) with rational coefficients;
  * numerically, as a rational interval obtained from rigorous bounds on the atoms.
Two quantities are equal only if their symbolic forms are identical. Otherwise their
difference must have an interval that excludes 0, or the verifier stops with UNDECIDED.
So every comparison made below (neighbour ranks, shortest paths, the threshold b_C, the
filtration order, loss minimisers) is proved, not estimated.

Input JSON (one of):
  {"name":..., "n":..., "atoms": {"c_0_1": ["lo","hi"], ..., "L": ["lo","hi"]},
   "reference": {"type": "arc", "frac": ["p/q", ...]}, "expect": {...}}
      smooth curve; atom intervals come from a separate geometry-bounds script.
  {"name":..., "coords": [["x","y"], ...], "reference": {"type": "polygon"}, "expect": {...}}
      polygon through exact rational points; chord bounds are computed here with isqrt,
      and the polygon is checked to be simple.

Usage: python3 interval_verify.py FILE.json
"""
import itertools
import json
import sys
from fractions import Fraction as F
from functools import cmp_to_key
from math import isqrt


class Undecided(Exception):
    pass


ATOM = {}
STATS = {"decisions": 0, "min_sep": None}


def note_sep(s):
    STATS["decisions"] += 1
    if STATS["min_sep"] is None or s < STATS["min_sep"]:
        STATS["min_sep"] = s


# ----------------------------------------------------------------------------- symbolic + interval
def lin(d):
    return {k: v for k, v in d.items() if v != 0}


def add(x, y, s=1):
    r = dict(x)
    for k, v in y.items():
        r[k] = r.get(k, 0) + s * v
    return lin(r)


def skey(x):
    return tuple(sorted(x.items()))


def ev(x):
    lo = hi = F(0)
    for k, c in x.items():
        a, b = ATOM[k]
        if c > 0:
            lo += c * a; hi += c * b
        else:
            lo += c * b; hi += c * a
    return lo, hi


def cmp(x, y, what=""):
    d = add(x, y, -1)
    if not d:
        return 0
    lo, hi = ev(d)
    if lo > 0:
        note_sep(lo); return 1
    if hi < 0:
        note_sep(-hi); return -1
    raise Undecided(f"cannot order two quantities ({what}); difference in [{float(lo):.3e}, {float(hi):.3e}]")


def iabs(iv):
    lo, hi = iv
    if lo >= 0:
        return iv
    if hi <= 0:
        return (-hi, -lo)
    return (F(0), max(-lo, hi))


def imax(ivs):
    ivs = list(ivs)
    return (max(i[0] for i in ivs), max(i[1] for i in ivs))


def imin(ivs):
    ivs = list(ivs)
    return (min(i[0] for i in ivs), min(i[1] for i in ivs))


def idiv(a, b):
    assert b[0] > 0
    q = [a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1]]
    return (min(q), max(q))


def isub(a, b):
    return (a[0] - b[1], a[1] - b[0])


# ----------------------------------------------------------------------------- input
def frac(s):
    return F(s)


def sqrt_bounds(q, scale=10 ** 40):
    """Rational lo <= sqrt(q) <= hi for a rational q >= 0."""
    p, d = q.numerator, q.denominator
    r = isqrt(p * d * scale * scale)
    return F(r, d * scale), F(r + 1, d * scale)


def seg_cross(p1, p2, p3, p4):
    def o(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (v > 0) - (v < 0)
    o1, o2, o3, o4 = o(p1, p2, p3), o(p1, p2, p4), o(p3, p4, p1), o(p3, p4, p2)
    if o1 != o2 and o3 != o4:
        return True
    return 0 in (o1, o2, o3, o4)  # touching or collinear overlap counts as not simple


def kernel_nonempty(P):
    """Kernel of a simple polygon (exact): nonempty iff some vertex of the half-plane arrangement is in it."""
    n = len(P)
    area2 = sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n))
    sgn = 1 if area2 > 0 else -1
    edges = [(P[i], P[(i + 1) % n]) for i in range(n)]

    def inside(x):
        return all(sgn * ((b[0] - a[0]) * (x[1] - a[1]) - (b[1] - a[1]) * (x[0] - a[0])) >= 0 for a, b in edges)

    cands = list(P)
    for (a, b), (c, d) in itertools.combinations(edges, 2):
        den = (b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0])
        if den == 0:
            continue
        t = ((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])) / den
        cands.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return any(inside(x) for x in cands)


def atom(i, j):
    i, j = min(i, j), max(i, j)
    return f"c_{i}_{j}"


# ----------------------------------------------------------------------------- graph pipeline
def knn_order(n):
    order = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        others.sort(key=cmp_to_key(lambda j, m: cmp({atom(i, j): 1}, {atom(i, m): 1}, f"rank at {i}") or (j - m)))
        order.append(others)
    return order


def graph_metric(n, edges):
    D = [[None] * n for _ in range(n)]
    for i in range(n):
        D[i][i] = {}
    for i, j in edges:
        D[i][j] = D[j][i] = {atom(i, j): 1}
    for m in range(n):
        for i in range(n):
            if D[i][m] is None:
                continue
            for j in range(n):
                if D[m][j] is None or i == j:
                    continue
                cand = add(D[i][m], D[m][j])
                if D[i][j] is None or cmp(cand, D[i][j], f"path {i}-{j}") < 0:
                    D[i][j] = cand
    return D


def cmax(xs, what):
    best = xs[0]
    for x in xs[1:]:
        if cmp(x, best, what) > 0:
            best = x
    return best


def bC(D, n):
    return cmax([D[i][(i + 1) % n] for i in range(n)], "b_C")


def f2_solve(cols, target):
    piv = {}
    for idx, v in enumerate(cols):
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
    return [i for i in range(len(cols)) if comb >> i & 1]


def f2_solve_rows(rows, rhs, m):
    """Solve rows[r] . z = rhs[r] over F2 for z in F2^m (rows are bitmasks); returns z or None."""
    piv = []  # (pivot bit, row, rhs)
    for r, b in zip(rows, rhs):
        for p_, pr, pb in piv:
            if r >> p_ & 1:
                r ^= pr; b ^= pb
        if r:
            p_ = r.bit_length() - 1
            piv = [(q, (qr ^ r, qb ^ b) if qr >> p_ & 1 else (qr, qb)) for q, (qr, qb) in
                   ((q, (qr, qb)) for q, qr, qb in piv)]
            piv = [(q, qr, qb) for q, (qr, qb) in piv] + [(p_, r, b)]
        elif b:
            return None
    z = 0
    for p_, r, b in piv:
        if b:
            z |= 1 << p_
    return z


def cocycle(tri_cols, cvec, m):
    """An F2 1-cocycle z with z(boundary T) = 0 for every triangle and z(C) = 1, then checked directly."""
    z = f2_solve_rows(list(tri_cols) + [cvec], [0] * len(tri_cols) + [1], m)
    assert z is not None
    par = lambda v: bin(v & z).count("1") & 1
    assert all(par(t) == 0 for t in tri_cols) and par(cvec) == 1, "cocycle check failed"
    return z


def recovery(D, n):
    """Return (recovers, filling triangles or None, b_C, cocycle edges or None)."""
    t = bC(D, n)
    pairs = list(itertools.combinations(range(n), 2))
    eidx = {p: k for k, p in enumerate(pairs)}
    inE = {p for p in pairs if cmp(D[p[0]][p[1]], t, "edge vs b_C") <= 0}
    tris = [T for T in itertools.combinations(range(n), 3) if all(p in inE for p in itertools.combinations(T, 2))]
    cols = [sum(1 << eidx[p] for p in itertools.combinations(T, 2)) for T in tris]
    target = sum(1 << eidx[tuple(sorted((i, (i + 1) % n)))] for i in range(n))
    sol = f2_solve(cols, target)
    if sol is not None:
        acc = 0
        for i in sol:
            acc ^= cols[i]
        assert acc == target, "filling check failed"
        return False, [tris[i] for i in sol], t, None
    z = cocycle(cols, target, len(pairs))
    return True, None, t, [pairs[e] for e in range(len(pairs)) if z >> e & 1]


def diagram(D, n):
    """Degree-1 diagram of the Vietoris-Rips filtration of D, bars as (birth, death) symbolic pairs."""
    pairs = list(itertools.combinations(range(n), 2))
    order = sorted(range(len(pairs)), key=cmp_to_key(
        lambda a, b: cmp(D[pairs[a][0]][pairs[a][1]], D[pairs[b][0]][pairs[b][1]], "filtration") or (a - b)))
    pos = {pairs[e]: r for r, e in enumerate(order)}
    tris = list(itertools.combinations(range(n), 3))
    tri_pos = [max(pos[p] for p in itertools.combinations(T, 2)) for T in tris]
    tri_order = sorted(range(len(tris)), key=lambda t: (tri_pos[t], t))
    low_of = {}
    bars = []
    for t in tri_order:
        col = 0
        for p in itertools.combinations(tris[t], 2):
            col |= 1 << pos[p]
        while col:
            lo = col.bit_length() - 1
            if lo in low_of:
                col ^= low_of[lo]
            else:
                low_of[lo] = col
                e = pairs[order[lo]]
                emax = pairs[order[tri_pos[t]]]
                b, d = D[e[0]][e[1]], D[emax[0]][emax[1]]
                if skey(b) != skey(d):
                    bars.append((b, d))
                break
    return bars


def bottleneck_iv(X, Y):
    """Rigorous enclosure of the bottleneck distance between two small diagrams of interval bars."""
    best = None
    nx, ny = len(X), len(Y)
    for m in range(min(nx, ny) + 1):
        for xs in itertools.combinations(range(nx), m):
            for ys in itertools.permutations(range(ny), m):
                costs = []
                for a, b in zip(xs, ys):
                    costs.append(imax([iabs(isub(X[a][0], Y[b][0])), iabs(isub(X[a][1], Y[b][1]))]))
                for a in range(nx):
                    if a not in xs:
                        w = isub(X[a][1], X[a][0]); costs.append((w[0] / 2, w[1] / 2))
                for b in range(ny):
                    if b not in ys:
                        w = isub(Y[b][1], Y[b][0]); costs.append((w[0] / 2, w[1] / 2))
                c = imax(costs) if costs else (F(0), F(0))
                best = c if best is None else imin([best, c])
    return best


# ----------------------------------------------------------------------------- symbolic values for losses
class SV:
    """A value with an exact identity (key) and a rational enclosure (iv). Linear ones keep their combination."""
    __slots__ = ("key", "iv", "c")

    def __init__(self, key, iv, c=None):
        if not all(isinstance(endpoint, (F, int)) for endpoint in iv):
            raise TypeError("Loss intervals require exact rational endpoints")
        self.key, self.iv, self.c = key, iv, c


def L(c):
    return SV(("lin", skey(c)), ev(c), c)


ZERO = None


def ssub(x, y):
    if x.key == y.key:
        return L({})
    if x.c is not None and y.c is not None:
        return L(add(x.c, y.c, -1))
    return SV(("-", x.key, y.key), isub(x.iv, y.iv))


def sabs(x):
    if x.c is not None:
        if not x.c:
            return x
        lo, hi = ev(x.c)
        if lo > 0:
            note_sep(lo); return x
        if hi < 0:
            note_sep(-hi); return L({k: -v for k, v in x.c.items()})
        return SV(("abs?", x.key), iabs((lo, hi)))
    lo, hi = x.iv
    if lo > 0:
        note_sep(lo); return x
    if hi < 0:
        note_sep(-hi); return SV(("neg", x.key), (-hi, -lo))
    # sign not decided: keep a valid enclosure; _pick fails only if this term contends for the max
    return SV(("abs?", x.key), iabs(x.iv))


def shalf(x):
    # Chord coefficients can be integers. Plain division would round the enclosure.
    if x.c is not None:
        return L({k: F(v, 2) for k, v in x.c.items()})
    return SV(("half", x.key), (F(x.iv[0], 2), F(x.iv[1], 2)))


def sdiv(x, d):
    return SV(("/", x.key, d.key), idiv(x.iv, d.iv))


def _pick(xs, sign):
    """Max (sign=+1) or min (sign=-1) of SVs; every contender must be decided or exactly equal."""
    xs = list(xs)
    if sign > 0:
        bound = max(x.iv[0] for x in xs)
        cont = [x for x in xs if x.iv[1] >= bound]
    else:
        bound = min(x.iv[1] for x in xs)
        cont = [x for x in xs if x.iv[0] <= bound]
    keys = {x.key for x in cont}
    if len(keys) == 1:
        for x in xs:
            if x.key not in keys:
                note_sep(bound - x.iv[1] if sign > 0 else x.iv[0] - bound)
        return cont[0]
    best = cont[0]
    for x in cont[1:]:
        if x.key == best.key:
            continue
        if x.c is not None and best.c is not None:
            r = cmp(x.c, best.c, "loss term")
        elif x.iv[0] > best.iv[1]:
            r = 1; note_sep(x.iv[0] - best.iv[1])
        elif x.iv[1] < best.iv[0]:
            r = -1; note_sep(best.iv[0] - x.iv[1])
        else:
            raise Undecided("two loss terms overlap")
        if r * sign > 0:
            best = x
    return best


def smax(xs):
    return _pick(xs, 1)


def smin(xs):
    return _pick(xs, -1)


def bottleneck_sv(X, Y):
    """Bottleneck distance of two small diagrams of SV bars, as an SV (exact identity of the optimum)."""
    nx, ny = len(X), len(Y)
    vals = []
    for m in range(min(nx, ny) + 1):
        for xs in itertools.combinations(range(nx), m):
            for ys in itertools.permutations(range(ny), m):
                costs = [smax([sabs(ssub(X[a][0], Y[b][0])), sabs(ssub(X[a][1], Y[b][1]))]) for a, b in zip(xs, ys)]
                costs += [shalf(ssub(X[a][1], X[a][0])) for a in range(nx) if a not in xs]
                costs += [shalf(ssub(Y[b][1], Y[b][0])) for b in range(ny) if b not in ys]
                vals.append(smax(costs) if costs else L({}))
    return smin(vals)


def minimisers(vals):
    """vals: k -> (lo, hi, key). Exact-equal values share a key. Returns the set of minimisers, or raises."""
    classes = {}
    for k, (lo, hi, key) in vals.items():
        classes.setdefault(key, [lo, hi, []])[2].append(k)
    cl = list(classes.values())
    for c in cl:
        others = [o for o in cl if o is not c]
        if all(c[1] < o[0] for o in others):
            for o in others:
                note_sep(o[0] - c[1])
            return set(c[2])
    raise Undecided("loss minimiser not separated from the runner-up")


def outcome(A, R):
    if not R:
        return "none"
    if A <= R:
        return "success"
    if A & R:
        return "tie"
    return "failure"


def show(iv, d=6):
    return f"{float((iv[0] + iv[1]) / 2):.{d}f}"


# ----------------------------------------------------------------------------- main
def verify_cycle_interval(D, n, bars, birth, witness):
    """Certify survival up to the bar endpoint and a filling at that endpoint."""
    edge = tuple(witness["edge"])
    filling = witness["filling"]
    vertices = witness.get("vertices", list(range(n)))
    cycle = {tuple(sorted((j, l))) for j, l in zip(vertices, vertices[1:] + vertices[:1])}
    if "vertices" in witness:
        birth = cmax([D[j][l] for j, l in cycle], "witness cycle entry")
        assert len(bars) == 1 and cmp(bars[0][0], birth, "smaller cycle entry") == 0
    assert edge in cycle
    assert len(bars) == 1 and cmp(bars[0][0], birth, "bar birth vs cycle entry") <= 0
    death = bars[0][1]
    triangles = [
        cmax([D[u][v] for u, v in itertools.combinations(triangle, 2)], "incident triangle")
        for triangle in itertools.combinations(range(n), 3)
        if set(edge).issubset(triangle)
    ]
    assert all(cmp(t, death, "cocycle threshold") >= 0 for t in triangles)
    assert any(skey(t) == skey(death) for t in triangles)
    assert cmp(death, birth, "positive lifetime") > 0

    boundary = set()
    for triangle in filling:
        for u, v in itertools.combinations(sorted(triangle), 2):
            assert cmp(D[u][v], death, "filling at death") <= 0
            boundary.symmetric_difference_update({(u, v)})
    assert boundary == cycle


def main(path):
    cfg = json.load(open(path))
    ref = cfg["reference"]
    print(f"== {cfg['name']}")
    if "coords" in cfg:
        P = [(frac(x), frac(y)) for x, y in cfg["coords"]]
        n = len(P)
        for i, j in itertools.combinations(range(n), 2):
            q = (P[i][0] - P[j][0]) ** 2 + (P[i][1] - P[j][1]) ** 2
            ATOM[atom(i, j)] = sqrt_bounds(q)
        simple = not any(seg_cross(P[i], P[(i + 1) % n], P[j], P[(j + 1) % n])
                         for i in range(n) for j in range(i + 2, n) if not (i == 0 and j == n - 1))
        star = kernel_nonempty(P)
        print(f"polygon through the {n} points is simple: {simple}; star-shaped: {star}")
        assert simple
        if "star_shaped" in cfg.get("expect", {}):
            assert star == cfg["expect"]["star_shaped"]
    else:
        n = cfg["n"]
        for k, (lo, hi) in cfg["atoms"].items():
            ATOM[k] = (frac(lo), frac(hi))
            assert ATOM[k][0] <= ATOM[k][1]
    width = max(b - a for a, b in ATOM.values())

    # reference metric D*
    Ds = [[{} for _ in range(n)] for _ in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        if ref["type"] == "arc":
            f = [frac(x) for x in ref["frac"]]
            dq = abs(f[i] - f[j]); dq = min(dq, 1 - dq)
            v = {"L": dq}
        else:
            fwd, bwd = {}, {}
            for m in range(i, j):
                fwd = add(fwd, {atom(m, m + 1): 1})
            for m in list(range(j, n)) + list(range(0, i)):
                bwd = add(bwd, {atom(m, (m + 1) % n): 1})
            v = fwd if cmp(fwd, bwd, "reference arc") <= 0 else bwd
        Ds[i][j] = Ds[j][i] = v
    ref_rec, _, bstar, _ = recovery(Ds, n)
    ref_bars = diagram(Ds, n)
    assert ref_rec and len(ref_bars) == 1, "reference must recover C and have exactly one bar"
    bs, ds = ref_bars[0]
    assert skey(bs) == skey(bstar)
    Lstar = ev(add(ds, bs, -1))
    Dstar_max = cmax([Ds[i][j] for i, j in itertools.combinations(range(n), 2)], "diam*")
    diam_s = ev(Dstar_max)
    ref_iv = [(ev(bs), ev(ds))]
    Ldiam_s = L(Dstar_max)
    ref_sv = [(L(bs), L(ds))]
    ref_sv_n = [(sdiv(L(bs), Ldiam_s), sdiv(L(ds), Ldiam_s))]
    print(f"reference bar [{show(ev(bs))}, {show(ev(ds))}), L* = {show(Lstar)}, L*/diam = {show(idiv(Lstar, diam_s), 4)}")

    order = knn_order(n)
    rows, R = {}, set()
    vals = {"EM_orig": {}, "ED_orig": {}, "EM_norm": {}, "ED_norm": {}}
    kclose = None
    witnesses = cfg.get("cycle_interval_witness", [])
    if isinstance(witnesses, dict):
        witnesses = [witnesses]
    for k in range(1, n):
        E = {tuple(sorted((i, j))) for i in range(n) for j in order[i][:k]}
        if kclose is None and all(tuple(sorted((i, (i + 1) % n))) in E for i in range(n)):
            kclose = k
        D = graph_metric(n, E)
        if any(D[i][j] is None for i in range(n) for j in range(n)):
            continue
        rec, filling, t, coc = recovery(D, n)
        if rec:
            R.add(k)
        bars = diagram(D, n)
        for witness in witnesses:
            if k in witness["k"]:
                verify_cycle_interval(D, n, bars, t, witness)
                print(f"k={k}: verified cycle survival and filling at death")
        diam = cmax([D[i][j] for i, j in itertools.combinations(range(n), 2)], "diam_k")
        Ld = L(diam)
        prs = list(itertools.combinations(range(n), 2))
        em_o = smax(sabs(ssub(L(D[i][j]), L(Ds[i][j]))) for i, j in prs)
        em_n = smax(sabs(ssub(sdiv(L(D[i][j]), Ld), sdiv(L(Ds[i][j]), Ldiam_s))) for i, j in prs)
        X = [(L(b), L(d)) for b, d in bars]
        Xn = [(sdiv(b, Ld), sdiv(d, Ld)) for b, d in X]
        ed_o = bottleneck_sv(X, ref_sv)
        ed_n = bottleneck_sv(Xn, ref_sv_n)
        for nm, v in (("EM_orig", em_o), ("EM_norm", em_n), ("ED_orig", ed_o), ("ED_norm", ed_n)):
            vals[nm][k] = (*v.iv, v.key)
        X = [(b.iv, d.iv) for b, d in X]
        em_o, em_n, ed_o, ed_n = em_o.iv, em_n.iv, ed_o.iv, ed_n.iv
        rows[k] = dict(rec=rec, filling=filling, cocycle=coc, bars=X, em_o=em_o, ed_o=ed_o, em_n=em_n, ed_n=ed_n, t=ev(t))
    print(f"k_close = {kclose}; R = {sorted(R)}")
    print(" k  recovers  b_C        E_M orig   E_D orig   E_M norm   E_D norm   bars (original units)")
    for k, r in rows.items():
        bars = ", ".join(f"[{show(b, 4)},{show(d, 4)})" for b, d in r["bars"]) or "none"
        print(f"{k:2d}  {str(r['rec']):8s}  {show(r['t'], 6)}  {show(r['em_o'])}  {show(r['ed_o'])}  "
              f"{show(r['em_n'])}  {show(r['ed_n'])}   {bars}")
    out = {}
    for loss, v in vals.items():
        A = minimisers(v)
        out[loss] = (outcome(A, R), sorted(A))
        print(f"{loss}: minimisers {sorted(A)} -> {out[loss][0]}")
    for k, r in rows.items():
        if not r["rec"]:
            print(f"filling of C at b_C for k={k}: triangles {r['filling']}")
        else:
            print(f"cocycle for k={k} (value 1 on these edges, 0 elsewhere): {r['cocycle']}")
    exp = cfg.get("expect", {})
    ok = True
    if "kclose" in exp:
        ok &= exp["kclose"] == kclose
    if "R" in exp:
        ok &= sorted(exp["R"]) == sorted(R)
    for loss, (o, A) in exp.get("outcomes", {}).items():
        ok &= out[loss] == (o, sorted(A))
    if "offdiag_normalised" in exp:
        k = exp["offdiag_normalised"]
        deletion_lower = idiv(Lstar, diam_s)[0] / 2
        ok &= rows[k]["ed_n"][1] < deletion_lower and not rows[k]["rec"]
        print(f"k={k}: normalised diagram loss {show(rows[k]['ed_n'])}; "
              f"reference deletion cost at least {float(deletion_lower):.6f}")
    if "offdiag" in exp:
        k = exp["offdiag"]
        half = (Lstar[0] / 2, Lstar[1] / 2)
        r = rows[k]
        assert r["ed_o"][1] < half[0], "E_D(k) is not below L*/2"
        inside = [b for b in r["bars"] if imax([iabs(isub(b[0], ref_iv[0][0])), iabs(isub(b[1], ref_iv[0][1]))])[1] < half[0]]
        print(f"k={k}: E_D = {show(r['ed_o'])} < L*/2 = {show(half)}, so its match is off the diagonal; "
              f"bars within L*/2 of the reference bar: {[(show(a, 4), show(b, 4)) for a, b in inside]}")
        ok &= len(inside) >= 1 and not r["rec"] and k >= kclose
    print(f"atom interval width at most {float(width):.2e}; {STATS['decisions']} decisions, "
          f"smallest separation {float(STATS['min_sep']):.2e}")
    print("ALL CLAIMS VERIFIED" if ok else "CLAIM MISMATCH")
    mid = lambda iv: float((iv[0] + iv[1]) / 2)
    res = {"name": cfg["name"], "verified": bool(ok), "n": n, "kclose": kclose, "R": sorted(R),
           "Lstar": mid(Lstar), "Lstar_rel": mid(idiv(Lstar, diam_s)), "ref_bar": [mid(ev(bs)), mid(ev(ds))],
           "outcomes": {k: [o, A] for k, (o, A) in out.items()},
           "rows": {str(k): {"rec": r["rec"], "bC": mid(r["t"]), "EM_orig": mid(r["em_o"]), "ED_orig": mid(r["ed_o"]),
                             "EM_norm": mid(r["em_n"]), "ED_norm": mid(r["ed_n"]),
                             "bars": [[mid(b), mid(d)] for b, d in r["bars"]],
                             "filling": [list(T) for T in r["filling"]] if r["filling"] else None,
                             "cocycle": [list(e) for e in r["cocycle"]] if r["cocycle"] else None}
                    for k, r in rows.items()},
           "atom_width": float(width), "decisions": STATS["decisions"], "min_separation": float(STATS["min_sep"])}
    if "cycle_interval_witness" in cfg:
        res["cycle_interval_witness"] = cfg["cycle_interval_witness"]
    if "coords" in cfg:
        res["coords"] = cfg["coords"]; res["star_shaped"] = star
    json.dump(res, open(path.replace(".json", "") + "_verified.json", "w"), indent=1)
    return ok


if __name__ == "__main__":
    try:
        sys.exit(0 if main(sys.argv[1]) else 1)
    except Undecided as e:
        print("UNDECIDED:", e)
        sys.exit(2)
