"""Independent check of the seven-point example (standard library only).

This file shares no code with interval_verify.py. It reads only the rational enclosures of the
curve length and of the 21 chords written by geom_bounds.py (certificate_7pt_bounds.json), and
the filling and cocycle printed by interval_verify.py, which it re-checks from scratch.

Every quantity is a closed interval [lo, hi] of exact fractions that contains the true value.
Sums, maxima, minima, absolute values and quotients of such intervals contain the true results.
Two different quantities are compared only when their intervals are disjoint; otherwise the
script stops. So every printed claim is a proof for this sample, given the enclosures.

Run:  python3 check_seven.py
"""
import itertools
import json
import os
from fractions import Fraction as Q

HERE = os.path.dirname(os.path.abspath(__file__))
N = 7
GAPS = []  # widths of every decided comparison, to report the smallest


class I:
    """Closed interval of fractions."""
    def __init__(self, lo, hi=None):
        self.lo, self.hi = Q(lo), Q(lo if hi is None else hi)
        assert self.lo <= self.hi

    def __add__(self, o):
        return I(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, o):
        return I(self.lo - o.hi, self.hi - o.lo)

    def times(self, q):  # q >= 0 exact
        return I(self.lo * q, self.hi * q)

    def over(self, o):  # both positive
        assert self.lo >= 0 and o.lo > 0
        return I(self.lo / o.hi, self.hi / o.lo)

    def __repr__(self):
        return f"{float(self.lo):.10f}"


def imax(xs):
    xs = list(xs)
    return I(max(x.lo for x in xs), max(x.hi for x in xs))


def imin(xs):
    xs = list(xs)
    return I(min(x.lo for x in xs), min(x.hi for x in xs))


def iabs(x):
    if x.lo >= 0:
        return x
    if x.hi <= 0:
        return I(-x.hi, -x.lo)
    return I(0, max(-x.lo, x.hi))


def less(x, y, what):
    """Decide x < y for two different quantities; stop if their intervals overlap."""
    if x.hi < y.lo:
        GAPS.append(y.lo - x.hi)
        return True
    if y.hi < x.lo:
        GAPS.append(x.lo - y.hi)
        return False
    raise SystemExit(f"UNDECIDED: {what}")


# ------------------------------------------------------------------ input
B = json.load(open(os.path.join(HERE, "certificate_7pt_bounds.json")))
atoms = {k: I(Q(v[0]), Q(v[1])) for k, v in B["atoms"].items()}
chord = {}
for i, j in itertools.combinations(range(N), 2):
    chord[i, j] = chord[j, i] = atoms[f"c_{i}_{j}"]
f = [Q(x) for x in B["reference"]["frac"]]
Lcurve = atoms["L"]
pairs = list(itertools.combinations(range(N), 2))
cons = [(i, (i + 1) % N) for i in range(N)]


def key(e):
    return tuple(sorted(e))


# reference metric: shorter arc, L times an exact fraction
Dref = {}
for i, j in pairs:
    d = abs(f[i] - f[j])
    Dref[i, j] = Dref[j, i] = Lcurve.times(min(d, 1 - d))

# ------------------------------------------------------------------ step 1: neighbour ranks and graphs
rank = {}
for i in range(N):
    others = [j for j in range(N) if j != i]
    for a, b in itertools.combinations(others, 2):  # every pair from i must be decided: no rank ties
        less(chord[i, a], chord[i, b], f"rank tie at {i}: {a},{b}")
    rank[i] = sorted(others, key=lambda j: chord[i, j].lo)


def graph(k):
    return {key((i, j)) for i in range(N) for j in rank[i][:k]}


def connected(E):
    seen, todo = {0}, [0]
    while todo:
        v = todo.pop()
        for a, b in E:
            for x, y in ((a, b), (b, a)):
                if x == v and y not in seen:
                    seen.add(y)
                    todo.append(y)
    return len(seen) == N


Ks = [k for k in range(1, N) if connected(graph(k))]
kclose = min(k for k in range(1, N) if all(key(e) in graph(k) for e in cons))


def shortest_paths(E):
    """Floyd on intervals; each entry encloses the true shortest-path length."""
    INF = None
    D = {(i, j): (I(0) if i == j else (chord[i, j] if key((i, j)) in E else INF)) for i in range(N) for j in range(N)}
    for m in range(N):
        for i in range(N):
            for j in range(N):
                if D[i, m] is not None and D[m, j] is not None:
                    cand = D[i, m] + D[m, j]
                    D[i, j] = cand if D[i, j] is None else imin([D[i, j], cand])
    return {(i, j): D[i, j] for i in range(N) for j in range(N) if i != j}


# ------------------------------------------------------------------ step 2: the class of C, and diagrams
def order_edges(D):
    """Edges sorted by distance; every two different edges are decided."""
    for (a, b) in itertools.combinations(pairs, 2):
        less(D[a], D[b], f"edge order {a} vs {b}")
    return sorted(pairs, key=lambda e: D[e].lo)


def vec(edges, idx):
    v = 0
    for e in edges:
        v ^= 1 << idx[key(e)]
    return v


def boundary(T, idx):
    a, b, c = T
    return vec([(a, b), (b, c), (a, c)], idx)


def rank_f2(vectors):
    basis = {}
    for v in vectors:
        while v:
            p = v.bit_length() - 1
            if p in basis:
                v ^= basis[p]
            else:
                basis[p] = v
                break
    return len(basis)


def class_of_C(D, filling=None, cocycle=None):
    """Return (recovers, b_C, decided triangle list). Checks a given filling or cocycle directly."""
    bmax = cons[0]
    for e in cons[1:]:
        if less(D[bmax], D[e], f"b_C argmax {bmax} {e}"):
            bmax = e
    bC = D[bmax]
    present = [e for e in pairs if key(e) == key(bmax) or less(D[e], bC, f"edge {e} vs b_C")]
    pset = set(present)
    tris = [T for T in itertools.combinations(range(N), 3)
            if all(key(e) in pset for e in ((T[0], T[1]), (T[1], T[2]), (T[0], T[2])))]
    idx = {e: n for n, e in enumerate(pairs)}
    cvec = vec(cons, idx)
    cols = [boundary(T, idx) for T in tris]
    rec = rank_f2(cols + [cvec]) > rank_f2(cols)
    if filling is not None:  # the triangles must be present and their boundaries must add up to C
        assert all(tuple(T) in tris for T in filling)
        acc = 0
        for T in filling:
            acc ^= boundary(tuple(T), idx)
        assert acc == cvec, "filling does not add up to C"
    if cocycle is not None:  # zero on every triangle boundary, one on C
        z = vec(cocycle, idx)
        assert all(bin(c & z).count("1") % 2 == 0 for c in cols), "cocycle not zero on a triangle"
        assert bin(cvec & z).count("1") % 2 == 1, "cocycle not one on C"
    return rec, bC


def diagram(D):
    """Degree-one bars of VR(D), each as (birth interval, death interval, birth edge)."""
    E = order_edges(D)
    pos = {e: n for n, e in enumerate(E)}
    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    creators = set()
    for e in E:  # an edge creates a cycle iff its ends are already connected
        a, b = find(e[0]), find(e[1])
        if a == b:
            creators.add(e)
        else:
            parent[a] = b
    tris = list(itertools.combinations(range(N), 3))
    top = lambda T: max(((T[0], T[1]), (T[1], T[2]), (T[0], T[2])), key=lambda e: pos[e])
    tris.sort(key=lambda T: pos[top(T)])  # a triangle enters with its longest edge
    low_of = {}
    bars = []
    for T in tris:
        col = sum(1 << pos[e] for e in ((T[0], T[1]), (T[1], T[2]), (T[0], T[2])))
        while col and (col.bit_length() - 1) in low_of:
            col ^= low_of[col.bit_length() - 1]
        if col:
            p = col.bit_length() - 1
            low_of[p] = col
            birth, death = E[p], top(T)
            if birth != death:  # zero-length pairs are not bars
                bars.append((D[birth], D[death], birth))
    assert {E[p] for p in low_of} == creators, "a cycle never dies"
    return bars


def bottleneck_one(bars, ref):
    """Bottleneck distance to a diagram with the single bar ref = (b, d)."""
    half = lambda u, v: (v - u).times(Q(1, 2))
    b, d = ref
    opts = [imax([half(b, d)] + [half(u, v) for u, v, _ in bars])]
    for j, (u, v, _) in enumerate(bars):
        rest = [half(x, y) for t, (x, y, _) in enumerate(bars) if t != j]
        opts.append(imax([iabs(u - b), iabs(v - d)] + rest))
    return imin(opts)


# ------------------------------------------------------------------ run
V = json.load(open(os.path.join(HERE, "certificate_7pt_bounds_verified.json")))
ref_bars = diagram(Dref)
assert len(ref_bars) == 1, "reference diagram is not a single bar"
bstar, dstar = ref_bars[0][0], ref_bars[0][1]
ref_rec, ref_bC = class_of_C(Dref)
assert ref_rec
Lstar = dstar - bstar
diam_ref = imax(Dref.values())
print(f"reference: single bar [{bstar}, {dstar}), L* = {Lstar}, diam(D*) = {diam_ref}")
print(f"connected k: {Ks}; k_close = {kclose}")

rows = {}
for k in Ks:
    D = shortest_paths(graph(k))
    w = V["rows"][str(k)]
    rec, bC = class_of_C(D, filling=w.get("filling"), cocycle=w.get("cocycle"))
    bars = diagram(D)
    diam = imax(D.values())
    nD = {e: D[e].over(diam) for e in D}
    nref = {e: Dref[e].over(diam_ref) for e in Dref}
    nbars = [(u.over(diam), v.over(diam), e) for u, v, e in bars]
    rows[k] = dict(rec=rec, bC=bC, bars=bars,
                   EM_orig=imax(iabs(D[e] - Dref[e]) for e in D),
                   ED_orig=bottleneck_one(bars, (bstar, dstar)),
                   EM_norm=imax(iabs(nD[e] - nref[e]) for e in nD),
                   ED_norm=bottleneck_one(nbars, (bstar.over(diam_ref), dstar.over(diam_ref))))
    print(f"k={k}: recovers={rec}  E_M={rows[k]['EM_orig']}  E_D={rows[k]['ED_orig']}  "
          f"E_M norm={rows[k]['EM_norm']}  E_D norm={rows[k]['ED_norm']}  bars={[(u, v) for u, v, _ in bars]}")

R = [k for k in Ks if rows[k]["rec"]]
claims = []


def unique_min(loss):
    """The unique minimiser of a loss, every other value strictly larger (disjoint intervals)."""
    best = min(Ks, key=lambda k: rows[k][loss].lo)
    for k in Ks:
        if k != best:
            assert less(rows[best][loss], rows[k][loss], f"{loss} at {best} vs {k}")
    return best


assert kclose == 3 and R == [3, 4, 5, 6], (kclose, R)
claims.append(f"k_close = 3 and the graphs that keep C are k = {R}")
for loss, want, ok in (("EM_orig", 2, False), ("ED_orig", 2, False), ("EM_norm", 6, True), ("ED_norm", 2, False)):
    got = unique_min(loss)
    assert got == want and (got in R) == ok
    claims.append(f"{loss}: unique minimiser k = {got} ({'keeps' if ok else 'has lost'} C)")
# k = 2: its only bar dies before C is even present, so it is made by another cycle
(u, v, _), = rows[2]["bars"]
assert less(v, rows[2]["bC"], "death of the k=2 bar vs b_C")
claims.append("the only bar of k = 2 dies before b_C(D_2): it is not the class of C")
assert less(rows[2]["ED_orig"], Lstar.times(Q(1, 2)), "E_D(2) vs L*/2")
claims.append("E_D(2) < L*/2, so the reference bar is matched to that other bar, not to the diagonal")

print("\nchecked claims:")
for c in claims:
    print("  -", c)
print(f"decided comparisons: {len(GAPS)}; smallest gap between compared intervals: {float(min(GAPS)):.3e}")
print("ALL SEVEN-POINT CLAIMS CHECKED")
