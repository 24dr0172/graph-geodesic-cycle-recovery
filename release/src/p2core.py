"""Core library for graph distances, persistence diagrams and cycle recovery (standalone).

Metric and filtration conventions:
  * curve  r(theta) = 1 + a cos(2 theta), counterclockwise, arc zero at theta = 0
  * graphs undirected OR-kNN, Euclidean chord weights, ranks tie-broken by vertex label
  * reference D* = minor-arc distance (original units = arc fraction * curve length L)
  * Rips thresholds closed; coefficients F2
  * recovery of k  <=>  the consecutive chain C is nonzero in H1(VR(D_k; b_C(D_k)))
"""
from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, shortest_path

REL_TOL = 1e-9  # relative tolerance (times the reference diameter) for ties and positivity

# --------------------------------------------------------------------------- geometry


@lru_cache(maxsize=16)
def arc_table(a: float, grid: int = 2_000_001):
    th = np.linspace(0.0, 2 * np.pi, grid)
    r = 1 + a * np.cos(2 * th)
    speed = np.sqrt(r ** 2 + (2 * a * np.sin(2 * th)) ** 2)
    S = cumulative_trapezoid(speed, th, initial=0.0)
    return th, S, float(S[-1])


def curve_points(a: float, frac) -> tuple[np.ndarray, float]:
    th, S, L = arc_table(float(a))
    t = np.interp(np.asarray(frac, float) * L, S, th)
    r = 1 + a * np.cos(2 * t)
    return np.c_[r * np.cos(t), r * np.sin(t)], L


def chords(X: np.ndarray) -> np.ndarray:
    return np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)


def intrinsic(frac, L: float) -> np.ndarray:
    f = np.asarray(frac, float)
    d = np.abs(f[:, None] - f[None, :])
    return np.minimum(d, 1 - d) * L


# --------------------------------------------------------------------------- graphs


def knn_order(C: np.ndarray) -> np.ndarray:
    """order[i] = other vertices sorted by (chord from i, label)."""
    n = len(C)
    out = np.empty((n, n - 1), int)
    for i in range(n):
        others = np.array([j for j in range(n) if j != i])
        out[i] = others[np.lexsort((others, C[i, others]))]
    return out


def closure_index(order: np.ndarray) -> int:
    """First symmetric OR-kNN graph containing the consecutive cycle."""
    n = len(order)
    vertices = np.arange(n)
    successors = (vertices + 1) % n
    ranks = np.empty((n, n), dtype=int)
    ranks[vertices[:, None], order] = np.arange(1, n)
    return int(np.minimum(ranks[vertices, successors], ranks[successors, vertices]).max())


def orknn_metric(C: np.ndarray, order: np.ndarray, k: int):
    n = len(C)
    A = np.zeros((n, n), bool)
    rows = np.repeat(np.arange(n), k)
    A[rows, order[:, :k].ravel()] = True
    A |= A.T
    D = shortest_path(csr_matrix(np.where(A, C, 0.0)), directed=False)
    return None if np.isinf(D).any() else D


def polygon_metric(C: np.ndarray) -> np.ndarray:
    n = len(C)
    W = np.zeros((n, n))
    for i in range(n):
        j = (i + 1) % n
        W[i, j] = W[j, i] = C[i, j]
    return shortest_path(csr_matrix(W), directed=False)


# --------------------------------------------------------------------------- persistence


def dgm1(D: np.ndarray, tol: float) -> np.ndarray:
    """Positive H1 bars of VR(D) over F2 (GUDHI, float64 filtration)."""
    import gudhi

    st = gudhi.RipsComplex(distance_matrix=D).create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2, min_persistence=0)
    I = np.asarray(st.persistence_intervals_in_dimension(1), float).reshape(-1, 2)
    I = I[np.isfinite(I[:, 1])]
    return I[(I[:, 1] - I[:, 0]) > tol]


def dgm1_reduction(D: np.ndarray, tol: float) -> np.ndarray:
    """Independent F2 boundary-matrix reduction (pure Python, for cross-checks, small n)."""
    n = len(D)
    simp = []
    for size in (1, 2, 3):
        for v in itertools.combinations(range(n), size):
            t = max((D[i, j] for i, j in itertools.combinations(v, 2)), default=0.0)
            simp.append((float(t), size, v))
    simp.sort()
    index = {v: q for q, (_, _, v) in enumerate(simp)}
    piv, bars = {}, []
    for death, size, v in simp:
        col = 0
        if size > 1:
            for j in range(size):
                col ^= 1 << index[v[:j] + v[j + 1:]]
        while col:
            p = col.bit_length() - 1
            if p not in piv:
                break
            col ^= piv[p]
        if col:
            p = col.bit_length() - 1
            piv[p] = col
            birth, bdim, _ = simp[p]
            if bdim == 2 and death - birth > tol:
                bars.append((birth, death))
    return np.asarray(sorted(bars), float).reshape(-1, 2)


def bottleneck(A: np.ndarray, B: np.ndarray) -> float:
    """Exact bottleneck distance between finite diagrams (L_inf ground metric)."""
    A = np.asarray(A, float).reshape(-1, 2)
    B = np.asarray(B, float).reshape(-1, 2)
    p, q = len(A), len(B)
    if p + q == 0:
        return 0.0
    m = p + q
    cost = np.full((m, m), np.inf)
    if p and q:
        cost[:p, :q] = np.maximum(np.abs(A[:, None, 0] - B[None, :, 0]), np.abs(A[:, None, 1] - B[None, :, 1]))
    for i in range(p):
        cost[i, q + i] = (A[i, 1] - A[i, 0]) / 2
    for j in range(q):
        cost[p + j, j] = (B[j, 1] - B[j, 0]) / 2
    cost[p:, q:] = 0.0
    cand = np.unique(cost[np.isfinite(cost)])
    lo, hi = 0, len(cand) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if (maximum_bipartite_matching(csr_matrix(cost <= cand[mid]), perm_type="column") >= 0).all():
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


# --------------------------------------------------------------------------- class of C


def _cyc_edges(n):
    return [(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)]


def b_C(D: np.ndarray) -> float:
    n = len(D)
    return max(D[e] for e in _cyc_edges(n))


def chain_bounds(D: np.ndarray, t: float, tol: float, coeff: int = 2) -> bool:
    """Is C a sum of boundaries of triangles of VR(D; t) (closed threshold, slack tol)?

    coeff=2 uses bitset elimination; coeff=3 uses oriented boundaries over Z/3.
    """
    n = len(D)
    iu, ju = np.where(np.triu(D <= t + tol, 1))
    eidx = {(int(i), int(j)): q for q, (i, j) in enumerate(zip(iu, ju))}
    cyc = _cyc_edges(n)
    if any(e not in eidx for e in cyc):
        raise ValueError("C is not in VR(D; t)")
    nb = [set() for _ in range(n)]
    for i, j in eidx:
        nb[i].add(j)
        nb[j].add(i)
    tris = [(i, j, k) for (i, j) in eidx for k in nb[i] & nb[j] if k > j]
    if coeff == 2:
        piv = {}
        for i, j, k in tris:
            v = (1 << eidx[(i, j)]) | (1 << eidx[(i, k)]) | (1 << eidx[(j, k)])
            while v:
                p = v.bit_length() - 1
                if p in piv:
                    v ^= piv[p]
                else:
                    piv[p] = v
                    break
        v = 0
        for e in cyc:
            v ^= 1 << eidx[e]
        while v:
            p = v.bit_length() - 1
            if p not in piv:
                return False
            v ^= piv[p]
        return True
    # Z/3 with orientation: boundary(ijk) = jk - ik + ij ; C = sum of oriented (i -> i+1)
    P = 3
    piv = {}

    def red(vec):
        while vec:
            p = max(vec)
            if p not in piv:
                return vec
            row = piv[p]
            f = vec[p] * pow(row[p], P - 2, P) % P
            for key, val in row.items():
                nv = (vec.get(key, 0) - f * val) % P
                if nv:
                    vec[key] = nv
                else:
                    vec.pop(key, None)
        return vec

    for i, j, k in tris:
        vec = {eidx[(j, k)]: 1, eidx[(i, k)]: P - 1, eidx[(i, j)]: 1}
        vec = red(vec)
        if vec:
            piv[max(vec)] = vec
    vec = {}
    for i in range(n):
        a, b = i, (i + 1) % n
        e = eidx[(min(a, b), max(a, b))]
        vec[e] = (vec.get(e, 0) + (1 if a < b else P - 1)) % P
    vec = {q: v for q, v in vec.items() if v}
    return not red(vec)


def recovers(D: np.ndarray, tol: float, coeff: int = 2) -> bool:
    return not chain_bounds(D, b_C(D), tol, coeff)


def d_C(D: np.ndarray, tol: float) -> float:
    """First closed threshold at which C bounds (binary search over pair distances)."""
    b = b_C(D)
    vals = np.unique(D[np.triu_indices(len(D), 1)])
    vals = vals[vals >= b - tol]
    lo, hi = 0, len(vals) - 1
    if not chain_bounds(D, vals[hi], tol):
        return math.inf
    while lo < hi:
        mid = (lo + hi) // 2
        if chain_bounds(D, vals[mid], tol):
            hi = mid
        else:
            lo = mid + 1
    return float(vals[lo])


# --------------------------------------------------------------------------- outcomes


def classify(scores: dict, R: set, tol: float):
    """Return (argmin set, outcome, strict margin). margin>0 <=> every argmin misses by that much."""
    if not scores:
        return set(), "disconnected", float("nan")
    best = min(scores.values())
    A = {k for k, v in scores.items() if v <= best + tol}
    if not R:
        return A, "no_recovery", float("nan")
    margin = min(scores[k] for k in R) - best
    if A <= R:
        return A, "safe", margin
    if A & R:
        return A, "tie", margin
    return A, "strict", margin



def audit_neighbourhood(
    points, reference, *, candidate_set=None, score="EM_orig", tie_rule="smallest",
    score_tolerance=0.0, recovery_tolerance=0.0,
):
    """Audit Algorithm 1 on vertices in cyclic order.

    Reference distances share that order. Search the connected candidates and
    evaluate recovery by testing the ordered chain against Rips boundaries.
    """
    points = np.asarray(points, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if points.ndim != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Expected at least three finite coordinate rows")
    if reference.shape != (len(points), len(points)) or not np.isfinite(reference).all():
        raise ValueError("Expected finite reference distances on the same vertices")
    symmetry_tolerance = len(points) * np.finfo(float).eps
    if (not np.allclose(reference, reference.T, rtol=symmetry_tolerance, atol=0.0)
            or np.any(reference < 0) or np.any(np.diag(reference) != 0)):
        raise ValueError("Reference distances must be symmetric and nonnegative with a zero diagonal")
    # Sums along a path can differ slightly when accumulated in reverse order.
    reference = 0.5 * reference + 0.5 * reference.T
    if score not in {"EM_orig", "ED_orig"}:
        raise ValueError("Use EM_orig or ED_orig")
    if tie_rule not in {"smallest", "largest"}:
        raise ValueError("Use smallest or largest")
    if not all(np.isfinite(tol) and tol >= 0 for tol in (score_tolerance, recovery_tolerance)):
        raise ValueError("Tolerances must be finite and nonnegative")

    weights = chords(points)
    if np.count_nonzero(weights == 0) != len(points):
        raise ValueError("Coordinates must be distinct")
    order = knn_order(weights)
    candidates = range(1, len(points)) if candidate_set is None else sorted(set(candidate_set))
    reference_bars = dgm1(reference, 0.0) if score == "ED_orig" else None
    losses, metrics = {}, {}
    for k in candidates:
        if not isinstance(k, (int, np.integer)) or not 1 <= k < len(points):
            raise ValueError("Each candidate must be an integer in 1 <= k < n")
        distances = orknn_metric(weights, order, k)
        if distances is None:
            continue
        metrics[k] = distances
        if reference_bars is None:
            losses[k] = float(np.abs(distances - reference).max())
        else:
            losses[k] = bottleneck(dgm1(distances, 0.0), reference_bars)
    if not losses:
        raise ValueError("The search must contain a connected graph")

    recovering = {k for k, distances in metrics.items() if recovers(distances, recovery_tolerance)}
    near_minimisers, outcome, price = classify(losses, recovering, score_tolerance)
    tied = sorted(near_minimisers)
    selected = tied[0] if tie_rule == "smallest" else tied[-1]
    return {
        "closure_k": closure_index(order), "scores": losses, "near_minimisers": tied,
        "selected_k": selected, "selected_recovers": selected in recovering,
        "recovering_k": sorted(recovering), "outcome": outcome,
        "recovery_price": price if recovering else None,
    }


def evaluate_cloud(frac, a: float, with_dC: bool = True, keep_matrices: bool = False):
    """Full k-sweep for one sample. Returns dict with per-k records and per-convention outcomes."""
    frac = np.asarray(frac, float)
    X, L = curve_points(a, frac)
    C = chords(X)
    Ds = intrinsic(frac, L)
    n = len(frac)
    order = knn_order(C)
    diam_s = Ds.max()
    out = {"n": n, "a": a, "L": L, "diam_ref": diam_s}
    tol_o = REL_TOL * diam_s
    ref_rec = recovers(Ds, tol_o)
    bC_s = b_C(Ds)
    dC_s = d_C(Ds, tol_o) if (with_dC and ref_rec) else float("nan")
    out.update(ref_recovers=ref_rec, bC_ref=bC_s, dC_ref=dC_s,
               Lstar=(dC_s - bC_s) if ref_rec else 0.0)
    rec_gap = np.min(np.diff(np.sort(C + np.diag(np.full(n, np.inf)), axis=1), axis=1)[:, : n - 2]) if n > 2 else np.inf
    out["min_rank_gap"] = float(rec_gap)
    Dpoly = polygon_metric(C)
    recs, mats = [], {}
    conv = {"orig": (Ds, 1.0), "norm": (Ds / diam_s, 1.0 / diam_s)}
    ref_dgm = {c: dgm1(M, REL_TOL * M.max()) for c, (M, _) in conv.items()}
    out["ref_bars"] = {c: ref_dgm[c].tolist() for c in conv}
    for k in range(1, n):
        Dk = orknn_metric(C, order, k)
        if Dk is None:
            continue
        r = {"k": k, "recovers": recovers(Dk, tol_o), "diam": Dk.max()}
        for c, (R0, _) in conv.items():
            M = Dk if c == "orig" else Dk / Dk.max()
            tol = REL_TOL * R0.max()
            bars = dgm1(M, tol)
            diff = M - R0
            r[f"EM_{c}"] = float(np.abs(diff).max())
            r[f"ED_{c}"] = bottleneck(bars, ref_dgm[c])
            r[f"eps_plus_{c}"] = float(max(diff.max(), 0.0))
            r[f"eps_minus_{c}"] = float(max((-diff).max(), 0.0))
            r[f"nbars_{c}"] = len(bars)
            r[f"maxpers_{c}"] = float((bars[:, 1] - bars[:, 0]).max()) if len(bars) else 0.0
            r[f"bars_{c}"] = bars.tolist()
        recs.append(r)
        if keep_matrices:
            mats[k] = Dk
    out["records"] = recs
    R = {r["k"] for r in recs if r["recovers"]}
    out["R"] = sorted(R)
    for c, (R0, s) in conv.items():
        tol = REL_TOL * R0.max()
        for loss in ("EM", "ED"):
            A, oc, mg = classify({r["k"]: r[f"{loss}_{c}"] for r in recs}, R, tol)
            out[f"{loss}_{c}"] = {"argmin": sorted(A), "outcome": oc, "margin": mg}
        # polygon baseline in this convention
        P = Dpoly if c == "orig" else Dpoly / Dpoly.max()
        out[f"poly_EM_{c}"] = float(np.abs(P - R0).max())
        out[f"poly_ED_{c}"] = bottleneck(dgm1(P, tol), ref_dgm[c])
    out["poly_recovers"] = recovers(Dpoly, tol_o)
    if keep_matrices:
        out["_mats"] = mats
        out["_C"] = C
        out["_Ds"] = Ds
    return out
