"""Independent float64 reference implementations used by verify_phaseA_5to6.py.

Symmetric kNN shortest paths, the F2 Vietoris-Rips degree-one reduction, the exact bottleneck distance for
small diagrams, and the filling scale of the consecutive chain C. They share no code with src/.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def or_knn_shortest_path(C: np.ndarray, k: int) -> np.ndarray | None:
    """OR-kNN graph with chord weights and Floyd-Warshall all-pairs shortest path."""
    n = len(C)
    nbrs = []
    for i in range(n):
        order = sorted([j for j in range(n) if j != i], key=lambda j: (C[i, j], j))
        nbrs.append(set(order[:k]))
    D = np.full((n, n), np.inf)
    np.fill_diagonal(D, 0.0)
    for i in range(n):
        for j in range(i + 1, n):
            if j in nbrs[i] or i in nbrs[j]:
                D[i, j] = D[j, i] = C[i, j]
    for m in range(n):
        for i in range(n):
            for j in range(n):
                if D[i, m] + D[m, j] < D[i, j]:
                    D[i, j] = D[i, m] + D[m, j]
    if not np.all(np.isfinite(D)):
        return None
    return D


def f2_reduce_vr1(D: np.ndarray, tol: float) -> tuple[list[tuple[float, float]], list[tuple[int, int]]]:
    """From-scratch standard Z/2Z persistence reduction for H_1 of VR(D).

    Returns (bars_in_Dgm1, positive_edges_list) along with helper info via reduction.
    """
    n = len(D)
    edges = [(D[i, j], (i, j)) for i in range(n) for j in range(i + 1, n)]
    tris = [
        (max(D[i, j], D[j, m], D[i, m]), (i, j, m))
        for i in range(n)
        for j in range(i + 1, n)
        for m in range(j + 1, n)
    ]
    edges.sort(key=lambda x: (x[0], x[1]))
    tris.sort(key=lambda x: (x[0], x[1]))
    edge_idx = {e: idx for idx, (_, e) in enumerate(edges)}

    # Disjoint set for 0-simplices to determine positive vs negative edges
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pos_edges: set[int] = set()
    for idx, (_, (i, j)) in enumerate(edges):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
        else:
            pos_edges.add(idx)

    # Reduce boundary columns of triangles (rows = edge indices, low = largest row index)
    pivots: dict[int, int] = {}  # low_row -> bitmask of column rows
    bars: list[tuple[float, float]] = []
    paired_pos: set[int] = set()
    for t_val, (i, j, m) in tris:
        col = (1 << edge_idx[(i, j)]) | (1 << edge_idx[(i, m)]) | (1 << edge_idx[(j, m)])
        while col:
            low = col.bit_length() - 1
            if low in pivots:
                col ^= pivots[low]
            else:
                pivots[low] = col
                paired_pos.add(low)
                b_val = edges[low][0]
                if t_val - b_val > tol:
                    bars.append((b_val, t_val))
                break
    for idx in sorted(pos_edges):
        if idx not in paired_pos:
            bars.append((edges[idx][0], math.inf))
    bars.sort()
    return bars, [edges[idx][1] for idx in sorted(pos_edges)]


def bottleneck_exact(A: list[tuple[float, float]], B: list[tuple[float, float]]) -> float:
    """Exact bottleneck distance between two finite diagrams of finite intervals."""
    m, k = len(A), len(B)
    N = m + k
    if N == 0:
        return 0.0
    C = np.zeros((N, N), dtype=float)
    for i in range(m):
        for j in range(k):
            C[i, j] = max(abs(A[i][0] - B[j][0]), abs(A[i][1] - B[j][1]))
        for j in range(k, N):
            C[i, j] = 0.5 * (A[i][1] - A[i][0])
    for i in range(m, N):
        for j in range(k):
            C[i, j] = 0.5 * (B[j][1] - B[j][0])
    row, col = linear_sum_assignment(C)
    # Binary search / exact min-max over candidate entries actually matches linear bottleneck:
    # We compute threshold graph matchings over sorted unique entries of C.
    vals = sorted(set(C.ravel()))
    lo, hi = 0, len(vals) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        thr = vals[mid]
        # bipartite maximum matching via DFS/Kuhn
        adj = [[j for j in range(N) if C[i, j] <= thr] for i in range(N)]
        match_r = [-1] * N

        def dfs(u: int, seen: list[bool]) -> bool:
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    if match_r[v] == -1 or dfs(match_r[v], seen):
                        match_r[v] = u
                        return True
            return False

        matched = 0
        for u in range(N):
            if dfs(u, [False] * N):
                matched += 1
        if matched == N:
            hi = mid
        else:
            lo = mid + 1
    return float(vals[lo])


def find_c_chain_death(D: np.ndarray, tol: float) -> tuple[float, bool, float, list[tuple[int, int, int]]]:
    """Compute b_C(D), recovers C?, d_C(D), and filling 2-chain if boundary before b_C."""
    n = len(D)
    consec = [(i, (i + 1) % n) for i in range(n)]
    bC = max(D[i, j] for i, j in consec)
    edges = [(min(i, j), max(i, j)) for i in range(n) for j in range(i + 1, n)]
    eidx = {e: idx for idx, e in enumerate(edges)}
    c_vec = 0
    for i, j in consec:
        a, b = min(i, j), max(i, j)
        c_vec |= (1 << eidx[(a, b)])

    tris = []
    for i in range(n):
        for j in range(i + 1, n):
            for m in range(j + 1, n):
                diam = max(D[i, j], D[i, m], D[j, m])
                bnd = (1 << eidx[(i, j)]) | (1 << eidx[(i, m)]) | (1 << eidx[(j, m)])
                tris.append((diam, (i, j, m), bnd))
    tris.sort(key=lambda x: (x[0], x[1]))

    # Track minimum filtration value t at which c_vec becomes a boundary in Z/2Z
    # Maintain reduced basis of triangle boundaries added in filtration order
    basis: dict[int, tuple[int, int]] = {}  # low_bit -> (vec, comb_mask_over_added_tris)
    added_tris: list[tuple[int, int, int]] = []
    dC = math.inf
    filling: list[tuple[int, int, int]] = []
    idx = 0
    while idx < len(tris):
        t_cur = tris[idx][0]
        while idx < len(tris) and tris[idx][0] <= t_cur + 1e-14:
            _, tri, bnd = tris[idx]
            t_num = len(added_tris)
            added_tris.append(tri)
            comb = 1 << t_num
            v = bnd
            while v:
                low = v.bit_length() - 1
                if low in basis:
                    bv, bc = basis[low]
                    v ^= bv
                    comb ^= bc
                else:
                    basis[low] = (v, comb)
                    break
            idx += 1
        # Test whether c_vec is in span of basis
        rem = c_vec
        sol_comb = 0
        while rem:
            low = rem.bit_length() - 1
            if low in basis:
                bv, bc = basis[low]
                rem ^= bv
                sol_comb ^= bc
            else:
                break
        if rem == 0:
            dC = t_cur
            filling = [added_tris[t] for t in range(len(added_tris)) if (sol_comb >> t) & 1]
            break

    recovers = (dC - bC) > tol
    return bC, recovers, dC, filling

