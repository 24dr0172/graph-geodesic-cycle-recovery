"""Shorter-arc parity and arc support on a cyclically ordered sample.

Choose sorted arc fractions in [0,1). At a half-turn choose the arc avoiding
the cut. Below the triangle cutoff the cochain vanishes on boundaries.
The consecutive cycle has odd parity if every forward gap is below 1/2.
The saved labels 'once' and 'local' mean odd and zero parity respectively.
Neither determines the exact winding number or spatial extent.
The arc support definition follows the companion manuscript, Definition 4.1.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def omega_matrix(frac) -> np.ndarray:
    f = np.asarray(frac, float)
    d = np.abs(f[:, None] - f[None, :])
    return d > 0.5


def t_omega(D: np.ndarray, frac) -> float:
    """First Rips scale of a triangle whose three forward arcs are each at most half the curve."""
    f = np.asarray(frac, float)
    n = len(f)
    best = np.inf
    for a in range(n - 2):
        B, Cc = np.triu_indices(n - a - 1, 1)
        B, Cc = B + a + 1, Cc + a + 1
        a1 = f[B] - f[a]
        a2 = f[Cc] - f[B]
        a3 = 1.0 - (f[Cc] - f[a])
        ok = (a1 <= 0.5) & (a2 <= 0.5) & (a3 <= 0.5)
        if ok.any():
            s = np.maximum(np.maximum(D[a, B[ok]], D[B[ok], Cc[ok]]), D[a, Cc[ok]])
            best = min(best, float(s.min()))
    return best


def has_odd_cycle(edges: np.ndarray, W: np.ndarray) -> bool:
    """Does the graph with adjacency `edges` contain a cycle on which omega sums to one (mod 2)?"""
    n = len(edges)
    col = np.full(n, -1)
    nbrs = [np.flatnonzero(edges[v]) for v in range(n)]
    for s in range(n):
        if col[s] >= 0:
            continue
        col[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in nbrs[u]:
                want = col[u] ^ int(W[u, v])
                if col[v] < 0:
                    col[v] = want
                    q.append(v)
                elif col[v] != want:
                    return True
    return False


def once_around_graph(D: np.ndarray, frac, tol: float, W=None, T=None) -> bool:
    """Some scale t < T_omega carries a degree-one class with omega = 1.

    Distances within tol of T_omega count as equal to it, as in bar_birth_class. Without the tolerance two
    equal path lengths that differ only by rounding can leave an edge just below T_omega.
    """
    W = omega_matrix(frac) if W is None else W
    T = t_omega(D, frac) if T is None else T
    E = (D < T - tol) & ~np.eye(len(D), dtype=bool)
    return has_odd_cycle(E, W)


def bar_birth_class(D: np.ndarray, frac, u: float, tol: float, W=None, T=None) -> str:
    """Classify the class born at scale u.

    Require an isolated positive birth before assigning parity to a bar.
    'once'      omega vanishes on every class present below u and not at u: the class born at u has omega = 1;
    'local'     omega vanishes on every class at u: the class born at u has omega = 0;
    'ambiguous' an older class already has omega = 1, so the born class is determined only up to it;
    'late'      u >= T_omega, where we withhold the test.
    """
    W = omega_matrix(frac) if W is None else W
    T = t_omega(D, frac) if T is None else T
    if u >= T - tol:
        return "late"
    off = ~np.eye(len(D), dtype=bool)
    before = has_odd_cycle((D < u - tol) & off, W)
    if before:
        return "ambiguous"
    at = has_odd_cycle((D <= u + tol) & off, W)
    return "once" if at else "local"


# --------------------------------------------------------------------------- arc support


def _arcmax_from(M: np.ndarray) -> np.ndarray:
    """F[p, j] = max of M[p, i] over i on the forward arc p, p+1, ..., j."""
    n = len(M)
    r = np.arange(n)
    idx = (r[:, None] + r[None, :]) % n           # idx[p, s] = p + s
    rolled = np.take_along_axis(M, idx, axis=1)
    acc = np.maximum.accumulate(rolled, axis=1)
    out = np.empty_like(M)
    np.put_along_axis(out, idx, acc, axis=1)
    return out


def _arcmax_to(M: np.ndarray) -> np.ndarray:
    """T[p, j] = max of M[p, i] over i on the forward arc j, j+1, ..., p."""
    n = len(M)
    r = np.arange(n)
    idx = (r[:, None] - r[None, :]) % n           # idx[p, s] = p - s
    rolled = np.take_along_axis(M, idx, axis=1)
    acc = np.maximum.accumulate(rolled, axis=1)
    out = np.empty_like(M)
    np.put_along_axis(out, idx, acc, axis=1)
    return out


def consecutive_arcmax(C: np.ndarray) -> np.ndarray:
    """G[a, b] = largest consecutive chord on the forward arc from a to b (0 on the diagonal)."""
    n = len(C)
    g = C[np.arange(n), (np.arange(n) + 1) % n]
    r = np.arange(n)
    idx = (r[:, None] + r[None, :]) % n           # vertex a + s
    steps = g[idx]                                # chord of step a+s -> a+s+1
    acc = np.maximum.accumulate(steps, axis=1)    # acc[a, s] = max over steps a..a+s
    out = np.zeros_like(C)
    # arc a -> a+s uses steps a..a+s-1
    vals = np.concatenate([np.zeros((n, 1)), acc[:, :-1]], axis=1)
    np.put_along_axis(out, idx, vals, axis=1)
    return out


def arc_supported(adj: np.ndarray, C: np.ndarray, D: np.ndarray, G=None, rel=1e-12) -> bool:
    """Every edge of the graph `adj` (chord weights C, shortest-path metric D) has arc support."""
    G = consecutive_arcmax(C) if G is None else G
    F = _arcmax_from(D)
    T = _arcmax_to(D)
    a, b = np.nonzero(np.triu(adj, 1))
    c = C[a, b] * (1 + rel)
    fwd = (G[a, b] <= c) & ((F[a, b] <= c) | (T[b, a] <= c))
    bwd = (G[b, a] <= c) & ((F[b, a] <= c) | (T[a, b] <= c))
    return bool(np.all(fwd | bwd))


def orknn_adjacency(order: np.ndarray, k: int) -> np.ndarray:
    n = len(order)
    A = np.zeros((n, n), bool)
    A[np.repeat(np.arange(n), k), order[:, :k].ravel()] = True
    return A | A.T
