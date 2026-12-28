"""Independent decimal checks of the eleven-point polygon and perturbation margins."""
from __future__ import annotations

from decimal import Decimal, getcontext
from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np

getcontext().prec = 60

HERE = Path(__file__).resolve().parent
REL = HERE.parent
sys.path[:0] = [str(REL / "src"), str(REL / ".deps")]

from p2core import chords


# ---------------------------------------------------------------------------
# Step 05: Independent 60-digit Decimal verifier for the 11-pt star polygon
# ---------------------------------------------------------------------------

STAR_PTS = [
    (16, 23), (1, 14), (-18, 28), (-21, 17), (-28, 16), (-12, -22),
    (-8, -22), (1, -17), (6, -19), (17, -14), (23, -3),
]


def dec_dist_matrix(pts) -> list[list[Decimal]]:
    n = len(pts)
    C = [[Decimal(0)] * n for _ in range(n)]
    for i in range(n):
        xi, yi = Decimal(pts[i][0]), Decimal(pts[i][1])
        for j in range(i + 1, n):
            xj, yj = Decimal(pts[j][0]), Decimal(pts[j][1])
            d = ((xi - xj) ** 2 + (yi - yj) ** 2).sqrt()
            C[i][j] = C[j][i] = d
    return C


def dec_dijkstra_all_pairs(C, edges_set) -> list[list[Decimal]] | None:
    n = len(C)
    INF = Decimal("1e30")
    D = [[INF] * n for _ in range(n)]
    for i in range(n):
        D[i][i] = Decimal(0)
    for i, j in edges_set:
        D[i][j] = D[j][i] = C[i][j]
    for m in range(n):
        for i in range(n):
            dim = D[i][m]
            if dim >= INF:
                continue
            for j in range(n):
                via = dim + D[m][j]
                if via < D[i][j]:
                    D[i][j] = via
    if any(D[0][j] >= INF for j in range(n)):
        return None
    return D


def dec_vr1_and_cycle_death(D: list[list[Decimal]], n: int, tol: Decimal):
    edges = sorted(
        ((D[i][j], (i, j)) for i in range(n) for j in range(i + 1, n)),
        key=lambda x: (x[0], x[1]),
    )
    eidx = {e: idx for idx, (_, e) in enumerate(edges)}
    c_mask = 0
    for i in range(n):
        j = (i + 1) % n
        a, b = min(i, j), max(i, j)
        c_mask |= 1 << eidx[(a, b)]
    bC = max(D[i][(i + 1) % n] for i in range(n))

    parent = list(range(n))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    pos_edges = set()
    for idx, (_, (i, j)) in enumerate(edges):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
        else:
            pos_edges.add(idx)

    tris = sorted(
        (
            (max(D[i][j], D[j][m], D[i][m]), (i, j, m))
            for i in range(n)
            for j in range(i + 1, n)
            for m in range(j + 1, n)
        ),
        key=lambda x: (x[0], x[1]),
    )

    pivots: dict[int, int] = {}
    bars: list[tuple[Decimal, Decimal]] = []
    paired = set()
    dC = None
    for t_val, (i, j, m) in tris:
        col = (1 << eidx[(i, j)]) | (1 << eidx[(j, m)]) | (1 << eidx[(i, m)])
        v = col
        while v:
            low = v.bit_length() - 1
            if low in pivots:
                v ^= pivots[low]
            else:
                pivots[low] = v
                paired.add(low)
                u_val = edges[low][0]
                if t_val - u_val > tol:
                    bars.append((u_val, t_val))
                break
        if dC is None and t_val >= bC - tol:
            rem = c_mask
            while rem:
                low = rem.bit_length() - 1
                if low in pivots:
                    rem ^= pivots[low]
                else:
                    break
            if rem == 0:
                dC = t_val
    assert len(paired) == len(pos_edges), "Unpaired cycle in finite complex"
    assert dC is not None
    bars.sort()
    return bars, bC, dC


def dec_bottleneck(bars: list[tuple[Decimal, Decimal]], ref_bar: tuple[Decimal, Decimal]) -> Decimal:
    b0, d0 = ref_bar
    best = max([(d0 - b0) / Decimal(2)] + [(v - u) / Decimal(2) for u, v in bars])
    for j, (u, v) in enumerate(bars):
        match_cost = max(abs(u - b0), abs(v - d0))
        others = [(t - s) / Decimal(2) for idx, (s, t) in enumerate(bars) if idx != j]
        cost = max([match_cost] + others)
        if cost < best:
            best = cost
    return best


def verify_step05_star():
    print("\n=== Step 05: Separate Decimal Star Verifier & Open-Neighbourhood Check ===")
    n = len(STAR_PTS)
    C = dec_dist_matrix(STAR_PTS)
    tol = Decimal("1e-30")

    # Star-shaped check
    dets = [STAR_PTS[i][0] * STAR_PTS[(i + 1) % n][1] - STAR_PTS[i][1] * STAR_PTS[(i + 1) % n][0] for i in range(n)]
    assert min(dets) >= 83
    radii_sq = [x * x + y * y for x, y in STAR_PTS]
    assert max(radii_sq) < 34 ** 2
    crossings = sum(1 for i in range(n) if STAR_PTS[i][1] < 0 < STAR_PTS[(i + 1) % n][1])
    assert crossings == 1

    # Strict rank gaps
    ranks = [sorted([j for j in range(n) if j != i], key=lambda j, i=i: C[i][j]) for i in range(n)]
    min_rank_gap = min(C[i][ranks[i][m + 1]] - C[i][ranks[i][m]] for i in range(n) for m in range(n - 2))
    assert min_rank_gap > Decimal("0.0098")
    print(f"  Geometry checks: min det={min(dets)}, max radius^2={max(radii_sq)}, min rank gap={min_rank_gap:.6f} > 0.0098")

    # Consecutive cycle & D*
    consec = {(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)}
    Dstar = dec_dijkstra_all_pairs(C, consec)
    assert Dstar is not None
    ref_bars, b_star, d_star = dec_vr1_and_cycle_death(Dstar, n, tol)
    assert len(ref_bars) == 1
    l_star = d_star - b_star
    assert abs(b_star - Decimal(1700).sqrt()) < Decimal("1e-20")
    print(f"  Reference bar: [{b_star:.5f}, {d_star:.5f}), del_cost={l_star/2:.5f}")

    def or_edges(k):
        nbrs = [set(ranks[i][:k]) for i in range(n)]
        return {(i, j) for i in range(n) for j in range(i + 1, n) if j in nbrs[i] or i in nbrs[j]}

    K = next(k for k in range(1, n) if consec.issubset(or_edges(k)))
    assert K == 4

    EM = {}
    ED = {}
    R = []
    assert dec_dijkstra_all_pairs(C, or_edges(1)) is None
    for k in range(2, n):
        Dk = dec_dijkstra_all_pairs(C, or_edges(k))
        assert Dk is not None
        bars, bC, dC = dec_vr1_and_cycle_death(Dk, n, tol)
        em = max(abs(Dk[i][j] - Dstar[i][j]) for i in range(n) for j in range(i + 1, n))
        ed = dec_bottleneck(bars, (b_star, d_star))
        diam = max(Dk[i][j] for i in range(n) for j in range(i + 1, n))
        lC = dC - bC
        EM[k] = em
        ED[k] = ed
        if lC > tol:
            R.append(k)
        if k in (2, 3):
            ecc0 = max(Dk[0][j] for j in range(n))
            assert ecc0 < bC and lC <= tol and bars == []
            print(f"  k={k}: ecc(0)={ecc0:.5f} < bC={bC:.5f} (cone at birth verified), EM={em:.5f}, ED={ed:.5f}")
        elif k == 4:
            assert lC / diam > Decimal("0.1173") and abs(lC / diam - Decimal("0.11740")) < Decimal("1e-4")
            print(f"  k=4: recovers=True, dC={dC:.5f}, diam={diam:.5f}, lC/diam={lC/diam:.5f}, EM={em:.5f}, ED={ed:.5f}")
        elif k == 5:
            assert len(bars) == 2 and lC <= tol
            assert bars[0][1] < b_star < bars[1][0] < Decimal(49) < bars[1][1]
            # Check edge {2,7} isolated from triangles at t=49
            assert Dk[2][7] < Decimal(49)
            assert all(max(Dk[2][j], Dk[7][j]) > Decimal(49) for j in range(n) if j not in (2, 7))
            # Check filling edges besides {4,5} < 41
            fill = [(0,1,10),(1,2,3),(1,3,4),(1,4,5),(1,5,10),(5,6,7),(5,7,10),(7,8,10),(8,9,10)]
            for t in fill:
                for u, w in combinations(t, 2):
                    if (min(u, w), max(u, w)) != (4, 5):
                        assert Dk[u][w] < Decimal(41)
            print(f"  k=5: loses C at bC={bC:.5f}; bars={[tuple(round(float(x),5) for x in b) for b in bars]}; EM={em:.5f}, ED={ed:.5f}")

    assert R == [4]
    assert min(EM, key=EM.get) == 4 and all(EM[k] > EM[4] + Decimal(15) for k in EM if k != 4)
    assert min(ED, key=ED.get) == 5 and all(ED[k] > ED[5] + Decimal(1) for k in ED if k != 5)
    print("  Unique EM winner k=4 (gap > 15), unique ED winner k=5 (gap > 1): VERIFIED")

    # Open-neighbourhood perturbation test (200 random perturbations with norm <= 0.001)
    rng = np.random.default_rng(202612)
    base_pts = np.array(STAR_PTS, dtype=float)
    C_base = np.array([[float(x) for x in row] for row in C])
    Dstar_base = np.array([[float(x) for x in row] for row in Dstar])
    ref_float = (float(b_star), float(d_star))

    import f2_reference as v14

    def eval_float_star(pts_arr):
        Cp = chords(pts_arr)
        Dp = np.zeros((n, n))
        for i in range(n):
            j = (i + 1) % n
            Dp[i, j] = Dp[j, i] = Cp[i, j]
        # Build polygon Dijkstra/FW
        G_poly = np.full((n, n), np.inf)
        np.fill_diagonal(G_poly, 0.0)
        for i in range(n):
            j = (i + 1) % n
            G_poly[i, j] = G_poly[j, i] = Cp[i, j]
        for m in range(n):
            for i in range(n):
                for j in range(n):
                    if G_poly[i, m] + G_poly[m, j] < G_poly[i, j]:
                        G_poly[i, j] = G_poly[i, m] + G_poly[m, j]
        rb, _ = v14.f2_reduce_vr1(G_poly, 1e-12)
        assert len(rb) == 1
        out = {}
        for k in range(2, n):
            Dk = v14.or_knn_shortest_path(Cp, k)
            bars, _ = v14.f2_reduce_vr1(Dk, 1e-12)
            bC, rec, dC, _ = v14.find_c_chain_death(Dk, 1e-12)
            em = float(np.max(np.abs(Dk - G_poly)))
            ed = v14.bottleneck_exact(bars, rb)
            out[k] = dict(Dk=Dk, rec=rec, bC=bC, dC=dC, em=em, ed=ed, diam=float(Dk.max()), bars=bars)
        return G_poly, rb[0], out

    _, _, base_out = eval_float_star(base_pts)
    for trial in range(200):
        angles = rng.uniform(0.0, 2.0 * np.pi, size=n)
        rad = np.full(n, 0.001) if trial < 50 else rng.uniform(0.0, 0.001, size=n)
        pts_p = base_pts + np.column_stack([rad * np.cos(angles), rad * np.sin(angles)])
        # Positive dets
        assert all(pts_p[i, 0] * pts_p[(i + 1) % n, 1] - pts_p[i, 1] * pts_p[(i + 1) % n, 0] > 0 for i in range(n))
        # Rank invariance
        Cp = chords(pts_p)
        for i in range(n):
            assert sorted(range(n), key=lambda j, i=i: Cp[i, j]) == sorted(range(n), key=lambda j, i=i: C_base[i, j])
        G_p, rb_p, out_p = eval_float_star(pts_p)
        assert np.max(np.abs(G_p - Dstar_base)) <= 0.02 + 1e-12
        for k in range(2, n):
            assert abs(out_p[k]["em"] - base_out[k]["em"]) <= 0.04 + 1e-12
            assert abs(out_p[k]["ed"] - base_out[k]["ed"]) <= 0.04 + 1e-12
        assert out_p[4]["rec"] and (out_p[4]["dC"] - out_p[4]["bC"]) / out_p[4]["diam"] > 0.1
        assert all(not out_p[k]["rec"] for k in range(2, n) if k != 4)
        assert min(range(2, n), key=lambda k: out_p[k]["em"]) == 4
        assert min(range(2, n), key=lambda k: out_p[k]["ed"]) == 5
    print("  200-trial 0.001 open-neighbourhood perturbation test: ALL PASS")


if __name__ == "__main__":
    verify_step05_star()
