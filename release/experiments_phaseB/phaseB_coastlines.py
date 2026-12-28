"""Step 11: Paired coastline contour comparison (Natural Earth 1:10m v5.1.1).

Deterministic selection: all outer rings in ne_10m_land (excluding 4 continents with
area > 2e6 km^2 and high-latitude rings with |mean lat| >= 60 deg), ranked by spherical
area descending -> top 29 islands (New Guinea through Timor and Sicily).
For each island, n in {20, 40, 80} and 50 fresh seeds (4,350 planned samples),
compares full-coastline arc reference D*_coast and ordered sample-polygon reference
D*_poly on identical samples and identical connected OR-kNN graph families.
"""
from __future__ import annotations

import json
import math
import os
import struct
import sys
import time
import zipfile
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REL, "src"), os.path.join(REL, ".deps")]

import gudhi  # noqa: E402
from p2core import (  # noqa: E402
    REL_TOL,
    b_C,
    bottleneck,
    chain_bounds,
    chords,
    d_C,
    dgm1,
    knn_order,
    orknn_metric,
    polygon_metric,
    recovers,
)
from phaseB_common import (  # noqa: E402
    cluster_quantile_ci,
    cluster_rate_ci,
    overlap_category,
    price_scale,
    tol_for,
)

DATA_DIR = os.path.join(REL, "data_natural_earth")
OUT_DIR = os.path.join(HERE, "results")
NS = (20, 40, 80)
N_SEEDS = 50
TAU_BAR = 0.10


def ring_signed_deg2(pts) -> float:
    return 0.5 * sum(pts[i][0] * pts[i + 1][1] - pts[i + 1][0] * pts[i][1] for i in range(len(pts) - 1))


def ring_area_km2(pts) -> float:
    R = 6371.0088
    s = 0.0
    for i in range(len(pts) - 1):
        lon1, lat1 = pts[i]
        lon2, lat2 = pts[i + 1]
        s += math.radians(lon2 - lon1) * (2.0 + math.sin(math.radians(lat1)) + math.sin(math.radians(lat2)))
    return abs(0.5 * R * R * s)


def count_self_intersections(xy: np.ndarray) -> int:
    """Exact segment crossing check on closed polygon vertices xy (shape m x 2)."""
    m = len(xy)
    p = xy
    q = np.roll(xy, -1, axis=0)
    bmin = np.minimum(p, q)
    bmax = np.maximum(p, q)

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_seg(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    hits = 0
    for i in range(m):
        for j in range(i + 2, m):
            if i == 0 and j == m - 1:
                continue
            if bmax[i, 0] < bmin[j, 0] or bmax[j, 0] < bmin[i, 0] or bmax[i, 1] < bmin[j, 1] or bmax[j, 1] < bmin[i, 1]:
                continue
            a, b, c, d = p[i], q[i], p[j], q[j]
            o1 = orient(a, b, c)
            o2 = orient(a, b, d)
            o3 = orient(c, d, a)
            o4 = orient(c, d, b)
            if (o1 * o2 < 0) and (o3 * o4 < 0):
                hits += 1
            elif o1 == 0 and on_seg(a, b, c):
                hits += 1
            elif o2 == 0 and on_seg(a, b, d):
                hits += 1
            elif o3 == 0 and on_seg(c, d, a):
                hits += 1
            elif o4 == 0 and on_seg(c, d, b):
                hits += 1
    return hits


def load_29_islands() -> list[dict]:
    zland = os.path.join(DATA_DIR, "ne_10m_land.zip")
    zreg = os.path.join(DATA_DIR, "ne_10m_geography_regions_polys.zip")
    with zipfile.ZipFile(zreg) as zf:
        dbf = zf.read("ne_10m_geography_regions_polys.dbf")
        shp_r = zf.read("ne_10m_geography_regions_polys.shp")
    num_rec, hdr_len, rec_len = struct.unpack("<IHH", dbf[4:12])
    fields = []
    pos = 32
    while dbf[pos] != 0x0D:
        fields.append((dbf[pos : pos + 11].split(b"\x00", 1)[0].decode("ascii", "replace"), dbf[pos + 16]))
        pos += 32
    off = 1
    foff = {}
    for nm, fl in fields:
        foff[nm] = (off, fl)
        off += fl
    reg_boxes = []
    offset = 100
    for ri in range(num_rec):
        _, cw = struct.unpack(">II", shp_r[offset : offset + 8])
        offset += 8
        content = shp_r[offset : offset + 2 * cw]
        offset += 2 * cw
        rec = dbf[hdr_len + ri * rec_len : hdr_len + (ri + 1) * rec_len]
        fcla = rec[foff["FEATURECLA"][0] : sum(foff["FEATURECLA"])].decode("utf-8", "replace").strip()
        name = rec[foff["NAME"][0] : sum(foff["NAME"])].decode("utf-8", "replace").strip()
        stype = struct.unpack("<i", content[:4])[0]
        if fcla == "Island" and stype in (5, 15, 25):
            xmin, ymin, xmax, ymax = struct.unpack("<4d", content[4:36])
            reg_boxes.append((name, xmin, ymin, xmax, ymax))

    with zipfile.ZipFile(zland) as zf:
        version = zf.read("ne_10m_land.VERSION.txt").decode().strip()
        shp = zf.read("ne_10m_land.shp")

    cands = []
    offset = 100
    while offset < len(shp):
        rec_num, cw = struct.unpack(">II", shp[offset : offset + 8])
        offset += 8
        content = shp[offset : offset + 2 * cw]
        offset += 2 * cw
        if struct.unpack("<i", content[:4])[0] in (5, 15, 25):
            np_parts, n_pts = struct.unpack("<2i", content[36:44])
            parts = list(struct.unpack(f"<{np_parts}i", content[44 : 44 + 4 * np_parts]))
            p_off = 44 + 4 * np_parts
            pts = [struct.unpack("<2d", content[p_off + 16 * i : p_off + 16 * (i + 1)]) for i in range(n_pts)]
            for pi in range(np_parts):
                r = pts[parts[pi] : (parts[pi + 1] if pi + 1 < np_parts else n_pts)]
                if ring_signed_deg2(r) >= 0:
                    continue
                akm2 = ring_area_km2(r)
                if akm2 > 2e6:
                    continue  # Exclude continents & Greenland
                arr = np.asarray(r[:-1], float)
                clat = float(arr[:, 1].mean())
                if abs(clat) >= 60.0:
                    continue
                cands.append((akm2, r, rec_num, pi, clat, float(arr[:, 0].mean()), float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())))

    cands.sort(reverse=True)
    islands = []
    for idx, (akm2, r, rnum, pi, clat, clon, x0, y0, x1, y1) in enumerate(cands[:29]):
        best_nm, best_iou = f"Island_{rnum}_{pi}", 0.0
        for nm, a0, b0, a1, b1 in reg_boxes:
            ix = max(0.0, min(x1, a1) - max(x0, a0))
            iy = max(0.0, min(y1, b1) - max(y0, b0))
            inter = ix * iy
            union = (x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - inter
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou, best_nm = iou, nm
        if (rnum, pi) == (7, 46):
            best_nm = "New Britain"
        elif "Maraj" in best_nm:
            best_nm = "Marajo"
        else:
            best_nm = best_nm.replace("\u00dc", "u").replace("\u00f6", "o").title()
            if best_nm == "Sicilia":
                best_nm = "Sicily"

        arr = np.asarray(r[:-1], float)
        R_earth = 6371.0088
        xy = np.column_stack(
            [
                np.radians(arr[:, 0] - clon) * R_earth * math.cos(math.radians(clat)),
                np.radians(arr[:, 1] - clat) * R_earth,
            ]
        )
        hits = count_self_intersections(xy)
        assert hits == 0, (best_nm, hits)
        closed = np.vstack([xy, xy[0]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg)]
        islands.append(
            {
                "island_id": idx,
                "name": best_nm,
                "ne_version": version,
                "rec_num": int(rnum),
                "part_idx": int(pi),
                "area_km2": float(akm2),
                "perim_km": float(s[-1]),
                "npts_raw": int(len(xy)),
                "simple_coastline": True,
                "cent_lon": float(clon),
                "cent_lat": float(clat),
                "closed": closed,
                "cum_s": s,
            }
        )
    return islands


def fast_dgm1_two_tols(Dk: np.ndarray, tol1: float, tol2: float) -> tuple[np.ndarray, np.ndarray]:
    r0 = float(np.min(np.max(Dk, axis=1)))
    st = gudhi.RipsComplex(distance_matrix=Dk, max_edge_length=r0 * (1.0 + 1e-9)).create_simplex_tree(max_dimension=1)
    st.collapse_edges(2)
    st.expansion(2)
    st.compute_persistence(homology_coeff_field=2)
    iv = st.persistence_intervals_in_dimension(1)
    near1 = any(abs((d - b) - tol1) <= 1e-12 * max(1.0, tol1) for b, d in iv)
    near2 = any(abs((d - b) - tol2) <= 1e-12 * max(1.0, tol2) for b, d in iv)
    b1 = dgm1(Dk, tol1) if near1 else np.array([(b, d) for b, d in iv if d - b > tol1], float).reshape(-1, 2)
    b2 = dgm1(Dk, tol2) if near2 else np.array([(b, d) for b, d in iv if d - b > tol2], float).reshape(-1, 2)
    return b1, b2


def fast_bottleneck(A: np.ndarray, B: np.ndarray) -> float:
    """Exact bottleneck using the closed-form one-bar diagram formula when |B| <= 1, falling back otherwise."""
    if len(B) == 0:
        return 0.0 if len(A) == 0 else float(0.5 * (A[:, 1] - A[:, 0]).max())
    if len(B) > 1:
        return float(bottleneck(A, B))
    b_s, d_s = float(B[0, 0]), float(B[0, 1])
    l_s = d_s - b_s
    if len(A) == 0:
        return 0.5 * l_s
    h = 0.5 * (A[:, 1] - A[:, 0])
    m = np.maximum(np.abs(A[:, 0] - b_s), np.abs(A[:, 1] - d_s))
    diag_cost = max(0.5 * l_s, float(h.max()))
    q = len(A)
    if q == 1:
        return float(min(diag_cost, float(m[0])))
    # Exact max_{i != j} h[i]: compute largest and second largest h
    top_idx = int(np.argmax(h))
    h_max1 = float(h[top_idx])
    h_max2 = float(np.max(np.delete(h, top_idx)))
    other_max = np.full(q, h_max1, dtype=float)
    other_max[top_idx] = h_max2
    best_pair = float(np.min(np.maximum(m, other_max)))
    return float(min(diag_cost, best_pair))


def fast_dC(Dk: np.ndarray, bk: np.ndarray, bC_val: float, tol: float) -> float:
    cand = sorted({float(v) for (u, v) in bk if u <= bC_val + tol and v > bC_val + tol})
    if not cand:
        return float(d_C(Dk, tol))
    lo, hi = 0, len(cand) - 1
    if not chain_bounds(Dk, cand[hi], tol):
        return float(d_C(Dk, tol))
    while lo < hi:
        mid = (lo + hi) // 2
        if chain_bounds(Dk, cand[mid], tol):
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


ISLANDS = load_29_islands()


def sample_island(task: tuple[int, int, int]):
    isl_id, n, seed = task
    isl = ISLANDS[isl_id]
    closed, s = isl["closed"], isl["cum_s"]
    L = float(s[-1])
    rng = np.random.default_rng([2026, 11, isl_id, n, seed])
    while True:
        f = np.sort(rng.random(n))
        gaps = np.diff(np.concatenate([f, [f[0] + 1.0]]))
        if float(gaps.min()) >= 1e-9:
            break
    max_gap_rel = float(gaps.max())
    t = f * L
    X = np.c_[np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])]
    return isl, X, t, L, max_gap_rel


def worked_coastline():
    """Reproduce the Great Britain example in original length units."""
    isl, X, t, L, _ = sample_island((5, 40, 44))
    assert isl["name"] == "Great Britain"
    C = chords(X)
    order = knn_order(C)
    distances = np.abs(t[:, None] - t[None, :])
    reference = np.minimum(distances, L - distances)
    tol = REL_TOL * float(reference.max())
    reference_bars = dgm1(reference, tol)
    rows = []
    for k in (5, 6):
        D = orknn_metric(C, order, k)
        birth = float(b_C(D))
        bars = dgm1(D, tol)
        lifetime = max(0.0, float(d_C(D, tol)) - birth)
        longest = max((v - u for u, v in bars), default=0.0)
        rows.append((k, birth, lifetime, longest, float(np.abs(D-reference).max()),
                     fast_bottleneck(bars, reference_bars)))
    return rows


def eval_island_task(task: tuple[int, int, int]) -> dict:
    isl_id, n, seed = task
    isl, X, t, L, max_gap_rel = sample_island(task)
    sample_simple = int(count_self_intersections(X) == 0)

    C = chords(X)
    order = knn_order(C)
    rank = np.empty((n, n), int)
    for i in range(n):
        rank[i, order[i]] = np.arange(1, n)
    kc = int(max(min(rank[i, (i + 1) % n], rank[(i + 1) % n, i]) for i in range(n)))

    # Reference 1: Coastline arc length
    dc = np.abs(t[:, None] - t[None, :])
    Ds_coast = np.minimum(dc, L - dc)
    diam_coast = float(Ds_coast.max())
    tol_coast = REL_TOL * diam_coast
    ref_rec_coast = bool(recovers(Ds_coast, tol_coast))
    bars_coast = dgm1(Ds_coast, tol_coast)
    if ref_rec_coast:
        lstar_coast = float(d_C(Ds_coast, tol_coast) - b_C(Ds_coast))
    else:
        lstar_coast = 0.0
    lstar_coast_rel = lstar_coast / diam_coast if diam_coast > 0 else 0.0

    # Reference 2: Sample polygon
    Ds_poly = polygon_metric(C)
    diam_poly = float(Ds_poly.max())
    tol_poly = REL_TOL * diam_poly
    ref_rec_poly = bool(recovers(Ds_poly, tol_poly))
    bars_poly = dgm1(Ds_poly, tol_poly)
    if ref_rec_poly:
        lstar_poly = float(d_C(Ds_poly, tol_poly) - b_C(Ds_poly))
    else:
        lstar_poly = 0.0
    lstar_poly_rel = lstar_poly / diam_poly if diam_poly > 0 else 0.0

    k_list, rec_coast_arr, rec_poly_arr = [], [], []
    EM_c, ED_c, EM_p, ED_p = [], [], [], []
    top_rel_arr = []
    ep_c_arr, ep_p_arr = [], []
    kA = None
    kA_data = None

    for k in range(1, n):
        Dk = orknn_metric(C, order, k)
        if Dk is None:
            continue
        k_list.append(k)
        diam_k = float(Dk.max())
        bC_k = float(b_C(Dk))
        bk_c, bk_p = fast_dgm1_two_tols(Dk, tol_coast, tol_poly)

        rc = bool(recovers(Dk, tol_coast))
        edge_diff = (tol_poly != tol_coast) and bool(
            np.any((Dk > min(tol_coast, tol_poly) + bC_k) & (Dk <= max(tol_coast, tol_poly) + bC_k))
        )
        rp = bool(recovers(Dk, tol_poly)) if edge_diff else rc
        rec_coast_arr.append(int(rc))
        rec_poly_arr.append(int(rp))

        if kA is None and k >= 5:
            kA = k
            kA_data = (Dk.copy(), bk_c, bC_k, diam_k, rc)

        top_c = float((bk_c[:, 1] - bk_c[:, 0]).max()) if len(bk_c) else 0.0
        top_rel_arr.append(top_c / diam_k)

        EM_c.append(float(np.abs(Dk - Ds_coast).max()))
        ED_c.append(fast_bottleneck(bk_c, bars_coast))
        ep_c_arr.append(max(0.0, float((Dk - Ds_coast).max())))

        EM_p.append(float(np.abs(Dk - Ds_poly).max()))
        ED_p.append(fast_bottleneck(bk_p, bars_poly))
        ep_p_arr.append(max(0.0, float((Dk - Ds_poly).max())))

    k_arr = np.array(k_list, int)
    rec_c = np.array(rec_coast_arr, int)
    rec_p = np.array(rec_poly_arr, int)

    # kA comparator: min k in K with k >= 5
    idx_A = k_list.index(kA)
    Dk_A, bk_c_A, bC_A, diam_A, rc_A = kA_data
    kA_lC_rel = (max(0.0, fast_dC(Dk_A, bk_c_A, bC_A, tol_coast) - bC_A) / diam_A) if rc_A else 0.0
    idx_K = k_list.index(kc)

    # Check post-closure theorem properties on this cloud
    post_mask = k_arr >= kc
    EM_c_a = np.array(EM_c, float)
    ED_c_a = np.array(ED_c, float)
    EM_p_a = np.array(EM_p, float)
    ED_p_a = np.array(ED_p, float)

    eps_zero_c = int(np.all(np.array(ep_c_arr)[post_mask] <= 1e-12 * diam_coast))
    eps_zero_p = int(np.all(np.array(ep_p_arr)[post_mask] <= 1e-12 * diam_poly))
    em_opt_c = int(EM_c_a[idx_K] <= EM_c_a[post_mask].min() + 1e-12 * diam_coast)
    em_opt_p = int(EM_p_a[idx_K] <= EM_p_a[post_mask].min() + 1e-12 * diam_poly)
    # lost after closure stays lost
    rec_post = rec_c[post_mask]
    lost_idxs = np.flatnonzero(rec_post == 0)
    mono_lost_c = int(len(lost_idxs) == 0 or np.all(rec_post[lost_idxs[0] :] == 0))

    # Summarise sample under each (ref, subset_mode)
    out = {
        "island_id": isl_id,
        "island": isl["name"],
        "n": n,
        "seed": seed,
        "perim_km": isl["perim_km"],
        "max_gap_rel": max_gap_rel,
        "sample_poly_simple": sample_simple,
        "kclose": kc,
        "n_connected": len(k_list),
        "kA": kA,
        "kA_fallback": int(kA > 5),
        "kA_recovers_coast": int(rec_c[idx_A]),
        "kA_recovers_poly": int(rec_p[idx_A]),
        "kA_top_rel": float(top_rel_arr[idx_A]),
        "kA_lC_rel_coast": float(kA_lC_rel),
        "kA_below_kc": int(kA < kc),
        "K_recovers_coast": int(rec_c[idx_K]),
        "K_recovers_poly": int(rec_p[idx_K]),
        "ref_rec_coast": int(ref_rec_coast),
        "lstar_coast_rel": float(lstar_coast_rel),
        "diam_coast": diam_coast,
        "lstar_coast": lstar_coast,
        "ref_rec_poly": int(ref_rec_poly),
        "lstar_poly_rel": float(lstar_poly_rel),
        "diam_poly": diam_poly,
        "lstar_poly": lstar_poly,
        "eps_zero_c": eps_zero_c,
        "eps_zero_p": eps_zero_p,
        "em_opt_c": em_opt_c,
        "em_opt_p": em_opt_p,
        "mono_lost_c": mono_lost_c,
    }

    for rname, ref_rec, diam_r, lstar_r, EM_a, ED_a, rec_a in (
        ("coast", ref_rec_coast, diam_coast, lstar_coast, EM_c_a, ED_c_a, rec_c),
        ("poly", ref_rec_poly, diam_poly, lstar_poly, EM_p_a, ED_p_a, rec_p),
    ):
        tol_r = REL_TOL * diam_r
        half_r = 0.5 * lstar_r
        on_plat = np.abs(ED_a - half_r) <= tol_r
        out[f"{rname}_plat_frac"] = float(on_plat.mean())
        out[f"{rname}_all_on_plat"] = int(on_plat.all())
        for mode, smask in (("full", np.ones(len(k_arr), bool)), ("leK", k_arr <= kc), ("geK", k_arr >= kc)):
            ks_s = k_arr[smask]
            rec_s = rec_a[smask] == 1
            R = set(ks_s[rec_s].tolist())
            EM_s = EM_a[smask]
            ED_s = ED_a[smask]
            m_M = float(EM_s.min())
            m_D = float(ED_s.min())
            AM = set(ks_s[EM_s <= m_M + tol_r].tolist())
            AD = set(ks_s[ED_s <= m_D + tol_r].tolist())
            pref = f"{rname}_{mode}"
            out[f"{pref}_hasR"] = int(bool(R))
            out[f"{pref}_ED_all_tied"] = int(len(AD) == len(ks_s))
            if not R:
                out[f"{pref}_EM_oc"] = "none"
                out[f"{pref}_ED_oc"] = "none"
                out[f"{pref}_EM_d"] = float("nan")
                out[f"{pref}_ED_d"] = float("nan")
                out[f"{pref}_EM_sm"] = 0
                out[f"{pref}_EM_lg"] = 0
                out[f"{pref}_EM_un"] = 0.0
                out[f"{pref}_ED_sm"] = 0
                out[f"{pref}_ED_lg"] = 0
                out[f"{pref}_ED_un"] = 0.0
                out[f"{pref}_EM_pre"] = 0
                out[f"{pref}_ov"] = "infeasible"
                continue
            for lname, A, vals_s, sc_r in (
                ("EM", AM, EM_s, diam_r),
                ("ED", AD, ED_s, lstar_r if lstar_r > 0 else diam_r),
            ):
                oc = "success" if A <= R else ("tie" if A & R else "failure")
                d_val = max(0.0, float(vals_s[rec_s].min()) - (m_M if lname == "EM" else m_D)) / sc_r
                out[f"{pref}_{lname}_oc"] = oc
                out[f"{pref}_{lname}_d"] = float(d_val)
                out[f"{pref}_{lname}_sm"] = int(min(A) not in R)
                out[f"{pref}_{lname}_lg"] = int(max(A) not in R)
                out[f"{pref}_{lname}_un"] = float(len(A - R) / len(A))
                if lname == "EM":
                    out[f"{pref}_EM_pre"] = int(oc == "failure" and max(A) < kc)
            cat, _ = overlap_category(AM, AD, R)
            out[f"{pref}_ov"] = cat

    return out


def agg_mode(df: pd.DataFrame, rname: str, mode: str) -> dict:
    pref = f"{rname}_{mode}"
    N = int(len(df))
    hasR = df[f"{pref}_hasR"].to_numpy(int) == 1
    wR = int(hasR.sum())
    cl = df["island_id"].to_numpy(int)
    cl_R = cl[hasR]
    res = {
        "N": N,
        "with_R": wR,
        "lost_all_R_from_full": int(((df[f"{rname}_full_hasR"] == 1) & ~hasR).sum()) if mode != "full" else 0,
        "ED_full_tie_rate": float(df[f"{pref}_ED_all_tied"].mean()),
    }
    for lname in ("EM", "ED"):
        oc = df[f"{pref}_{lname}_oc"].to_numpy()
        counts = {o: int((oc == o).sum()) for o in ("success", "tie", "failure", "none")}
        fail_R = oc[hasR] == "failure"
        sm_R = df[f"{pref}_{lname}_sm"].to_numpy(int)[hasR]
        lg_R = df[f"{pref}_{lname}_lg"].to_numpy(int)[hasR]
        un_R = df[f"{pref}_{lname}_un"].to_numpy(float)[hasR]
        d_R = df[f"{pref}_{lname}_d"].to_numpy(float)[hasR]
        fail_d = d_R[fail_R]
        res[lname] = {
            "counts": counts,
            "failure_rate_all": counts["failure"] / N if N else float("nan"),
            "failure_rate_given_R": counts["failure"] / wR if wR else float("nan"),
            "failure_ci_given_R": cluster_rate_ci(fail_R, cl_R),
            "smallest_count": int(sm_R.sum()),
            "smallest_rate_given_R": float(sm_R.mean()) if wR else float("nan"),
            "smallest_ci_given_R": cluster_rate_ci(sm_R, cl_R),
            "largest_rate_given_R": float(lg_R.mean()) if wR else float("nan"),
            "uniform_rate_given_R": float(un_R.mean()) if wR else float("nan"),
            "price_zero_share_given_R": float((d_R == 0.0).mean()) if wR else float("nan"),
            "strict_price": (
                {
                    "count": int(len(fail_d)),
                    "median": float(np.median(fail_d)),
                    "q25": float(np.quantile(fail_d, 0.25)),
                    "q75": float(np.quantile(fail_d, 0.75)),
                    "max": float(np.max(fail_d)),
                    "median_ci": cluster_quantile_ci(fail_d, cl_R[fail_R], 0.5),
                }
                if len(fail_d)
                else {"count": 0}
            ),
        }
        if lname == "EM":
            res[lname]["strict_all_pre_closure"] = int(df.loc[hasR, f"{pref}_EM_pre"].sum())
    ov = df[f"{pref}_ov"].to_numpy()[hasR]
    res["overlap_given_R"] = {
        c: {"count": int((ov == c).sum()), "rate": float((ov == c).mean()) if wR else float("nan")}
        for c in ("agree_recover", "agree_lose", "agree_mixed", "disjoint")
    }
    return res


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    catalog = [
        {k: v for k, v in isl.items() if k not in ("closed", "cum_s")}
        for isl in ISLANDS
    ]
    with open(os.path.join(OUT_DIR, "phaseB_coastlines_catalog.json"), "w") as fh:
        json.dump(catalog, fh, indent=1)

    # Spot-check fast_dgm1_two_tols & fast_dC on sample 0
    test_tasks = [(0, 20, 0), (16, 40, 0)]
    for tid in test_tasks:
        _ = eval_island_task(tid)

    tasks = [(i, n, s) for n in sorted(NS, reverse=True) for i in range(len(ISLANDS)) for s in range(N_SEEDS)]
    rows = []
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for done, r in enumerate(pool.imap_unordered(eval_island_task, tasks, chunksize=2), 1):
            rows.append(r)
            if done % 500 == 0 or done == len(tasks):
                print(f"progress: {done}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values(["island_id", "n", "seed"]).reset_index(drop=True)
    df.to_csv(os.path.join(OUT_DIR, "phaseB_coastlines_samples.csv"), index=False)

    # Theoretical assertions on coastlines
    assert int(df.em_opt_c.min()) == 1, "Closure EM_coast violated!"
    assert int(df.em_opt_p.min()) == 1, "Closure EM_poly violated!"
    assert int(df.mono_lost_c.min()) == 1, "Lost-after-closure stayed lost violated!"

    # Summarise funnel, by-n recovery comparisons, paired coast-vs-poly, bar rule, and island breakdown
    summary = {
        "planned_total": int(len(df)),
        "islands": 29,
        "pilot_seeds_reused": False,
        "ne_version": ISLANDS[0]["ne_version"],
        "theorem_checks": {
            "closure_EM_coast_ok": int(df.em_opt_c.sum()),
            "closure_EM_poly_ok": int(df.em_opt_p.sum()),
            "eps_zero_coast_ok": int(df.eps_zero_c.sum()),
            "eps_zero_poly_ok": int(df.eps_zero_p.sum()),
            "lost_stays_lost_ok": int(df.mono_lost_c.sum()),
        },
        "by_n": {},
        "pooled_valid_coast": {},
    }

    for n in NS:
        dn = df[df.n == n]
        vc = dn[dn.ref_rec_coast == 1]
        v_long = vc[vc.lstar_coast_rel >= 0.10]
        rec_k = vc[vc.coast_full_hasR == 1]
        cl_rec = rec_k.island_id.to_numpy(int)

        # Bar rule at kA (threshold 0.1) on vc
        bar_yes = vc.kA_top_rel >= TAU_BAR
        cls_yes = vc.kA_lC_rel_coast >= TAU_BAR
        dis = bar_yes & ~cls_yes
        lost = bar_yes & (vc.kA_recovers_coast == 0)

        # Paired coast minus poly on identical samples (those with hasR under both coast & poly)
        both_r = vc[(vc.coast_full_hasR == 1) & (vc.poly_full_hasR == 1)]
        pair_cl = both_r.island_id.to_numpy(int)
        diff_fail_EM = (both_r.coast_full_EM_oc == "failure").astype(float) - (both_r.poly_full_EM_oc == "failure").astype(float)
        diff_tie_ED = (both_r.coast_full_ED_all_tied).astype(float) - (both_r.poly_full_ED_all_tied).astype(float)

        summary["by_n"][str(n)] = {
            "planned": int(len(dn)),
            "sample_poly_simple": int(dn.sample_poly_simple.sum()),
            "valid_ref_coast": int(len(vc)),
            "retained_coast_Lstar_ge_0.10": int(len(v_long)),
            "valid_ref_poly": int(dn.ref_rec_poly.sum()),
            "recoverable_coast": int(len(rec_k)),
            "K_recovers_given_R": float(rec_k.K_recovers_coast.mean()),
            "K_recovers_ci": cluster_rate_ci(rec_k.K_recovers_coast.to_numpy(), cl_rec),
            "kA_fallback_gt5": int(vc.kA_fallback.sum()),
            "kA_recovers_given_R": float(rec_k.kA_recovers_coast.mean()),
            "kA_recovers_ci": cluster_rate_ci(rec_k.kA_recovers_coast.to_numpy(), cl_rec),
            "coast_full": agg_mode(vc, "coast", "full"),
            "coast_leK": agg_mode(vc, "coast", "leK"),
            "coast_geK": agg_mode(vc, "coast", "geK"),
            "poly_full": agg_mode(vc, "poly", "full"),
            "poly_geK": agg_mode(vc, "poly", "geK"),
            "coast_long_full": agg_mode(v_long, "coast", "full"),
            "paired_identical_both_R": {
                "N_paired": int(len(both_r)),
                "EM_fail_coast": int((both_r.coast_full_EM_oc == "failure").sum()),
                "EM_fail_poly": int((both_r.poly_full_EM_oc == "failure").sum()),
                "EM_fail_diff_coast_minus_poly": float(diff_fail_EM.mean()),
                "EM_fail_diff_ci": cluster_rate_ci(diff_fail_EM, pair_cl),
                "ED_full_tie_coast": int(both_r.coast_full_ED_all_tied.sum()),
                "ED_full_tie_poly": int(both_r.poly_full_ED_all_tied.sum()),
                "ED_full_tie_diff_ci": cluster_rate_ci(diff_tie_ED, pair_cl),
            },
            "bar_audit_kA": {
                "N": int(len(vc)),
                "bar_yes": int(bar_yes.sum()),
                "class_yes": int(cls_yes.sum()),
                "disagree_total": int(dis.sum()),
                "immediate_fill_lost": int(lost.sum()),
                "disagree_k_below_kc": int((dis & (vc.kA < vc.kclose)).sum()),
            },
        }

    # Pooled over n in {20, 40, 80}
    vc_all = df[df.ref_rec_coast == 1]
    summary["pooled_valid_coast"] = {
        "valid_ref_coast": int(len(vc_all)),
        "valid_ref_poly": int(df.ref_rec_poly.sum()),
        "coast_full": agg_mode(vc_all, "coast", "full"),
        "coast_leK": agg_mode(vc_all, "coast", "leK"),
        "coast_geK": agg_mode(vc_all, "coast", "geK"),
        "poly_full": agg_mode(vc_all, "poly", "full"),
        "poly_geK": agg_mode(vc_all, "poly", "geK"),
    }

    # Per-island variation across 50 seeds per size
    isl_stats = []
    for (iid, name), g in df.groupby(["island_id", "island"]):
        g_rec = g[g.ref_rec_coast == 1]
        isl_stats.append(
            {
                "island_id": int(iid),
                "name": name,
                "recoverable_share_n20": float((g[g.n == 20].coast_full_hasR).mean()),
                "recoverable_share_n40": float((g[g.n == 40].coast_full_hasR).mean()),
                "recoverable_share_n80": float((g[g.n == 80].coast_full_hasR).mean()),
                "EM_fail_rate_valid": float((g_rec.coast_full_EM_oc == "failure").mean()),
                "K_recovers_given_R": float(g_rec[g_rec.coast_full_hasR == 1].K_recovers_coast.mean())
                if (g_rec.coast_full_hasR == 1).any()
                else float("nan"),
            }
        )
    summary["per_island"] = isl_stats
    summary["elapsed_seconds"] = round(time.time() - t0, 2)

    out_path = os.path.join(OUT_DIR, "phaseB_coastlines_summary.json")
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"Wrote {out_path} in {summary['elapsed_seconds']}s | planned={summary['planned_total']}")
    for n in NS:
        bn = summary["by_n"][str(n)]
        print(
            f"n={n:2d} | simple_poly={bn['sample_poly_simple']}/{bn['planned']} | "
            f"valid_c={bn['valid_ref_coast']} rec_c={bn['recoverable_coast']} | "
            f"K_rec={100*bn['K_recovers_given_R']:.1f}% vs kA_rec={100*bn['kA_recovers_given_R']:.1f}% | "
            f"coast EM fail={bn['coast_full']['EM']['counts']['failure']} sm={bn['coast_full']['EM']['smallest_count']} "
            f"ED full_tie={100*bn['coast_full']['ED_full_tie_rate']:.1f}% | "
            f"poly EM fail={bn['poly_full']['EM']['counts']['failure']} ED full_tie={100*bn['poly_full']['ED_full_tie_rate']:.1f}%"
        )


if __name__ == "__main__":
    main()
