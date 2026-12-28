"""Shared analysis primitives for Phase B experiments."""
from __future__ import annotations

import math
import os
import sys
import numpy as np
import pandas as pd

REL_TOL = 1e-9


def tol_for(key: str, diam_ref: float) -> float:
    """Return tie tolerance for a given loss key."""
    base = REL_TOL * (diam_ref if key.endswith("_orig") else 1.0)
    return base * base if key.startswith("MSE_") else base


def price_scale(key: str, diam_ref: float, lstar: float) -> float:
    """Denominator normalizing recovery price Delta_E."""
    if key.startswith("ED_"):
        return lstar if key == "ED_orig" else (lstar / diam_ref)
    if key.startswith("MSE_"):
        return (diam_ref * diam_ref) if key == "MSE_orig" else 1.0
    return diam_ref if key.endswith("_orig") else 1.0


def wilson_ci(x: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (rate, lo, hi) 95% Wilson score confidence interval."""
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = x / n
    z2 = z * z
    den = 1.0 + z2 / n
    c = (p + z2 / (2.0 * n)) / den
    h = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / den
    return (p, max(0.0, c - h), min(1.0, c + h))


def cluster_rate_ci(indicators: np.ndarray, clusters: np.ndarray, B: int = 4000, seed: int = 0) -> list[float]:
    """Return 95% cluster-bootstrap percentile CI for mean indicator rate."""
    if len(indicators) == 0:
        return [float("nan"), float("nan")]
    df = pd.DataFrame({"val": np.asarray(indicators, float), "c": clusters})
    g = df.groupby("c", sort=True)["val"].agg(["sum", "count"])
    sums = g["sum"].to_numpy(float)
    cnts = g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(B, len(g)))
    rates = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return [float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975))]


def cluster_quantile_ci(values: np.ndarray, clusters: np.ndarray, q: float = 0.5, B: int = 4000, seed: int = 0) -> list[float]:
    """Return 95% cluster-bootstrap percentile CI for a sample quantile."""
    if len(values) == 0:
        return [float("nan"), float("nan")]
    df = pd.DataFrame({"val": np.asarray(values, float), "c": clusters})
    groups = [g["val"].to_numpy(float) for _, g in df.groupby("c", sort=True)]
    m = len(groups)
    rng = np.random.default_rng(seed)
    out = np.empty(B, float)
    for b in range(B):
        idx = rng.integers(0, m, size=m)
        samp = np.concatenate([groups[i] for i in idx])
        out[b] = float(np.quantile(samp, q))
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def recovering_set(g: pd.DataFrame, tau: float = 0.0, tol_l: float = 0.0) -> set[int]:
    """Return recovering candidate set R_{S, tau} from per-candidate rows."""
    if tau <= 0.0:
        return set(g.k.to_numpy(int)[g.recovers.to_numpy(int) == 1].tolist())
    # Use relative lifetime lC / diam >= tau - 1e-12 when lC and diam are present
    rel = g["lC"].to_numpy(float) / g["diam"].to_numpy(float)
    mask = (g.recovers.to_numpy(int) == 1) & (rel >= tau - 1e-12)
    return set(g.k.to_numpy(int)[mask].tolist())


def argmin_set(g: pd.DataFrame, key: str, tol: float) -> tuple[set[int], float]:
    """Return (A_s(E, S), min_S E) from per-candidate rows."""
    vals = g[key].to_numpy(float)
    ks = g.k.to_numpy(int)
    m = float(vals.min())
    return set(ks[vals <= m + tol].tolist()), m


def analyse_sample(
    g: pd.DataFrame,
    diam_ref: float,
    lstar: float,
    keys: tuple[str, ...],
    tau: float = 0.0,
) -> dict:
    """Reconstruct R, minimiser sets A_s, outcomes, tie-losses, prices, and M-vs-D overlap from candidate rows."""
    if len(g) == 0:
        return {"empty_S": True, "R": set(), "per_key": {}}
    R = recovering_set(g, tau=tau)
    per_key = {}
    ks = g.k.to_numpy(int)
    k_to_val = {}
    for key in keys:
        t = tol_for(key, diam_ref)
        vals = g[key].to_numpy(float)
        m_all = float(vals.min())
        A = set(ks[vals <= m_all + t].tolist())
        k_to_val[key] = A
        if not R:
            per_key[key] = {
                "outcome": "none",
                "A": A,
                "smallest_loss": 0,
                "largest_loss": 0,
                "uniform_loss": 0.0,
                "delta_raw": float("nan"),
                "delta_norm": float("nan"),
                "delta_zero": False,
                "delta_pos_within_tol": False,
            }
            continue
        r_mask = np.isin(ks, list(R))
        m_rec = float(vals[r_mask].min())
        delta_raw = max(0.0, m_rec - m_all)
        scale = price_scale(key, diam_ref, lstar)
        delta_norm = delta_raw / scale if scale > 0 else float("nan")
        if A <= R:
            oc = "success"
        elif A & R:
            oc = "tie"
        else:
            oc = "failure"
        per_key[key] = {
            "outcome": oc,
            "A": A,
            "smallest_loss": int(min(A) not in R),
            "largest_loss": int(max(A) not in R),
            "uniform_loss": len(A - R) / len(A),
            "delta_raw": delta_raw,
            "delta_norm": delta_norm,
            "delta_zero": bool(delta_raw == 0.0),
            "delta_pos_within_tol": bool(0.0 < delta_raw <= t),
            "tol": t,
        }
    return {"empty_S": False, "R": R, "per_key": per_key}


def overlap_category(AM: set[int], AD: set[int], R: set[int]) -> tuple[str, bool]:
    """Classify overlap I = AM & AD wrt R. Returns (category, is_mixed_overlap)."""
    if not R:
        return "infeasible", False
    I = AM & AD
    if not I:
        return "disjoint", False
    if I <= R:
        return "agree_recover", False
    if not (I & R):
        return "agree_lose", False
    return "agree_mixed", True
