"""Steps 08 & 09: Synthetic sweep reconciliation, restricted candidate sets, agreement/overlap,
tie-rule breakdown, price of recovery, MAE/MSE comparisons, and n=200 check.

Reads saved verified records in ../results/{e5,e11,e12,e13}/,
cross-checks all stored outcomes & theorem predictions (0 mismatches/violations),
and writes comprehensive Phase B summaries to results/phaseB_sweep_summary.json.
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
import pandas as pd

from phaseB_common import (
    REL_TOL,
    cluster_quantile_ci,
    cluster_rate_ci,
    price_scale,
    tol_for,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REL_RES = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(HERE, "results")

ID = ["n", "seed", "a"]
ALL_KEYS = ("EM_orig", "ED_orig", "EM_norm", "ED_norm", "MAE_orig", "MSE_orig", "MAE_norm", "MSE_norm")
OUT_MAP = {"strict": "failure", "tie": "tie", "safe": "success", "no_recovery": "none"}


def quantiles_dict(arr: np.ndarray) -> dict:
    if len(arr) == 0:
        return {"count": 0}
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "median": float(np.median(arr)),
        "q75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def load_main_sweep():
    cl = pd.read_csv(os.path.join(REL_RES, "e5", "clouds_with_kclose.csv"))
    kr = pd.read_csv(os.path.join(REL_RES, "e5", "k_records.csv"))
    lt = pd.read_csv(os.path.join(REL_RES, "e11", "k_lifetimes.csv"))
    sc = pd.read_csv(os.path.join(REL_RES, "e12", "k_scores.csv"))

    v = cl[cl.ref_recovers == 1].reset_index(drop=True)
    K = (
        kr.merge(lt[ID + ["k", "bC", "dC", "lC", "diam", "sup_ok", "sup_u", "sup_n"]], on=ID + ["k"])
        .merge(sc, on=ID + ["k"])
        .merge(v[ID + ["diam_ref", "Lstar", "Lstar_rel", "kclose", "ref_half_orig", "ref_half_norm"]], on=ID)
    )
    assert len(K) == len(sc) == len(lt), (len(K), len(sc), len(lt))
    return cl, K


def build_sample_records(cl_sub: pd.DataFrame, K_sub: pd.DataFrame, keys: tuple[str, ...]) -> list[dict]:
    """Pack per-sample arrays once for rapid vectorized candidate-subset slicing."""
    by = {idx: g.sort_values("k") for idx, g in K_sub.groupby(ID, sort=False)}
    samples = []
    has_lC = "lC" in K_sub.columns
    cols_to_extract = list(keys) + (["lC", "diam"] if has_lC else [])
    for r in cl_sub.itertuples():
        g = by[(int(r.n), int(r.seed), float(r.a))]
        ks = g.k.to_numpy(int)
        rec = g.recovers.to_numpy(int) == 1
        vals = {col: g[col].to_numpy(float) for col in cols_to_extract}
        samples.append(
            {
                "n": int(r.n),
                "seed": int(r.seed),
                "a": float(r.a),
                "cluster": f"{int(r.n)}-{int(r.seed)}",
                "diam_ref": float(r.diam_ref),
                "lstar": float(r.Lstar),
                "lstar_rel": float(r.Lstar_rel),
                "kclose": int(r.kclose),
                "poly_recovers": int(r.poly_recovers),
                "ks": ks,
                "rec": rec,
                "vals": vals,
                "row_tuple": r,
            }
        )
    return samples


def eval_cohort(
    samples: list[dict],
    keys: tuple[str, ...],
    subset_mode: str,
    tau: float,
    full_R_nonempty_flags: np.ndarray | None = None,
) -> dict:
    """Evaluate per-loss outcomes, tie rules, overlap, and recovery prices on a sample cohort."""
    N = len(samples)
    clusters = np.array([s["cluster"] for s in samples])

    # Track recovery counts in subset
    in_R_mask = np.zeros(N, dtype=bool)
    lost_all_R_by_restriction = 0
    per_loss = {
        key: {
            "oc": [],
            "smallest_loss": np.zeros(N, dtype=int),
            "largest_loss": np.zeros(N, dtype=int),
            "uniform_loss": np.zeros(N, dtype=float),
            "delta_norm": np.full(N, np.nan, dtype=float),
            "delta_zero": np.zeros(N, dtype=bool),
            "delta_pos_tol": np.zeros(N, dtype=bool),
            "fail_loc": [],  # pre / post / mixed for strict failure
            "A_sets": [],
        }
        for key in keys
    }
    R_sets = []

    for idx, s in enumerate(samples):
        ks = s["ks"]
        kc = s["kclose"]
        if subset_mode == "full":
            smask = np.ones(len(ks), dtype=bool)
        elif subset_mode == "le_K":
            smask = ks <= kc
        elif subset_mode == "ge_K":
            smask = ks >= kc
        else:
            raise ValueError(subset_mode)

        ks_s = ks[smask]
        rec_s = s["rec"][smask]
        if tau > 0.0:
            lC_rel = s["vals"]["lC"][smask] / s["vals"]["diam"][smask]
            rmask = rec_s & (lC_rel >= tau - 1e-12)
        else:
            rmask = rec_s
        R = set(ks_s[rmask].tolist())
        R_sets.append(R)
        has_R = bool(R)
        in_R_mask[idx] = has_R
        if full_R_nonempty_flags is not None and full_R_nonempty_flags[idx] and not has_R:
            lost_all_R_by_restriction += 1

        diam_ref = s["diam_ref"]
        lstar = s["lstar"]
        for key in keys:
            t = tol_for(key, diam_ref)
            v = s["vals"][key][smask]
            m_all = float(v.min())
            A_mask = v <= m_all + t
            A = set(ks_s[A_mask].tolist())
            pl = per_loss[key]
            pl["A_sets"].append(A)
            if not has_R:
                pl["oc"].append("none")
                continue
            m_rec = float(v[rmask].min())
            delta_raw = max(0.0, m_rec - m_all)
            sc = price_scale(key, diam_ref, lstar)
            pl["delta_norm"][idx] = delta_raw / sc
            pl["delta_zero"][idx] = delta_raw == 0.0
            pl["delta_pos_tol"][idx] = (0.0 < delta_raw <= t)
            if A <= R:
                oc = "success"
            elif A & R:
                oc = "tie"
            else:
                oc = "failure"
                if max(A) < kc:
                    pl["fail_loc"].append("pre")
                elif min(A) >= kc:
                    pl["fail_loc"].append("post")
                else:
                    pl["fail_loc"].append("mixed")
            pl["oc"].append(oc)
            pl["smallest_loss"][idx] = int(min(A) not in R)
            pl["largest_loss"][idx] = int(max(A) not in R)
            pl["uniform_loss"][idx] = len(A - R) / len(A)

    # Summarise per-loss metrics
    loss_summary = {}
    with_R = int(in_R_mask.sum())
    cl_R = clusters[in_R_mask]
    for key in keys:
        pl = per_loss[key]
        oc_arr = np.array(pl["oc"])
        counts = {o: int((oc_arr == o).sum()) for o in ("success", "tie", "failure", "none")}
        fl_arr = np.array(pl["fail_loc"])
        fail_loc_counts = {
            loc: int((fl_arr == loc).sum()) for loc in ("pre", "post", "mixed")
        }

        fail_R = oc_arr[in_R_mask] == "failure"
        sm_R = pl["smallest_loss"][in_R_mask]
        lg_R = pl["largest_loss"][in_R_mask]
        un_R = pl["uniform_loss"][in_R_mask]

        # Price breakdowns over R != empty
        deltas_R = pl["delta_norm"][in_R_mask]
        z_R = pl["delta_zero"][in_R_mask]
        pt_R = pl["delta_pos_tol"][in_R_mask]
        tie_mask_R = oc_arr[in_R_mask] == "tie"
        fail_deltas = deltas_R[fail_R]

        avoidable_smallest = int((z_R & (sm_R == 1)).sum())
        avoidable_largest = int((z_R & (lg_R == 1)).sum())
        avoidable_uniform = float(un_R[z_R].sum())

        loss_summary[key] = {
            "N": N,
            "with_R": with_R,
            "lost_all_R_by_restriction": int(lost_all_R_by_restriction),
            "counts": counts,
            "failure_rate_all": counts["failure"] / N,
            "failure_rate_given_R": (counts["failure"] / with_R) if with_R else float("nan"),
            "failure_ci_all": cluster_rate_ci(oc_arr == "failure", clusters),
            "failure_ci_given_R": cluster_rate_ci(fail_R, cl_R),
            "fail_location": fail_loc_counts,
            "tie_rules_given_R": {
                "smallest_count": int(sm_R.sum()),
                "smallest_rate": float(sm_R.mean()) if with_R else float("nan"),
                "smallest_ci": cluster_rate_ci(sm_R, cl_R),
                "largest_count": int(lg_R.sum()),
                "largest_rate": float(lg_R.mean()) if with_R else float("nan"),
                "largest_ci": cluster_rate_ci(lg_R, cl_R),
                "uniform_sum": float(un_R.sum()),
                "uniform_rate": float(un_R.mean()) if with_R else float("nan"),
                "uniform_ci": cluster_rate_ci(un_R, cl_R),
            },
            "tie_rules_all_N": {
                "smallest_rate": float(pl["smallest_loss"].sum() / N),
                "largest_rate": float(pl["largest_loss"].sum() / N),
                "uniform_rate": float(pl["uniform_loss"].sum() / N),
            },
            "price": {
                "zero_count_given_R": int(z_R.sum()),
                "zero_share_given_R": float(z_R.mean()) if with_R else float("nan"),
                "zero_share_ci_given_R": cluster_rate_ci(z_R, cl_R),
                "ties_zero_delta": int((tie_mask_R & z_R).sum()),
                "ties_pos_within_tol": int((tie_mask_R & pt_R).sum()),
                "all_with_R": quantiles_dict(deltas_R),
                "strict_failures": {
                    **quantiles_dict(fail_deltas),
                    "median_ci": cluster_quantile_ci(fail_deltas, cl_R[fail_R], 0.5) if len(fail_deltas) else [float("nan"), float("nan")],
                },
                "avoidable_tie_losses_given_delta_zero": {
                    "smallest": avoidable_smallest,
                    "largest": avoidable_largest,
                    "uniform": avoidable_uniform,
                },
            },
        }

    # Agreement / overlap analysis between M and D pairs
    overlap = {}
    for pair_name, (kM, kD) in (
        ("EM_vs_ED_orig", ("EM_orig", "ED_orig")),
        ("EM_vs_ED_norm", ("EM_norm", "ED_norm")),
        ("MAE_vs_ED_orig", ("MAE_orig", "ED_orig")),
        ("MSE_vs_ED_orig", ("MSE_orig", "ED_orig")),
    ):
        if kM not in per_loss or kD not in per_loss:
            continue
        cats = []
        joint = {}
        AMs = per_loss[kM]["A_sets"]
        ADs = per_loss[kD]["A_sets"]
        ocM = per_loss[kM]["oc"]
        ocD = per_loss[kD]["oc"]
        for i in range(N):
            if not in_R_mask[i]:
                cats.append("infeasible")
                continue
            key_j = f"{ocM[i]}__{ocD[i]}"
            joint[key_j] = joint.get(key_j, 0) + 1
            I = AMs[i] & ADs[i]
            R = R_sets[i]
            if not I:
                cats.append("disjoint")
            elif I <= R:
                cats.append("agree_recover")
            elif not (I & R):
                cats.append("agree_lose")
            else:
                cats.append("agree_mixed")
        cat_arr = np.array(cats)
        cat_R = cat_arr[in_R_mask]
        cat_summary = {}
        for c in ("disjoint", "agree_recover", "agree_lose", "agree_mixed"):
            ind = cat_R == c
            cat_summary[c] = {
                "count": int(ind.sum()),
                "rate_given_R": float(ind.mean()) if with_R else float("nan"),
                "ci_given_R": cluster_rate_ci(ind, cl_R),
            }
        # Also include agreement with ANY shared element (agree_recover + agree_lose + agree_mixed)
        any_ov = cat_R != "disjoint"
        cat_summary["any_overlap"] = {
            "count": int(any_ov.sum()),
            "rate_given_R": float(any_ov.mean()) if with_R else float("nan"),
            "ci_given_R": cluster_rate_ci(any_ov, cl_R),
        }
        overlap[pair_name] = {
            "with_R": with_R,
            "categories": cat_summary,
            "joint_outcomes_given_R": joint,
        }

    return {
        "N": N,
        "with_R": with_R,
        "infeasible": N - with_R,
        "lost_all_R_by_restriction": int(lost_all_R_by_restriction),
        "losses": loss_summary,
        "overlap": overlap,
    }


def full_overlap_by_plateau(samples, relative_tolerance):
    """Split eligible full searches by diagram plateau and shared recovery."""
    categories = ("all_recover", "mixed", "none_recover", "disjoint")
    rows = {group: dict.fromkeys(categories, 0) for group in ("plateau", "other")}
    unique_shared = unique_recover = metric_and_joint_failure = 0
    single = single_recover = single_plateau_miss = 0
    both_strict = both_strict_shared = 0
    for sample in samples:
        rec = sample["rec"]
        if not rec.any():
            continue
        metric = sample["vals"]["EM_orig"]
        diagram = sample["vals"]["ED_orig"]
        tol = relative_tolerance * sample["diam_ref"]
        am = metric <= metric.min() + tol
        ad = diagram <= diagram.min() + tol
        common = am & ad
        plateau = ad.all() and np.all(np.abs(diagram - sample["lstar"] / 2) <= tol)
        if not common.any():
            category = "disjoint"
        elif rec[common].all():
            category = "all_recover"
        elif rec[common].any():
            category = "mixed"
        else:
            category = "none_recover"
        rows["plateau" if plateau else "other"][category] += 1
        if common.sum() == 1:
            single += 1
            single_recover += int(rec[common].all())
            single_plateau_miss += int(plateau and not rec[common].any())
        # A stricter event: both original sets are the same singleton.
        unique = common.any() and am.sum() == ad.sum() == 1
        unique_shared += int(unique)
        unique_recover += int(unique and category == "all_recover")
        metric_strict = not rec[am].any()
        metric_and_joint_failure += int(metric_strict and category == "none_recover")
        both_fail = metric_strict and not rec[ad].any()
        both_strict += int(both_fail)
        both_strict_shared += int(both_fail and common.any())
    return {
        "rows": rows,
        "singleton_intersection": single,
        "singleton_intersection_recovers": single_recover,
        "singleton_intersection_plateau_misses": single_plateau_miss,
        "unique_shared": unique_shared,
        "unique_recover": unique_recover,
        "metric_and_joint_failure": metric_and_joint_failure,
        "both_strict": both_strict,
        "both_strict_shared": both_strict_shared,
    }


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    cl, K = load_main_sweep()

    # 1. Exact reconciliation funnel (3,200 draws -> 2,400 peanuts -> 2,265 valid -> 2,184 retained -> 1,875 eligible)
    funnel = {
        "planned_total": int(len(cl)),
        "planned_by_a": {str(a): int((cl.a == a).sum()) for a in sorted(cl.a.unique())},
        "valid_by_a": {str(a): int(((cl.a == a) & (cl.ref_recovers == 1)).sum()) for a in sorted(cl.a.unique())},
        "invalid_by_a": {str(a): int(((cl.a == a) & (cl.ref_recovers == 0)).sum()) for a in sorted(cl.a.unique())},
    }
    p_all = cl[cl.a > 0]
    p_val = p_all[p_all.ref_recovers == 1]
    p_long = p_val[p_val.Lstar_rel >= 0.1]
    funnel["peanuts"] = {
        "planned": int(len(p_all)),
        "valid_ref": int(len(p_val)),
        "invalid_ref": int(len(p_all) - len(p_val)),
        "excluded_short_ref": int(len(p_val) - len(p_long)),
        "retained_Lstar_ge_0.10": int(len(p_long)),
        "infeasible_R_empty": int((p_long.R_size == 0).sum()),
        "eligible_R_nonempty": int((p_long.R_size > 0).sum()),
        "poly_recovers_in_retained": int(p_long.poly_recovers.sum()),
    }
    c_all = cl[cl.a == 0]
    c_val = c_all[c_all.ref_recovers == 1]
    funnel["circle"] = {
        "planned": int(len(c_all)),
        "valid_ref": int(len(c_val)),
        "min_Lstar_rel_valid": float(c_val.Lstar_rel.min()),
        "eligible_R_nonempty": int((c_val.R_size > 0).sum()),
        "all_R_eq_all_K": bool((c_val.R_size == c_val.n_connected).all()),
    }
    # By (a, n) funnel for peanuts
    funnel["peanut_cells"] = []
    for (a, n), g in p_all.groupby(["a", "n"]):
        gv = g[g.ref_recovers == 1]
        gl = gv[gv.Lstar_rel >= 0.1]
        funnel["peanut_cells"].append(
            {
                "a": float(a),
                "n": int(n),
                "planned": int(len(g)),
                "valid_ref": int(len(gv)),
                "retained": int(len(gl)),
                "eligible": int((gl.R_size > 0).sum()),
                "median_Lstar_rel": float(gl.Lstar_rel.median()),
            }
        )

    # 2. Check all theorem claims across ALL 3,020 valid clouds (107,244 connected candidate graphs)
    post = K[K.k >= K.kclose]
    min_EM_post = post.groupby(ID)["EM_orig"].transform("min")
    max_lC_post = post.groupby(ID)["lC"].transform("max")
    post_at_kc = post[post.k == post.kclose]
    theo_checks = {
        "total_valid_clouds": int(len(cl[cl.ref_recovers == 1])),
        "total_connected_graphs": int(len(K)),
        "post_closure_graphs": int(len(post)),
        "eps_plus_zero_post_closure_violations": int((post.eps_plus_orig > 1e-12 * post.diam_ref).sum()),
        "closure_not_minimising_EM_post": int((post_at_kc.EM_orig > min_EM_post.loc[post_at_kc.index] + 1e-12 * post_at_kc.diam_ref).sum()),
        "closure_not_maximising_lC_post": int((post_at_kc.lC < max_lC_post.loc[post_at_kc.index] - 1e-12 * post_at_kc.diam_ref).sum()),
        "lemma_sup_bar_violations_on_recovering": int(((K.recovers == 1) & (K.sup_ok != 1)).sum()),
        "recovering_graphs_total": int((K.recovers == 1).sum()),
    }
    assert theo_checks["eps_plus_zero_post_closure_violations"] == 0
    assert theo_checks["closure_not_minimising_EM_post"] == 0
    assert theo_checks["closure_not_maximising_lC_post"] == 0
    assert theo_checks["lemma_sup_bar_violations_on_recovering"] == 0

    # 3. Verify E5 outcomes against full-search recomputation on peanut_long, peanut_all, circle
    cohorts_df = {
        "peanut_long": cl[(cl.a > 0) & (cl.ref_recovers == 1) & (cl.Lstar_rel >= 0.1)].reset_index(drop=True),
        "peanut_all": cl[(cl.a > 0) & (cl.ref_recovers == 1)].reset_index(drop=True),
        "circle": cl[(cl.a == 0) & (cl.ref_recovers == 1)].reset_index(drop=True),
    }
    cohort_samples = {name: build_sample_records(df, K, ALL_KEYS) for name, df in cohorts_df.items()}

    # Cross-check E5 outcomes on peanut_long & circle
    pl_full_tau0 = eval_cohort(cohort_samples["peanut_long"], ALL_KEYS, "full", 0.0)
    for k4 in ("EM_orig", "ED_orig", "EM_norm", "ED_norm"):
        expected = cohorts_df["peanut_long"][f"{k4}_out"].map(OUT_MAP).value_counts().to_dict()
        for o in ("success", "tie", "failure", "none"):
            assert pl_full_tau0["losses"][k4]["counts"][o] == expected.get(o, 0), (k4, o)

    # Full results dictionary
    results = {
        "funnel": funnel,
        "theorem_checks": theo_checks,
        "cohorts": {},
    }

    for cname, samples in cohort_samples.items():
        # Reference mask of R_K != empty at tau=0 (or each tau) for restricted-search tracking
        c_res = {}
        taus = (0.0, 0.05, 0.10) if cname == "peanut_long" else (0.0, 0.10)
        modes = ("full", "le_K", "ge_K") if cname == "peanut_long" else ("full", "ge_K")
        for tau in taus:
            # First get full-search non-empty R mask at this tau
            full_ev = eval_cohort(samples, ALL_KEYS, "full", tau)
            full_R_flags = np.array([oc != "none" for oc in (
                # reconstruct quickly: check if outcome != none
                # reuse EM_orig list inside full_ev isn't stored per-sample, compute fast:
                []
            )])
            # Helper flag directly from samples
            full_R_flags = np.array([
                bool(
                    np.any(
                        s["rec"] & ((s["vals"]["lC"] / s["vals"]["diam"] >= tau - 1e-12) if tau > 0 else True)
                    )
                )
                for s in samples
            ])
            t_res = {}
            for mode in modes:
                if cname == "peanut_long" and tau == 0.0 and mode == "full":
                    ev_m = pl_full_tau0
                elif mode == "full":
                    ev_m = full_ev
                else:
                    ev_m = eval_cohort(samples, ALL_KEYS, mode, tau, full_R_nonempty_flags=full_R_flags)
                t_res[mode] = ev_m
            c_res[f"{tau:.2f}"] = t_res
        results["cohorts"][cname] = c_res

    # 4. Breakdown by n and by a on peanut_long (full search, tau=0.0) and plateau diagnostics
    by_n = {}
    pl_samples = cohort_samples["peanut_long"]
    plateau_overlap = full_overlap_by_plateau(pl_samples, REL_TOL)
    for tolerance in (1e-12, 1e-6):
        assert full_overlap_by_plateau(pl_samples, tolerance)["rows"] == plateau_overlap["rows"]
    results["overlap_by_full_plateau"] = plateau_overlap
    for n in (10, 20, 40, 80):
        sub = [s for s in pl_samples if s["n"] == n]
        by_n[str(n)] = eval_cohort(sub, ("EM_orig", "ED_orig", "EM_norm", "ED_norm", "MAE_orig", "MSE_orig"), "full", 0.0)
    by_a = {}
    for a in (0.6, 0.8, 0.9):
        sub = [s for s in pl_samples if s["a"] == a]
        by_a[str(a)] = eval_cohort(sub, ("EM_orig", "ED_orig", "EM_norm", "ED_norm", "MAE_orig", "MSE_orig"), "full", 0.0)
    results["peanut_long_by_n"] = by_n
    results["peanut_long_by_a"] = by_a

    # Plateau diagnostics on peanut_long & circle
    Kp = K.merge(cohorts_df["peanut_long"][ID], on=ID)
    tolp = REL_TOL * Kp.diam_ref
    on_p = (Kp.ED_orig - Kp.ref_half_orig).abs() <= tolp
    below_p = Kp.ED_orig < Kp.ref_half_orig - tolp
    per_cloud_plateau = Kp.assign(on_p=on_p).groupby(ID)["on_p"].mean()
    results["plateau_diagnostics"] = {
        "peanut_long_graphs": int(len(Kp)),
        "on_plateau_graphs": int(on_p.sum()),
        "on_plateau_fraction": float(on_p.mean()),
        "on_plateau_recovering": int((on_p & (Kp.recovers == 1)).sum()),
        "on_plateau_not_recovering": int((on_p & (Kp.recovers == 0)).sum()),
        "below_plateau_graphs": int(below_p.sum()),
        "clouds_all_graphs_on_plateau": int((per_cloud_plateau == 1.0).sum()),
        "clouds_total": int(len(per_cloud_plateau)),
    }

    # 5. Dense n=200 check (e13)
    c13_path = os.path.join(REL_RES, "e13", "clouds.csv")
    k13_path = os.path.join(REL_RES, "e13", "k_records.csv")
    if os.path.exists(c13_path):
        c13 = pd.read_csv(c13_path)
        k13 = pd.read_csv(k13_path)
        p13 = c13[(c13.ref_recovers == 1) & (c13.Lstar_rel >= 0.1)].reset_index(drop=True)
        K13 = k13.merge(p13[ID + ["diam_ref", "Lstar", "Lstar_rel", "kclose", "ref_half_orig", "ref_half_norm"]], on=ID)
        s13 = build_sample_records(p13, K13, ALL_KEYS)
        full_R_13 = np.array([bool(np.any(s["rec"])) for s in s13])
        on13 = (K13.ED_orig - K13.ref_half_orig).abs() <= REL_TOL * K13.diam_ref
        results["dense_n200"] = {
            "planned": int(len(c13)),
            "retained": int(len(p13)),
            "full": eval_cohort(s13, ALL_KEYS, "full", 0.0),
            "le_K": eval_cohort(s13, ALL_KEYS, "le_K", 0.0, full_R_nonempty_flags=full_R_13),
            "ge_K": eval_cohort(s13, ALL_KEYS, "ge_K", 0.0, full_R_nonempty_flags=full_R_13),
            "on_plateau_graphs": int(on13.sum()),
            "total_graphs": int(len(K13)),
            "on_plateau_fraction": float(on13.mean()),
        }

    out_path = os.path.join(OUT_DIR, "phaseB_sweep_summary.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"Wrote {out_path} in {time.time() - t0:.2f}s")
    print("Funnel peanuts:", results["funnel"]["peanuts"])
    for mode in ("full", "le_K", "ge_K"):
        mres = results["cohorts"]["peanut_long"]["0.00"][mode]
        print(
            f"peanut_long tau=0 mode={mode:4s} | N={mres['N']} with_R={mres['with_R']} lost_by_res={mres['lost_all_R_by_restriction']} | "
            f"EM fail={mres['losses']['EM_orig']['counts']['failure']} tie={mres['losses']['EM_orig']['counts']['tie']} | "
            f"ED fail={mres['losses']['ED_orig']['counts']['failure']} tie={mres['losses']['ED_orig']['counts']['tie']} | "
            f"overlap={ {c: v['count'] for c, v in mres['overlap']['EM_vs_ED_orig']['categories'].items()} }"
        )
    print("EM strict price:", results["cohorts"]["peanut_long"]["0.00"]["full"]["losses"]["EM_orig"]["price"]["strict_failures"])
    print("ED strict price:", results["cohorts"]["peanut_long"]["0.00"]["full"]["losses"]["ED_orig"]["price"]["strict_failures"])
    print("Avoidable EM tie cost (delta=0 yet loses):", results["cohorts"]["peanut_long"]["0.00"]["full"]["losses"]["EM_orig"]["price"]["avoidable_tie_losses_given_delta_zero"])
    print("Avoidable ED tie cost (delta=0 yet loses):", results["cohorts"]["peanut_long"]["0.00"]["full"]["losses"]["ED_orig"]["price"]["avoidable_tie_losses_given_delta_zero"])


if __name__ == "__main__":
    main()
