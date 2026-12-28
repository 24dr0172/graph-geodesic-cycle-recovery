"""E5b: add k_close to every E5 cloud and split strict misses into pre-/post-closure selections.
Writes results/e5/clouds_with_kclose.csv and results/e5/closure_split.json."""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", ".deps")]
from p2core import chords, closure_index, curve_points, knn_order  # noqa: E402


def kclose(fractions, a):
    points, _ = curve_points(a, fractions)
    return closure_index(knn_order(chords(points)))



RES = os.path.join(HERE, "..", "results", "e5")
c = pd.read_csv(os.path.join(RES, "clouds.csv"))
k = pd.read_csv(os.path.join(RES, "k_records.csv"))
c["kclose"] = [kclose(np.sort(np.random.default_rng([2026, r.n, r.seed]).random(r.n)), r.a) for r in c.itertuples()]
R = k[k.recovers == 1].groupby(["n", "seed", "a"]).k.agg(["min", "max"]).rename(columns={"min": "Rmin", "max": "Rmax"})
c = c.merge(R, on=["n", "seed", "a"], how="left")
c.to_csv(os.path.join(RES, "clouds_with_kclose.csv"), index=False)
v = c[(c.ref_recovers == 1) & c.Rmin.notna()]
iv = k[k.recovers == 1].groupby(["n", "seed", "a"]).k.apply(lambda x: x.max() - x.min() + 1 == len(x))
out = {"clouds_with_R": int(len(v)), "Rmin_eq_kclose": float((v.Rmin == v.kclose).mean()),
       "Rmin_gt_kclose": float((v.Rmin > v.kclose).mean()), "Rmax_eq_last_k": float((v.Rmax == v.n - 1).mean()),
       "R_is_interval_fraction": float(iv.mean())}
for key in ["EM_orig", "EM_norm", "ED_orig", "ED_norm"]:
    s = v[v[f"{key}_out"] == "strict"]
    am = s[f"{key}_argmin"].astype(str).str.split().apply(lambda x: [int(q) for q in x])
    is_post = [all(q >= kc for q in a) for a, kc in zip(am, s.kclose)]
    out[key] = {"strict": int(len(s)),
                "all_argmin_pre_closure": int(sum(all(q < kc for q in a) for a, kc in zip(am, s.kclose))),
                "all_argmin_post_closure": int(sum(is_post)),
                "post_closure_and_Lstar_rel>=0.10": int(sum(p and lr >= 0.10 for p, lr in zip(is_post, s.Lstar_rel))),
                "post_closure_by_a_n": {str(x): int(y) for x, y in s[is_post].groupby(["a", "n"]).size().items()}}
json.dump(out, open(os.path.join(RES, "closure_split.json"), "w"), indent=1)
print(json.dumps({x: (y if not isinstance(y, dict) else {kk: vv for kk, vv in y.items() if kk != "post_closure_by_a_n"}) for x, y in out.items()}, indent=1))
