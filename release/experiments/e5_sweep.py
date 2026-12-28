"""E5 paired sweep. Also stores the per-(cloud, k) records used by E4 and E6.

Outputs (../results/e5/): clouds.csv, k_records.csv
"""
import csv, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", ".deps")]
from p2core import evaluate_cloud  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "e5")
AS = [0.0, 0.6, 0.8, 0.9]
NS = [10, 20, 40, 80]
SEEDS = range(int(os.environ.get("E5_SEEDS", 200)))
KEYS = ["EM_orig", "ED_orig", "EM_norm", "ED_norm"]


def task(args):
    n, seed = args
    f = np.sort(np.random.default_rng([2026, n, seed]).random(n))
    clouds, krecs = [], []
    for a in AS:
        o = evaluate_cloud(f, a)
        diam = o["diam_ref"]
        c = {"n": n, "seed": seed, "a": a, "ref_recovers": int(o["ref_recovers"]),
             "Lstar": o["Lstar"], "diam_ref": diam, "Lstar_rel": o["Lstar"] / diam,
             "R_size": len(o["R"]), "n_connected": len(o["records"]),
             "poly_recovers": int(o["poly_recovers"])}
        for key in KEYS:
            c[f"{key}_out"] = o[key]["outcome"]
            c[f"{key}_argmin"] = " ".join(map(str, o[key]["argmin"]))
            m = o[key]["margin"]
            c[f"{key}_margin_rel"] = (m / diam if key.endswith("orig") else m) if m == m else float("nan")
        for conv in ("orig", "norm"):
            c[f"poly_EM_{conv}"] = o[f"poly_EM_{conv}"]
            c[f"poly_ED_{conv}"] = o[f"poly_ED_{conv}"]
            c[f"ref_half_{conv}"] = max(((b[1] - b[0]) / 2 for b in o["ref_bars"][conv]), default=0.0)
        clouds.append(c)
        for r in o["records"]:
            k = {"n": n, "seed": seed, "a": a, "k": r["k"], "recovers": int(r["recovers"])}
            for conv in ("orig", "norm"):
                for x in ("EM", "ED", "eps_plus", "eps_minus", "nbars", "maxpers"):
                    k[f"{x}_{conv}"] = r[f"{x}_{conv}"]
            krecs.append(k)
    return clouds, krecs


def main():
    os.makedirs(OUT, exist_ok=True)
    tasks = [(n, s) for n in sorted(NS, reverse=True) for s in SEEDS]
    t0 = time.time()
    C, K = [], []
    with Pool(12) as pool:
        for c, k in pool.imap_unordered(task, tasks, chunksize=2):
            C += c; K += k
    print(f"E5: {len(C)} clouds, {len(K)} (cloud,k) records in {time.time() - t0:.0f}s")
    for name, rows in (("clouds.csv", C), ("k_records.csv", K)):
        with open(os.path.join(OUT, name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
