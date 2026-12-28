"""Report the worked example and the coastline validity and simplicity filters."""
from pathlib import Path

import pandas as pd

from phaseB_coastlines import worked_coastline


def main():
    columns = ["k", "entry", "lifetime", "longest_bar", "metric_loss", "diagram_loss"]
    print("Great Britain, n=40, seed=44 (km)")
    print(pd.DataFrame(worked_coastline(), columns=columns).round(2).to_string(index=False))
    samples = pd.read_csv(Path(__file__).parent / "results/phaseB_coastlines_samples.csv")
    rows = []
    for n, group in samples.groupby("n"):
        valid = group[group.ref_rec_coast == 1]
        for label, frame in (("all", valid), ("simple", valid[valid.sample_poly_simple == 1])):
            row = dict(n=n, polygons=label, valid=len(frame),
                       closure_recovers=int(frame.K_recovers_coast.sum()),
                       fixed_recovers=int(frame.kA_recovers_coast.sum()))
            for target in ("coast", "poly"):
                eligible = frame[frame[f"{target}_full_hasR"] == 1]
                row[f"{target}_eligible"] = len(eligible)
                row[f"{target}_metric_failures"] = (eligible[f"{target}_full_EM_oc"] == "failure").sum()
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
