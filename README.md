# Metric Accuracy, Persistence Diagrams, and Cycle Recovery in Graph-Geodesic Persistence

When does choosing a neighbour count by metric error or persistence-diagram error preserve the cycle through consecutive samples of a closed curve?

This repository contains the research code, finite certificates, study records and numerical table inputs for the article. The [v1.1.0 source archive](https://github.com/24dr0172/graph-geodesic-cycle-recovery/archive/refs/tags/v1.1.0.zip) includes all datasets used by the checks. Extract the archive and open a terminal in its top-level directory.

Version 1.1.0 adds a comparison of the two scores on the same coastline draws, a separate polygon baseline with the coastline target held fixed, and checks of the circle exceptions and tie rules. The study samples and measured runtimes are unchanged.

## Verify the results

Use Python 3.12 in a clean environment. On Linux, run

```sh
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r release/requirements.txt
sh verify.sh
```

The checksum step uses GNU coreutils. The verification script needs Python assertions enabled. Its coastline checks use four worker processes by default. Set `WORKERS=1` for a single worker. After installation the checks run offline.

The script verifies finite comparisons, reconstructs selected graphs, checks the saved search results and timings, and compares the reported numbers with six LaTeX inputs in `main-paper/`. The article itself is distributed separately. A successful run ends with `All standalone article checks passed.`

## Reproduce individual results

- The [verification map](release/README.md) identifies the scripts, records, certificates and optional steps for regenerating the geometry, sweeps and figures.
- The [numerical protocol](release/checks/PRACTICAL.md) describes the tolerances, denominators, randomisation and timing design.
- The [Natural Earth inputs](release/data_natural_earth) are 1:10m Land v5.1.1 and Geography Regions v5.0.0. The latter supplies names.

Use a working copy for regeneration. Some verification routines re-emit derived JSON summaries. Compare checksums against the original distribution before replacing any data.
