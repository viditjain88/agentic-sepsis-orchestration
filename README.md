# Agentic Sepsis Orchestration — honest evaluation

Five-agent clinical decision support for early sepsis detection, evaluated with
strong baselines, per-agent ablation, calibration, and alert-burden analysis.
The honest findings are the point.

## Results

**Phase A — synthetic cohort** (200 patients, 615 encounters, held-out test):
composite AUROC 0.886 vs single gradient boosting 0.882, NEWS2 0.752.
Judge agent added ~nothing; note-only variant 0.892 (keyword-leakage trap);
equal fusion weights 0.902 beat designed weights. See `phase-a/REPORT.md`.

**Phase B — real open data** (PhysioNet Challenge 2019, 30,380 analysed ICU
patients, 1,563 sepsis / 5.1%, 24h landmark, held-out test 9,114):
single gradient boosting AUROC 0.781, agentic composite 0.764, logistic
0.751, NEWS2 approx 0.609. Judge/agreement agent added exactly nothing
again. Alert burden: 10% alert rate, sensitivity 0.36, PPV 0.18.
No clinical notes in this dataset, so the NLP agent is untested on real
data. See `phase-b-open/REPORT.md`.

## Reproduce
Each phase folder has its own README, pinned requirements, src/, tests/,
and results/. Raw Challenge 2019 data is not redistributed here; download
from PhysioNet (ODbL): https://physionet.org/content/challenge-2019/1.0.0/
(Reyna et al., doi:10.13026/v64v-d857).

## Status
Research code. Not for clinical use. Earlier proof-of-concept numbers
(AUROC 0.989) were retired as non-reproducible; this repository now reflects
the Phase A/B evaluation above.
