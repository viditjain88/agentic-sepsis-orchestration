# Phase B (open data) — Sepsis evaluation on PhysioNet Challenge 2019

Pre-registered Dec 23, 2026, before modelling. Vidit directed using public
data instead of credentialed MIMIC-IV (no time for credentialing).

## Data provenance and license

- Reyna M, Josef C, Jeter R, Shashikumar S, Moody B, Westover MB, Sharma A,
  Nemati S, Clifford GD. Early Prediction of Sepsis from Clinical Data: The
  PhysioNet/Computing in Cardiology Challenge 2019 (version 1.0.0).
  PhysioNet. doi:10.13026/v64v-d857. https://physionet.org/content/challenge-2019/1.0.0/
- ICU patients from two publicly released hospital systems (training set A:
  20,336 patients; set B: 20,000; a third system was the hidden test set).
  One pipe-delimited .psv per patient, hourly rows: 8 vitals, 26 labs,
  demographics, SepsisLabel.
- Sepsis defined by Sepsis-3 (≥2-point SOFA deterioration + suspicion of
  infection). SepsisLabel = 1 from 6 hours before onset (t_sepsis − 6).
- License: the dataset LICENSE.txt is the **ODC Open Database License
  (ODbL)** — verified Dec 23, 2026 from
  https://physionet.org/files/challenge-2019/1.0.0/LICENSE.txt
  (not CC BY 4.0 as initially assumed; open access, no credentialing).
- Downloaded from https://physionet.org/files/challenge-2019/1.0.0/training/
  (training_setA/, training_setB/) into data/ (not committed anywhere).
- **No clinical notes exist in this dataset.** The Phase A NLP/note agent
  cannot run here; this is a structured-data-only evaluation. The
  note-leakage question from Phase A remains untested on real data.

## Pre-registered method

- Unit: patient. Outcome: sepsis ever (any SepsisLabel = 1).
- Prediction window / leakage control: **amended Dec 23, 2026 before any
  modelling.** The originally registered matched-truncation scheme was
  abandoned after feature building showed control windows averaged 25h vs
  39h for cases (control records are shorter than drawn lengths), which
  would leak observation length into aggregate features. Primary design is
  now a fixed **24-hour landmark**: include patients with ≥24h of record
  and no SepsisLabel = 1 in the first 24h; features use hours 1–24 only;
  outcome is first SepsisLabel = 1 after hour 24 (sepsis onset >30h after
  ICU admission, preserving the 6h horizon) vs never. Early-onset cases
  and short records are excluded and counted. Every patient contributes an
  identical-length window, so length cannot leak.
- Features per vital/lab over the window: last, mean, min, max, slope
  (least-squares per hour, if ≥3 observations), observation count fraction
  (missingness). Demographics: Age, Gender, Unit1, Unit2, HospAdmTime.
  ICULOS/window length excluded as a feature (matching artifact).
- Rule scores from the last 6h of the window (worst value): SIRS (temp, HR,
  RR, WBC — all available), qSOFA approximation (RR, SBP; **GCS absent**,
  scored 0 — max 2), NEWS2 approximation (RR, SpO2 scale 1, SBP, pulse,
  temp; **consciousness absent** scored 0/alert; supplemental O2 proxied by
  FiO2 > 0.21 where recorded, else 0). Missing inputs score 0.
- Models (patient-level stratified 70/30 split, seed 42; test set touched
  once for the table):
  1. SIRS / qSOFA-approx / NEWS2-approx
  2. Logistic regression (all features, median impute + scale)
  3. Gradient boosting (HistGradientBoosting, all features)
  4. Agentic composite mirroring Phase A: vitals agent (GB on vitals),
     labs agent (GB on labs), context agent (logistic on demographics);
     designed weights 0.40/0.40/0.20; judge/agreement check shrinks fused
     probability toward 0.5 when max pairwise agent disagreement > 0.4
     (same form as Phase A).
  5. Ablations: no vitals agent, no labs agent, no context agent,
     no judge, equal fusion weights. Single-agent AUROCs reported too.
- Metrics: AUROC + AUPRC with patient-level bootstrap 95% CIs (1,000
  resamples, seed 42), ECE (10 bins), alert burden at 10%/20% alert rates
  (sensitivity, PPV), decision-curve net benefit at thresholds
  0.05–0.50. Prevalence stated for full cohort and test set.
- Reporting: honest nulls front and centre; no superiority claim beyond
  CIs; comparison table against Phase A synthetic results.

## Reproduce

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/download.py        # fetches .psv files into data/
.venv/bin/python src/run_all.py         # features, models, results, figures
.venv/bin/python -m pytest tests/ -q
```

## Limitations (stated up front)

Sepsis-3 label derived from SOFA + suspicion (treatment-defined component);
two centres only; hourly aggregation; no notes, medications, or GCS;
landmark design excludes early-onset sepsis (onset ≤30h) and short stays,
so results apply to patients still in ICU at 24h without sepsis by then;
outcome ascertainment ends at record end (discharge/death censoring not
modelled); this measures 24h-landmark discrimination, not admission-time
or continuous hourly prediction (the Challenge utility task).
