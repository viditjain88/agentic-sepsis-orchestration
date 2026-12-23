# Phase A Report — What the strengthening experiments show

Dec 18, 2026. New synthetic cohort (200 patients, 615 encounters, 89 sepsis
encounters, 14.5% prevalence, 97 borderline), patient-level 70/30 split
(test: 191 encounters, 27 sepsis, 14.1% prevalence), seed 42.
**Not the manuscript cohort; does not reproduce manuscript metrics.**
Full numbers: `results/summary.json`, `results/model_comparison.csv`.

## Headline results (held-out patients)

| Model | AUROC [95% CI] | AUPRC | ECE |
|---|---|---|---|
| SIRS | 0.682 [0.579–0.778] | 0.229 | — |
| qSOFA | 0.704 [0.609–0.801] | 0.272 | — |
| NEWS2 | 0.752 [0.649–0.851] | 0.394 | — |
| Logistic regression (structured) | 0.860 [0.789–0.926] | 0.451 | 0.062 |
| Gradient boosting (structured) | 0.759 [0.655–0.856] | 0.340 | 0.118 |
| Gradient boosting (structured+notes) | 0.882 [0.808–0.951] | 0.587 | 0.083 |
| **Agentic composite (full)** | **0.886 [0.829–0.942]** | 0.553 | 0.058 |
| Ablation: no NLP agent | 0.759 | 0.340 | 0.118 |
| Ablation: no structured agent | 0.892 | 0.642 | 0.043 |
| Ablation: no judge/agreement | 0.885 | 0.539 | 0.059 |
| Ablation: equal fusion weights | 0.902 | 0.630 | 0.031 |

Alert burden (composite): at a 20% alert rate (~20 alerts/100 encounters),
sensitivity 0.70, PPV 0.50. At 10%: sensitivity 0.33, PPV 0.47.
Decision curve: composite net benefit exceeds treat-all/treat-none across
thresholds 0.05–0.50 (e.g. 0.076 at threshold 0.20 vs −0.073 treat-all).
Bundle planning (threshold 0.30): 15.2 alerts/100 encounters, sepsis rate
among alerted 0.59, mean Hour-1 Bundle completeness among alerted 0.53
vs 0.39 among non-alerted — i.e. roughly half the bundle is still
outstanding at alert time, which is the actionable gap.

Robustness (composite AUROC, base 0.886): +30pp lab missingness 0.904
(no degradation — the note agent carries), vitals noise 0.887,
prevalence shift to ~10% AUROC 0.867 with PPV at 20% alert rate falling
0.50 → 0.33.

## What improved / what the evidence supports

- The composite clearly beats rule scores (NEWS2 0.752) and structured-only
  gradient boosting (0.759), and is at least as good as a single gradient
  boosting model given all features (0.882), with better calibration
  (ECE 0.058 vs 0.083).
- Removing the NLP agent is the single biggest ablation drop
  (0.886 → 0.759): note-derived signal is doing most of the work.
- The evaluation protocol itself (baselines, ablation, calibration, alert
  burden, decision curve, robustness) is the part JBI's editorial asks
  for and the manuscript lacked.

## What did not improve — honest nulls

- **The judge/agreement check adds essentially nothing** (0.886 with,
  0.885 without; ECE 0.058 vs 0.059). As implemented it is not a
  contribution; it needs a different design or should be dropped from
  the novelty claim.
- **The structured agent does not help detection** in this cohort:
  NLP-only scores 0.892, above the full composite. The chosen 0.65
  structured fusion weight is worse than equal weights (0.902) — fusion
  weighting was asserted, not validated.
- Gradient boosting on structured features underperforms logistic
  regression (0.759 vs 0.860) at this sample size and calibrates poorly
  (ECE 0.118). Small-n structured modelling is fragile.
- All CIs are wide (27 test positives); composite vs GB(structured+notes)
  vs NLP-only differences are well within noise. No superiority claim
  over a strong single model is supported.

## Limitations

- Synthetic data with assumed generative parameters; note keywords
  (antibiotic, culture, lactate mention) partly encode clinician
  suspicion/treatment, a leakage risk that inflates NLP-agent performance
  — the same risk must be addressed explicitly in the manuscript.
- Single split, single seed for the headline table; encounter-level
  bootstrap CIs do not account for within-patient correlation.
- Keyword counts are a crude stand-in for MedCAT/NER extraction; no LLM
  components were exercised.
- No lead-time, fairness/subgroup, or workflow evaluation yet.
- Real-data validation (Phase B, MIMIC-IV) remains the decisive upgrade;
  expect substantial performance drop from synthetic numbers.

## Implication for the manuscript

Reframe the contribution away from detection accuracy and the judge, toward
(1) orchestration of heterogeneous signals with measured ablation,
(2) the bundle-planning/action layer and its completeness gap, and
(3) the evaluation protocol. Validate fusion weights, address note-leakage
head-on, and do not claim superiority over single-model baselines without
real-data evidence.
