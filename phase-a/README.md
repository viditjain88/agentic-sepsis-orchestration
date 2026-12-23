# Phase A — Sepsis Manuscript Strengthening Experiments

Built from scratch Dec 18, 2026, after IJMI rejection and JBI desk
rejection (JBI-26-4878, scope: novelty beyond SoA + sound evaluation +
clinical applicability).

**This is a NEW synthetic cohort and a functional reimplementation.**
It does not reproduce the manuscript cohort or its metrics
(AUROC 0.989 / AUPRC 0.977 / ECE 0.053), and no code from the public
GitHub PoC repo was run or imported. The agentic composite mimics the
manuscript architecture functionally (structured agent + note-NLP agent +
judge/agreement check + bundle-planning rule) with no LLM API calls.

## Reproduce

```bash
cd ~/workspace/sepsis-strengthening/phase-a
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q     # scoring-function tests
.venv/bin/python src/run_all.py          # cohort, models, evaluation, figures
```

Seed is fixed (42) throughout: cohort generation, patient-level split,
model training, bootstrap CIs (1,000 resamples).

## Layout

- `src/cohort.py` — synthetic cohort generator; generative assumptions
  documented in the module docstring (200 patients, ~615 encounters,
  overlapping state distributions, 15% borderline encounters, MAR lab
  missingness, note-keyword Poisson counts with documentation noise).
- `src/scores.py` — SIRS, qSOFA, NEWS2 from published criteria.
- `src/models.py` — logistic regression, gradient boosting
  (HistGradientBoosting), agentic-style composite with ablation flags,
  Hour-1 Bundle planning rule.
- `src/evaluate.py` — AUROC/AUPRC + bootstrap CIs, ECE/Brier, calibration
  curve data, sensitivity/PPV at fixed alert rates, decision-curve net
  benefit.
- `src/run_all.py` — end-to-end run; writes all outputs.
- `tests/test_scores.py` — NEWS2/qSOFA/SIRS unit tests (5 tests).
- `results/` — `summary.json`, `model_comparison.csv`, `calibration.csv`,
  `decision_curve.csv`, `robustness.csv`, `cohort.csv`.
- `figures/` — ROC, calibration, decision curve, AUROC comparison
  (PNG + PDF each).
- `REPORT.md` — findings, honest nulls, limitations.
