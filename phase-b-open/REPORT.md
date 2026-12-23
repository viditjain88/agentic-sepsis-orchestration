# Phase B (open data) Report — Real-data sepsis evaluation

Dec 23, 2026. PhysioNet/Computing in Cardiology Challenge 2019 training
sets A+B (40,336 patients; Reyna et al. 2019, doi:10.13026/v64v-d857,
ODbL license, open access — no credentialing). **24-hour landmark design**
(amended before modelling, see README): patients with ≥24h record and no
sepsis label in hours 1–24; features from hours 1–24 only; outcome =
sepsis label after hour 24 (onset >30h). Excluded: 9,675 short records,
281 early-onset among the rest. **Analysed: 30,380 patients, 1,563 sepsis
(5.1%)** — set A 15,645 (6.1%), set B 14,735 (4.2%). Patient-level
stratified 70/30 split, seed 42; test 9,114 patients, 469 sepsis (5.1%).
**No clinical notes exist in this dataset — the NLP/note agent could not
run; structured agents only.** Full numbers: `results/summary.json`,
`results/model_comparison.csv`.

## Headline results (held-out patients)

| Model | AUROC [95% CI] | AUPRC | ECE |
|---|---|---|---|
| SIRS | 0.563 [0.536–0.587] | 0.064 | — |
| qSOFA approx (no GCS, max 2) | 0.523 [0.497–0.549] | 0.054 | — |
| NEWS2 approx (no consciousness) | 0.609 [0.581–0.636] | 0.075 | — |
| Logistic regression (all features) | 0.751 [0.728–0.773] | 0.156 | 0.009 |
| **Gradient boosting (all features)** | **0.781 [0.760–0.802]** | **0.171** | **0.006** |
| Agent alone: vitals | 0.691 [0.665–0.716] | 0.121 | 0.002 |
| Agent alone: labs | 0.748 [0.726–0.769] | 0.150 | 0.005 |
| Agent alone: context/demographics | 0.530 [0.502–0.557] | 0.063 | 0.001 |
| Agentic composite (full) | 0.764 [0.741–0.786] | 0.160 | 0.010 |
| Ablation: no vitals agent | 0.748 | 0.150 | 0.009 |
| Ablation: no labs agent | 0.695 | 0.122 | 0.003 |
| Ablation: no context agent | 0.763 | 0.160 | 0.009 |
| Ablation: no judge/agreement | 0.764 | 0.161 | 0.010 |
| Ablation: equal fusion weights | 0.763 | 0.160 | 0.009 |

Alert burden: composite at 10% alert rate — sensitivity 0.36, PPV 0.18;
at 20% — sensitivity 0.57, PPV 0.15. Gradient boosting slightly better
(10%: 0.38/0.20; 20%: 0.57/0.15). Decision curve: composite net benefit
positive but small, beating treat-all/treat-none only at thresholds
0.05–0.30 (0.021 at 0.05, 0.008 at 0.10, ~0 at 0.30; no alerts above
~0.35 predicted probability).

## Honest nulls and negatives (front and centre)

- **The agentic composite does NOT beat a single gradient-boosting model
  on real data** (0.764 vs 0.781; AUPRC 0.160 vs 0.171; ECE worse, 0.010
  vs 0.006). CIs overlap, so this is "no benefit shown", not proof of
  inferiority — but there is no detection-accuracy case for the composite
  here. Splitting features across agents and fusing loses cross-feature
  interactions the single model uses.
- **The judge/agreement check adds exactly nothing again** (0.7638 with,
  0.7638 without) — replicating the Phase A null on real data. Drop it
  from any novelty claim or redesign it.
- **The context/demographics agent is dead weight** (alone 0.530; removing
  it: 0.764 → 0.763). Equal vs designed fusion weights: identical (0.763
  vs 0.764) — on real data the Phase A weight sensitivity does not recur,
  because the weak agent is weak either way.
- What carries signal: labs (removing labs agent: 0.764 → 0.695), then
  vitals (removing: → 0.748). Rule scores are weak at a 24h landmark for
  onset >30h (NEWS2-approx 0.609) — expected: they were designed for
  concurrent deterioration, not next-day onset, and GCS/consciousness are
  missing.
- PPV is low in absolute terms (0.15–0.18 at 10–20% alert rates) because
  prevalence is 5.1%. Any alerting claim must carry this arithmetic.

## Vs Phase A synthetic (not like-for-like, stated plainly)

Phase A: 200 synthetic patients, 14.5% prevalence, composite 0.886,
NEWS2 0.752, GB(structured+notes) 0.882, judge null, NLP-only > full.
Real data: 30,380 patients, 5.1%, composite 0.764, NEWS2-approx 0.609,
GB(all structured) 0.781, judge null replicated. The ~0.12 AUROC drop is
the expected synthetic-to-real gap Phase A predicted. The one Phase A
finding that replicates exactly is the judge null. The note-agent finding
cannot be tested here (no notes).

## Limitations

Landmark cohort excludes early-onset sepsis (onset ≤30h — a large share
of all sepsis in this dataset: of 2,932 sepsis patients in A+B, only
1,563 are in the analysed cohort) and short stays; results apply to
patients still in ICU at 24h. Outcome ascertainment ends at record end
(discharge/death censoring unmodelled). Sepsis-3 label has a
treatment-defined component (suspicion = cultures/antibiotics). Two
centres, pooled split (no centre-held-out validation — set A vs B
prevalence differs, 6.1% vs 4.2%; a train-A/test-B check is the obvious
next robustness step). Hourly aggregation; no medications, GCS, or notes.
Single split/seed. This is not the Challenge hourly utility task and
numbers are not comparable to Challenge leaderboard utility scores.

## What this changes

- **Manuscript v2:** it can now cite a real-data structured evaluation
  (30,380 patients) instead of synthetic-only — but the honest headline
  is that the composite does not outperform a single model, and the judge
  is null on both synthetic and real data. The contribution claim must
  stay on orchestration/evaluation protocol/bundle action layer, with
  these numbers in, not detection superiority. MIMIC-IV credentialing is
  no longer the only route to real data; whether v2 targets AI in
  Medicine/JAMIA with Challenge-2019 validation (plus notes work still
  synthetic-only) or still waits for MIMIC-IV is Vidit's call.
- **IEEE Software article:** stronger and more honest. The abstract's
  synthetic numbers (0.886/0.882) should be updated or supplemented with
  the real-data replication: judge null replicated, composite ≤ single
  model, labs carry, context agent useless, PPV arithmetic at 5%
  prevalence. That is exactly the practitioner-lessons story, now on
  30k real patients. Do not send the current EIC draft unchanged.
- **GitHub repo:** still not updated; nothing pushed. When Vidit approves,
  this phase-b-open code/results are the reproducible real-data artefact
  to publish (data itself not redistributed; download script included).
