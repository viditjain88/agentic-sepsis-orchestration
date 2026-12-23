"""Synthetic cohort generator for Phase A strengthening experiments.

NEW cohort, written from scratch Dec 18, 2026. It does NOT reproduce the
manuscript cohort or its metrics (AUROC 0.989 etc.); it is a harder,
deliberately overlapping synthetic cohort for baseline/ablation/robustness
experiments, labelled as such everywhere.

Generative assumptions (explicit):
- 200 patients; encounters/patient ~ 1 + Poisson(2.15), capped at 6,
  giving ~629 encounters (exact count recorded in summary.json).
- Each patient has a latent frailty u ~ N(0, 0.6) shifting infection risk.
- Encounter state: no infection / infection without sepsis / sepsis
  (Sepsis-3 style: suspected infection + acute organ dysfunction).
  Base probabilities depend on frailty via softmax logits.
- Within-state latent severity s ~ N(mu_state, 1) drives vitals/labs, so
  distributions overlap substantially. 15% of encounters are "borderline":
  their severity is pulled 60% toward the neighbouring state's mean.
- Vitals/labs: Gaussian (lognormal for lactate/creatinine/bilirubin/WBC)
  with state-dependent means; correlations induced through shared s.
- Note-keyword counts: Poisson with state-dependent rates; keywords also
  occur in non-sepsis notes (documentation noise), and are sometimes
  absent in sepsis notes.
- Missingness: labs missing 20-45% (MAR: less missing when sicker, since
  sicker patients get more labs drawn); vitals missing ~3%.
- Age ~ N(62, 17) clipped 18-95; sex Bernoulli(0.48 female).
"""
import numpy as np
import pandas as pd

SEED = 42

NOTE_KEYWORDS = [
    "kw_fever", "kw_rigors", "kw_dyspnea", "kw_confusion",
    "kw_hypotension", "kw_antibiotic", "kw_culture", "kw_lactate_mention",
    "kw_tachycardia", "kw_oliguria",
]
# Poisson rates by state: [no infection, infection, sepsis]
NOTE_RATES = {
    "kw_fever": [0.20, 0.80, 0.95],
    "kw_rigors": [0.04, 0.30, 0.45],
    "kw_dyspnea": [0.30, 0.50, 0.75],
    "kw_confusion": [0.12, 0.25, 0.55],
    "kw_hypotension": [0.06, 0.15, 0.50],
    "kw_antibiotic": [0.30, 0.90, 1.00],
    "kw_culture": [0.15, 0.60, 0.75],
    "kw_lactate_mention": [0.08, 0.25, 0.60],
    "kw_tachycardia": [0.20, 0.40, 0.65],
    "kw_oliguria": [0.05, 0.12, 0.40],
}

STRUCTURED = [
    "age", "sex_female", "heart_rate", "resp_rate", "temp_c", "sbp",
    "spo2", "gcs", "on_oxygen", "wbc", "lactate", "creatinine",
    "bilirubin", "platelets",
]


def generate(seed: int = SEED, n_patients: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    enc_id = 0
    for pid in range(n_patients):
        frailty = rng.normal(0, 0.6)
        age = float(np.clip(rng.normal(62, 17), 18, 95))
        sex_f = int(rng.random() < 0.48)
        n_enc = int(min(6, 1 + rng.poisson(2.15)))
        for _ in range(n_enc):
            logits = np.array([0.55 - 0.5 * frailty, -0.15 + 0.3 * frailty,
                               -1.05 + 0.7 * frailty])
            p = np.exp(logits) / np.exp(logits).sum()
            state = int(rng.choice(3, p=p))  # 0 none, 1 infection, 2 sepsis
            mu = [-0.9, 0.0, 1.0][state]
            borderline = rng.random() < 0.15
            if borderline:
                neighbour = [-0.0, 0.5, 0.0][state] if state != 1 else rng.choice([-0.9, 1.0])
                mu = 0.4 * mu + 0.6 * neighbour
            s = rng.normal(mu, 0.85)  # latent severity

            def g(base, slope, sd, lo=None, hi=None):
                v = rng.normal(base + slope * s, sd)
                return float(np.clip(v, lo, hi)) if lo is not None else float(v)

            def ln(base, slope, sd):
                return float(np.exp(rng.normal(np.log(base) + slope * s, sd)))

            hr = g(82, 13, 13, 35, 180)
            rr = g(17, 3.2, 3.6, 6, 45)
            temp = g(36.9, 0.45, 0.55, 34.0, 41.5)
            sbp = g(126, -13, 19, 55, 230)
            spo2 = g(97, -1.8, 2.2, 70, 100)
            gcs = int(np.clip(round(g(15, -0.85, 1.15)), 3, 15))
            on_o2 = int(rng.random() < 1 / (1 + np.exp(-(-2.2 + 0.9 * s))))
            wbc = ln(7.5, 0.38, 0.42)
            lactate = ln(1.15, 0.50, 0.48)
            creat = ln(0.95, 0.26, 0.38)
            bili = ln(0.65, 0.22, 0.45)
            platelets = g(255, -38, 78, 15, 700)

            row = dict(
                encounter_id=enc_id, patient_id=pid, state=state,
                sepsis=int(state == 2), infection=int(state >= 1),
                borderline=int(borderline), age=age, sex_female=sex_f,
                heart_rate=hr, resp_rate=rr, temp_c=temp, sbp=sbp,
                spo2=spo2, gcs=gcs, on_oxygen=on_o2, wbc=wbc,
                lactate=lactate, creatinine=creat, bilirubin=bili,
                platelets=platelets,
            )
            for kw, rates in NOTE_RATES.items():
                row[kw] = int(rng.poisson(rates[state]))
            # Missingness: labs MAR (sicker -> more measured); vitals ~3%
            lab_miss = {"wbc": 0.18, "lactate": 0.42, "creatinine": 0.22,
                        "bilirubin": 0.45, "platelets": 0.20}
            for col, base in lab_miss.items():
                pm = float(np.clip(base - 0.10 * s, 0.03, 0.80))
                if rng.random() < pm:
                    row[col] = np.nan
            for col in ["heart_rate", "resp_rate", "temp_c", "sbp", "spo2"]:
                if rng.random() < 0.03:
                    row[col] = np.nan
            rows.append(row)
            enc_id += 1
    return pd.DataFrame(rows)
