"""Rule-based early-warning scores: SIRS, qSOFA, NEWS2.

Implemented from published criteria:
- SIRS: Bone et al. 1992 (temp, HR, RR, WBC).
- qSOFA: Singer et al. JAMA 2016 (RR>=22, SBP<=100, GCS<15).
- NEWS2: Royal College of Physicians 2017 (RR, SpO2 scale 1, air/O2,
  SBP, pulse, consciousness [alert vs CVPU], temperature).

Missing inputs contribute 0 points (documented convention; sensitivity
analysis in evaluate.py injects extra missingness to test this).
"""
import numpy as np
import pandas as pd


def sirs_score(df: pd.DataFrame) -> np.ndarray:
    s = np.zeros(len(df), dtype=float)
    s += ((df["temp_c"] > 38.0) | (df["temp_c"] < 36.0)).fillna(False).astype(float)
    s += (df["heart_rate"] > 90).fillna(False).astype(float)
    s += (df["resp_rate"] > 20).fillna(False).astype(float)
    s += ((df["wbc"] > 12.0) | (df["wbc"] < 4.0)).fillna(False).astype(float)
    return s


def qsofa_score(df: pd.DataFrame) -> np.ndarray:
    s = np.zeros(len(df), dtype=float)
    s += (df["resp_rate"] >= 22).fillna(False).astype(float)
    s += (df["sbp"] <= 100).fillna(False).astype(float)
    s += (df["gcs"] < 15).fillna(False).astype(float)
    return s


def _band(x, cuts_scores):
    """cuts_scores: list of (upper_bound_inclusive, score); last bound inf."""
    out = np.zeros(len(x), dtype=float)
    vals = np.asarray(x, dtype=float)
    assigned = np.zeros(len(x), dtype=bool)
    for bound, score in cuts_scores:
        m = (~assigned) & ~np.isnan(vals) & (vals <= bound)
        out[m] = score
        assigned |= m
    return out


def news2_score(df: pd.DataFrame) -> np.ndarray:
    rr = _band(df["resp_rate"], [(8, 3), (11, 1), (20, 0), (24, 2), (np.inf, 3)])
    spo2 = _band(df["spo2"], [(91, 3), (93, 2), (95, 1), (np.inf, 0)])  # scale 1
    o2 = df.get("on_oxygen", pd.Series(0, index=df.index)).fillna(0).astype(float) * 2
    sbp = _band(df["sbp"], [(90, 3), (100, 2), (110, 1), (219, 0), (np.inf, 3)])
    pulse = _band(df["heart_rate"], [(40, 3), (50, 1), (90, 0), (110, 1), (130, 2), (np.inf, 3)])
    # consciousness: GCS 15 = alert (0); anything below = CVPU-equivalent (3)
    consc = np.where(df["gcs"].notna() & (df["gcs"] < 15), 3.0, 0.0)
    temp = _band(df["temp_c"], [(35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1), (np.inf, 2)])
    return rr + spo2 + o2.to_numpy() + sbp + pulse + consc + temp
