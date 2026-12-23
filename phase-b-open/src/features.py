"""Rule scores (SIRS, qSOFA-approx, NEWS2-approx) + feature extraction.

GCS/consciousness absent in Challenge 2019 data: qSOFA max 2, NEWS2
consciousness scored 0 (alert). Supplemental O2 proxied by FiO2 > 0.21.
Missing inputs score 0 points (Phase A convention).
"""
import numpy as np

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
        "Alkalinephos", "Calcium", "Chloride", "Creatinine",
        "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
        "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT",
        "WBC", "Fibrinogen", "Platelets"]
DEMO = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]


def _worst(vals, mode):
    v = vals[~np.isnan(vals)]
    if len(v) == 0:
        return np.nan
    return v.max() if mode == "max" else v.min()


def sirs(temp, hr, resp, wbc):
    s = 0
    if not np.isnan(temp) and (temp > 38.0 or temp < 36.0):
        s += 1
    if not np.isnan(hr) and hr > 90:
        s += 1
    if not np.isnan(resp) and resp > 20:
        s += 1
    if not np.isnan(wbc) and (wbc > 12.0 or wbc < 4.0):
        s += 1
    return float(s)


def qsofa_approx(resp, sbp):
    s = 0
    if not np.isnan(resp) and resp >= 22:
        s += 1
    if not np.isnan(sbp) and sbp <= 100:
        s += 1
    return float(s)  # GCS component absent; max 2 of 3


def _band(x, cuts):
    if np.isnan(x):
        return 0
    for bound, score in cuts:
        if x <= bound:
            return score
    return cuts[-1][1]


def news2_approx(resp, spo2, on_o2, sbp, hr, temp):
    s = _band(resp, [(8, 3), (11, 1), (20, 0), (24, 2), (np.inf, 3)])
    s += _band(spo2, [(91, 3), (93, 2), (95, 1), (np.inf, 0)])
    s += 2 if on_o2 else 0
    s += _band(sbp, [(90, 3), (100, 2), (110, 1), (219, 0), (np.inf, 3)])
    s += _band(hr, [(40, 3), (50, 1), (90, 0), (110, 1), (130, 2), (np.inf, 3)])
    s += _band(temp, [(35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1), (np.inf, 2)])
    return float(s)  # consciousness absent, scored 0


def aggregate(vals):
    """last, mean, min, max, slope/hr, observed fraction for one series."""
    n = len(vals)
    obs = ~np.isnan(vals)
    k = int(obs.sum())
    if k == 0:
        return [np.nan] * 5 + [0.0]
    v = vals[obs]
    t = np.flatnonzero(obs).astype(float)
    slope = np.nan
    if k >= 3 and t.std() > 0:
        slope = float(np.polyfit(t, v, 1)[0])
    return [float(v[-1]), float(v.mean()), float(v.min()), float(v.max()),
            slope, k / n]


AGG_SUFFIX = ["last", "mean", "min", "max", "slope", "obsfrac"]


def patient_features(arr, cols):
    """arr: (hours, ncols) float array for the truncated window."""
    idx = {c: i for i, c in enumerate(cols)}
    feats = {}
    for group in (VITALS, LABS):
        for c in group:
            for suf, val in zip(AGG_SUFFIX, aggregate(arr[:, idx[c]])):
                feats[f"{c}_{suf}"] = val
    for c in DEMO:
        v = arr[:, idx[c]]
        v = v[~np.isnan(v)]
        feats[c] = float(v[0]) if len(v) else np.nan
    # Rule scores from worst values in last 6h of window
    tail = arr[-6:]
    def col(c):
        return tail[:, idx[c]]
    temp = _worst(col("Temp"), "max")
    temp_lo = _worst(col("Temp"), "min")
    temp_sirs = temp if (not np.isnan(temp) and temp > 38) else temp_lo
    feats["SIRS"] = sirs(temp_sirs, _worst(col("HR"), "max"),
                         _worst(col("Resp"), "max"),
                         _worst(col("WBC"), "max") if not (
                             not np.isnan(_worst(col("WBC"), "min"))
                             and _worst(col("WBC"), "min") < 4)
                         else _worst(col("WBC"), "min"))
    feats["qSOFA_approx"] = qsofa_approx(_worst(col("Resp"), "max"),
                                         _worst(col("SBP"), "min"))
    fio2 = _worst(col("FiO2"), "max")
    on_o2 = bool(not np.isnan(fio2) and fio2 > 0.21)
    feats["NEWS2_approx"] = news2_approx(
        _worst(col("Resp"), "max"), _worst(col("O2Sat"), "min"), on_o2,
        _worst(col("SBP"), "min"), _worst(col("HR"), "max"),
        _worst(col("Temp"), "max"))
    return feats
