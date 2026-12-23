"""Build patient-level feature table: 24h landmark design (see README).

Include: record >=24h, no SepsisLabel=1 in first 24h.
Features: hours 1-24. Outcome: any SepsisLabel=1 after hour 24.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from features import patient_features

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
CACHE = os.path.join(DATA, "features.pkl")
LANDMARK = 24


def process(job):
    s, name = job
    df = pd.read_csv(os.path.join(DATA, s, name), sep="|")
    if len(df) < LANDMARK:
        return ("short_record", None)
    if (df["SepsisLabel"].iloc[:LANDMARK] == 1).any():
        return ("early_onset", None)
    y = int((df["SepsisLabel"].iloc[LANDMARK:] == 1).any())
    arr = df.iloc[:LANDMARK].to_numpy(dtype=float)
    feats = patient_features(arr, list(df.columns))
    feats.update({"set": s, "patient": name, "y": y, "window_h": LANDMARK})
    return ("included", feats)


def build():
    jobs = []
    for s in ("training_setA", "training_setB"):
        for name in sorted(os.listdir(os.path.join(DATA, s))):
            if name.endswith(".psv"):
                jobs.append((s, name))
    rows, counts = [], {"short_record": 0, "early_onset": 0, "included": 0}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for status, feats in ex.map(process, jobs, chunksize=128):
            counts[status] += 1
            if feats is not None:
                rows.append(feats)
    return pd.DataFrame(rows), counts


if __name__ == "__main__":
    df, counts = build()
    df.to_pickle(CACHE)
    print(counts)
    print(f"patients={len(df)} sepsis={int(df.y.sum())} "
          f"prevalence={df.y.mean():.4f}")
    print(df.groupby("set").y.agg(["count", "sum", "mean"]))
