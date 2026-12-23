"""Models: ML baselines + agentic-style functional composite.

The composite mimics the manuscript architecture functionally, with no LLM
calls: structured-vitals agent (gradient boosting), note-NLP keyword agent
(logistic regression on keyword counts), weighted fusion, a judge/agreement
check that shrinks the fused probability toward 0.5 when agents disagree
strongly, and a bundle-planning rule (Hour-1 Bundle completeness) that
affects the recommended action, not the detection probability.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cohort import NOTE_KEYWORDS, STRUCTURED

SEED = 42


def make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, alpha=1.0, random_state=SEED),
    )


def make_gb():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_depth=3,
        min_samples_leaf=15, random_state=SEED,
    )


class AgenticComposite:
    """Functional reimplementation; ablations via flags."""

    def __init__(self, use_structured=True, use_nlp=True, use_judge=True,
                 w_structured=0.65):
        self.use_structured = use_structured
        self.use_nlp = use_nlp
        self.use_judge = use_judge
        self.w = w_structured

    def fit(self, df, y):
        if self.use_structured:
            self.structured = make_gb().fit(df[STRUCTURED], y)
        if self.use_nlp:
            self.nlp = make_lr().fit(df[NOTE_KEYWORDS], y)
        return self

    def predict_proba(self, df):
        parts, weights = [], []
        p_s = p_n = None
        if self.use_structured:
            p_s = self.structured.predict_proba(df[STRUCTURED])[:, 1]
            parts.append(p_s); weights.append(self.w)
        if self.use_nlp:
            p_n = self.nlp.predict_proba(df[NOTE_KEYWORDS])[:, 1]
            parts.append(p_n); weights.append(1 - self.w)
        w = np.array(weights) / sum(weights)
        p = sum(wi * pi for wi, pi in zip(w, parts))
        if self.use_judge and p_s is not None and p_n is not None:
            disagree = np.abs(p_s - p_n)
            shrink = np.clip((disagree - 0.4) / 0.6, 0, 1) * 0.35
            p = p * (1 - shrink) + 0.5 * shrink
        return np.clip(p, 1e-6, 1 - 1e-6)


def bundle_plan(df: pd.DataFrame, p: np.ndarray, threshold: float = 0.30):
    """Hour-1 Bundle rule: for alerted encounters, which bundle elements
    are already evidenced in the record (lactate measured, cultures drawn,
    antibiotics started) vs still needed. Returns completeness fraction
    among alerted encounters and the alert mask."""
    alert = p >= threshold
    evidenced = pd.DataFrame({
        "lactate_measured": df["lactate"].notna().astype(float),
        "culture_drawn": (df["kw_culture"] > 0).astype(float),
        "antibiotic_started": (df["kw_antibiotic"] > 0).astype(float),
    })
    completeness = evidenced.mean(axis=1).to_numpy()
    return alert, completeness
