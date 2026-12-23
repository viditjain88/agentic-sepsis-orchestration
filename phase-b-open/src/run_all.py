"""Train ladder + agentic composite, evaluate on held-out patients."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import AGG_SUFFIX, DEMO, LABS, VITALS

ROOT = os.path.join(os.path.dirname(__file__), "..")
SEED = 42
VITAL_F = [f"{c}_{s}" for c in VITALS for s in AGG_SUFFIX]
LAB_F = [f"{c}_{s}" for c in LABS for s in AGG_SUFFIX]
ALL_F = VITAL_F + LAB_F + DEMO


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, alpha=1.0,
                                            random_state=SEED))


def make_gb():
    return HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_depth=3,
        min_samples_leaf=40, random_state=SEED)


class Composite:
    """Vitals + labs + context agents, weighted fusion, judge shrinkage."""

    def __init__(self, agents=("vitals", "labs", "context"),
                 weights=(0.40, 0.40, 0.20), judge=True):
        self.agents, self.weights, self.judge = agents, weights, judge

    def fit(self, df, y):
        self.models = {}
        if "vitals" in self.agents:
            self.models["vitals"] = make_gb().fit(df[VITAL_F], y)
        if "labs" in self.agents:
            self.models["labs"] = make_gb().fit(df[LAB_F], y)
        if "context" in self.agents:
            self.models["context"] = make_lr().fit(df[DEMO], y)
        return self

    def agent_probs(self, df):
        cols = {"vitals": VITAL_F, "labs": LAB_F, "context": DEMO}
        return {a: m.predict_proba(df[cols[a]])[:, 1]
                for a, m in self.models.items()}

    def predict_proba(self, df):
        probs = self.agent_probs(df)
        order = ["vitals", "labs", "context"]
        w = np.array([self.weights[order.index(a)] for a in probs], float)
        w = w / w.sum()
        p = sum(wi * probs[a] for wi, a in zip(w, probs))
        if self.judge and len(probs) > 1:
            stacked = np.vstack(list(probs.values()))
            disagree = stacked.max(axis=0) - stacked.min(axis=0)
            shrink = np.clip((disagree - 0.4) / 0.6, 0, 1) * 0.35
            p = p * (1 - shrink) + 0.5 * shrink
        return np.clip(p, 1e-6, 1 - 1e-6)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1]) if i else \
            (p >= edges[i]) & (p <= edges[i + 1])
        if m.sum():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def boot_ci(y, p, fn, n=1000):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(y)):
            continue
        vals.append(fn(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def alert_burden(y, p, rate):
    k = max(1, int(round(rate * len(y))))
    top = np.argsort(-p)[:k]
    tp = y[top].sum()
    return {"alert_rate": rate, "sensitivity": float(tp / y.sum()),
            "ppv": float(tp / k)}


def net_benefit(y, p, thresholds):
    out = []
    prev = y.mean()
    for t in thresholds:
        alert = p >= t
        tp = ((alert) & (y == 1)).mean()
        fp = ((alert) & (y == 0)).mean()
        nb = tp - fp * t / (1 - t)
        nb_all = prev - (1 - prev) * t / (1 - t)
        out.append({"threshold": t, "net_benefit": float(nb),
                    "treat_all": float(nb_all), "treat_none": 0.0})
    return out


def main():
    df = pd.read_pickle(os.path.join(ROOT, "data", "features.pkl"))
    train, test = train_test_split(df, test_size=0.30, random_state=SEED,
                                   stratify=df["y"])
    ytr, yte = train["y"].to_numpy(), test["y"].to_numpy()
    preds = {}
    for name in ("SIRS", "qSOFA_approx", "NEWS2_approx"):
        preds[name] = test[name].to_numpy(dtype=float)
    preds["Logistic regression (all)"] = make_lr().fit(
        train[ALL_F], ytr).predict_proba(test[ALL_F])[:, 1]
    preds["Gradient boosting (all)"] = make_gb().fit(
        train[ALL_F], ytr).predict_proba(test[ALL_F])[:, 1]
    comp = Composite().fit(train, ytr)
    for a, p in comp.agent_probs(test).items():
        preds[f"Agent alone: {a}"] = p
    preds["Agentic composite (full)"] = comp.predict_proba(test)
    variants = {
        "Ablation: no vitals agent": Composite(("labs", "context")),
        "Ablation: no labs agent": Composite(("vitals", "context")),
        "Ablation: no context agent": Composite(("vitals", "labs")),
        "Ablation: no judge/agreement": Composite(judge=False),
        "Ablation: equal fusion weights": Composite(
            weights=(1 / 3, 1 / 3, 1 / 3)),
    }
    for name, model in variants.items():
        preds[name] = model.fit(train, ytr).predict_proba(test)

    rows, summary = [], {}
    for name, p in preds.items():
        is_prob = name not in ("SIRS", "qSOFA_approx", "NEWS2_approx")
        row = {"model": name,
               "auroc": float(roc_auc_score(yte, p)),
               "auroc_ci": boot_ci(yte, p, roc_auc_score),
               "auprc": float(average_precision_score(yte, p)),
               "auprc_ci": boot_ci(yte, p, average_precision_score),
               "ece": ece(yte, p) if is_prob else None}
        rows.append(row)
        summary[name] = row
        print(f"{name:38s} AUROC {row['auroc']:.3f} "
              f"[{row['auroc_ci'][0]:.3f}-{row['auroc_ci'][1]:.3f}] "
              f"AUPRC {row['auprc']:.3f} ECE {row['ece']}")

    comp_p = preds["Agentic composite (full)"]
    gb_p = preds["Gradient boosting (all)"]
    extra = {
        "n_patients": int(len(df)), "n_sepsis": int(df.y.sum()),
        "prevalence": float(df.y.mean()),
        "n_train": int(len(train)), "n_test": int(len(test)),
        "test_sepsis": int(yte.sum()), "test_prevalence": float(yte.mean()),
        "alert_burden_composite": [alert_burden(yte, comp_p, r)
                                   for r in (0.10, 0.20)],
        "alert_burden_gb": [alert_burden(yte, gb_p, r) for r in (0.10, 0.20)],
        "decision_curve_composite": net_benefit(
            yte, comp_p, [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]),
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    pd.DataFrame(rows).to_csv(
        os.path.join(ROOT, "results", "model_comparison.csv"), index=False)
    pd.DataFrame(extra["decision_curve_composite"]).to_csv(
        os.path.join(ROOT, "results", "decision_curve.csv"), index=False)
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
        json.dump({"cohort": extra, "models": summary}, f, indent=2)

    # Figures
    figdir = os.path.join(ROOT, "figures")
    os.makedirs(figdir, exist_ok=True)
    plt.figure(figsize=(6, 5))
    for name in ("NEWS2_approx", "Gradient boosting (all)",
                 "Agentic composite (full)"):
        fpr, tpr, _ = roc_curve(yte, preds[name])
        plt.plot(fpr, tpr, label=f"{name} ({summary[name]['auroc']:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.legend(loc="lower right"); plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(figdir, f"roc.{ext}"), dpi=200)
    plt.close()

    plt.figure(figsize=(6, 5))
    for name in ("Gradient boosting (all)", "Agentic composite (full)"):
        p = preds[name]
        bins = np.quantile(p, np.linspace(0, 1, 11))
        bins[0], bins[-1] = -1e-9, 1 + 1e-9
        xs, ys = [], []
        for i in range(10):
            m = (p > bins[i]) & (p <= bins[i + 1])
            if m.sum():
                xs.append(p[m].mean()); ys.append(yte[m].mean())
        plt.plot(xs, ys, "o-", label=name)
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed sepsis fraction")
    plt.legend(); plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(figdir, f"calibration.{ext}"), dpi=200)
    plt.close()

    names = [r["model"] for r in rows]
    plt.figure(figsize=(8, 5))
    ypos = np.arange(len(names))
    vals = [r["auroc"] for r in rows]
    err = [[v - r["auroc_ci"][0] for v, r in zip(vals, rows)],
           [r["auroc_ci"][1] - v for v, r in zip(vals, rows)]]
    plt.barh(ypos, vals, xerr=err, capsize=3)
    plt.yticks(ypos, names, fontsize=8)
    plt.xlabel("AUROC (held-out patients, 95% bootstrap CI)")
    plt.xlim(0.4, 1.0); plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(figdir, f"auroc_comparison.{ext}"), dpi=200)
    plt.close()
    print(json.dumps(extra, indent=2))


if __name__ == "__main__":
    main()
