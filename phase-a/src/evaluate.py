"""Evaluation: discrimination with bootstrap CIs, calibration, alert
burden at fixed alert rates, decision-curve net benefit, robustness."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 42


def ece(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1]) if i else (p >= 0) & (p <= edges[1])
        if m.sum():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def calibration_curve(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1]) if i else (p >= 0) & (p <= edges[1])
        if m.sum() >= 5:
            rows.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return rows


def bootstrap_ci(y, p, metric, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(metric(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def alert_metrics(y, p, rates=(0.10, 0.20, 0.30)):
    y, p = np.asarray(y), np.asarray(p)
    out = {}
    order = np.argsort(-p)
    for r in rates:
        k = max(1, int(round(r * len(y))))
        flagged = np.zeros(len(y), bool)
        flagged[order[:k]] = True
        tp = int((flagged & (y == 1)).sum())
        out[f"alert_{int(r*100)}pct"] = {
            "alerts_per_100": float(100 * flagged.mean()),
            "sensitivity": float(tp / max(1, (y == 1).sum())),
            "ppv": float(tp / k),
        }
    return out


def net_benefit(y, p, thresholds=np.arange(0.05, 0.55, 0.05)):
    y, p = np.asarray(y, float), np.asarray(p, float)
    n, prev = len(y), y.mean()
    rows = []
    for t in thresholds:
        flagged = p >= t
        tp = (flagged & (y == 1)).sum() / n
        fp = (flagged & (y == 0)).sum() / n
        nb = tp - fp * t / (1 - t)
        nb_all = prev - (1 - prev) * t / (1 - t)
        rows.append((float(t), float(nb), float(nb_all), 0.0))
    return rows


def full_eval(y, p, is_prob=True):
    y, p = np.asarray(y), np.asarray(p, float)
    auroc = float(roc_auc_score(y, p))
    auprc = float(average_precision_score(y, p))
    res = {
        "auroc": auroc,
        "auroc_ci": bootstrap_ci(y, p, roc_auc_score),
        "auprc": auprc,
        "auprc_ci": bootstrap_ci(y, p, average_precision_score),
    }
    if is_prob:
        res["ece"] = ece(y, p)
        res["brier"] = float(np.mean((p - y) ** 2))
        res["alerts"] = alert_metrics(y, p)
    return res
