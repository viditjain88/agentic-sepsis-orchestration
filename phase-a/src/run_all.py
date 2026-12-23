"""Phase A run: cohort -> patient-level split -> models -> evaluation,
ablation, robustness, figures, summary.json + CSVs. Seed fixed (42)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))
from cohort import NOTE_KEYWORDS, STRUCTURED, generate  # noqa: E402
from evaluate import calibration_curve, full_eval, net_benefit  # noqa: E402
from models import AgenticComposite, bundle_plan, make_gb, make_lr  # noqa: E402
from scores import news2_score, qsofa_score, sirs_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main():
    df = generate(SEED)
    df.to_csv(ROOT / "results" / "cohort.csv", index=False)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, df["sepsis"], df["patient_id"]))
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    ytr, yte = train["sepsis"].to_numpy(), test["sepsis"].to_numpy()
    assert not set(train.patient_id) & set(test.patient_id)

    preds, is_prob = {}, {}
    # Rule scores (not probabilities)
    for name, fn in [("SIRS", sirs_score), ("qSOFA", qsofa_score), ("NEWS2", news2_score)]:
        preds[name] = fn(test).astype(float); is_prob[name] = False
    # ML baselines
    lr = make_lr().fit(train[STRUCTURED], ytr)
    preds["Logistic regression (structured)"] = lr.predict_proba(test[STRUCTURED])[:, 1]
    gb = make_gb().fit(train[STRUCTURED], ytr)
    preds["Gradient boosting (structured)"] = gb.predict_proba(test[STRUCTURED])[:, 1]
    gb_all = make_gb().fit(train[STRUCTURED + NOTE_KEYWORDS], ytr)
    preds["Gradient boosting (structured+notes)"] = gb_all.predict_proba(
        test[STRUCTURED + NOTE_KEYWORDS])[:, 1]
    # Agentic composite + ablations
    comp = AgenticComposite().fit(train, ytr)
    preds["Agentic composite (full)"] = comp.predict_proba(test)
    ablations = {
        "Ablation: no NLP agent": AgenticComposite(use_nlp=False),
        "Ablation: no structured agent": AgenticComposite(use_structured=False),
        "Ablation: no judge/agreement": AgenticComposite(use_judge=False),
        "Ablation: equal fusion weights": AgenticComposite(w_structured=0.5),
    }
    for name, model in ablations.items():
        preds[name] = model.fit(train, ytr).predict_proba(test)
    for name in preds:
        is_prob.setdefault(name, True)

    results = {name: full_eval(yte, p, is_prob[name]) for name, p in preds.items()}

    # Bundle planning (action layer, not detection)
    alert, completeness = bundle_plan(test, preds["Agentic composite (full)"])
    bundle = {
        "threshold": 0.30,
        "alerted_encounters": int(alert.sum()),
        "alerts_per_100": float(100 * alert.mean()),
        "mean_bundle_completeness_alerted": float(completeness[alert].mean()) if alert.any() else None,
        "mean_bundle_completeness_not_alerted": float(completeness[~alert].mean()),
        "sepsis_rate_alerted": float(yte[alert].mean()) if alert.any() else None,
    }

    # Robustness on the full composite (refit-free: perturb test inputs)
    rng = np.random.default_rng(SEED)
    robust = {}
    base_auroc = results["Agentic composite (full)"]["auroc"]
    # 1) extra lab missingness +30pp
    t2 = test.copy()
    for col in ["wbc", "lactate", "creatinine", "bilirubin", "platelets"]:
        t2.loc[rng.random(len(t2)) < 0.30, col] = np.nan
    robust["extra_lab_missingness_30pct"] = float(
        roc_auc_score(yte, comp.predict_proba(t2)))
    # 2) vitals noise (+10% of SD)
    t3 = test.copy()
    for col, sd in [("heart_rate", 1.6), ("resp_rate", 0.45), ("temp_c", 0.07),
                    ("sbp", 2.4), ("spo2", 0.3)]:
        t3[col] = t3[col] + rng.normal(0, sd, len(t3))
    robust["vitals_noise"] = float(roc_auc_score(yte, comp.predict_proba(t3)))
    # 3) prevalence shift: downsample sepsis to ~10% prevalence
    pos = np.where(yte == 1)[0]; neg = np.where(yte == 0)[0]
    keep_pos = rng.choice(pos, size=max(5, int(0.10 / 0.90 * len(neg))), replace=False)
    idx = np.sort(np.concatenate([neg, keep_pos]))
    p_full = preds["Agentic composite (full)"]
    robust["prevalence_shift_10pct"] = {
        "prevalence": float(yte[idx].mean()),
        "auroc": float(roc_auc_score(yte[idx], p_full[idx])),
        "ppv_at_20pct_alert_rate": None,
    }
    order = idx[np.argsort(-p_full[idx])]
    k = int(round(0.20 * len(idx)))
    robust["prevalence_shift_10pct"]["ppv_at_20pct_alert_rate"] = float(
        yte[order[:k]].mean())
    robust["base_auroc"] = base_auroc

    summary = {
        "seed": SEED,
        "cohort": {
            "patients": int(df.patient_id.nunique()),
            "encounters": int(len(df)),
            "sepsis_encounters": int(df.sepsis.sum()),
            "sepsis_prevalence": float(df.sepsis.mean()),
            "borderline_encounters": int(df.borderline.sum()),
            "train_encounters": int(len(train)), "test_encounters": int(len(test)),
            "test_sepsis_prevalence": float(yte.mean()),
            "note": "NEW synthetic cohort for strengthening experiments; does not "
                    "reproduce manuscript cohort/metrics.",
        },
        "results": results,
        "bundle_planning": bundle,
        "robustness": robust,
    }
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))

    # CSVs
    rows = []
    for name, r in results.items():
        row = {"model": name, "auroc": r["auroc"],
               "auroc_lo": r["auroc_ci"][0], "auroc_hi": r["auroc_ci"][1],
               "auprc": r["auprc"], "auprc_lo": r["auprc_ci"][0],
               "auprc_hi": r["auprc_ci"][1],
               "ece": r.get("ece"), "brier": r.get("brier")}
        if "alerts" in r:
            for rate, m in r["alerts"].items():
                row[f"{rate}_sensitivity"] = m["sensitivity"]
                row[f"{rate}_ppv"] = m["ppv"]
                row[f"{rate}_alerts_per_100"] = m["alerts_per_100"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "model_comparison.csv", index=False)

    cal_rows = []
    for name in ["Logistic regression (structured)",
                 "Gradient boosting (structured+notes)",
                 "Agentic composite (full)"]:
        for pred_mean, obs, n in calibration_curve(yte, preds[name]):
            cal_rows.append({"model": name, "predicted": pred_mean,
                             "observed": obs, "n": n})
    pd.DataFrame(cal_rows).to_csv(ROOT / "results" / "calibration.csv", index=False)

    dca = pd.DataFrame(net_benefit(yte, preds["Agentic composite (full)"]),
                       columns=["threshold", "net_benefit_model",
                                "net_benefit_treat_all", "net_benefit_treat_none"])
    dca.to_csv(ROOT / "results" / "decision_curve.csv", index=False)
    pd.DataFrame([{"scenario": k, "auroc": v if not isinstance(v, dict) else v["auroc"]}
                  for k, v in robust.items() if k != "base_auroc"]).to_csv(
        ROOT / "results" / "robustness.csv", index=False)

    # Figures
    fig, ax = plt.subplots(figsize=(6, 5))
    for name in ["SIRS", "qSOFA", "NEWS2", "Logistic regression (structured)",
                 "Gradient boosting (structured+notes)", "Agentic composite (full)"]:
        fpr, tpr, _ = roc_curve(yte, preds[name])
        ax.plot(fpr, tpr, label=f"{name} ({results[name]['auroc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(fontsize=7, loc="lower right"); ax.set_title("ROC — held-out patients")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / "figures" / f"roc.{ext}", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    cal = pd.DataFrame(cal_rows)
    for name, grp in cal.groupby("model"):
        ax.plot(grp.predicted, grp.observed, "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed sepsis rate")
    ax.legend(fontsize=7); ax.set_title("Calibration — held-out patients")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / "figures" / f"calibration.{ext}", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(dca.threshold, dca.net_benefit_model, label="Agentic composite")
    ax.plot(dca.threshold, dca.net_benefit_treat_all, label="Treat all")
    ax.axhline(0, color="k", lw=0.8, label="Treat none")
    ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
    ax.legend(fontsize=8); ax.set_title("Decision curve — held-out patients")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / "figures" / f"decision_curve.{ext}", dpi=200)
    plt.close(fig)

    names = [n for n in results if not n.startswith("Ablation")]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    aurocs = [results[n]["auroc"] for n in names]
    lo = [results[n]["auroc"] - results[n]["auroc_ci"][0] for n in names]
    hi = [results[n]["auroc_ci"][1] - results[n]["auroc"] for n in names]
    ax.barh(names, aurocs, xerr=[lo, hi], capsize=3)
    ax.set_xlim(0.4, 1.0); ax.set_xlabel("AUROC (95% bootstrap CI)")
    ax.set_title("Model comparison — held-out patients")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / "figures" / f"auroc_comparison.{ext}", dpi=200)
    plt.close(fig)

    print(json.dumps(summary["cohort"], indent=2))
    for name, r in results.items():
        print(f"{name:48s} AUROC {r['auroc']:.3f} "
              f"[{r['auroc_ci'][0]:.3f}-{r['auroc_ci'][1]:.3f}]  "
              f"AUPRC {r['auprc']:.3f}" +
              (f"  ECE {r['ece']:.3f}" if "ece" in r else ""))
    print("bundle:", bundle)
    print("robustness:", robust)


if __name__ == "__main__":
    main()
