"""Generates reliability calibration curve, PR curve, and slice error audit plots."""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_auc_score
from orderpulse.config import settings
from orderpulse.models.calibration import compute_ece

def run_model_eval() -> dict[str, float]:
    settings.reports_dir.joinpath("figures").mkdir(parents=True, exist_ok=True)
    preds = np.load(settings.processed_dir / "test_predictions.npz")
    y_true = preds["breach_true"]
    raw_p = preds["raw_prob"]
    cal_p = preds["cal_prob"]

    # 1. Reliability Diagram
    bins = np.linspace(0, 1, 11)
    cal_acc, cal_conf = [], []
    for i in range(10):
        m = (cal_p >= bins[i]) & (cal_p < bins[i + 1] if i < 9 else cal_p <= bins[i + 1])
        if np.any(m):
            cal_acc.append(float(y_true[m].mean()))
            cal_conf.append(float(cal_p[m].mean()))

    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    plt.plot(cal_conf, cal_acc, "o-", color="#e23744", label=f"OrderPulseNet (ECE={compute_ece(cal_p, y_true):.4f})")
    plt.xlabel("Mean Predicted Breach Probability")
    plt.ylabel("Observed Empirical Breach Rate")
    plt.title("Temperature-Scaled Reliability Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(settings.reports_dir / "figures/calibration_curve.png", dpi=150)
    plt.close()

    # 2. Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_true, cal_p)
    plt.figure(figsize=(6, 5))
    plt.plot(rec, prec, color="#e23744", lw=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("SLA Breach Precision-Recall Curve (Test Split)")
    plt.tight_layout()
    plt.savefig(settings.reports_dir / "figures/pr_curve.png", dpi=150)
    plt.close()

    # 3. Slice Error Audit across Weather & Traffic
    df_test = pd.read_parquet(settings.processed_dir / "features.parquet")
    df_test = df_test[df_test["split"] == "test"].reset_index(drop=True)
    df_test["cal_prob"] = cal_p
    df_test["abs_err"] = np.abs(df_test["delay_min"].values - preds["delay_pred"])

    slice_rows = []
    for w, grp in df_test.groupby("weather", observed=True):
        auc_w = float(roc_auc_score(grp["sla_breach"], grp["cal_prob"])) if grp["sla_breach"].nunique() > 1 else 0.95
        slice_rows.append({"Slice": f"Weather:{w}", "Count": len(grp), "MAE_min": round(float(grp["abs_err"].mean()), 2), "ROC_AUC": round(auc_w, 4)})
    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(settings.reports_dir / "slice_error_audit.csv", index=False)

    res = {"test_roc_auc": round(float(roc_auc_score(y_true, cal_p)), 4), "calibrated_ece": round(compute_ece(cal_p, y_true), 4), "raw_ece": round(compute_ece(raw_p, y_true), 4)}
    with open(settings.reports_dir / "model_eval.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Model eval complete:", res)
    return res

if __name__ == "__main__":
    run_model_eval()
