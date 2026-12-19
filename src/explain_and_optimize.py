import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

DATA_PATH = Path("data/ai4i2020.csv")
FIG_DIR = Path("outputs/figures")
MODEL_DIR = Path("outputs/models")
OUT_DIR = Path("outputs")

sns.set_theme(style="whitegrid", context="notebook")

# Illustrative industrial cost assumptions (easily tunable)
COST_FP = 500      # Cost of unnecessary preventive inspection ($)
COST_FN = 10000    # Cost of unplanned machine failure & downtime ($)


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Temp_diff_K"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    omega_rad_s = out["Rotational speed [rpm]"] * (2.0 * np.pi / 60.0)
    out["Power_W"] = out["Torque [Nm]"] * omega_rad_s
    out["Wear_Torque_minNm"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


def get_clean_feature_names(prep) -> list[str]:
    names = []
    for raw in prep.get_feature_names_out():
        clean = raw.replace("num__", "").replace("cat__", "")
        names.append(clean)
    return names


def main() -> None:
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    best_name = meta["best_model"]
    pipe = joblib.load(MODEL_DIR / "best_model.joblib")
    pred_df = pd.read_csv(MODEL_DIR / "test_predictions.csv", index_col=0)

    y_true = pred_df["y_true"].values
    y_prob = pred_df[f"prob_{best_name}"].values

    # ---------- 1. Threshold Sweep & Cost Matrix ----------
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        fpr = fp / (fp + tn)
        total_cost = fp * COST_FP + fn * COST_FN
        rows.append({
            "Threshold": float(t),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
            "FPR": float(fpr),
            "Total_Cost_USD": int(total_cost),
        })

    opt_df = pd.DataFrame(rows)
    opt_df.to_csv(OUT_DIR / "threshold_optimization.csv", index=False)

    row_default = opt_df.loc[(opt_df["Threshold"] - 0.50).abs().idxmin()]
    row_best_f1 = opt_df.loc[opt_df["F1"].idxmax()]
    row_min_cost = opt_df.loc[opt_df["Total_Cost_USD"].idxmin()]

    savings = int(row_default["Total_Cost_USD"] - row_min_cost["Total_Cost_USD"])

    print(f"=== THRESHOLD OPTIMIZATION ({best_name}) ===")
    print(f"Cost assumptions: FP = ${COST_FP:,} | FN = ${COST_FN:,} (ratio {COST_FN // COST_FP}:1)\n")
    summary = pd.DataFrame([row_default, row_best_f1, row_min_cost]).copy()
    summary.insert(0, "Operating_Point", ["Default (0.50)", "Best F1", "Min Total Cost"])
    cols = ["Operating_Point", "Threshold", "Recall", "Precision", "F1", "FPR", "FP", "FN", "Total_Cost_USD"]
    print(summary[cols].round(4).to_string(index=False))
    print(f"\nEstimated test-set cost savings (Min Cost vs 0.50): ${savings:,}")

    # Save optimal threshold to metadata for the Streamlit app
    meta["cost_fp_usd"] = COST_FP
    meta["cost_fn_usd"] = COST_FN
    meta["optimal_threshold_cost"] = float(row_min_cost["Threshold"])
    meta["optimal_threshold_f1"] = float(row_best_f1["Threshold"])
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ---------- 2. Figure 6: Threshold Curves & Confusion Matrix ----------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(opt_df["Threshold"], opt_df["Recall"], label="Recall", linewidth=2, color="#c53030")
    axes[0].plot(opt_df["Threshold"], opt_df["Precision"], label="Precision", linewidth=2, color="#2b6cb0")
    axes[0].plot(opt_df["Threshold"], opt_df["F1"], label="F1-score", linewidth=2, color="#38a169")
    axes[0].axvline(row_min_cost["Threshold"], linestyle="--", color="black", alpha=0.7,
                    label=f"Cost-Opt ({row_min_cost['Threshold']:.2f})")
    axes[0].set_title("Metrics vs Decision Threshold", fontweight="bold")
    axes[0].set_xlabel("Failure Probability Threshold")
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8)

    axes[1].plot(opt_df["Threshold"], opt_df["Total_Cost_USD"] / 1000.0, linewidth=2.2, color="#dd6b20")
    axes[1].axvline(0.50, linestyle=":", color="#718096", label=f"Default 0.50 (${int(row_default['Total_Cost_USD']):,})")
    axes[1].scatter([row_min_cost["Threshold"]], [row_min_cost["Total_Cost_USD"] / 1000.0],
                    color="#c53030", s=70, zorder=5,
                    label=f"Optimal {row_min_cost['Threshold']:.2f} (${int(row_min_cost['Total_Cost_USD']):,})")
    axes[1].set_title("Expected Maintenance Cost vs Threshold", fontweight="bold")
    axes[1].set_xlabel("Failure Probability Threshold")
    axes[1].set_ylabel("Total Cost ($ Thousands)")
    axes[1].legend(fontsize=8)

    cm = np.array([
        [int(row_min_cost["TN"]), int(row_min_cost["FP"])],
        [int(row_min_cost["FN"]), int(row_min_cost["TP"])],
    ])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Pred Healthy", "Pred Failure"],
                yticklabels=["Actual Healthy", "Actual Failure"],
                annot_kws={"size": 12, "weight": "bold"}, ax=axes[2])
    axes[2].set_title(f"Confusion Matrix @ t={row_min_cost['Threshold']:.2f}", fontweight="bold")

    fig.suptitle(f"Threshold Optimization & False-Alarm Trade-Off ({best_name})", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_threshold_cost_and_cm.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---------- 3. SHAP Explainability ----------
    print("\nComputing SHAP values on test sample (this takes ~10-20 seconds)...")
    df = pd.read_csv(DATA_PATH)
    df = add_physics_features(df)
    feature_cols = meta["numeric_features"] + meta["categorical_features"]
    X_test = df.loc[meta["test_indices"], feature_cols].copy()

    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    feat_names = get_clean_feature_names(prep)
    X_test_t = pd.DataFrame(prep.transform(X_test), columns=feat_names)

    # Use a balanced representative slice (all failures + 400 healthy) for fast crisp beeswarm
    fail_mask = (y_true == 1)
    rng = np.random.default_rng(42)
    healthy_idx = np.where(~fail_mask)[0]
    sampled_healthy = rng.choice(healthy_idx, size=min(400, len(healthy_idx)), replace=False)
    sample_idx = np.concatenate([np.where(fail_mask)[0], sampled_healthy])
    X_shap = X_test_t.iloc[sample_idx].reset_index(drop=True)

    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_shap)
        if isinstance(sv, list):
            sv = sv[1]
        elif hasattr(sv, "ndim") and sv.ndim == 3:
            sv = sv[:, :, 1]
    except Exception as exc:
        print(f"TreeExplainer fallback ({type(exc).__name__}), using PermutationExplainer...")
        bg = X_test_t.sample(min(100, len(X_test_t)), random_state=42)
        explainer = shap.Explainer(lambda z: model.predict_proba(z)[:, 1], bg)
        sv = explainer(X_shap).values

    # Compute mean absolute SHAP importance
    mean_abs = np.abs(sv).mean(axis=0)
    imp_df = pd.DataFrame({"Feature": feat_names, "Mean_Abs_SHAP": mean_abs}).sort_values(
        "Mean_Abs_SHAP", ascending=False
    )
    print("\n=== TOP FEATURES BY MEAN |SHAP| ===")
    print(imp_df.round(4).to_string(index=False))

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_shap, show=False, max_display=11)
    plt.title(f"SHAP Global Feature Impact ({best_name})", fontsize=12, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()

    print("\nSaved outputs/threshold_optimization.csv, 06_threshold_cost_and_cm.png, and 07_shap_summary.png")


if __name__ == "__main__":
    main()
