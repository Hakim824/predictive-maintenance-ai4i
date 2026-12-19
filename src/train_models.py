import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_PATH = Path("data/ai4i2020.csv")
FIG_DIR = Path("outputs/figures")
MODEL_DIR = Path("outputs/models")
OUT_DIR = Path("outputs")
for d in (FIG_DIR, MODEL_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temp_diff_K",
    "Power_W",
    "Wear_Torque_minNm",
]
CATEGORICAL_FEATURES = ["Type"]
LEAKAGE_AND_ID_COLS = ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Temp_diff_K"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    omega_rad_s = out["Rotational speed [rpm]"] * (2.0 * np.pi / 60.0)
    out["Power_W"] = out["Torque [Nm]"] * omega_rad_s
    out["Wear_Torque_minNm"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df = add_physics_features(df)

    y = df["Machine failure"].astype(int)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

    # Safety assertion: ensure zero leakage columns enter X
    for bad in LEAKAGE_AND_ID_COLS:
        assert bad not in X.columns, f"Leakage column detected: {bad}"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos

    print(f"Train shape: {X_train.shape} | Failures: {n_pos} ({y_train.mean()*100:.2f}%)")
    print(f"Test shape : {X_test.shape} | Failures: {int(y_test.sum())} ({y_test.mean()*100:.2f}%)")
    print(f"XGBoost scale_pos_weight: {scale_pos_weight:.2f}\n")

    models = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_depth=6,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    fitted_pipelines = {}
    pred_df = pd.DataFrame({"y_true": y_test.values}, index=X_test.index)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = ["#718096", "#2b6cb0", "#38a169", "#c53030"]

    for (name, estimator), color in zip(models.items(), colors):
        pipe = Pipeline([
            ("prep", build_preprocessor()),
            ("model", estimator),
        ])

        cv_pr = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)
        pred_df[f"prob_{name}"] = y_prob

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        fpr = fp / (fp + tn)
        pr_auc = average_precision_score(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)

        results.append({
            "Model": name,
            "CV_PR_AUC_Mean": cv_pr.mean(),
            "CV_PR_AUC_Std": cv_pr.std(),
            "Test_PR_AUC": pr_auc,
            "Test_ROC_AUC": roc_auc,
            "Recall@0.5": recall_score(y_test, y_pred),
            "Precision@0.5": precision_score(y_test, y_pred, zero_division=0),
            "F1@0.5": f1_score(y_test, y_pred, zero_division=0),
            "FPR@0.5": fpr,
            "Accuracy@0.5": accuracy_score(y_test, y_pred),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
        })

        prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)
        axes[0].plot(rec_c, prec_c, label=f"{name} (PR-AUC={pr_auc:.3f})", linewidth=2, color=color)

        fpr_c, tpr_c, _ = roc_curve(y_test, y_prob)
        axes[1].plot(fpr_c, tpr_c, label=f"{name} (ROC-AUC={roc_auc:.3f})", linewidth=2, color=color)

    axes[0].axhline(y_test.mean(), linestyle="--", color="black", alpha=0.5, label=f"Baseline ({y_test.mean():.3f})")
    axes[0].set_title("Precision-Recall Curves (Test Set)", fontweight="bold")
    axes[0].set_xlabel("Recall (Failure Detection Rate)")
    axes[0].set_ylabel("Precision (Alarm Reliability)")
    axes[0].legend(loc="lower left", fontsize=9)

    axes[1].plot([0, 1], [0, 1], linestyle="--", color="black", alpha=0.5, label="Random (0.500)")
    axes[1].set_title("ROC Curves (Test Set)", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate (False Alarm Rate)")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="lower right", fontsize=9)

    fig.suptitle("Model Comparison on Unseen Hold-Out Test Set (n=2,000)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_model_comparison_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    res_df = pd.DataFrame(results).sort_values("Test_PR_AUC", ascending=False).reset_index(drop=True)
    res_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    pred_df.to_csv(MODEL_DIR / "test_predictions.csv", index=True)

    best_name = str(res_df.loc[0, "Model"])
    best_pipe = fitted_pipelines[best_name]
    joblib.dump(best_pipe, MODEL_DIR / "best_model.joblib")

    metadata = {
        "best_model": best_name,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_indices": [int(i) for i in X_test.index.tolist()],
        "best_test_pr_auc": float(res_df.loc[0, "Test_PR_AUC"]),
        "best_test_roc_auc": float(res_df.loc[0, "Test_ROC_AUC"]),
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== MODEL COMPARISON (SORTED BY TEST PR-AUC) ===")
    display_cols = [
        "Model", "CV_PR_AUC_Mean", "Test_PR_AUC", "Test_ROC_AUC",
        "Recall@0.5", "Precision@0.5", "F1@0.5", "FPR@0.5", "Accuracy@0.5"
    ]
    print(res_df[display_cols].round(4).to_string(index=False))
    print(f"\nChampion model saved: {best_name} -> outputs/models/best_model.joblib")
    print("Confusion counts (top model): TP={TP}, FP={FP}, FN={FN}, TN={TN}".format(**res_df.loc[0].to_dict()))
    print("Saved outputs/model_comparison.csv and outputs/figures/05_model_comparison_curves.png")


if __name__ == "__main__":
    main()
