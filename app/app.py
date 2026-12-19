import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

DATA_PATH = Path("data/ai4i2020.csv")
MODEL_DIR = Path("outputs/models")
OUT_DIR = Path("outputs")
FIG_DIR = Path("outputs/figures")

st.set_page_config(
    page_title="Smart Manufacturing Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Temp_diff_K"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    omega_rad_s = out["Rotational speed [rpm]"] * (2.0 * np.pi / 60.0)
    out["Power_W"] = out["Torque [Nm]"] * omega_rad_s
    out["Wear_Torque_minNm"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


def assign_priority(prob: float, critical_thr: float, watch_thr: float) -> str:
    if prob >= critical_thr:
        return "Critical"
    if prob >= watch_thr:
        return "Watch"
    return "Healthy"


@st.cache_resource
def load_model_and_meta():
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    pipe = joblib.load(MODEL_DIR / "best_model.joblib")
    return pipe, meta


@st.cache_data
def load_fleet_data(test_indices: list[int]):
    df = pd.read_csv(DATA_PATH)
    df = add_physics_features(df)
    test_df = df.loc[test_indices].copy().reset_index(drop=True)
    comp_df = pd.read_csv(OUT_DIR / "model_comparison.csv")
    return test_df, comp_df


pipe, meta = load_model_and_meta()
best_name = meta["best_model"]
test_df, comp_df = load_fleet_data(meta["test_indices"])

feature_cols = meta["numeric_features"] + meta["categorical_features"]
test_df["Failure_Prob"] = pipe.predict_proba(test_df[feature_cols])[:, 1]

# ---------- Sidebar ----------
st.sidebar.title("Control Panel")
st.sidebar.caption(f"Champion Model: **{best_name}**")
st.sidebar.caption(f"Test PR-AUC: **{meta['best_test_pr_auc']:.4f}** | ROC-AUC: **{meta['best_test_roc_auc']:.4f}**")

default_thr = float(meta.get("optimal_threshold_cost", 0.15))
critical_thr = st.sidebar.slider(
    "Critical Alert Threshold",
    min_value=0.05,
    max_value=0.95,
    value=default_thr,
    step=0.01,
    help="Machines at or above this probability trigger immediate preventive maintenance.",
)
watch_thr = round(max(0.02, critical_thr * 0.45), 2)

st.sidebar.subheader("Cost Matrix (USD)")
cost_fp = st.sidebar.number_input("False Alarm Inspection ($)", min_value=50, max_value=50000, value=int(meta.get("cost_fp_usd", 500)), step=50)
cost_fn = st.sidebar.number_input("Unplanned Breakdown ($)", min_value=500, max_value=200000, value=int(meta.get("cost_fn_usd", 10000)), step=500)

selected_types = st.sidebar.multiselect("Filter Product Quality Type", ["L", "M", "H"], default=["L", "M", "H"])

# Apply filtering & priorities
view_df = test_df[test_df["Type"].isin(selected_types)].copy()
view_df["Priority"] = view_df["Failure_Prob"].apply(lambda p: assign_priority(p, critical_thr, watch_thr))
view_df["Predicted_Failure"] = (view_df["Failure_Prob"] >= critical_thr).astype(int)

# ---------- Header ----------
st.title("Smart Manufacturing Predictive Maintenance Dashboard")
st.markdown(
    "Leakage-free ML monitoring & reliability decision system built on the **AI4I 2020** dataset "
    "(note: dataset contains thermal, speed, torque, and tool-wear signals; no vibration sensor)."
)

# Compute live cost metrics on filtered test set
y_true = view_df["Machine failure"].values
y_pred = view_df["Predicted_Failure"].values
if len(view_df) > 0 and len(np.unique(y_true)) == 2:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = int(fp * cost_fp + fn * cost_fn)
    y_def = (view_df["Failure_Prob"].values >= 0.50).astype(int)
    _, fp_d, fn_d, _ = confusion_matrix(y_true, y_def, labels=[0, 1]).ravel()
    default_cost = int(fp_d * cost_fp + fn_d * cost_fn)
    savings = default_cost - total_cost
    recall_val = tp / max(1, (tp + fn))
else:
    tn = fp = fn = tp = total_cost = savings = 0
    recall_val = 0.0

tab1, tab2, tab3, tab4 = st.tabs([
    "Priority Queue",
    "Single Machine Diagnostics",
    "Model & Cost Analysis",
    "Figures & SHAP Gallery",
])

# ---------- Tab 1: Priority Queue ----------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Machines Monitored", f"{len(view_df):,}")
    c2.metric("Critical Alerts", f"{int((view_df['Priority'] == 'Critical').sum()):,}", delta=f"t >= {critical_thr:.2f}")
    c3.metric("Failure Recall", f"{recall_val*100:.1f}%", delta=f"{tp}/{tp+fn} caught")
    c4.metric("Est. Cost vs t=0.50", f"${total_cost:,}", delta=f"${savings:,} saved" if savings >= 0 else f"+${abs(savings):,} higher")

    st.subheader("Top Maintenance Priority Queue")
    display_cols = [
        "Product ID", "Type", "Priority", "Failure_Prob", "Machine failure",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
        "Temp_diff_K", "Power_W", "Wear_Torque_minNm",
    ]
    queue_df = view_df[display_cols].sort_values("Failure_Prob", ascending=False).reset_index(drop=True)
    queue_df["Failure_Prob"] = (queue_df["Failure_Prob"] * 100).round(2)
    queue_df = queue_df.rename(columns={"Failure_Prob": "Risk (%)", "Machine failure": "Actual Failure"})
    st.dataframe(queue_df.head(50), hide_index=True)

    st.download_button(
        label="Download Full Priority Queue (CSV)",
        data=queue_df.to_csv(index=False).encode("utf-8"),
        file_name="maintenance_priority_queue.csv",
        mime="text/csv",
    )

# ---------- Tab 2: Single Machine Diagnostics ----------
with tab2:
    st.subheader("Predict Failure Risk for One Machine")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        m_type = st.selectbox("Product Quality Type", ["L", "M", "H"], index=0)
        air_t = st.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1)
    with col_b:
        proc_t = st.slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1)
        rpm = st.slider("Rotational speed [rpm]", 1150, 2900, 1400, 5)
    with col_c:
        torque = st.slider("Torque [Nm]", 3.0, 80.0, 55.0, 0.5)
        wear = st.slider("Tool wear [min]", 0, 260, 190, 1)

    sample = pd.DataFrame([{
        "Type": m_type,
        "Air temperature [K]": air_t,
        "Process temperature [K]": proc_t,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }])
    sample = add_physics_features(sample)
    prob = float(pipe.predict_proba(sample[feature_cols])[0, 1])
    tier = assign_priority(prob, critical_thr, watch_thr)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Failure Probability", f"{prob*100:.2f}%")
    r2.metric("Priority Tier", tier)
    r3.metric("Power [W]", f"{float(sample['Power_W'].iloc[0]):,.0f}")
    r4.metric("Wear x Torque", f"{float(sample['Wear_Torque_minNm'].iloc[0]):,.0f}")

    if tier == "Critical":
        st.error(f"Immediate inspection recommended (risk {prob*100:.1f}% >= {critical_thr*100:.0f}% threshold).")
    elif tier == "Watch":
        st.warning(f"Schedule preventive check during next maintenance window (watch zone {watch_thr*100:.0f}%-{critical_thr*100:.0f}%).")
    else:
        st.success(f"Machine operating within healthy envelope (risk {prob*100:.1f}%).")

# ---------- Tab 3: Model & Cost Analysis ----------
with tab3:
    st.subheader("Model Benchmark Comparison (Unseen Test Set, n=2,000)")
    show_cols = [
        "Model", "CV_PR_AUC_Mean", "Test_PR_AUC", "Test_ROC_AUC",
        "Recall@0.5", "Precision@0.5", "F1@0.5", "FPR@0.5", "Accuracy@0.5",
    ]
    st.dataframe(comp_df[show_cols].round(4), hide_index=True)

    st.subheader(f"Confusion Counts at Current Threshold (t = {critical_thr:.2f})")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("True Positives (Caught)", f"{tp}")
    m2.metric("False Alarms (FP)", f"{fp}")
    m3.metric("Missed Failures (FN)", f"{fn}")
    m4.metric("True Negatives (Healthy)", f"{tn}")

# ---------- Tab 4: Figures & SHAP Gallery ----------
with tab4:
    st.subheader("Generated Engineering & Explainability Figures")
    gallery = [
        ("01_failure_overview.png", "Class Imbalance, Failure Modes & Product Quality Impact"),
        ("02_sensor_distributions.png", "Raw Sensor & Physics Feature Distributions"),
        ("03_physics_failure_boundaries.png", "Physics-Informed Operating Envelopes (HDF / PWF / OSF)"),
        ("04_correlation_heatmap.png", "Feature Correlation Matrix"),
        ("05_model_comparison_curves.png", "Precision-Recall & ROC Curves"),
        ("06_threshold_cost_and_cm.png", "Threshold Optimization, Cost Curve & Confusion Matrix"),
        ("07_shap_summary.png", "SHAP Global Feature Impact"),
    ]
    for fname, caption in gallery:
        fpath = FIG_DIR / fname
        if fpath.exists():
            st.image(str(fpath), caption=caption)
