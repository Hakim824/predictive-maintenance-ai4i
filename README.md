# Machine Learning-Based Predictive Maintenance for Smart Manufacturing Systems
**Live Interactive Dashboard:** [Launch Streamlit App](https://predictive-maintenance-ai4i-us8pittbwow9vi4heezbed.streamlit.app/)

End-to-end, **leakage-free** predictive maintenance and reliability decision system built on the **UCI AI4I 2020 Predictive Maintenance Dataset**. Designed to bridge **Industrial Engineering, Reliability Engineering, and Explainable AI (XAI)**—featuring physics-informed feature engineering, imbalance-aware model benchmarking, cost-sensitive threshold optimization, SHAP explainability, and an interactive **Streamlit** maintenance-priority dashboard.

## Key Highlights

- **Strict Leakage Prevention:** Drops IDs (`UDI`, `Product ID`) and all failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from binary training; all scaling and encoding run inside `scikit-learn` `Pipeline` objects.
- **Sensor Transparency:** The project brief mentions vibration, but **AI4I 2020 contains no vibration sensor**—only thermal (`Air/Process temp`), mechanical (`Rotational speed`, `Torque`), and `Tool wear` signals. Rotational speed and torque act as mechanical-load proxies.
- **Physics-Informed Features (SHAP Top-6 Validated):** Engineered `Temp_diff_K`, `Power_W`, and `Wear_Torque_minNm`—all three ranked inside the **Top 6 global drivers** of failure risk.
- **Cost-Sensitive Decision Making:** Tuning the decision threshold under an illustrative 20:1 cost ratio (`FP = $500` inspection vs. `FN = $10,000` breakdown) reduced expected test-set cost by **$25,500 (−22.0%)**.
- **Interactive Priority Queue:** Streamlit dashboard for fleet triage, single-machine what-if diagnostics, cost simulation, and CSV export.

## Dataset Overview (`data/ai4i2020.csv`)

- **Size:** 10,000 observations, 14 columns, 0 missing values
- **Class Imbalance:** 9,661 Healthy (96.61%) vs. **339 Failures (3.39%)**
- **Failure Modes:** `HDF` (115), `OSF` (98), `PWF` (95), `TWF` (46), `RNF` (19; **18 rows have `RNF=1` with `Machine failure=0`**)
- **Failure Rate by Product Quality (`Type`):** `L` = 3.92% (235/6,000) | `M` = 2.77% (83/2,997) | `H` = 2.09% (21/1,003)

[outputs/figures/01_failure_overview.png]

## Physics-Informed Feature Engineering

| Feature | Formula | Failure Mechanism | Mean Change on Failure |
| :--- | :--- | :--- | :--- |
| `Temp_diff_K` | $T_{\text{process}} - T_{\text{air}}$ | Heat Dissipation (`HDF`) | −6.16% |
| `Power_W` | $\tau \cdot (\text{RPM} \cdot 2\pi / 60)$ | Power Failure (`PWF`) | +16.63% |
| `Wear_Torque_minNm` | $\text{Tool wear} \times \tau$ | Overstrain (`OSF`) | **+70.58%** |

[outputs/figures/03_physics_failure_boundaries.png]

## Model Benchmark (Unseen Hold-Out Test Set, n = 2,000)

Stratified 80/20 split (8,000 train / 2,000 test, `random_state=42`) with 5-Fold Stratified Cross-Validation. Ranked by **PR-AUC** due to severe 3.39% class imbalance:

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Recall@0.5 | Precision@0.5 | F1@0.5 | FPR@0.5 | Accuracy@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | 0.8897 | **0.9018** | 0.9818 | 0.8382 | 0.8261 | 0.8321 | 0.0062 | 0.9885 |
| XGBoost | 0.8630 | 0.8930 | **0.9860** | 0.8235 | 0.8000 | 0.8116 | 0.0072 | 0.9870 |
| RandomForest | **0.8923** | 0.8798 | 0.9810 | 0.8235 | **0.9655** | **0.8889** | **0.0010** | **0.9930** |
| LogisticRegression | 0.4586 | 0.4297 | 0.9385 | **0.8824** | 0.1791 | 0.2978 | 0.1423 | 0.8585 |

[outputs/figures/05_model_comparison_curves.png]

## Cost-Sensitive Threshold Optimization (`HistGradientBoosting`)

Illustrative industrial cost matrix: **FP = $500** (preventive inspection) | **FN = $10,000** (unplanned breakdown).

| Operating Point | Threshold | Recall | Precision | F1 | FPR | FP | FN | Total Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default | 0.50 | 0.8382 | 0.8261 | 0.8321 | 0.0062 | 12 | 11 | $116,000 |
| Best F1 | 0.83 | 0.8382 | **1.0000** | **0.9120** | **0.0000** | 0 | 11 | $110,000 |
| **Min Total Cost** | **0.15** | **0.8971** | 0.5980 | 0.7176 | 0.0212 | 41 | **7** | **$90,500** |

[outputs/figures/06_threshold_cost_and_cm.png]

## Explainability (SHAP Global Feature Impact)

Top 6 features by mean $|\text{SHAP}|$: `Rotational speed [rpm]` (0.9015), `Tool wear [min]` (0.7384), `Torque [Nm]` (0.5824), **`Power_W` (0.5529)**, **`Temp_diff_K` (0.5409)**, and **`Wear_Torque_minNm` (0.4901)**.

[outputs/figures/07_shap_summary.png]

## How to Run Locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/eda.py
python src/train_models.py
python src/explain_and_optimize.py
streamlit run app/app.py
```

## Tech Stack

Python 3.13 • Scikit-learn • XGBoost • SHAP • Pandas • NumPy • Matplotlib • Seaborn • Streamlit
