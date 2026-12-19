from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path("data/ai4i2020.csv")
FIG_DIR = Path("outputs/figures")
OUT_DIR = Path("outputs")
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {0: "#2b6cb0", 1: "#c53030"}


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Temp_diff_K"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    omega_rad_s = out["Rotational speed [rpm]"] * (2.0 * np.pi / 60.0)
    out["Power_W"] = out["Torque [Nm]"] * omega_rad_s
    out["Wear_Torque_minNm"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df = add_physics_features(df)

    failure_modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    sensor_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Temp_diff_K",
        "Power_W",
        "Wear_Torque_minNm",
    ]

    # ---------- Console & Text Summary ----------
    lines = []
    lines.append("=== AI4I 2020 PREDICTIVE MAINTENANCE EDA SUMMARY ===")
    lines.append(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    lines.append(f"Missing values: {int(df.isna().sum().sum())}")
    lines.append(f"Healthy (0): {int((df['Machine failure'] == 0).sum()):,} ({(df['Machine failure'] == 0).mean()*100:.2f}%)")
    lines.append(f"Failure (1): {int((df['Machine failure'] == 1).sum()):,} ({(df['Machine failure'] == 1).mean()*100:.2f}%)")
    lines.append("\nFailure mode counts (overlap with Machine failure=1):")
    for m in failure_modes:
        total = int(df[m].sum())
        overlap = int(df.loc[df[m] == 1, "Machine failure"].sum())
        lines.append(f"  {m}: {total} total | {overlap} with Machine failure=1")
    rnf_anomaly = int(((df["RNF"] == 1) & (df["Machine failure"] == 0)).sum())
    lines.append(f"RNF anomaly (RNF=1 & Machine failure=0): {rnf_anomaly} rows")

    lines.append("\nFailure rate by product variant (Type):")
    type_stats = df.groupby("Type")["Machine failure"].agg(["count", "sum", "mean"])
    for idx, row in type_stats.loc[["L", "M", "H"]].iterrows():
        lines.append(f"  Type {idx}: {int(row['sum'])}/{int(row['count'])} ({row['mean']*100:.2f}%)")

    lines.append("\nMean values (Healthy vs Failure):")
    means = df.groupby("Machine failure")[sensor_cols].mean().T
    means.columns = ["Healthy_Mean", "Failure_Mean"]
    means["Diff_%"] = (means["Failure_Mean"] - means["Healthy_Mean"]) / means["Healthy_Mean"] * 100
    lines.append(means.round(2).to_string())

    report = "\n".join(lines)
    print(report)
    (OUT_DIR / "eda_summary.txt").write_text(report, encoding="utf-8")

    # ---------- Figure 1: Failure Overview ----------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    counts = df["Machine failure"].value_counts().sort_index()
    bars0 = axes[0].bar(["Healthy (0)", "Failure (1)"], counts.values, color=["#2b6cb0", "#c53030"])
    axes[0].set_title("Class Imbalance (Machine Failure)", fontweight="bold")
    axes[0].set_ylabel("Number of Observations")
    for b in bars0:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 150, f"{int(b.get_height()):,}",
                     ha="center", va="bottom", fontweight="bold")

    mode_counts = df[failure_modes].sum()
    bars1 = axes[1].bar(failure_modes, mode_counts.values, color="#3182ce")
    axes[1].set_title("Failure Mode Breakdown", fontweight="bold")
    axes[1].set_ylabel("Count")
    for b in bars1:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{int(b.get_height())}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    t_order = ["L", "M", "H"]
    t_rates = type_stats.loc[t_order, "mean"] * 100
    bars2 = axes[2].bar(t_order, t_rates.values, color=["#dd6b20", "#38a169", "#2b6cb0"])
    axes[2].set_title("Failure Rate by Product Quality Type", fontweight="bold")
    axes[2].set_ylabel("Failure Rate (%)")
    for b in bars2:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}%",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("AI4I 2020 Smart Manufacturing Dataset - Failure Overview", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_failure_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure 2: Sensor & Physics Distributions ----------
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flat, sensor_cols):
        sns.kdeplot(data=df, x=col, hue="Machine failure", common_norm=False,
                    palette=PALETTE, fill=True, alpha=0.25, linewidth=1.8, ax=ax, legend=False)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Density")
    fig.legend(["Healthy (0)", "Failure (1)"], loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Raw Sensor & Physics-Engineered Feature Distributions (Healthy vs Failure)", fontsize=13, fontweight="bold", y=1.08)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_sensor_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure 3: Physics-Informed Failure Boundaries ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    healthy = df[df["Machine failure"] == 0]
    failed = df[df["Machine failure"] == 1]

    axes[0].scatter(healthy["Rotational speed [rpm]"], healthy["Temp_diff_K"],
                    s=8, alpha=0.18, color="#2b6cb0", label="Healthy")
    axes[0].scatter(failed["Rotational speed [rpm]"], failed["Temp_diff_K"],
                    s=20, alpha=0.8, color="#c53030", label="Failure (All)")
    hdf = df[df["HDF"] == 1]
    axes[0].scatter(hdf["Rotational speed [rpm]"], hdf["Temp_diff_K"],
                    s=35, facecolors="none", edgecolors="#f6e05e", linewidths=1.2, label="HDF")
    axes[0].set_title("Thermal Envelope: Temp Diff vs Rotational Speed", fontweight="bold")
    axes[0].set_xlabel("Rotational speed [rpm]")
    axes[0].set_ylabel("Temp_diff_K (Process - Air) [K]")
    axes[0].legend(frameon=True)

    axes[1].scatter(healthy["Power_W"], healthy["Wear_Torque_minNm"],
                    s=8, alpha=0.18, color="#2b6cb0", label="Healthy")
    axes[1].scatter(failed["Power_W"], failed["Wear_Torque_minNm"],
                    s=20, alpha=0.8, color="#c53030", label="Failure (All)")
    osf = df[df["OSF"] == 1]
    pwf = df[df["PWF"] == 1]
    axes[1].scatter(osf["Power_W"], osf["Wear_Torque_minNm"],
                    s=35, facecolors="none", edgecolors="#38a169", linewidths=1.2, label="OSF")
    axes[1].scatter(pwf["Power_W"], pwf["Wear_Torque_minNm"],
                    s=35, facecolors="none", edgecolors="#d69e2e", linewidths=1.2, label="PWF")
    axes[1].set_title("Mechanical Envelope: Power vs Wear-Torque", fontweight="bold")
    axes[1].set_xlabel("Mechanical Power [W]")
    axes[1].set_ylabel("Wear x Torque [min*Nm]")
    axes[1].legend(frameon=True)

    fig.suptitle("Physics-Informed Operating Envelopes & Failure Regimes", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_physics_failure_boundaries.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure 4: Correlation Heatmap ----------
    corr_cols = sensor_cols + ["Machine failure"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Matrix: Sensor & Physics Features vs Machine Failure", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_correlation_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved 4 figures to outputs/figures/ and summary to outputs/eda_summary.txt")


if __name__ == "__main__":
    main()
