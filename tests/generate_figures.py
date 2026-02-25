"""Generates summary figures from saved experiment outputs."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["figure.dpi"] = 150

fig_dir = Path("figures")
fig_dir.mkdir(exist_ok=True)

data = {
    "slide": [
        "151507",
        "151508",
        "151509",
        "151510",
        "151669",
        "151670",
        "151671",
        "151672",
        "151673",
        "151674",
        "151675",
        "151676",
    ],
    "subject": ["S1", "S1", "S1", "S1", "S2", "S2", "S2", "S2", "S3", "S3", "S3", "S3"],
    "k": [7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7],
    "pca": [
        0.3208,
        0.3215,
        0.2946,
        0.2209,
        0.2047,
        0.1680,
        0.2891,
        0.1636,
        0.2061,
        0.2244,
        0.2060,
        0.2123,
    ],
    "stagate_partial": [
        0.3800,
        0.1695,
        0.3985,
        0.2829,
        0.1660,
        0.3204,
        0.2509,
        0.3443,
        0.2913,
        0.1822,
        0.2206,
        0.1966,
    ],
    "stagate_full": [
        0.0797,
        0.2952,
        0.2621,
        0.2427,
        -0.0716,
        0.2325,
        0.3727,
        0.1241,
        0.2720,
        0.1918,
        0.2363,
        0.1954,
    ],
    "ours": [
        0.2899,
        0.2358,
        0.3447,
        0.3374,
        0.4620,
        0.3669,
        0.3059,
        0.5043,
        0.2048,
        0.2383,
        0.2363,
        0.2137,
    ],
}
df = pd.DataFrame(data)

df["stagate"] = df[["stagate_partial", "stagate_full"]].max(axis=1)
df["delta"] = df["ours"] - df["stagate"]
df["delta_vs_partial"] = df["ours"] - df["stagate_partial"]

lambda_data = {
    "slide": ["151509", "151510", "151669", "151671", "151673", "151675"],
    0.03: [0.3360, 0.2984, 0.3224, 0.4487, 0.2473, 0.2591],
    0.05: [0.3613, 0.2959, 0.3750, 0.3135, 0.2830, 0.2474],
    0.07: [0.3261, 0.3937, 0.2707, 0.4043, 0.2659, 0.2469],
}
df_lambda = pd.DataFrame(lambda_data)

subject_colors = {"S1": "#1f77b4", "S2": "#ff7f0e", "S3": "#2ca02c"}

fig, ax = plt.subplots(figsize=(10, 8))

df_sorted = df.sort_values("delta_vs_partial", ascending=True)

for i, (idx, row) in enumerate(df_sorted.iterrows()):
    color = subject_colors[row["subject"]]

    line_color = "green" if row["delta_vs_partial"] > 0 else "red"
    ax.plot(
        [row["stagate_partial"], row["ours"]],
        [i, i],
        color=line_color,
        linewidth=2,
        alpha=0.6,
        zorder=1,
    )

    ax.scatter(
        row["stagate_partial"],
        i,
        color=color,
        s=100,
        zorder=2,
        marker="o",
        edgecolors="black",
        linewidth=0.5,
    )

    ax.scatter(
        row["ours"],
        i,
        color=color,
        s=120,
        zorder=2,
        marker="D",
        edgecolors="black",
        linewidth=1,
    )

ax.set_yticks(range(len(df_sorted)))
ax.set_yticklabels(
    [f"{row['slide']} ({row['subject']})" for _, row in df_sorted.iterrows()]
)
ax.set_xlabel("ARI")
ax.set_title(
    "Per-Slide Performance: Ours (Inductive) vs STAGATE (Transductive)\nSorted by ΔARI"
)

stagate_mean = df["stagate_partial"].mean()
ours_mean = df["ours"].mean()
ax.axvline(stagate_mean, color="red", linestyle="--", alpha=0.7, linewidth=2)
ax.axvline(ours_mean, color="blue", linestyle="--", alpha=0.7, linewidth=2)

ax.text(
    stagate_mean,
    len(df_sorted) - 0.3,
    f"STAGATE\nmean={stagate_mean:.3f}",
    ha="center",
    va="bottom",
    fontsize=9,
    color="red",
)
ax.text(
    ours_mean,
    len(df_sorted) - 0.3,
    f"Ours\nmean={ours_mean:.3f}",
    ha="center",
    va="bottom",
    fontsize=9,
    color="blue",
)

legend_elements = [
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor="gray",
        markersize=10,
        markeredgecolor="black",
        label="STAGATE (transductive)",
    ),
    plt.Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor="gray",
        markersize=10,
        markeredgecolor="black",
        label="Ours (inductive)",
    ),
    plt.Line2D([0], [0], color="green", linewidth=2, label="Ours wins"),
    plt.Line2D([0], [0], color="red", linewidth=2, label="STAGATE wins"),
    mpatches.Patch(color=subject_colors["S1"], label="Subject 1"),
    mpatches.Patch(color=subject_colors["S2"], label="Subject 2"),
    mpatches.Patch(color=subject_colors["S3"], label="Subject 3"),
]
ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

plt.tight_layout()
plt.savefig(fig_dir / "fig1_dumbbell_comparison.png", dpi=300, bbox_inches="tight")
plt.savefig(fig_dir / "fig1_dumbbell_comparison.pdf", bbox_inches="tight")
print("Saved: fig1_dumbbell_comparison.png/pdf")
plt.close()

fig, ax = plt.subplots(figsize=(9, 6))

methods = ["PCA+KMeans\n(baseline)", "STAGATE\n(default)", "Ours\n(inductive)"]
means = [df["pca"].mean(), df["stagate_partial"].mean(), df["ours"].mean()]
stds = [df["pca"].std(), df["stagate_partial"].std(), df["ours"].std()]
colors = ["#808080", "#e74c3c", "#3498db"]

bars = ax.bar(
    methods, means, yerr=stds, capsize=5, color=colors, edgecolor="black", linewidth=1.5
)

for bar, mean in zip(bars, means):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"{mean:.3f}",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )

ax.annotate(
    "",
    xy=(2, means[2]),
    xytext=(1, means[1]),
    arrowprops=dict(arrowstyle="->", color="green", lw=2),
)
ax.text(
    1.5,
    (means[1] + means[2]) / 2 + 0.02,
    f"+{means[2]-means[1]:.3f}\n(+{(means[2]-means[1])/means[1]*100:.1f}%)",
    ha="center",
    fontsize=10,
    color="green",
    fontweight="bold",
)

ax.set_ylabel("ARI")
ax.set_title("Overall Performance Comparison")
ax.set_ylim(0, 0.45)

ax.text(
    0.98,
    0.02,
    "Note: STAGATE + StandardScaler = 0.203 ARI\n(scaler hurts STAGATE)",
    transform=ax.transAxes,
    fontsize=9,
    ha="right",
    va="bottom",
    style="italic",
    color="gray",
)

plt.tight_layout()
plt.savefig(fig_dir / "fig2_method_comparison.png", dpi=300, bbox_inches="tight")
plt.savefig(fig_dir / "fig2_method_comparison.pdf", bbox_inches="tight")
print("Saved: fig2_method_comparison.png/pdf")
plt.close()

fig, ax = plt.subplots(figsize=(8, 5))

df_sorted_delta = df.sort_values("delta_vs_partial")
bars = ax.bar(
    range(len(df)),
    df_sorted_delta["delta_vs_partial"].values,
    color=[subject_colors[s] for s in df_sorted_delta["subject"]],
)

ax.axhline(0, color="black", linestyle="-", linewidth=1)

mean_delta = df["ours"].mean() - df["stagate_partial"].mean()
ax.axhline(
    mean_delta,
    color="blue",
    linestyle="--",
    linewidth=2,
    label=f"Mean Δ: {mean_delta:+.3f}",
)

ax.set_xticks(range(len(df)))
ax.set_xticklabels(df_sorted_delta["slide"].values, rotation=45, ha="right")
ax.set_xlabel("Slide")
ax.set_ylabel("ΔARI (Ours − STAGATE)")
ax.set_title("Per-Slide Improvement over STAGATE (default preprocessing)")

wins = (df["delta_vs_partial"] > 0).sum()
losses = (df["delta_vs_partial"] < 0).sum()
ax.text(
    0.02,
    0.98,
    f"Ours wins: {wins}/12",
    transform=ax.transAxes,
    fontsize=12,
    verticalalignment="top",
    fontweight="bold",
    color="green",
)
ax.text(
    0.02,
    0.88,
    f"STAGATE wins: {losses}/12",
    transform=ax.transAxes,
    fontsize=12,
    verticalalignment="top",
    fontweight="bold",
    color="red",
)

ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(fig_dir / "fig3_delta_distribution.png", dpi=300, bbox_inches="tight")
plt.savefig(fig_dir / "fig3_delta_distribution.pdf", bbox_inches="tight")
print("Saved: fig3_delta_distribution.png/pdf")
plt.close()

fig, ax = plt.subplots(figsize=(8, 5))

lambdas = [0.03, 0.05, 0.07]
means = [df_lambda[l].mean() for l in lambdas]
stds = [df_lambda[l].std() for l in lambdas]

ax.errorbar(
    lambdas,
    means,
    yerr=stds,
    marker="o",
    markersize=10,
    capsize=5,
    linewidth=2,
    color="#3498db",
    markeredgecolor="black",
)

best_idx = np.argmax(means)
ax.scatter(
    [lambdas[best_idx]],
    [means[best_idx]],
    s=200,
    color="gold",
    marker="*",
    edgecolors="black",
    zorder=5,
    label=f"Best: λ={lambdas[best_idx]}",
)

ax.set_xlabel("λ_spatial")
ax.set_ylabel("Mean ARI")
ax.set_title(
    "Hyperparameter Sensitivity: λ_spatial\n(Diagnostic subset: 6 slides, 2 per subject)"
)
ax.set_xticks(lambdas)

ax.annotate(
    f"Range: {min(means):.3f} - {max(means):.3f}\n(stable ±{(max(means)-min(means))/np.mean(means)*100:.1f}%)",
    xy=(0.05, min(means)),
    xytext=(0.055, min(means) - 0.02),
    fontsize=10,
    ha="left",
)

slides_used = ", ".join(df_lambda["slide"].tolist())
ax.text(
    0.02,
    0.02,
    f"Slides: {slides_used}",
    transform=ax.transAxes,
    fontsize=8,
    color="gray",
    style="italic",
)

ax.legend()
plt.tight_layout()
plt.savefig(fig_dir / "fig4_lambda_sensitivity.png", dpi=300, bbox_inches="tight")
plt.savefig(fig_dir / "fig4_lambda_sensitivity.pdf", bbox_inches="tight")
print("Saved: fig4_lambda_sensitivity.png/pdf")
plt.close()

fig, ax = plt.subplots(figsize=(9, 6))

subjects = ["Subject 1\n(7-class)", "Subject 2\n(5-class)", "Subject 3\n(7-class)"]
x = np.arange(len(subjects))
width = 0.25

subject_groups = (
    df.groupby("subject")
    .agg({"pca": "mean", "stagate_partial": "mean", "ours": "mean"})
    .reset_index()
)

bars1 = ax.bar(
    x - width,
    subject_groups["pca"],
    width,
    label="PCA+KMeans",
    color="#808080",
    edgecolor="black",
)
bars2 = ax.bar(
    x,
    subject_groups["stagate_partial"],
    width,
    label="STAGATE (default)",
    color="#e74c3c",
    edgecolor="black",
)
bars3 = ax.bar(
    x + width,
    subject_groups["ours"],
    width,
    label="Ours (inductive)",
    color="#3498db",
    edgecolor="black",
)

ax.set_ylabel("ARI")
ax.set_title("Performance by Subject")
ax.set_xticks(x)
ax.set_xticklabels(subjects)
ax.legend(loc="upper right")
ax.set_ylim(0, 0.55)

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.01,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

s2_ours = subject_groups.loc[subject_groups["subject"] == "S2", "ours"].values[0]
s2_stagate = subject_groups.loc[
    subject_groups["subject"] == "S2", "stagate_partial"
].values[0]
ax.annotate(
    f"+{(s2_ours-s2_stagate)/s2_stagate*100:.0f}%",
    xy=(1 + width, s2_ours),
    xytext=(1.5, s2_ours + 0.05),
    fontsize=11,
    color="green",
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="green", lw=1.5),
)

plt.tight_layout()
plt.savefig(fig_dir / "fig5_by_subject.png", dpi=300, bbox_inches="tight")
plt.savefig(fig_dir / "fig5_by_subject.pdf", bbox_inches="tight")
print("Saved: fig5_by_subject.png/pdf")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

feature_data = {
    "slide": [
        "151507",
        "151508",
        "151509",
        "151510",
        "151669",
        "151670",
        "151671",
        "151672",
        "151673",
        "151674",
        "151675",
        "151676",
    ],
    "subject": ["S1", "S1", "S1", "S1", "S2", "S2", "S2", "S2", "S3", "S3", "S3", "S3"],
    "per_spot_total": [
        2592,
        2127,
        2556,
        2451,
        3776,
        3433,
        3903,
        3634,
        4590,
        5908,
        3598,
        3871,
    ],
}
df_feat = pd.DataFrame(feature_data)

ax = axes[0]
for i, subject in enumerate(["S1", "S2", "S3"]):
    subset = df_feat[df_feat["subject"] == subject]
    ax.scatter(
        [i] * len(subset),
        subset["per_spot_total"],
        color=subject_colors[subject],
        s=100,
        alpha=0.7,
    )
    ax.scatter(
        [i],
        [subset["per_spot_total"].mean()],
        color=subject_colors[subject],
        s=200,
        marker="D",
        edgecolors="black",
        linewidth=2,
        zorder=5,
    )

ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["Subject 1", "Subject 2", "Subject 3"])
ax.set_ylabel("Mean Total Counts per Spot")
ax.set_title("A) Feature Scale Varies by Subject")

ax.annotate(
    "",
    xy=(2, 4500),
    xytext=(0, 2500),
    arrowprops=dict(arrowstyle="->", color="red", lw=2, ls="--"),
)
ax.text(1, 3500, "~2x scale\ndifference", ha="center", fontsize=10, color="red")

ax = axes[1]
configs = ["Raw\nfeatures", "With\npreprocessing"]
ours_raw = 0.2338
ours_prep = 0.3117
pca_prep = 0.2360

ax.bar([0], [ours_raw], color="#e74c3c", label="Ours", edgecolor="black", width=0.4)
ax.bar([1], [ours_prep], color="#3498db", label="Ours", edgecolor="black", width=0.4)
ax.axhline(
    pca_prep,
    color="gray",
    linestyle="--",
    linewidth=2,
    label=f"PCA baseline: {pca_prep:.3f}",
)

ax.set_xticks([0, 1])
ax.set_xticklabels(configs)
ax.set_ylabel("ARI")
ax.set_title("B) Preprocessing Fixes Scale Mismatch")
ax.set_ylim(0, 0.42)

ax.annotate(
    f"+{(ours_prep-ours_raw)*100:.0f}%",
    xy=(0.5, (ours_raw + ours_prep) / 2),
    fontsize=14,
    ha="center",
    color="green",
    fontweight="bold",
)

plt.tight_layout()
plt.savefig(fig_dir / "fig6_root_cause.png", dpi=300, bbox_inches="tight")
plt.savefig(fig_dir / "fig6_root_cause.pdf", bbox_inches="tight")
print("Saved: fig6_root_cause.png/pdf")
plt.close()

fig, ax = plt.subplots(figsize=(10, 4))
ax.axis("off")

table_data = [
    ["Method", "Type", "Preprocessing", "Overall ARI", "vs PCA"],
    ["PCA + KMeans", "Baseline", "norm + log1p + scaler", "0.2360", "---"],
    ["STAGATE", "Transductive", "norm + log1p (default)", "0.2669", "+0.0309"],
    ["STAGATE", "Transductive", "+ StandardScaler", "0.2027", "-0.0333"],
    ["Ours", "Inductive", "norm + log1p + scaler", "0.3117", "+0.0757"],
]

colors = [
    ["#f0f0f0"] * 5,
    ["#ffffff"] * 5,
    ["#ffe6e6"] * 5,
    ["#ffcccc"] * 5,
    ["#e6f3ff"] * 5,
]

table = ax.table(
    cellText=table_data,
    cellLoc="center",
    loc="center",
    cellColours=colors,
    colWidths=[0.18, 0.15, 0.12, 0.15, 0.12],
)
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 2)

for j in range(5):
    table[(0, j)].set_text_props(fontweight="bold")

for j in range(5):
    table[(4, j)].set_text_props(fontweight="bold")

ax.set_title("Summary: Method Comparison", fontsize=16, fontweight="bold", pad=20)

plt.tight_layout()
plt.savefig(fig_dir / "fig7_summary_table.png", dpi=300, bbox_inches="tight")
plt.savefig(fig_dir / "fig7_summary_table.pdf", bbox_inches="tight")
print("Saved: fig7_summary_table.png/pdf")
plt.close()

print(f"\nAll figures saved to: {fig_dir.absolute()}")
