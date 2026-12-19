#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Genera la figura comparativa Q1 enfocada en el régimen de brotes activos
y auditoría de ablaciones (reports/figures/08_comparativa_baselines_oe4.png)
a partir de reports/tabla_q1_baselines_completos.csv.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_focused_figure(
    csv_path="reports/tabla_q1_baselines_completos.csv",
    out_path="reports/figures/08_comparativa_baselines_oe4.png",
):
    df = pd.read_csv(csv_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=300)

    # --- Panel A: Error durante brotes activos (MAE_outbreak) ---
    ax = axes[0, 0]
    order_a = [
        "ST-GNN (Full)",
        "Persistence (Naive)",
        "Pure GRU (w/o GAT)",
        "Random Forest",
        "XGBoost",
        "Seasonal-AR(4)",
    ]
    sub_a = df[df["model"].isin(order_a)].copy()
    sub_a["ord"] = sub_a["model"].apply(lambda m: order_a.index(m))
    sub_a = sub_a.sort_values("ord")

    cols_a = ["#1B4F72" if m == "ST-GNN (Full)" else "#95A5A6" for m in sub_a["model"]]
    x_a = np.arange(len(sub_a))
    bars_a = ax.bar(x_a, sub_a["mae_outbreak"], color=cols_a, edgecolor="#222222", linewidth=0.7)
    best_ob = float(sub_a.loc[sub_a["model"] == "ST-GNN (Full)", "mae_outbreak"].iloc[0])
    ax.axhline(best_ob, color="#1B4F72", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_ylim(0, max(sub_a["mae_outbreak"]) * 1.16)
    ax.set_title(r"(A) Active-Outbreak Regression Error: MAE$_{\mathrm{outbreak}}$ ($\downarrow$)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("MAE during Outbreaks (cases)", fontsize=9.5)
    ax.set_xticks(x_a)
    ax.set_xticklabels(sub_a["model"], rotation=24, ha="right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for b, v, m in zip(bars_a, sub_a["mae_outbreak"], sub_a["model"]):
        lbl = f"{v:.2f} (Best)" if m == "ST-GNN (Full)" else f"{v:.2f}"
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.35, lbl,
            ha="center", va="bottom", fontsize=8,
            fontweight="bold" if m == "ST-GNN (Full)" else "normal",
            color="#1B4F72" if m == "ST-GNN (Full)" else "#222222",
        )

    # --- Panel B: Inflación de error al pasar de régimen basal a brote ---
    ax = axes[0, 1]
    sub_b = sub_a.copy()
    sub_b["surge_pct"] = 100.0 * (sub_b["mae_outbreak"] - sub_b["mae_mean"]) / sub_b["mae_mean"]
    sub_b = sub_b.sort_values("surge_pct")

    cols_b = ["#1B4F72" if m == "ST-GNN (Full)" else "#95A5A6" for m in sub_b["model"]]
    x_b = np.arange(len(sub_b))
    bars_b = ax.bar(x_b, sub_b["surge_pct"], color=cols_b, edgecolor="#222222", linewidth=0.7)
    ax.set_ylim(0, max(sub_b["surge_pct"]) * 1.18)
    ax.set_title(r"(B) Error Inflation Under Epidemic Surges ($\Delta$% vs. Global MAE, $\downarrow$)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Error Increase in Outbreaks (%)", fontsize=9.5)
    ax.set_xticks(x_b)
    ax.set_xticklabels(sub_b["model"], rotation=24, ha="right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for b, v, m in zip(bars_b, sub_b["surge_pct"], sub_b["model"]):
        lbl = f"+{v:.1f}% (Lowest)" if m == "ST-GNN (Full)" else f"+{v:.1f}%"
        ax.text(
            b.get_x() + b.get_width() / 2, v + 2.0, lbl,
            ha="center", va="bottom", fontsize=8,
            fontweight="bold" if m == "ST-GNN (Full)" else "normal",
            color="#1B4F72" if m == "ST-GNN (Full)" else "#222222",
        )

    # --- Panel C: Auditoría de ablaciones (Compuerta Q3 y PeakFocal) ---
    ax = axes[1, 0]
    order_c = ["ST-GNN (Full)", "w/o Physical Gate", "w/o PeakFocal", "GCN+GRU"]
    sub_c = df[df["model"].isin(order_c)].copy()
    sub_c["ord"] = sub_c["model"].apply(lambda m: order_c.index(m))
    sub_c = sub_c.sort_values("ord")

    x_c = np.arange(len(sub_c))
    w = 0.36
    b1 = ax.bar(
        x_c - w / 2, sub_c["f1_mean"] * 100, yerr=sub_c["f1_std"] * 100,
        width=w, capsize=3, label=r"$F_1$-Outbreak ($\times 100$)",
        color="#1B4F72", edgecolor="#222222", linewidth=0.6,
    )
    b2 = ax.bar(
        x_c + w / 2, sub_c["rec_mean"], yerr=sub_c["rec_std"],
        width=w, capsize=3, label="Outbreak Sensitivity (%)",
        color="#E67E22", edgecolor="#222222", linewidth=0.6,
    )
    ax.set_ylim(0, 102)
    ax.set_title(r"(C) Ablation Audit: Necessity of $Q_3$ Gate & PeakFocal Loss ($\uparrow$)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Score / Percentage (%)", fontsize=9.5)
    ax.set_xticks(x_c)
    ax.set_xticklabels(sub_c["model"], rotation=15, ha="right", fontsize=8.8)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for b, v, e in zip(b1, sub_c["f1_mean"] * 100, sub_c["f1_std"] * 100):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b, v, e in zip(b2, sub_c["rec_mean"], sub_c["rec_std"]):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # --- Panel D: Contraste Global MAE vs. Outbreak-Week MAE ---
    ax = axes[1, 1]
    x_d = np.arange(len(sub_a))
    b_gl = ax.bar(x_d - w / 2, sub_a["mae_mean"], width=w, label="Global MAE (All Weeks)", color="#5DADE2", edgecolor="#222222", linewidth=0.6)
    b_ob = ax.bar(x_d + w / 2, sub_a["mae_outbreak"], width=w, label=r"Outbreak-Week MAE ($y > Q_3^{\mathrm{train}}$)", color="#C0392B", edgecolor="#222222", linewidth=0.6)
    ax.set_ylim(0, max(sub_a["mae_outbreak"]) * 1.16)
    ax.set_title(r"(D) Basal-Week Smoothing vs. Active-Outbreak Accuracy ($\downarrow$)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("MAE (Weekly Cases)", fontsize=9.5)
    ax.set_xticks(x_d)
    ax.set_xticklabels(sub_a["model"], rotation=24, ha="right", fontsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for b, v in zip(b_gl, sub_a["mae_mean"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(b_ob, sub_a["mae_outbreak"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    generate_focused_figure()