import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_NAME = "tabla_q1_baselines_completos.csv"
BASE_DIR = Path(__file__).resolve().parent

# Buscar el CSV en la carpeta del proyecto y sus subcarpetas (sin entrar a venv/.git)
matches = [
    p for p in BASE_DIR.rglob(CSV_NAME)
    if "venv" not in p.parts and ".git" not in p.parts
]

if not matches:
    raise FileNotFoundError(
        f"No se encontró '{CSV_NAME}' dentro de '{BASE_DIR}' ni en sus subcarpetas."
    )

# Si hay más de uno, toma el más recientemente modificado
csv_path = max(matches, key=lambda p: p.stat().st_mtime)
print(f"[CSV ENCONTRADO] {csv_path}")

OUT_PATH = BASE_DIR / "08_comparativa_baselines_oe4.png"

df = pd.read_csv(csv_path)
row_map = {r["model"]: r for _, r in df.iterrows()}

# Orden de modelos para paneles A, B y D (menor MAE_outbreak primero)
order_models = [
    "ST-GNN (Full)",
    "Persistence (Naive)",
    "Pure GRU (w/o GAT)",
    "Random Forest",
    "XGBoost",
    "Seasonal-AR(4)",
]

mae_out = np.array([row_map[m]["mae_outbreak"] for m in order_models], dtype=float)
mae_glob = np.array([row_map[m]["mae_mean"] for m in order_models], dtype=float)
surge_pct = ((mae_out - mae_glob) / mae_glob) * 100.0

# Datos para Panel C (Ablación y comparación con GCN+GRU)
abl_models = ["ST-GNN (Full)", "w/o Physical Gate", "w/o PeakFocal", "GCN+GRU"]
f1_vals = np.array([row_map[m]["f1_mean"] * 100.0 for m in abl_models], dtype=float)
f1_errs = np.array([row_map[m]["f1_std"] * 100.0 for m in abl_models], dtype=float)
rec_vals = np.array([row_map[m]["rec_mean"] for m in abl_models], dtype=float)
rec_errs = np.array([row_map[m]["rec_std"] for m in abl_models], dtype=float)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), dpi=300)
(axA, axB), (axC, axD) = axes

colors_ab = ["#1B4F72" if m == "ST-GNN (Full)" else "#95A5A6" for m in order_models]
x = np.arange(len(order_models))

# --- PANEL A: Active-Outbreak MAE ---
bars_a = axA.bar(x, mae_out, width=0.64, color=colors_ab, edgecolor="#222222", linewidth=0.7)
axA.axhline(mae_out[0], color="#1B4F72", linestyle="--", linewidth=1.0, alpha=0.75)
for i, (bar, val) in enumerate(zip(bars_a, mae_out)):
    label = f"{val:.2f}\n(Best)" if i == 0 else f"{val:.2f}"
    axA.text(
        bar.get_x() + bar.get_width() / 2.0,
        val + 0.35,
        label,
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold" if i == 0 else "normal",
        color="#1B4F72" if i == 0 else "#222222",
    )
axA.set_title("(A) Active-Outbreak Regression Error: MAE$_{\\mathrm{outbreak}}$ ($\\downarrow$)", fontsize=10.8, fontweight="bold", pad=10)
axA.set_ylabel("MAE during Outbreaks (cases)", fontsize=9.5)
axA.set_ylim(0, 19.2)
axA.set_xticks(x)
axA.set_xticklabels(order_models, rotation=20, ha="right", fontsize=8.8)
axA.grid(axis="y", linestyle="--", alpha=0.35)
axA.spines["top"].set_visible(False)
axA.spines["right"].set_visible(False)

# --- PANEL B: Error Inflation Under Epidemic Surges ---
bars_b = axB.bar(x, surge_pct, width=0.64, color=colors_ab, edgecolor="#222222", linewidth=0.7)
for i, (bar, val) in enumerate(zip(bars_b, surge_pct)):
    label = f"+{val:.1f}%\n(Lowest)" if i == 0 else f"+{val:.1f}%"
    axB.text(
        bar.get_x() + bar.get_width() / 2.0,
        val + 2.2,
        label,
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold" if i == 0 else "normal",
        color="#1B4F72" if i == 0 else "#222222",
    )
axB.set_title("(B) Error Inflation Under Epidemic Surges ($\\Delta\\%$ vs. Global MAE, $\\downarrow$)", fontsize=10.8, fontweight="bold", pad=10)
axB.set_ylabel("Error Increase in Outbreaks (%)", fontsize=9.5)
axB.set_ylim(0, 118)
axB.set_xticks(x)
axB.set_xticklabels(order_models, rotation=20, ha="right", fontsize=8.8)
axB.grid(axis="y", linestyle="--", alpha=0.35)
axB.spines["top"].set_visible(False)
axB.spines["right"].set_visible(False)

# --- PANEL C: Ablation Audit ---
xc = np.arange(len(abl_models))
wc = 0.34
axC.bar(
    xc - wc / 2, f1_vals, width=wc, yerr=f1_errs, capsize=3.5,
    color="#1B4F72", edgecolor="#222222", linewidth=0.7,
    label="$F_1$-Outbreak ($\\times 100$)", error_kw={"elinewidth": 1.0, "ecolor": "#111111"}
)
axC.bar(
    xc + wc / 2, rec_vals, width=wc, yerr=rec_errs, capsize=3.5,
    color="#E67E22", edgecolor="#222222", linewidth=0.7,
    label="Outbreak Sensitivity (%)", error_kw={"elinewidth": 1.0, "ecolor": "#111111"}
)
for i in range(len(abl_models)):
    axC.text(
        xc[i] - wc / 2, f1_vals[i] + f1_errs[i] + 1.8, f"{f1_vals[i]:.1f}",
        ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#111111"
    )
    axC.text(
        xc[i] + wc / 2, rec_vals[i] + rec_errs[i] + 1.8, f"{rec_vals[i]:.1f}%",
        ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#111111"
    )
axC.set_title("(C) Ablation Audit: Necessity of $Q_3$ Gate & PeakFocal Loss ($\\uparrow$)", fontsize=10.8, fontweight="bold", pad=10)
axC.set_ylabel("Score / Percentage (%)", fontsize=9.5)
axC.set_ylim(0, 112)
axC.set_xticks(xc)
axC.set_xticklabels(abl_models, rotation=18, ha="right", fontsize=8.8)
axC.legend(loc="upper center", ncol=2, frameon=False, fontsize=9.2)
axC.grid(axis="y", linestyle="--", alpha=0.35)
axC.spines["top"].set_visible(False)
axC.spines["right"].set_visible(False)

# --- PANEL D: Basal-Week Smoothing vs. Active-Outbreak Accuracy ---
wd = 0.34
axD.bar(
    x - wd / 2, mae_glob, width=wd, color="#5DADE2", edgecolor="#222222",
    linewidth=0.7, label="Global MAE (All Weeks)"
)
axD.bar(
    x + wd / 2, mae_out, width=wd, color="#C0392B", edgecolor="#222222",
    linewidth=0.7, label="Outbreak-Week MAE ($y > Q_3^{\\mathrm{train}}$)"
)
for i in range(len(order_models)):
    axD.text(x[i] - wd / 2, mae_glob[i] + 0.3, f"{mae_glob[i]:.2f}", ha="center", va="bottom", fontsize=8.2)
    axD.text(x[i] + wd / 2, mae_out[i] + 0.3, f"{mae_out[i]:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
axD.set_title("(D) Basal-Week Smoothing vs. Active-Outbreak Accuracy ($\\downarrow$)", fontsize=10.8, fontweight="bold", pad=10)
axD.set_ylabel("MAE (Weekly Cases)", fontsize=9.5)
axD.set_ylim(0, 19.2)
axD.set_xticks(x)
axD.set_xticklabels(order_models, rotation=20, ha="right", fontsize=8.8)
axD.legend(loc="upper left", frameon=False, fontsize=8.8)
axD.grid(axis="y", linestyle="--", alpha=0.35)
axD.spines["top"].set_visible(False)
axD.spines["right"].set_visible(False)

plt.tight_layout()
fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"[SAVED] {OUT_PATH}")