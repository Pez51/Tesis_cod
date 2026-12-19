import re
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

OUT_DIR = Path("reports/figures_q1")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_mean_std(val):
    s = str(val).strip()
    if "+-" in s:
        a, b = s.split("+-")
        return float(a.strip()), float(b.strip())
    return float(s), 0.0


def short_corridor(origin, dest):
    """Acorta nombres largos para que no invadan el Panel A."""
    repl = {
        "DATEM DEL MARA\ufffdON": "Datem del M.",
        "DATEM DEL MARA?ON": "Datem del M.",
        "DATEM DEL MARAÑON": "Datem del M.",
        "DATEM DEL MARAÑÓN": "Datem del M.",
        "ALTO AMAZONAS": "Alto Amaz.",
        "CORONEL PORTILLO": "C. Portillo",
        "LA CONVENCION": "La Conv.",
        "VILCAS HUAMAN": "Vilcas H.",
        "HUANCABAMBA": "Huancab.",
        "LAMBAYEQUE": "Lambay.",
        "SAN ROMAN": "San Román",
        "HUANCANE": "Huancané",
        "ZARUMILLA": "Zarumilla",
        "PADRE ABAD": "Padre Abad",
        "LAURICOCHA": "Lauricocha",
        "HUANUCO": "Huánuco",
        "HUAMANGA": "Huamanga",
        "UCAYALI": "Ucayali",
        "LORETO": "Loreto",
        "TUMBES": "Tumbes",
        "LA MAR": "La Mar",
    }

    def fmt(s):
        s = str(s).strip().replace("(LA )", "(LAL)")
        m = re.match(r"(.+?)\s*\(([^)]+)\)", s)
        if not m:
            return s.title()
        name = m.group(1).strip().upper()
        dep = m.group(2).strip().upper()
        name = repl.get(name, name.title())
        return name, dep

    o_name, o_dep = fmt(origin)
    d_name, d_dep = fmt(dest)
    if o_dep == d_dep:
        return f"{o_name} → {d_name} ({o_dep})"
    return f"{o_name} ({o_dep}) → {d_name} ({d_dep})"


# ==============================================================================
# FIGURA 2: COMPARATIVA DE BASELINES (ST-GNN DESTACADO + MORAN'S I SIN SOLAPES)
# ==============================================================================
def build_fig2_baselines():
    df_tab = pd.read_csv("reports/q1_rev_tabla_completa.csv")
    df_mor = pd.read_csv("reports/q1_rev_moran_espacial.csv")

    df_tab[["MAE_ob_m", "MAE_ob_s"]] = df_tab["MAE_outbreak"].apply(lambda x: pd.Series(parse_mean_std(x)))
    df_tab[["F1_m", "F1_s"]] = df_tab["F1"].apply(lambda x: pd.Series(parse_mean_std(x)))

    # Orden agrupado por familia en Panel A para resaltar la comparación real
    order_a = [
        "ST-GNN (Full)",
        "Pure GRU (w/o GAT)",
        "GraphSAGE+GRU",
        "GCN+GRU",
        "STGCN",
        "Random Forest",
        "w/o PeakFocal",
        "XGBoost",
        "Seasonal-AR(4)",
        "Persistence (Naive)",
    ]
    sub_a = df_tab.set_index("Model").loc[order_a].reset_index()

    order_b = [
        "ST-GNN (Full)",
        "Pure GRU (w/o GAT)",
        "GraphSAGE+GRU",
        "GCN+GRU",
        "STGCN",
        "w/o PeakFocal",
        "w/o Physical Gate",
        "Random Forest",
        "XGBoost",
        "Seasonal-AR(4)",
        "Persistence (Naive)",
    ]
    sub_b = df_tab.set_index("Model").loc[order_b].reset_index()

    sig_vs_stgnn = {"STGCN", "Random Forest", "w/o PeakFocal", "XGBoost"}

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=300)
    plt.subplots_adjust(wspace=0.46, bottom=0.22)

    # --- Panel A: MAE_outbreak ---
    ax = axes[0]
    y_a = np.arange(len(sub_a))
    colors_a, edges_a, lws_a = [], [], []
    for m in sub_a["Model"]:
        if m == "ST-GNN (Full)":
            colors_a.append("#1d4ed8"); edges_a.append("#0f172a"); lws_a.append(1.5)
        elif m in sig_vs_stgnn:
            colors_a.append("#fb923c"); edges_a.append("#9a3412"); lws_a.append(0.8)
        elif m in ("Seasonal-AR(4)", "Persistence (Naive)"):
            colors_a.append("#cbd5e1"); edges_a.append("#64748b"); lws_a.append(0.7)
        else:
            colors_a.append("#94a3b8"); edges_a.append("#334155"); lws_a.append(0.7)

    for i, r in sub_a.iterrows():
        ax.barh(i, r["MAE_ob_m"], xerr=r["MAE_ob_s"], color=colors_a[i],
                edgecolor=edges_a[i], linewidth=lws_a[i], capsize=2.5, height=0.66, zorder=3)
    # Separador visual antes de los univariados
    ax.axhline(7.5, color="#475569", ls="--", lw=1.0, zorder=2)
    #ax.text(17.9, 7.35, "Neural / Tabular / Ablation ↑", ha="right", va="bottom", fontsize=6.8, color="#475569")
    #ax.text(17.9, 7.68, "Univariate inertia (no spatial XAI) ↓", ha="right", va="top", fontsize=6.8, color="#64748b")

    # Línea de referencia vertical en ST-GNN (Full)
    st_mae = float(sub_a.loc[sub_a["Model"] == "ST-GNN (Full)", "MAE_ob_m"].iloc[0])
    ax.axvline(st_mae, color="#1d4ed8", ls=":", lw=1.1, alpha=0.8, zorder=2)

    ax.set_yticks(y_a)
    ax.set_yticklabels(sub_a["Model"])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color("#1d4ed8")
    ax.invert_yaxis()
    ax.set_xlabel(r"$\mathrm{MAE}_{\mathrm{outbreak}}$ (cases/week, $\downarrow$ better)")
    ax.set_title("A) Active-Outbreak Error (5 Seeds)", fontweight="bold")
    ax.set_xlim(0, 18.6)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=1)
    for i, r in sub_a.iterrows():
        star = " *" if r["Model"] in sig_vs_stgnn else ""
        ax.text(r["MAE_ob_m"] + r["MAE_ob_s"] + 0.28, i,
                f"{r['MAE_ob_m']:.2f}{star}", va="center", fontsize=7.8,
                fontweight="bold" if r["Model"] == "ST-GNN (Full)" else "normal",
                color="#1d4ed8" if r["Model"] == "ST-GNN (Full)" else ("#9a3412" if r["Model"] in sig_vs_stgnn else "#0f172a"))

    leg_a = [
        patches.Patch(fc="#1d4ed8", ec="#0f172a", label="ST-GNN (Full)"),
        patches.Patch(fc="#fb923c", ec="#9a3412", label="* Worse than ST-GNN (DM-HAC p<0.05)"),
    ]
    ax.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=1, frameon=False, fontsize=7.5)

    # --- Panel B: Outbreak F1 ---
    ax = axes[1]
    y_b = np.arange(len(sub_b))
    colors_b, edges_b, lws_b = [], [], []
    for m in sub_b["Model"]:
        if m == "ST-GNN (Full)":
            colors_b.append("#1d4ed8"); edges_b.append("#0f172a"); lws_b.append(1.5)
        elif "w/o P" in m:
            colors_b.append("#fca5a5"); edges_b.append("#991b1b"); lws_b.append(0.8)
        elif m in ("Seasonal-AR(4)", "Persistence (Naive)"):
            colors_b.append("#cbd5e1"); edges_b.append("#64748b"); lws_b.append(0.7)
        else:
            colors_b.append("#94a3b8"); edges_b.append("#334155"); lws_b.append(0.7)

    for i, r in sub_b.iterrows():
        ax.barh(i, r["F1_m"], xerr=r["F1_s"], color=colors_b[i],
                edgecolor=edges_b[i], linewidth=lws_b[i], capsize=2.5, height=0.66, zorder=3)
    ax.axhline(6.5, color="#475569", ls="--", lw=1.0, zorder=2)
    ax.set_yticks(y_b)
    ax.set_yticklabels(sub_b["Model"])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color("#1d4ed8")
    ax.invert_yaxis()
    ax.set_xlabel(r"Outbreak Detection $F_1$ ($\uparrow$ better)")
    ax.set_title(r"B) Outbreak $F_1$ Score (5 Seeds)", fontweight="bold")
    ax.set_xlim(0.40, 1.03)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=1)
    for i, r in sub_b.iterrows():
        ax.text(r["F1_m"] + r["F1_s"] + 0.012, i, f"{r['F1_m']:.3f}",
                va="center", fontsize=7.8,
                fontweight="bold" if r["Model"] == "ST-GNN (Full)" else "normal",
                color="#1d4ed8" if r["Model"] == "ST-GNN (Full)" else "#0f172a")

    leg_b = [
        patches.Patch(fc="#fca5a5", ec="#991b1b", label="Ablation collapse (no PeakFocal / Gate)"),
        patches.Patch(fc="#cbd5e1", ec="#64748b", label="Univariate / inertia baselines"),
    ]
    ax.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=1, frameon=False, fontsize=7.5)

    # --- Panel C: Residual Moran's I ---
    ax = axes[2]
    df_mor_plot = df_mor.copy()
    df_mor_plot["Short"] = df_mor_plot["Variable"].str.replace("Residuals: ", "", regex=False)
    df_mor_plot = df_mor_plot.sort_values("Moran_I", ascending=False).reset_index(drop=True)
    y_c = np.arange(len(df_mor_plot))

    ax.axvline(0, color="#0f172a", lw=1.1, zorder=2)
    ax.axvspan(-0.08, 0.08, color="#bbf7d0", alpha=0.55, zorder=1, label=r"Near-neutral zone ($|Z|<2$)")

    for i, r in df_mor_plot.iterrows():
        if "ST-GNN" in r["Short"]:
            c, ec, lw = "#1d4ed8", "#0f172a", 1.5
        elif "Raw" in r["Short"]:
            c, ec, lw = "#ef4444", "#7f1d1d", 0.8
        elif r["Moran_I"] > 0:
            c, ec, lw = "#f59e0b", "#78350f", 0.8
        else:
            c, ec, lw = "#64748b", "#1e293b", 0.8
        ax.barh(i, r["Moran_I"], color=c, edgecolor=ec, linewidth=lw, height=0.60, zorder=3)

        offset = 0.012 if r["Moran_I"] >= 0 else -0.012
        ha = "left" if r["Moran_I"] >= 0 else "right"
        ax.text(r["Moran_I"] + offset, i,
                f"{r['Moran_I']:+.3f}\n(Z={r['Z']:+.1f})",
                va="center", ha=ha, fontsize=7.0,
                fontweight="bold" if "ST-GNN" in r["Short"] else "normal",
                color="#1d4ed8" if "ST-GNN" in r["Short"] else "#0f172a")

    ax.set_yticks(y_c)
    ax.set_yticklabels(df_mor_plot["Short"])
    for lbl in ax.get_yticklabels():
        if "ST-GNN" in lbl.get_text():
            lbl.set_fontweight("bold")
            lbl.set_color("#1d4ed8")
    ax.invert_yaxis()
    ax.set_xlabel(r"Global Moran's $I$ (closer to $0$ = less bias)")
    ax.set_title("C) Residual Spatial Bias (Test)", fontweight="bold")
    ax.set_xlim(-0.46, 0.30)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, frameon=False, fontsize=7.5)

    out_path = OUT_DIR / "08_comparativa_baselines_oe4.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] {out_path}")


# ==============================================================================
# FIGURA 4: MACROREGIONES Y TOP 10 CORREDORES (SIN COLISIÓN DE TEXTOS)
# ==============================================================================
def build_fig4_macro_and_corridors():
    df_reg = pd.read_csv("reports/q1_rev_estratificado_5seeds.csv")
    df_cor = pd.read_csv("reports/q1_rev_top25_corredores_queen.csv").head(10).copy()

    for col in ["MAE", "Prec (%)", "Rec (%)", "F1"]:
        df_reg[[f"{col}_m", f"{col}_s"]] = df_reg[col].apply(lambda x: pd.Series(parse_mean_std(x)))

    fig = plt.figure(figsize=(16.2, 5.0), dpi=300)
    gs = GridSpec(1, 2, width_ratios=[0.90, 1.25], wspace=0.72)

    # Panel A
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(df_reg))
    w = 0.25
    ax1.bar(x - w, df_reg["Prec (%)_m"]/100.0, yerr=df_reg["Prec (%)_s"]/100.0, width=w,
            label="Precision", color="#38bdf8", edgecolor="#0f172a", capsize=3)
    ax1.bar(x, df_reg["Rec (%)_m"]/100.0, yerr=df_reg["Rec (%)_s"]/100.0, width=w,
            label="Recall", color="#818cf8", edgecolor="#0f172a", capsize=3)
    ax1.bar(x + w, df_reg["F1_m"], yerr=df_reg["F1_s"], width=w,
            label=r"$F_1$ Score", color="#1d4ed8", edgecolor="#0f172a", capsize=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r['Region'].title()}\n(Prev: {r['Prevalence_Test (%)']:.2f}%)" for _, r in df_reg.iterrows()])
    ax1.set_ylim(0, 1.09)
    ax1.set_ylabel("Score (5-Seed Mean ± SD)")
    ax1.set_title("A) Macro-Regional Performance (Test 2021–2024)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    for i, r in df_reg.iterrows():
        ax1.text(i + w, r["F1_m"] + r["F1_s"] + 0.025, f"{r['F1_m']:.3f}",
                 ha="center", fontsize=8, fontweight="bold", color="#1d4ed8")

    # Panel B
    ax2 = fig.add_subplot(gs[1])
    df_cor["pair"] = df_cor.apply(lambda r: short_corridor(r["origin"], r["dest"]), axis=1)
    y_c = np.arange(len(df_cor))
    colors_cor = ["#dc2626" if bool(r["interdep"]) else "#2563eb" for _, r in df_cor.iterrows()]
    ax2.barh(y_c, df_cor["mean_alpha"], xerr=df_cor["std_alpha"], color=colors_cor,
             edgecolor="#0f172a", linewidth=0.7, capsize=2.5, height=0.64)
    ax2.set_yticks(y_c)
    ax2.set_yticklabels(df_cor["pair"], fontsize=8.1)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.84)
    ax2.set_xlabel(r"Mean Active-Outbreak Attention $\bar{\alpha}_{ij}$ (5 Seeds ± SD)")
    ax2.set_title("B) Top 10 Queen-Adjacent Attention Corridors", fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for i, r in df_cor.iterrows():
        ax2.text(r["mean_alpha"] + r["std_alpha"] + 0.013, i, f"{r['mean_alpha']:.3f}", va="center", fontsize=7.8)

    handles = [
        patches.Patch(facecolor="#2563eb", edgecolor="#0f172a", label="Intradepartmental"),
        patches.Patch(facecolor="#dc2626", edgecolor="#0f172a", label="Interdepartmental"),
    ]
    ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)

    out_path = OUT_DIR / "paper_fig_macrorregiones_gat_cb.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] {out_path}")


# ==============================================================================
# FIGURA 5: MAPA CARTOGRÁFICO LIMPIO (TOP 10 + LÍMITES DEPARTAMENTALES)
# ==============================================================================
def build_fig5_cartographic_map():
    geo_path = Path("data/geo/distritos_peru.geojson")
    if not geo_path.exists():
        print(f"[AVISO] No se encontró {geo_path}; omitiendo mapa.")
        return

    gdf = gpd.read_file(geo_path)
    gdf["IDDIST_STR"] = gdf["IDDIST"].astype(str).str.zfill(6)
    gdf["ubigeo_prov"] = gdf["IDPROV"].astype(str).str.zfill(4)
    gdf.loc[gdf["IDDIST_STR"].isin(["160109", "160114"]), "ubigeo_prov"] = "1608"

    gdf_prov = gdf.dissolve(by="ubigeo_prov").reset_index()
    gdf_dep = gdf.dissolve(by="NOMBDEP").reset_index()
    gdf_prov.loc[gdf_prov["ubigeo_prov"] == "1608", "NOMBPROV"] = "PUTUMAYO"
    gdf_prov["NOMBPROV_NORM"] = gdf_prov["NOMBPROV"].astype(str).str.upper().str.strip()

    centroids_utm = gdf_prov.to_crs(epsg=32718).geometry.centroid.to_crs(epsg=4326)
    gdf_prov["cx"] = centroids_utm.x
    gdf_prov["cy"] = centroids_utm.y

    df_cor = pd.read_csv("reports/q1_rev_top25_corredores_queen.csv").head(10)

    def norm(s):
        return str(s).upper().replace("Ñ", "N").replace("Á", "A").replace("É", "E").replace("Í", "I").replace("Ó", "O").replace("Ú", "U")

    def find_coords(label):
        m = re.match(r"(.+?)\s*\(([^)]+)\)", str(label).strip())
        if not m:
            return None
        tgt_p = norm(m.group(1).strip().replace("MARA\ufffdON", "MARANON").replace("MARA?ON", "MARANON"))
        d_pref = m.group(2).strip().upper()[:2]
        for _, row in gdf_prov.iterrows():
            if norm(row["NOMBPROV_NORM"]) == tgt_p and str(row["NOMBDEP"]).upper().startswith(d_pref):
                return (row["cx"], row["cy"])
        return None

    fig, ax = plt.subplots(figsize=(8.0, 9.2), dpi=300)
    gdf_prov.plot(ax=ax, color="#f8fafc", edgecolor="#e2e8f0", linewidth=0.35, zorder=1)
    gdf_dep.plot(ax=ax, facecolor="none", edgecolor="#64748b", linewidth=0.75, zorder=2)

    # Red Queen base muy tenue para no ensuciar el mapa
    import torch
    pt_path = Path("data/processed/graph_topology.pt")
    if pt_path.exists():
        gdata = torch.load(pt_path, map_location="cpu", weights_only=False)
        ei = gdata["edge_index"].numpy()
        ub_list = gdata["ubigeos"]
        cmap = gdf_prov.set_index("ubigeo_prov")[["cx", "cy"]].to_dict("index")
        cidx = {i: (cmap[u]["cx"], cmap[u]["cy"]) for i, u in enumerate(ub_list) if u in cmap}
        for u_i, v_i in ei.T:
            if u_i < v_i and u_i in cidx and v_i in cidx:
                ax.plot([cidx[u_i][0], cidx[v_i][0]], [cidx[u_i][1], cidx[v_i][1]],
                        color="#94a3b8", lw=0.28, alpha=0.22, zorder=2)

    # Offsets manuales limpios (dx, dy) para las 10 etiquetas sin solapamientos
    label_offsets = {
        1:  (0.65, -0.35),   # San Román -> Huancané (Puno)
        2:  (1.25, 0.95),   # Alto Amazonas -> Datem
        3:  (-0.65, 1.15),   # Zarumilla -> Tumbes
        4:  (0.95,  0.15),   # Padre Abad -> C. Portillo
        5:  (-1.95, -0.85),  # Huancabamba -> Lambayeque
        6:  (0.95, -0.25),   # Loreto -> Datem
        7:  (0.85,  0.85),   # La Convención -> La Mar
        8:  (-2.10, -0.95),  # Vilcas Huamán -> Huamanga
        9:  (1.05,  0.65),   # C. Portillo -> Ucayali
        10: (-2.05,  0.35),  # Huánuco -> Lauricocha
    }

    short_names = {
        1: "#1 San Román→Huancané (0.65)",
        2: "#2 Alto Amaz.→Datem (0.58)",
        3: "#3 Zarumilla→Tumbes (0.52)",
        4: "#4 P. Abad→C. Portillo (0.51)",
        5: "#5 Huancab.→Lambay. (0.49)",
        6: "#6 Loreto→Datem (0.48)",
        7: "#7 La Conv.→La Mar (0.47)",
        8: "#8 Vilcas H.→Huamanga (0.46)",
        9: "#9 C. Portillo→Ucayali (0.42)",
        10: "#10 Huánuco→Lauricocha (0.42)",
    }

    for _, r in df_cor.iterrows():
        rk = int(r["rank"])
        c1, c2 = find_coords(r["origin"]), find_coords(r["dest"])
        if not (c1 and c2):
            continue
        col = "#dc2626" if bool(r["interdep"]) else "#1d4ed8"
        lw = 1.6 + 2.8 * float(r["mean_alpha"])
        ax.annotate("", xy=c2, xytext=c1,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, alpha=0.9,
                                    connectionstyle="arc3,rad=0.14", shrinkA=2, shrinkB=2),
                    zorder=4)
        ax.scatter([c1[0], c2[0]], [c1[1], c2[1]], s=26, color=col, edgecolor="white", lw=0.7, zorder=5)

        dx, dy = label_offsets.get(rk, (0.6, 0.3))
        tx, ty = c2[0] + dx, c2[1] + dy
        ax.annotate(short_names[rk], xy=c2, xytext=(tx, ty),
                    fontsize=6.8, fontweight="bold", color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=0.8, alpha=0.93),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
                    zorder=6)

    ax.set_title("Top-10 Outbreak Attention Corridors on Corrected Queen Graph\n(196 Provinces, 525 Undirected Edges; 5-Seed Mean)",
                 fontweight="bold", pad=10)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_xlim(-82.5, -67.5)
    ax.set_ylim(-18.8, 0.5)
    ax.grid(linestyle=":", alpha=0.30)

    handles = [
        Line2D([0], [0], color="#64748b", lw=1.0, label="Departmental Borders"),
        Line2D([0], [0], color="#94a3b8", lw=0.8, alpha=0.6, label="Queen Graph (525 Edges)"),
        Line2D([0], [0], color="#1d4ed8", lw=2.4, label="Intradepartmental Corridor"),
        Line2D([0], [0], color="#dc2626", lw=2.4, label="Interdepartmental Corridor"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8)

    out_path = OUT_DIR / "11_mapa_cartografico_red_corredores_peru.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] {out_path}")


if __name__ == "__main__":
    build_fig2_baselines()
    build_fig4_macro_and_corridors()
    build_fig5_cartographic_map()
    print("\n[LISTO] Figuras v2 exportadas en:", OUT_DIR.resolve())