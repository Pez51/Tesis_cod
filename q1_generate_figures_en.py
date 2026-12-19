import os, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.collections import PatchCollection
import networkx as nx
import torch
from src.utils import load_config, load_pickle

os.makedirs("reports/figures", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

# ==============================================================================
# 1. FIGURA 1: ARQUITECTURA ST-GNN EN INGLÉS (EXACTA)
# ==============================================================================
def plot_fig1_architecture():
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=300)
    ax.set_xlim(0, 14); ax.set_ylim(0, 6.2); ax.axis("off")

    def draw_box(x, y, w, h, title, subtitle, fc="#F8FAFC", ec="#2563EB", lw=1.8):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.18",
                             facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(box)
        ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", fontsize=10, fontweight="bold", color="#0F172A")
        ax.text(x + w/2, y + h*0.30, subtitle, ha="center", va="center", fontsize=8.3, color="#334155")

    def draw_group(x, y, w, h, label, fc, ec):
        grp = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                             facecolor=fc, edgecolor=ec, linewidth=1.2, linestyle="--", alpha=0.55)
        ax.add_patch(grp)
        ax.text(x + w/2, y + h - 0.18, label, ha="center", va="top", fontsize=9.5, fontweight="bold", color=ec)

    def arrow(x1, y1, x2, y2, col="#475569"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=col, lw=1.6))

    # Groups
    draw_group(0.2, 0.4, 2.7, 5.4, "A) Causal Data & Graph", "#EFF6FF", "#2563EB")
    draw_group(3.2, 0.4, 3.6, 5.4, "B) Spatial GAT Encoder", "#F5F3FF", "#7C3AED")
    draw_group(7.1, 1.9, 2.4, 3.9, "C) Temporal Encoder", "#EEF2FF", "#4F46E5")
    draw_group(9.8, 2.3, 3.9, 3.5, "D) Multitask Heads & Q3 Gate", "#ECFDF5", "#059669")
    draw_group(7.1, 0.4, 6.6, 1.4, "E) Multi-Seed XAI & Out-of-Sample Networks", "#FFF1F2", "#E11D48")

    # Boxes
    draw_box(0.4, 3.5, 2.3, 1.6, "NOTI-MINSA Tensor", "1,304 wks x 196 prov x 17 feat\nTrain-only log1p & Z-score", "#FFFFFF", "#2563EB")
    draw_box(0.4, 1.6, 2.3, 1.5, "Queen Contiguity Graph", "N = 196 nodes, |E| = 1,078\nMean degree = 5.5", "#FFFFFF", "#2563EB")
    draw_box(0.4, 0.55, 2.3, 0.8, "Nodal Embedding", "e_i in R^8 (65,619 total params)", "#FFFFFF", "#475569")

    draw_box(3.4, 3.8, 3.2, 1.3, "Residual GAT1 (K = 2 heads)", "In-proj 25->64, LN + GELU\nLeakyReLU (0.2), Dropout 0.15", "#FFFFFF", "#7C3AED")
    draw_box(3.4, 2.2, 3.2, 1.3, "Skip GAT2 (K = 1 head)", "Concat [h1 || h0] -> 64\nGlobal Max-Pool g_t in R^64", "#FFFFFF", "#7C3AED")
    draw_box(3.4, 0.6, 3.2, 1.2, "5-Seed Attention Matrix A_t", "Mean +/- SD of alpha_ij\nOutbreak vs. basal weeks", "#FFFFFF", "#7C3AED")

    draw_box(7.3, 2.5, 2.0, 2.6, "1-Layer GRU +\nTemporal Attention", "Input [h2 || g_t] in R^128\nHidden H = 64, L = 8 wks\nContext z_t,i in R^64", "#FFFFFF", "#4F46E5")

    draw_box(10.0, 4.1, 3.5, 1.1, "Continuous Regressor Head", "MLP 64->32->1 (LN, GELU)\nPeak-Aware Huber (w = 2.5)", "#FFFFFF", "#059669")
    draw_box(10.0, 2.5, 3.5, 1.3, "Outbreak Head + Q3 Gate", "MLP 73->48->1 + Weighted Focal\nTrain-only Q3 & sigma_i gate", "#FFFFFF", "#059669")

    draw_box(7.3, 0.55, 2.9, 0.8, "Learned Attention Corridors", "Intra vs. Interdepartmental\n5-seed stability (mean +/- SD)", "#FFFFFF", "#E11D48")
    draw_box(10.5, 0.55, 3.0, 0.8, "OOS Vulnerability & Diagnostics", "Partial Spearman (2017-2024)\nDM HAC, Block-Boot, Moran's I", "#FFFFFF", "#E11D48")

    # Arrows
    arrow(2.7, 4.3, 3.4, 4.4, "#2563EB")
    arrow(2.7, 2.35, 3.4, 4.1, "#2563EB")
    arrow(2.7, 0.95, 3.4, 3.9, "#475569")
    arrow(5.0, 3.8, 5.0, 3.5, "#7C3AED")
    arrow(5.0, 3.8, 5.0, 1.8, "#7C3AED")
    arrow(6.6, 2.85, 7.3, 3.8, "#4F46E5")
    arrow(9.3, 4.2, 10.0, 4.6, "#059669")
    arrow(9.3, 3.4, 10.0, 3.15, "#059669")
    arrow(6.6, 1.0, 7.3, 0.95, "#E11D48")
    arrow(10.2, 0.95, 10.5, 0.95, "#E11D48")

    plt.tight_layout()
    plt.savefig("reports/figures/paper_fig1_architecture_en.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] paper_fig1_architecture_en.png")

# ==============================================================================
# 2. FIGURA 2: COMPARATIVA MULTI-SEMILLA EN INGLÉS (5 SEEDS MEAN +/- SD)
# ==============================================================================
def plot_fig2_baselines():
    models = ["ST-GNN\n(Full)", "w/o\nGate", "Pure GRU\n(w/o GAT)", "GCN+\nGRU", "GraphSAGE\n+GRU", "STGCN"]
    mae_m = [7.73, 7.73, 7.16, 7.87, 7.44, 7.21]
    mae_s = [0.27, 0.26, 0.16, 0.41, 0.16, 0.16]
    rec_m = [83.5, 76.2, 85.5, 83.5, 81.9, 85.2]
    rec_s = [0.9,  3.5,  1.2,  1.5,  2.2,  2.4]
    f1_m  = [0.762, 0.608, 0.796, 0.778, 0.786, 0.789]
    f1_s  = [0.027, 0.032, 0.011, 0.013, 0.007, 0.024]
    bri_m = [0.0835, 0.1437, 0.0812, 0.0780, 0.0823, 0.0778]
    bri_s = [0.0025, 0.0028, 0.0020, 0.0054, 0.0051, 0.0053]

    colors = ["#1D4ED8", "#DC2626", "#0284C7", "#0D9488", "#059669", "#D97706"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.5), dpi=300)
    panels = [
        (axes[0,0], mae_m, mae_s, "A) Mean Absolute Error (Lower is Better)", "MAE (Weekly Cases)", (0, 9.5)),
        (axes[0,1], rec_m, rec_s, "B) Outbreak Sensitivity / Recall ±1w (Higher is Better)", "Recall (%)", (60, 95)),
        (axes[1,0], f1_m,  f1_s,  "C) F1-Outbreak Score ±1w (Higher is Better)", "F1-Outbreak", (0.45, 0.90)),
        (axes[1,1], bri_m, bri_s, "D) Probability Calibration: Brier Score (Lower is Better)", "Brier Score", (0, 0.17)),
    ]
    x = np.arange(len(models))
    for ax, m, s, title, ylab, ylim in panels:
        bars = ax.bar(x, m, yerr=s, capsize=4, color=colors, edgecolor="#1E293B", linewidth=0.8, alpha=0.92)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels(models, fontsize=8.8)
        ax.set_ylim(*ylim); ax.grid(axis="y", linestyle="--", alpha=0.4)
        for b, val, sd in zip(bars, m, s):
            fmt = f"{val:.3f}" if val < 1 else f"{val:.2f}"
            ax.text(b.get_x() + b.get_width()/2, val + sd + (ylim[1]-ylim[0])*0.02, fmt,
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.suptitle("5-Seed Blind Test Performance (2021–2024, Mean ± SD): Ablations & Modern ST-GNN Baselines",
                 fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig("reports/figures/08_comparativa_baselines_oe4.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] 08_comparativa_baselines_oe4.png")

# ==============================================================================
# 3. FIGURA 3: ESTABILIDAD DE CORREDORES GAT EN 5 SEMILLAS (EN INGLÉS)
# ==============================================================================
def plot_fig3_corridors():
    labels = [
        "SANDIA (PUN) -> PUTUMAYO (LOR) [INTER]",
        "LIMA (LIM) -> CALLAO (CAL) [INTER]",
        "JAEN (CAJ) -> CUTERVO (CAJ) [INTRA]",
        "CHUCUITO (PUN) -> YUNGUYO (PUN) [INTRA]",
        "HUANUCO (HUA) -> YAROWILCA (HUA) [INTRA]",
        "JAEN (CAJ) -> SAN IGNACIO (CAJ) [INTRA]",
        "HUANCANE (PUN) -> MOHO (PUN) [INTRA]",
        "TUMBES (TUM) -> ZARUMILLA (TUM) [INTRA]"
    ]
    means = [0.3833, 0.3974, 0.4098, 0.4365, 0.4423, 0.4439, 0.4679, 0.5283]
    sds   = [0.0932, 0.0807, 0.1086, 0.0991, 0.1383, 0.1071, 0.0567, 0.1131]
    cols  = ["#DC2626" if "[INTER]" in l else "#2563EB" for l in labels]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    y = np.arange(len(labels))
    for i in range(len(labels)):
        ax.errorbar(means[i], y[i], xerr=sds[i], fmt="D", color=cols[i], ecolor=cols[i],
                    elinewidth=2.2, capsize=5, markersize=8, zorder=4)
        ax.text(means[i] + sds[i] + 0.012, y[i], f"{means[i]:.3f} ± {sds[i]:.3f}",
                va="center", fontsize=9, fontweight="bold", color="#1E293B")

    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Mean Outbreak Spatial Attention Weight (α_ij, 5 Seeds ± SD)", fontsize=10, fontweight="bold")
    ax.set_title("Stability of Top Learned Spatial Attention Corridors Across 5 Random Seeds",
                 fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(0.22, 0.76); ax.grid(axis="x", linestyle="--", alpha=0.45)
    p1 = mpatches.Patch(color="#2563EB", label="Intradepartmental Edge [INTRA]")
    p2 = mpatches.Patch(color="#DC2626", label="Interdepartmental Edge [INTER]")
    ax.legend(handles=[p1, p2], loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig("reports/figures/paper_fig_contraste_gat_basal_brote.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] paper_fig_contraste_gat_basal_brote.png")

# ==============================================================================
# 4. FIGURA 4: ESTRATIFICACIÓN MACRORREGIONAL Y CENTRALIDADES (EN INGLÉS)
# ==============================================================================
def plot_fig4_macroregions():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    # Panel A: Stratified performance by macroregion
    regs = ["Coast (Costa)", "Highlands (Sierra)", "Jungle (Selva)"]
    prec = [51.8, 41.0, 89.9]
    rec  = [83.9, 73.6, 91.4]
    f1b  = [64.0, 52.7, 90.6]
    x = np.arange(len(regs)); w = 0.25
    ax1.bar(x - w, prec, w, label="Precision (%)", color="#F59E0B")
    ax1.bar(x,     rec,  w, label="Recall (%)", color="#2563EB")
    ax1.bar(x + w, f1b,  w, label="F1-Outbreak (%)", color="#10B981")
    ax1.set_xticks(x); ax1.set_xticklabels(regs, fontsize=9.5)
    ax1.set_ylim(0, 108); ax1.set_ylabel("Percentage (%)", fontsize=10)
    ax1.set_title("A) Stratified Test Performance by Macroregion", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4); ax1.legend(loc="upper left", fontsize=8.8)

    # Panel B: Out-of-Sample Partial Spearman vs Centralities
    metrics = ["Betweenness\n(C_B)", "Closeness\n(C_C)", "PageRank\n(PR_i)", "Degree\n(k_i)", "Clustering\n(C_i)"]
    raw_rs  = [0.1964, 0.2621, 0.0891, 0.0719, -0.1332]
    part_rs = [0.2761, 0.2754, 0.1302, 0.1034, -0.1778]
    xm = np.arange(len(metrics)); wm = 0.34
    ax2.bar(xm - wm/2, raw_rs,  wm, label="Spearman r_s (OOS 2017–2024)", color="#64748B")
    ax2.bar(xm + wm/2, part_rs, wm, label="Partial r_s (Caseload Adjusted)", color="#0F4C81")
    ax2.axhline(0, color="#1E293B", lw=1.0)
    ax2.set_xticks(xm); ax2.set_xticklabels(metrics, fontsize=9)
    ax2.set_ylim(-0.26, 0.36); ax2.set_ylabel("Rank Correlation with OOS Vulnerability", fontsize=10)
    ax2.set_title("B) OOS Vulnerability vs. Centralities (Bonferroni α=0.01)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4); ax2.legend(loc="upper right", fontsize=8.5)
    for i, val in enumerate(part_rs):
        if i in (0, 1):
            ax2.text(xm[i] + wm/2, val + 0.012, "*", ha="center", fontsize=14, fontweight="bold", color="#DC2626")

    plt.tight_layout()
    plt.savefig("reports/figures/paper_fig_macrorregiones_gat_cb.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] paper_fig_macrorregiones_gat_cb.png")

# ==============================================================================
# 5. FIGURA 5: MAPA CARTOGRÁFICO EN INGLÉS (VULN OOS + CORREDORES MULTI-SEMILLA)
# ==============================================================================
def plot_fig5_map():
    cfg = load_config()
    proc = cfg["paths"]["processed_dir"]
    tensor = np.load(os.path.join(proc, "tensor_eda_TNF.npy"))
    graph_data = torch.load(os.path.join(proc, "graph_topology.pt"), weights_only=False)
    meta = load_pickle(os.path.join(proc, "metadata.pkl"))
    time_index = meta["time_index"]
    ubigeos = meta["ubigeos"]
    N = len(ubigeos)

    # Causal OOS vulnerability (2017-2024 vs Q3_train)
    train_end = 912
    q3_tr = np.zeros((53, N), dtype=np.float32)
    for s in range(1, 54):
        idx_s = [t for t in range(train_end) if time_index[t][1] == s]
        if idx_s:
            q3_tr[s-1] = np.percentile(tensor[idx_s, :, 0], 75, axis=0)
    q3_full = np.stack([q3_tr[time_index[t][1]-1] for t in range(len(time_index))], axis=0)
    vuln_oos = np.mean((tensor[train_end:, :, 0] > q3_full[train_end:]) & (tensor[train_end:, :, 0] >= 5.0), axis=0) * 100.0

    ei = graph_data["edge_index"].numpy()
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for u, v in zip(ei[0], ei[1]):
        if u != v: G.add_edge(int(u), int(v))
    bet = nx.betweenness_centrality(G)

    with open("data/external/peru_provincial_simple.geojson", "r", encoding="utf-8") as f:
        prov_geo = json.load(f)
    with open("data/external/peru_departamental_simple.geojson", "r", encoding="utf-8") as f:
        dep_geo = json.load(f)

    ubi_to_idx = {str(u).zfill(4)[:4]: i for i, u in enumerate(ubigeos)}
    centroids = {}
    patches_list, vals_list = [], []

    for feat in prov_geo["features"]:
        props = feat["properties"]
        ubi = str(props.get("FIRST_IDPR") or props.get("IDPROV") or props.get("CODPROV") or "").strip().zfill(4)[:4]
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        all_pts = []
        for poly in polys:
            ring = poly[0]
            arr = np.array(ring)
            patches_list.append(Polygon(arr, closed=True))
            vals_list.append(vuln_oos[ubi_to_idx[ubi]] if ubi in ubi_to_idx else np.nan)
            all_pts.append(arr)
        if ubi in ubi_to_idx and all_pts:
            pts_cat = np.vstack(all_pts)
            centroids[ubi_to_idx[ubi]] = (np.mean(pts_cat[:, 0]), np.mean(pts_cat[:, 1]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 7.2), dpi=300)
    cmap = plt.cm.YlOrRd
    pc1 = PatchCollection(patches_list, cmap=cmap, edgecolor="#94A3B8", linewidths=0.25)
    pc1.set_array(np.nan_to_num(vals_list, nan=np.nanmean(vals_list)))
    ax1.add_collection(pc1)
    plt.colorbar(pc1, ax=ax1, fraction=0.035, pad=0.02, label="OOS Outbreak Frequency (% Weeks > Q3_train)")

    for feat in dep_geo["features"]:
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            arr = np.array(poly[0])
            ax1.plot(arr[:,0], arr[:,1], color="#334155", lw=0.6, alpha=0.6)
            ax2.plot(arr[:,0], arr[:,1], color="#475569", lw=0.6, alpha=0.6)

    for idx, (cx, cy) in centroids.items():
        ax1.scatter(cx, cy, s=15 + bet[idx]*420, color="#0F172A", alpha=0.65, zorder=5)

    ax1.set_title("A) Out-of-Sample Vulnerability (2017–2024) & Bridge Nodes (C_B)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Longitude (°W)"); ax1.set_ylabel("Latitude (°S)")
    ax1.set_aspect("equal"); ax1.autoscale_view()

    # Panel B: Queen edges + Top 5-seed GAT corridors
    pc2 = PatchCollection([Polygon(p.get_xy(), closed=True) for p in patches_list],
                          facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidths=0.25)
    ax2.add_collection(pc2)
    for u, v in G.edges():
        if u in centroids and v in centroids:
            ax2.plot([centroids[u][0], centroids[v][0]], [centroids[u][1], centroids[v][1]],
                     color="#94A3B8", lw=0.35, alpha=0.45, zorder=2)

    top_pairs = [
        ("TUMBES", "ZARUMILLA", 0.528, False),
        ("HUANCANE", "MOHO", 0.468, False),
        ("JAEN", "SAN IGNACIO", 0.444, False),
        ("HUANUCO", "YAROWILCA", 0.442, False),
        ("CHUCUITO", "YUNGUYO", 0.437, False),
        ("LIMA", "CALLAO", 0.397, True),
        ("SANDIA", "PUTUMAYO", 0.383, True),
    ]
    cat = meta.get("provinces_catalog", [])
    pname_to_idx = {str(c.get("provincia","")).upper(): i for i, c in enumerate(cat)}
    for o, d, val, is_inter in top_pairs:
        u, v = pname_to_idx.get(o), pname_to_idx.get(d)
        if u in centroids and v in centroids:
            col = "#DC2626" if is_inter else "#2563EB"
            ax2.annotate("", xy=centroids[v], xytext=centroids[u],
                         arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, alpha=0.9), zorder=6)

    p1 = mpatches.Patch(color="#2563EB", label="Top Intradepartmental Attention Corridor")
    p2 = mpatches.Patch(color="#DC2626", label="Top Interdepartmental Attention Corridor")
    ax2.legend(handles=[p1, p2], loc="lower left", fontsize=8.5, frameon=True)
    ax2.set_title("B) Multi-Seed Learned Spatial Attention Corridors (5 Seeds)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Longitude (°W)"); ax2.set_ylabel("Latitude (°S)")
    ax2.set_aspect("equal"); ax2.autoscale_view()

    plt.tight_layout()
    plt.savefig("reports/figures/11_mapa_cartografico_red_corredores_peru.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] 11_mapa_cartografico_red_corredores_peru.png")

if __name__ == "__main__":
    plot_fig1_architecture()
    plot_fig2_baselines()
    plot_fig3_corridors()
    plot_fig4_macroregions()
    plot_fig5_map()
    print("\nAll 5 English Q1 figures generated in reports/figures/")


