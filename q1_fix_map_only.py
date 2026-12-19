import json, unicodedata
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 300})

def norm_txt(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.upper().strip().split())

def extract_rings_and_centroid(geom):
    rings = []
    if not geom: return rings, None
    gtype, coords = geom.get("type"), geom.get("coordinates", [])
    if gtype == "Polygon":
        for r in coords:
            arr = np.asarray(r, dtype=float)
            if arr.ndim == 2 and len(arr) >= 3: rings.append(arr[:, :2])
    elif gtype == "MultiPolygon":
        for poly in coords:
            for r in poly:
                arr = np.asarray(r, dtype=float)
                if arr.ndim == 2 and len(arr) >= 3: rings.append(arr[:, :2])
    if not rings: return rings, None
    pts = np.vstack(rings)
    return rings, (float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])))

df_red = pd.read_csv("reports/tabla_metricas_red_oe3.csv")
df_corr = pd.read_csv("reports/q1_top25_corridors.csv")
edge_index = torch.load("data/processed/graph_topology.pt", weights_only=False)["edge_index"]

# Vulnerabilidad OOS real (2017-2024 vs Q3_train estacional por semana epidemiologica)
Y_raw = np.load("data/processed/tensor_eda_TNF.npy")[:, :, 0]
q3_tr = np.zeros((52, Y_raw.shape[1]), dtype=float)
for w in range(52):
    idx_w = [t for t in range(36, 912) if (t % 52) == w]
    q3_tr[w] = np.percentile(Y_raw[idx_w], 75, axis=0)
oos_hits = np.array([Y_raw[t] > np.maximum(q3_tr[t % 52], 5.0) for t in range(912, Y_raw.shape[0])])
oos_pct = 100.0 * np.mean(oos_hits, axis=0)
df_red["oos_vuln_pct"] = [float(oos_pct[int(i)]) for i in df_red["node_idx"]]

with open("data/external/peru_provincial_simple.geojson", "r", encoding="utf-8") as f: prov_geo = json.load(f)
with open("data/external/peru_departamental_simple.geojson", "r", encoding="utf-8") as f: dep_geo = json.load(f)

ubigeo_to_c, name_to_c, prov_polys = {}, {}, []
for feat in prov_geo["features"]:
    props = feat.get("properties", {})
    ubi = str(props.get("FIRST_IDPR") or props.get("IDPROV") or "").strip().zfill(4)[:4]
    p_n = norm_txt(props.get("NOMBPROV", ""))
    d_n = norm_txt(props.get("FIRST_NOMB") or props.get("NOMBDEP") or "")
    rings, cent = extract_rings_and_centroid(feat.get("geometry"))
    if cent:
        if ubi: ubigeo_to_c[ubi] = cent
        if p_n:
            name_to_c[p_n] = cent
            if d_n: name_to_c[f"{d_n}_{p_n}"] = cent
        prov_polys.append((rings, ubi, p_n))

dep_rings = []
for feat in dep_geo["features"]:
    r, _ = extract_rings_and_centroid(feat.get("geometry"))
    dep_rings.extend(r)

special = {"PUTUMAYO": (-72.85, -2.45)}
coords = {}
for _, row in df_red.iterrows():
    idx = int(row["node_idx"])
    u, p, d = str(row["ubigeo"]).strip().zfill(4)[:4], norm_txt(row["provincia"]), norm_txt(row["departamento"])
    if u in ubigeo_to_c: coords[idx] = ubigeo_to_c[u]
    elif f"{d}_{p}" in name_to_c: coords[idx] = name_to_c[f"{d}_{p}"]
    elif p in name_to_c: coords[idx] = name_to_c[p]
    elif p in special: coords[idx] = special[p]
    else:
        hit = next((v for k, v in name_to_c.items() if p and (p in k or k in p)), None)
        if hit is not None: coords[idx] = hit
        else:
            d_hits = [v for k, v in name_to_c.items() if d and k.startswith(d + "_")]
            coords[idx] = (float(np.mean([c[0] for c in d_hits])), float(np.mean([c[1] for c in d_hits]))) if d_hits else (-75.0, -10.0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19, 11.5))
brote_u = {str(r["ubigeo"]).strip().zfill(4)[:4]: float(r["oos_vuln_pct"]) for _, r in df_red.iterrows()}
brote_p = {norm_txt(r["provincia"]): float(r["oos_vuln_pct"]) for _, r in df_red.iterrows()}
vmin, vmax = float(df_red["oos_vuln_pct"].min()), float(df_red["oos_vuln_pct"].max())
cmap = plt.cm.YlOrRd

p1, c1, p2 = [], [], []
for rings, ubi, p_n in prov_polys:
    val = brote_u.get(ubi, brote_p.get(p_n, np.mean(df_red["oos_vuln_pct"])))
    nv = np.clip((val - vmin) / (vmax - vmin + 1e-6), 0.0, 1.0)
    for r in rings:
        p1.append(MplPolygon(r, closed=True)); c1.append(cmap(nv * 0.70 + 0.05)); p2.append(MplPolygon(r, closed=True))

ax1.add_collection(PatchCollection(p1, facecolors=c1, edgecolors="#bcaaa4", linewidths=0.35, alpha=0.70, zorder=1))
ax2.add_collection(PatchCollection(p2, facecolors="#f5f3ef", edgecolors="#cbd5e1", linewidths=0.40, alpha=0.95, zorder=1))

for r in dep_rings:
    ax1.plot(r[:, 0], r[:, 1], color="#64748b", lw=0.85, alpha=0.75, zorder=2)
    ax2.plot(r[:, 0], r[:, 1], color="#64748b", lw=0.90, alpha=0.80, zorder=2)

for ax in (ax1, ax2):
    ax.set_facecolor("#dceefb"); ax.set_xlim(-81.8, -68.2); ax.set_ylim(-18.7, 0.3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude (°W)", fontweight="bold"); ax.set_ylabel("Latitude (°S)", fontweight="bold")
    ax.grid(True, linestyle="--", color="#94a3b8", alpha=0.35)

src_e, dst_e = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()
for u, v in zip(src_e, dst_e):
    if u < v and u in coords and v in coords:
        ax1.plot([coords[u][0], coords[v][0]], [coords[u][1], coords[v][1]], color="#475569", alpha=0.25, lw=0.6, zorder=3)
        ax2.plot([coords[u][0], coords[v][0]], [coords[u][1], coords[v][1]], color="#94a3b8", alpha=0.30, lw=0.55, zorder=3)

valid_df = df_red[df_red["node_idx"].astype(int).isin(coords)].copy()
lons = [coords[int(i)][0] for i in valid_df["node_idx"]]
lats = [coords[int(i)][1] for i in valid_df["node_idx"]]
bet = valid_df["intermediacion_betweenness"].values
sizes = 28 + (bet / (np.max(bet) + 1e-6)) * 280
sc = ax1.scatter(lons, lats, c=valid_df["oos_vuln_pct"].values, s=sizes, cmap="YlOrRd",
                 vmin=vmin, vmax=vmax, edgecolors="#1e293b", lw=0.7, alpha=0.92, zorder=4)
cbar = plt.colorbar(sc, ax=ax1, fraction=0.038, pad=0.025)
cbar.set_label("Outbreak Frequency (% Weeks > Q3_train)", fontweight="bold")
ax1.set_title("A) Out-of-Sample Vulnerability (2017–2024) & Bridge Nodes (C_B)", fontweight="bold", pad=10)

ax2.scatter(lons, lats, c="#334155", s=22, edgecolors="white", lw=0.4, alpha=0.70, zorder=4)
seen, unique_rows = set(), []
for _, row in df_corr.iterrows():
    u, v = int(row["src_idx"]), int(row["dst_idx"])
    pair = tuple(sorted((u, v)))
    if pair not in seen: seen.add(pair); unique_rows.append(row)
    if len(unique_rows) >= 25: break

# Offsets hacia el interior del mapa para evitar cortes en los bordes
offsets = [(1.3, 0.55), (-4.9, 0.35), (1.1, 0.65), (-3.8, -0.55), (-4.9, -0.95)]
for rank, row in enumerate(unique_rows):
    u, v = int(row["src_idx"]), int(row["dst_idx"])
    if u in coords and v in coords:
        x1, y1 = coords[u]; x2, y2 = coords[v]
        col = "#dc2626" if bool(row["is_inter"]) else "#2563eb"
        lw = 2.4 if rank < 8 else 1.5
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.14", color=col, lw=lw, alpha=0.92), zorder=5)
        ax2.scatter([x1, x2], [y1, y2], c=col, s=50, edgecolors="white", lw=0.8, zorder=6)
        if rank < 5:
            xm, ym = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dx, dy = offsets[rank]
            s_lbl, d_lbl = str(row["src_name"]).split("(")[0].strip(), str(row["dst_name"]).split("(")[0].strip()
            ax2.annotate(f"#{rank+1}: {s_lbl} -> {d_lbl}\n(α = {row['alpha_mean']:.3f})",
                         xy=(xm, ym), xytext=(xm + dx, ym + dy),
                         fontsize=7.8, fontweight="bold", color="#0f172a",
                         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=1.1, alpha=0.95),
                         arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.1", color=col, lw=1.0), zorder=7)

l1 = mlines.Line2D([], [], color="#dc2626", lw=2.4, marker="o", label="Interdepartmental Corridor (5-Seed GAT)")
l2 = mlines.Line2D([], [], color="#2563eb", lw=2.2, marker="o", label="Intradepartmental Corridor (5-Seed GAT)")
l3 = mlines.Line2D([], [], color="#64748b", lw=1.2, label="Departmental Borders")
l4 = mlines.Line2D([], [], color="#94a3b8", lw=0.8, label="Queen Contiguity Graph (196 Provinces)")
ax2.legend(handles=[l1, l2, l3, l4], loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.8)
ax2.set_title("B) Top 25 Multi-Seed Learned Spatial Attention Corridors (5 Seeds)", fontweight="bold", pad=10)

plt.tight_layout()
plt.savefig("reports/figures/11_mapa_cartografico_red_corredores_peru.png", dpi=300)
plt.close()
print("[OK] 11_mapa_cartografico_red_corredores_peru.png actualizado")
