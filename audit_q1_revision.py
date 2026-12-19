#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_q1_revision.py — Auditoría integral para responder al Major Revision Q1
Ejecutar desde la raíz de Tesis_cod:
    python audit_q1_revision.py
"""

import os
import glob
import pickle
import warnings
import numpy as np
import pandas as pd
import torch
import networkx as nx
from scipy.stats import spearmanr, norm
from scipy.ndimage import maximum_filter1d

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
GEO_PATH = os.path.join(BASE_DIR, "data", "geo", "distritos_peru.geojson")
MODELS_DIR = os.path.join(BASE_DIR, "models_saved")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

TRAIN_START, TRAIN_END = 36, 912
VAL_START, VAL_END = 912, 1108
TEST_START, TEST_END = 1108, 1304
MIN_CASES = 5.0

MACROREGIONS_MAP = {
    "01": "SELVA", "02": "SIERRA", "03": "SIERRA", "04": "SIERRA",
    "05": "SIERRA", "06": "SIERRA", "07": "COSTA", "08": "SIERRA",
    "09": "SIERRA", "10": "SIERRA", "11": "COSTA", "12": "SIERRA",
    "13": "COSTA", "14": "COSTA", "15": "COSTA", "16": "SELVA",
    "17": "SELVA", "18": "COSTA", "19": "SIERRA", "20": "COSTA",
    "21": "SIERRA", "22": "SELVA", "23": "COSTA", "24": "COSTA",
    "25": "SELVA",
}


# ==============================================================================
# 1. AUDITORÍA DEL GRAFO QUEEN (Caso Sandia -> Putumayo)
# ==============================================================================
def audit_queen_graph(meta):
    print("\n" + "=" * 72)
    print("[1/4] AUDITORÍA DEL GRAFO QUEEN (Verificando Sandia -> Putumayo)")
    print("=" * 72)

    graph_path = os.path.join(PROC_DIR, "graph_topology.pt")
    if not os.path.exists(graph_path):
        print(f"[AVISO] No existe {graph_path}")
        return None

    g = torch.load(graph_path, map_location="cpu", weights_only=False)
    edge_index = g["edge_index"].numpy()
    ubigeos = meta["ubigeos"]
    cat = {c["ubigeo_prov"]: f"{c['provincia']} ({c['departamento']})" for c in meta["provinces_catalog"]}

    src, dst = edge_index[0], edge_index[1]
    non_self = [(int(u), int(v)) for u, v in zip(src, dst) if u != v]
    self_loops = sum(1 for u, v in zip(src, dst) if u == v)
    undirected = set(tuple(sorted((u, v))) for u, v in non_self)

    print(f"Nodos: {len(ubigeos)} | Arcos totales en edge_index: {len(src)}")
    print(f"Self-loops: {self_loops} | Arcos dirigidos (u!=v): {len(non_self)}")
    print(f"Aristas no dirigidas únicas: {len(undirected)} | Grado medio: {2*len(undirected)/len(ubigeos):.2f}")

    # Verificar Sandia (2112) y Putumayo (1608)
    u2i = meta["ubigeo_to_idx"]
    if "2112" in u2i and "1608" in u2i:
        i_san, i_put = u2i["2112"], u2i["1608"]
        connected = (i_san, i_put) in set(non_self) or (i_put, i_san) in set(non_self)
        print(f"¿Sandia (2112) y Putumayo (1608) conectadas en graph_topology.pt?: {connected}")

    # Contrastar contra geometría Queen real si existe geopandas y geojson
    if os.path.exists(GEO_PATH):
        try:
            import geopandas as gpd
            gdf = gpd.read_file(GEO_PATH)
            # Detectar columna de ubigeo
            prov_col = None
            for col in gdf.columns:
                if col == "geometry":
                    continue
                s = gdf[col].dropna().astype(str).str.strip().str.zfill(6).str[:4]
                if s.isin(set(ubigeos)).sum() > 100:
                    gdf["ubigeo_prov"] = s
                    prov_col = "ubigeo_prov"
                    break
            if prov_col:
                gdf_prov = gdf.dissolve(by="ubigeo_prov").reset_index()
                gdf_prov = gdf_prov[gdf_prov["ubigeo_prov"].isin(set(ubigeos))].copy()
                geom_map = dict(zip(gdf_prov["ubigeo_prov"], gdf_prov["geometry"]))

                non_queen = []
                for u, v in sorted(undirected):
                    uu, vv = ubigeos[u], ubigeos[v]
                    if uu in geom_map and vv in geom_map:
                        if not geom_map[uu].touches(geom_map[vv]) and not geom_map[uu].intersects(geom_map[vv]):
                            non_queen.append({
                                "u_idx": u, "v_idx": v,
                                "ubigeo_u": uu, "prov_u": cat.get(uu, uu),
                                "ubigeo_v": vv, "prov_v": cat.get(vv, vv),
                            })
                df_nq = pd.DataFrame(non_queen)
                out_nq = os.path.join(REPORTS_DIR, "audit_aristas_no_queen.csv")
                df_nq.to_csv(out_nq, index=False)
                print(f"Aristas NO contiguas bajo Queen real: {len(df_nq)} (guardado en {out_nq})")
                if len(df_nq) > 0:
                    print(df_nq.head(15).to_string(index=False))
        except Exception as e:
            print(f"[AVISO geopandas] {e}")

    return non_self


# ==============================================================================
# 2. AUDITORÍA EXACTA DE Q3 Y PREVALENCIA REGIONAL (Train / Val / Test)
# ==============================================================================
def audit_q3_and_prevalence(Y_cases, weeks, meta):
    print("\n" + "=" * 72)
    print("[2/4] AUDITORÍA DE Q3 Y PREVALENCIA DE BROTES POR MACROREGIÓN")
    print("=" * 72)

    T, N = Y_cases.shape
    ubigeos = meta["ubigeos"]
    regions = np.array([MACROREGIONS_MAP.get(u[:2], "OTRO") for u in ubigeos])

    # Recalcular Q3 estrictamente en Train (t=36..911) igual que step01_etl.py
    q3_train = np.zeros((53, N), dtype=np.float32)
    q3_smooth = np.zeros((53, N), dtype=np.float32)
    q90_train = np.zeros((53, N), dtype=np.float32)

    Y_tr = Y_cases[TRAIN_START:TRAIN_END]
    w_tr = weeks[TRAIN_START:TRAIN_END]

    for s in range(1, 54):
        idx_s = (w_tr == s)
        if np.any(idx_s):
            q3_train[s - 1] = np.percentile(Y_tr[idx_s], 75, axis=0)
            q90_train[s - 1] = np.percentile(Y_tr[idx_s], 90, axis=0)
        # Ventana suavizada +-1 semana (wrapping 1..53)
        s_prev = 53 if s == 1 else s - 1
        s_next = 1 if s == 53 else s + 1
        idx_sm = np.isin(w_tr, [s_prev, s, s_next])
        if np.any(idx_sm):
            q3_smooth[s - 1] = np.percentile(Y_tr[idx_sm], 75, axis=0)

    print(f"Celdas Q3==0: {(q3_train==0).sum()} / {q3_train.size} ({100*(q3_train==0).mean():.2f}%)")
    print(f"Celdas Q3<5 : {(q3_train<5).sum()} / {q3_train.size} ({100*(q3_train<5).mean():.2f}%)")

    rows = []
    splits = [
        ("Train (2000-2017)", TRAIN_START, TRAIN_END),
        ("Val (2017-2021)", VAL_START, VAL_END),
        ("Test (2021-2024)", TEST_START, TEST_END),
    ]
    for s_name, t0, t1 in splits:
        y_blk = Y_cases[t0:t1]
        w_blk = weeks[t0:t1]
        q3_blk = np.stack([q3_train[w - 1] for w in w_blk], axis=0)
        q3s_blk = np.stack([q3_smooth[w - 1] for w in w_blk], axis=0)
        q90_blk = np.stack([q90_train[w - 1] for w in w_blk], axis=0)

        ob_q3 = (y_blk > q3_blk) & (y_blk >= MIN_CASES)
        ob_q3s = (y_blk > q3s_blk) & (y_blk >= MIN_CASES)
        ob_q90 = (y_blk > q90_blk) & (y_blk >= MIN_CASES)

        for reg in ["GLOBAL", "COSTA", "SIERRA", "SELVA"]:
            mask = slice(None) if reg == "GLOBAL" else (regions == reg)
            rows.append({
                "Split": s_name,
                "Region": reg,
                "Prev_Q3_Weekly (%)": round(100 * ob_q3[:, mask].mean(), 2),
                "Prev_Q3_Smooth3w (%)": round(100 * ob_q3s[:, mask].mean(), 2),
                "Prev_Q90_Weekly (%)": round(100 * ob_q90[:, mask].mean(), 2),
                "Mean_Cases": round(float(y_blk[:, mask].mean()), 2),
            })

    df_prev = pd.DataFrame(rows)
    out_prev = os.path.join(REPORTS_DIR, "audit_q3_prevalencia.csv")
    df_prev.to_csv(out_prev, index=False)
    print(df_prev.to_string(index=False))
    print(f"[GUARDADO] {out_prev}")
    return q3_train


# ==============================================================================
# 3. PRUEBAS ESTADÍSTICAS: DM-HAC (lags 4,8,12) y BLOCK BOOTSTRAP (blocks 4,8,12)
# ==============================================================================
def dm_hac(loss_a_t, loss_b_t, lag=4):
    d = np.asarray(loss_a_t, dtype=float) - np.asarray(loss_b_t, dtype=float)
    T = len(d)
    d_bar = np.mean(d)
    dc = d - d_bar
    gamma0 = np.dot(dc, dc) / T
    var_nw = gamma0
    for l in range(1, min(lag, T - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        gamma_l = np.dot(dc[l:], dc[:-l]) / T
        var_nw += 2.0 * w * gamma_l
    se = np.sqrt(max(var_nw / T, 1e-12))
    stat = d_bar / se
    p_val = 2.0 * (1.0 - norm.cdf(abs(stat)))
    return float(stat), float(p_val)


def eval_tol1_week(y_true_bin, y_pred_bin):
    # Tolerancia +-1 semana sobre eje temporal (T, N)
    yt = y_true_bin.astype(int)
    yp = y_pred_bin.astype(int)
    yt_dil = maximum_filter1d(yt, size=3, axis=0, mode="constant", cval=0)
    yp_dil = maximum_filter1d(yp, size=3, axis=0, mode="constant", cval=0)
    tp_p = (yp & yt_dil).sum()
    tp_r = (yt & yp_dil).sum()
    prec = tp_p / max(yp.sum(), 1)
    rec = tp_r / max(yt.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return float(prec * 100), float(rec * 100), float(f1)


def block_bootstrap_metrics(y_true_bin, y_pred_bin, y_true_cases, y_pred_cases, block_len=4, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    T = y_true_bin.shape[0]
    n_blocks = int(np.ceil(T / block_len))
    f1s, precs, recs, maes_ob = [], [], [], []
    for _ in range(n_boot):
        starts = rng.integers(0, max(T - block_len + 1, 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_len, T)) for s in starts])[:T]
        yt_b = y_true_bin[idx]
        yp_b = y_pred_bin[idx]
        p, r, f1 = eval_tol1_week(yt_b, yp_b)
        f1s.append(f1)
        precs.append(p)
        recs.append(r)
        ob_m = yt_b == 1
        if np.any(ob_m):
            maes_ob.append(np.mean(np.abs(y_true_cases[idx][ob_m] - y_pred_cases[idx][ob_m])))
    return {
        "f1_ci": (float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))),
        "prec_ci": (float(np.percentile(precs, 2.5)), float(np.percentile(precs, 97.5))),
        "rec_ci": (float(np.percentile(recs, 2.5)), float(np.percentile(recs, 97.5))),
        "mae_ob_ci": (float(np.percentile(maes_ob, 2.5)), float(np.percentile(maes_ob, 97.5))) if maes_ob else (np.nan, np.nan),
    }


def morans_i(values, edges_non_self, N=196, n_perm=999, seed=42):
    x = np.asarray(values, dtype=float)
    z = x - x.mean()
    denom = np.sum(z ** 2)
    if denom < 1e-12:
        return 0.0, 0.0, 1.0
    W = np.zeros((N, N), dtype=float)
    for u, v in edges_non_self:
        W[u, v] = 1.0
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    W = W / row_sums
    S0 = W.sum()
    I_obs = (N / S0) * float(z @ W @ z) / denom

    rng = np.random.default_rng(seed)
    perm_I = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        zp = rng.permutation(z)
        perm_I[k] = (N / S0) * float(zp @ W @ zp) / denom
    sd = np.std(perm_I, ddof=1)
    Z_val = (I_obs - np.mean(perm_I)) / max(sd, 1e-12)
    p_val = (np.sum(np.abs(perm_I) >= abs(I_obs)) + 1.0) / (n_perm + 1.0)
    return float(I_obs), float(Z_val), float(p_val)


# ==============================================================================
# 4. VULNERABILIDAD ESTRICTA OUT-OF-SAMPLE (Test 2021-2024 vs 2017-2024)
# ==============================================================================
def audit_vulnerability(Y_cases, weeks, q3_train, edges_non_self, meta):
    print("\n" + "=" * 72)
    print("[3/4] AUDITORÍA DE VULNERABILIDAD Y COLINEALIDAD DE CENTRALIDADES")
    print("=" * 72)

    N = len(meta["ubigeos"])
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(edges_non_self)

    cent_df = pd.DataFrame({
        "Betweenness": pd.Series(nx.betweenness_centrality(G)),
        "Closeness": pd.Series(nx.closeness_centrality(G)),
        "Degree": pd.Series(dict(G.degree())),
        "Clustering": pd.Series(nx.clustering(G)),
        "PageRank": pd.Series(nx.pagerank(G, alpha=0.85)),
    })

    print("Matriz de correlación (Spearman) entre centralidades:")
    print(cent_df.corr(method="spearman").round(3).to_string())

    caseload_train = np.log1p(Y_cases[TRAIN_START:TRAIN_END].mean(axis=0))

    windows = [
        ("Out-of-Training (2017-2024, t>=912)", VAL_START, TEST_END),
        ("Strict Test (2021-2024, t>=1108)", TEST_START, TEST_END),
        ("Post-COVID Test (2022-2024, t>=1160)", 1160, TEST_END),
    ]

    rows = []
    rng = np.random.default_rng(42)
    for w_name, t0, t1 in windows:
        y_blk = Y_cases[t0:t1]
        wk_blk = weeks[t0:t1]
        q3_blk = np.stack([q3_train[w - 1] for w in wk_blk], axis=0)
        vuln = ((y_blk > q3_blk) & (y_blk >= MIN_CASES)).mean(axis=0)

        for col in cent_df.columns:
            x = cent_df[col].values
            rs, p = spearmanr(x, vuln)
            # Partial Spearman controlling for caseload_train
            rx = pd.Series(x).rank().values
            ry = pd.Series(vuln).rank().values
            rz = pd.Series(caseload_train).rank().values
            res_x = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
            res_y = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
            prs, pp = spearmanr(res_x, res_y)

            # Bootstrap 95% CI para partial rs
            boot_prs = []
            for _ in range(1000):
                b_idx = rng.integers(0, N, size=N)
                bx, by, bz = pd.Series(x[b_idx]).rank().values, pd.Series(vuln[b_idx]).rank().values, pd.Series(caseload_train[b_idx]).rank().values
                brx = bx - np.polyval(np.polyfit(bz, bx, 1), bz)
                bry = by - np.polyval(np.polyfit(bz, by, 1), bz)
                boot_prs.append(spearmanr(brx, bry)[0])
            ci_lo, ci_hi = np.percentile(boot_prs, [2.5, 97.5])

            rows.append({
                "Window": w_name,
                "Metric": col,
                "Spearman_rs": round(float(rs), 4),
                "p_val": f"{p:.2e}",
                "Partial_rs": round(float(prs), 4),
                "Partial_p": f"{pp:.2e}",
                "Partial_95CI": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            })

    df_v = pd.DataFrame(rows)
    out_v = os.path.join(REPORTS_DIR, "audit_vulnerabilidad_estricta.csv")
    df_v.to_csv(out_v, index=False)
    print("\nResultados de vulnerabilidad por ventana:")
    print(df_v.to_string(index=False))
    print(f"[GUARDADO] {out_v}")


# ==============================================================================
# 5. INVENTARIO DE ARTEFACTOS GUARDADOS + MORAN EN INCIDENCIA CRUDA
# ==============================================================================
def main():
    meta_path = os.path.join(PROC_DIR, "metadata.pkl")
    pq_path = os.path.join(PROC_DIR, "df_master_weekly.parquet")
    if not os.path.exists(meta_path) or not os.path.exists(pq_path):
        raise FileNotFoundError("Ejecuta este script desde la raíz de Tesis_cod donde existe data/processed/")

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    df_m = pd.read_parquet(pq_path)
    N = len(meta["ubigeos"])

    # Reconstruir matriz exacta (T, N) de ep_men5 y semanas epidemiológicas
    piv = df_m.pivot(index=["ano", "semana"], columns="ubigeo_prov", values="ep_men5")
    idx = pd.MultiIndex.from_tuples([tuple(x) for x in meta["time_index"]], names=["ano", "semana"])
    Y_cases = piv.reindex(index=idx, columns=meta["ubigeos"]).fillna(0.0).values.astype(np.float32)
    weeks = np.array([int(x[1]) for x in meta["time_index"]], dtype=int)

    edges_non_self = audit_queen_graph(meta)
    q3_train = audit_q3_and_prevalence(Y_cases, weeks, meta)

    if edges_non_self:
        audit_vulnerability(Y_cases, weeks, q3_train, edges_non_self, meta)

        print("\n" + "=" * 72)
        print("[4/4] MORAN'S I EN INCIDENCIA CRUDA TEST Y BASELINE PERSISTENCE")
        print("=" * 72)
        y_test_mean = Y_cases[TEST_START:TEST_END].mean(axis=0)
        I_raw, Z_raw, p_raw = morans_i(y_test_mean, edges_non_self, N=N)
        print(f"Incidencia cruda Test (media 2021-2024): I = {I_raw:.4f}, Z = {Z_raw:.2f}, p = {p_raw:.4f}")

        # Residuos Persistence
        res_pers = (Y_cases[TEST_START:TEST_END] - Y_cases[TEST_START - 1:TEST_END - 1]).mean(axis=0)
        I_p, Z_p, p_p = morans_i(res_pers, edges_non_self, N=N)
        print(f"Residuos Persistence (Test):             I = {I_p:.4f}, Z = {Z_p:.2f}, p = {p_p:.4f}")

    # Inventario de modelos/predicciones disponibles para el siguiente paso
    print("\n[INVENTARIO] Archivos en models_saved/:")
    if os.path.exists(MODELS_DIR):
        for f in sorted(os.listdir(MODELS_DIR)):
            print("  -", f)
    else:
        print("  (carpeta models_saved no encontrada)")


if __name__ == "__main__":
    main()