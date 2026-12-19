#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_q1_full_revision.py
Evaluación completa multi-semilla (5 semillas) sobre el grafo Queen corregido
para responder a todas las observaciones del Major Revision Q1.
"""

import os
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, ChebConv
from scipy.ndimage import maximum_filter1d
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge

try:
    from xgboost import XGBRegressor, XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

SEEDS = [42, 101, 202, 303, 404]
TRAIN_START, TRAIN_END = 36, 912
VAL_START, VAL_END = 912, 1108
TEST_START, TEST_END = 1108, 1304
L = 8
MIN_CASES = 5.0
W_POS = 3.14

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
# 1. CARGA Y NORMALIZACIÓN SIN FUGA DE DATOS
# ==============================================================================
def load_all_data():
    with open(os.path.join(PROC_DIR, "metadata.pkl"), "rb") as f:
        meta = pickle.load(f)
    g = torch.load(os.path.join(PROC_DIR, "graph_topology.pt"), map_location="cpu", weights_only=False)
    edge_index = g["edge_index"]

    ubigeos = meta["ubigeos"]
    u2i = meta["ubigeo_to_idx"]
    time_index = meta["time_index"]
    T, N, F = len(time_index), len(ubigeos), 17

    tensor_path = os.path.join(PROC_DIR, "tensor_eda_TNF.npy")
    if os.path.exists(tensor_path):
        raw_tensor = np.load(tensor_path).astype(np.float32)
    else:
        df = pd.read_parquet(os.path.join(PROC_DIR, "df_master_weekly.parquet"))
        t2i = {tuple(ti): i for i, ti in enumerate(time_index)}
        base = np.zeros((T, N, 6), dtype=np.float32)
        for row in df.itertuples(index=False):
            ti = t2i.get((int(row.ano), int(row.semana)))
            ni = u2i.get(str(row.ubigeo_prov))
            if ti is not None and ni is not None:
                base[ti, ni] = [row.ep_men5, row.hosp_men5, row.def_men5, row.ep_may5, row.hosp_may5, row.def_may5]
        raw_tensor = np.zeros((T, N, F), dtype=np.float32)
        raw_tensor[:, :, 0:6] = base
        raw_tensor[1:, :, 6] = base[1:, :, 0] - base[:-1, :, 0]
        raw_tensor[1:, :, 7] = raw_tensor[1:, :, 6] - raw_tensor[:-1, :, 6]
        raw_tensor[:, :, 8] = base[:, :, 1] / (base[:, :, 0] + 1.0)
        raw_tensor[:, :, 9] = base[:, :, 2] / (base[:, :, 0] + 1.0)
        for t in range(T):
            s0 = max(0, t - 4)
            raw_tensor[t, :, 10] = base[s0:t + 1, :, 0].mean(axis=0)
            raw_tensor[t, :, 11] = base[s0:t + 1, :, 0].std(axis=0)
        raw_tensor[:, :, 12] = base[:, :, 0] / (raw_tensor[:, :, 10] + 1.0)
        for t_i, (_, sem) in enumerate(time_index):
            raw_tensor[t_i, :, 13] = np.sin(2 * np.pi * sem / 53.0)
            raw_tensor[t_i, :, 14] = np.cos(2 * np.pi * sem / 53.0)
        dep_dict = {}
        for idx, u in enumerate(ubigeos):
            dep_dict.setdefault(u[:2], []).append(idx)
        for _, idxs in dep_dict.items():
            raw_tensor[1:, idxs, 15] = base[:-1, idxs, 0].mean(axis=1, keepdims=True)
        raw_tensor[2:, :, 16] = base[:-2, :, 0]

    Y_cases = raw_tensor[:, :, 0].copy()
    weeks = np.array([int(x[1]) for x in time_index], dtype=int)

    # Q3 estrictamente sobre Train (t=36..911)
    q3_train = np.zeros((53, N), dtype=np.float32)
    for s in range(1, 54):
        m = (weeks[TRAIN_START:TRAIN_END] == s)
        if np.any(m):
            q3_train[s - 1] = np.percentile(Y_cases[TRAIN_START:TRAIN_END][m], 75, axis=0)
    sigma_train = np.maximum(Y_cases[TRAIN_START:TRAIN_END].std(axis=0), 1.0)

    # Estandarización log1p + Z-score solo Train
    norm_tensor = raw_tensor.copy()
    norm_tensor[:, :, 0:6] = np.log1p(np.maximum(norm_tensor[:, :, 0:6], 0.0))
    mu_tr = norm_tensor[TRAIN_START:TRAIN_END].mean(axis=(0, 1), keepdims=True)
    sd_tr = norm_tensor[TRAIN_START:TRAIN_END].std(axis=(0, 1), keepdims=True)
    sd_tr = np.where(sd_tr < 1e-5, 1.0, sd_tr)
    norm_tensor = (norm_tensor - mu_tr) / sd_tr

    mu_y = float(mu_tr[0, 0, 0])
    sd_y = float(sd_tr[0, 0, 0])

    # Targets binarios
    q3_all = np.stack([q3_train[w - 1] for w in weeks], axis=0)
    Y_bin = ((Y_cases > q3_all) & (Y_cases >= MIN_CASES)).astype(np.float32)
    regions = np.array([MACROREGIONS_MAP.get(u[:2], "SIERRA") for u in ubigeos])

    return {
        "raw": raw_tensor, "norm": norm_tensor, "Y_cases": Y_cases, "Y_bin": Y_bin,
        "Y_reg_norm": norm_tensor[:, :, 0], "weeks": weeks, "q3_train": q3_train,
        "q3_all": q3_all, "sigma_train": sigma_train, "mu_y": mu_y, "sd_y": sd_y,
        "edge_index": edge_index, "ubigeos": ubigeos, "regions": regions, "meta": meta,
    }


def make_sequences(data, t_start, t_end):
    X, y_reg, y_cls, y_cases, q3_t = [], [], [], [], []
    for t in range(t_start, t_end):
        X.append(data["norm"][t - L:t])
        y_reg.append(data["Y_reg_norm"][t])
        y_cls.append(data["Y_bin"][t])
        y_cases.append(data["Y_cases"][t])
        q3_t.append(data["q3_all"][t])
    return (
        np.stack(X).astype(np.float32),
        np.stack(y_reg).astype(np.float32),
        np.stack(y_cls).astype(np.float32),
        np.stack(y_cases).astype(np.float32),
        np.stack(q3_t).astype(np.float32),
    )


# ==============================================================================
# 2. GATE FÍSICO Y MÉTRICAS
# ==============================================================================
def phys_prob(y_pred_cases, q3_mat, sigma_vec):
    z = np.where(y_pred_cases < MIN_CASES, -10.0, (y_pred_cases - q3_mat) / sigma_vec[None, :])
    return 1.0 / (1.0 + np.exp(-1.5 * np.clip(z, -30.0, 30.0)))


def eval_tol1_week(yt, yp):
    yt_d = maximum_filter1d(yt.astype(int), size=3, axis=0, mode="constant", cval=0)
    yp_d = maximum_filter1d(yp.astype(int), size=3, axis=0, mode="constant", cval=0)
    tp_p = (yp.astype(int) & yt_d).sum()
    tp_r = (yt.astype(int) & yp_d).sum()
    prec = tp_p / max(yp.sum(), 1)
    rec = tp_r / max(yt.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return float(prec * 100), float(rec * 100), float(f1)


def calibrate_gate(y_val_bin, p_val_cls, y_val_pred, q3_val, sigma, regions, macro=True):
    p_phys = phys_prob(y_val_pred, q3_val, sigma)
    if macro:
        params = {}
        for reg in ["COSTA", "SIERRA", "SELVA"]:
            m = (regions == reg)
            best_f1, best_wc = -1.0, (0.5, 0.5)
            for w in np.linspace(0.15, 0.75, 13):
                s = w * p_val_cls[:, m] + (1 - w) * p_phys[:, m]
                for c in np.linspace(0.15, 0.70, 12):
                    _, _, f1 = eval_tol1_week(y_val_bin[:, m], (s >= c).astype(int))
                    if f1 > best_f1:
                        best_f1, best_wc = f1, (float(w), float(c))
            params[reg] = best_wc
        return params
    else:
        best_f1, best_wc = -1.0, (0.5, 0.5)
        for w in np.linspace(0.15, 0.75, 13):
            s = w * p_val_cls + (1 - w) * p_phys
            for c in np.linspace(0.15, 0.70, 12):
                _, _, f1 = eval_tol1_week(y_val_bin, (s >= c).astype(int))
                if f1 > best_f1:
                    best_f1, best_wc = f1, (float(w), float(c))
        return best_wc


def apply_gate(p_cls, y_pred, q3_mat, sigma, regions, params, macro=True):
    p_phys = phys_prob(y_pred, q3_mat, sigma)
    scores = np.zeros_like(p_cls)
    alerts = np.zeros_like(p_cls, dtype=int)
    if macro:
        for reg, (w, c) in params.items():
            m = (regions == reg)
            scores[:, m] = w * p_cls[:, m] + (1 - w) * p_phys[:, m]
            alerts[:, m] = (scores[:, m] >= c).astype(int)
    else:
        w, c = params
        scores = w * p_cls + (1 - w) * p_phys
        alerts = (scores >= c).astype(int)
    return scores, alerts


# ==============================================================================
# 3. ARQUITECTURAS NEURONALES (ST-GNN, ABLACIONES Y BASELINES GNN)
# ==============================================================================
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, h):
        w = torch.softmax(self.attn(h), dim=1)
        return torch.sum(w * h, dim=1)


class UnifiedSpatioTemporalNet(nn.Module):
    def __init__(self, arch="ST-GNN", num_nodes=196, in_features=17, embed_dim=8, hidden_dim=64, dropout=0.15):
        super().__init__()
        self.arch = arch
        self.embed_dim = 0 if arch == "NO_EMB" else embed_dim
        if self.embed_dim > 0:
            self.node_embeddings = nn.Embedding(num_nodes, self.embed_dim)
        self.in_proj = nn.Linear(in_features + self.embed_dim, hidden_dim)

        if arch in ["ST-GNN", "NO_EMB"]:
            self.conv1 = GATConv(hidden_dim, hidden_dim, heads=2, concat=False, dropout=dropout)
            self.conv2 = GATConv(hidden_dim * 2, hidden_dim, heads=1, concat=False, dropout=dropout)
        elif arch == "GCN+GRU":
            self.conv1 = GCNConv(hidden_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim * 2, hidden_dim)
        elif arch == "GraphSAGE+GRU":
            self.conv1 = SAGEConv(hidden_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim * 2, hidden_dim)
        elif arch == "STGCN":
            self.conv1 = ChebConv(hidden_dim, hidden_dim, K=2)
            self.conv2 = ChebConv(hidden_dim * 2, hidden_dim, K=2)
        elif arch == "PURE_GRU":
            self.conv1 = nn.Linear(hidden_dim, hidden_dim)
            self.conv2 = nn.Linear(hidden_dim * 2, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim * 2, hidden_dim, num_layers=1, batch_first=True)
        self.temp_attn = TemporalAttention(hidden_dim)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + 1 + self.embed_dim, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, 1)
        )
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_seq, edge_index, return_attn=False):
        B, P, N, _ = x_seq.shape
        device = x_seq.device
        if self.embed_dim > 0:
            emb = self.node_embeddings(torch.arange(N, device=device))
            x_in = torch.cat([x_seq, emb.unsqueeze(0).unsqueeze(0).expand(B, P, N, -1)], dim=-1)
        else:
            emb = None
            x_in = x_seq

        if B > 1 and self.arch != "PURE_GRU":
            off = torch.arange(B, device=device).repeat_interleave(edge_index.size(1)) * N
            b_edge = torch.stack([edge_index[0].repeat(B) + off, edge_index[1].repeat(B) + off], dim=0)
        else:
            b_edge = edge_index

        outs = []
        last_attn = None
        for t in range(P):
            h0 = self.in_proj(x_in[:, t].reshape(B * N, -1))
            if self.arch == "PURE_GRU":
                h1 = self.dropout(self.norm1(h0 + self.gelu(self.conv1(h0))))
                h2 = self.norm2(h1 + self.gelu(self.conv2(torch.cat([h1, h0], dim=-1))))
            elif self.arch in ["ST-GNN", "NO_EMB"] and return_attn and t == P - 1:
                g1, (e_idx, alpha) = self.conv1(h0, b_edge, return_attention_weights=True)
                last_attn = (e_idx, alpha.mean(dim=1))
                h1 = self.dropout(self.norm1(h0 + self.gelu(g1)))
                h2 = self.norm2(h1 + self.gelu(self.conv2(torch.cat([h1, h0], dim=-1), b_edge)))
            else:
                h1 = self.dropout(self.norm1(h0 + self.gelu(self.conv1(h0, b_edge))))
                h2 = self.norm2(h1 + self.gelu(self.conv2(torch.cat([h1, h0], dim=-1), b_edge)))
            h2r = h2.reshape(B, N, -1)
            gw = h2r.max(dim=1, keepdim=True)[0].expand(-1, N, -1)
            outs.append(torch.cat([h2r, gw], dim=-1))

        seq = torch.stack(outs, dim=1).permute(0, 2, 1, 3).reshape(B * N, P, -1)
        gru_out, _ = self.gru(seq)
        ctx = self.temp_attn(gru_out)
        reg_flat = self.regressor(ctx)
        cls_in = [ctx, reg_flat]
        if self.embed_dim > 0:
            cls_in.append(emb.unsqueeze(0).expand(B, N, -1).reshape(B * N, -1))
        cls_flat = self.classifier(torch.cat(cls_in, dim=-1))
        if return_attn:
            return reg_flat.reshape(B, N), cls_flat.reshape(B, N), last_attn
        return reg_flat.reshape(B, N), cls_flat.reshape(B, N)


def train_and_eval_neural(arch, data, seed, device, use_peak_focal=True):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr, yr_tr, yc_tr, _, _ = make_sequences(data, TRAIN_START, TRAIN_END)
    X_va, yr_va, yc_va, yca_va, q3_va = make_sequences(data, VAL_START, VAL_END)
    X_te, yr_te, yc_te, yca_te, q3_te = make_sequences(data, TEST_START, TEST_END)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(yr_tr), torch.from_numpy(yc_tr)), batch_size=32, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(yr_va), torch.from_numpy(yc_va)), batch_size=32, shuffle=False)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te)), batch_size=32, shuffle=False)

    model = UnifiedSpatioTemporalNet(arch=arch).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    edge_index = data["edge_index"].to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20, eta_min=1e-5)
    huber = nn.SmoothL1Loss(reduction="none", beta=1.0)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_val, wait, best_state = 1e9, 0, None
    for ep in range(60):
        model.train()
        for xb, yrb, ycb in tr_loader:
            xb, yrb, ycb = xb.to(device), yrb.to(device), ycb.to(device)
            opt.zero_grad()
            pr, pc = model(xb, edge_index)
            if use_peak_focal:
                w_reg = torch.where(ycb > 0.5, 2.5, 1.0)
                l_reg = (w_reg * huber(pr, yrb)).mean()
                p = torch.sigmoid(pc)
                pt = torch.where(ycb > 0.5, p, 1.0 - p)
                alpha = torch.where(ycb > 0.5, 0.60 * W_POS, 0.40)
                l_cls = (alpha * ((1.0 - pt) ** 2.0) * bce(pc, ycb)).mean()
                loss = l_reg + 1.2 * l_cls
            else:
                loss = huber(pr, yrb).mean() + 1.2 * bce(pc, ycb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        v_losses = []
        with torch.no_grad():
            for xb, yrb, ycb in va_loader:
                xb, yrb, ycb = xb.to(device), yrb.to(device), ycb.to(device)
                pr, pc = model(xb, edge_index)
                v_losses.append(float(huber(pr, yrb).mean() + 1.2 * bce(pc, ycb).mean()))
        v_loss = np.mean(v_losses)
        if v_loss < best_val:
            best_val, wait = v_loss, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 15:
                break

    model.load_state_dict(best_state)
    model.to(device).eval()

    def predict(loader):
        pr_list, pc_list = [], []
        with torch.no_grad():
            for batch in loader:
                xb = batch[0].to(device)
                pr, pc = model(xb, edge_index)
                pr_list.append(pr.cpu().numpy())
                pc_list.append(torch.sigmoid(pc).cpu().numpy())
        pr_arr = np.concatenate(pr_list, axis=0)
        pc_arr = np.concatenate(pc_list, axis=0)
        y_cases_pred = np.maximum(np.exp(pr_arr * data["sd_y"] + data["mu_y"]) - 1.0, 0.0)
        return y_cases_pred, pc_arr

    va_pred, va_pcls = predict(va_loader)
    te_pred, te_pcls = predict(te_loader)

    # Extraer atención en semanas de brote test si es ST-GNN
    attn_edges = None
    if arch == "ST-GNN":
        ob_weeks = np.where(yc_te.sum(axis=1) > 0)[0]
        acc_alpha = np.zeros(edge_index.size(1), dtype=np.float64)
        with torch.no_grad():
            for ti in ob_weeks:
                xb = torch.from_numpy(X_te[ti:ti + 1]).to(device)
                _, _, (e_idx, alpha) = model(xb, edge_index, return_attn=True)
                acc_alpha += alpha.cpu().numpy()
        attn_edges = acc_alpha / max(len(ob_weeks), 1)

    return n_params, va_pred, va_pcls, te_pred, te_pcls, attn_edges


# ==============================================================================
# 4. PRUEBAS ESTADÍSTICAS Y MORAN'S I
# ==============================================================================
def dm_hac(loss_a, loss_b, lag=4):
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    T_len = len(d)
    d_bar = d.mean()
    dc = d - d_bar
    var_nw = np.dot(dc, dc) / T_len
    for l in range(1, min(lag, T_len - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        var_nw += 2.0 * w * (np.dot(dc[l:], dc[:-l]) / T_len)
    se = np.sqrt(max(var_nw / T_len, 1e-12))
    stat = d_bar / se
    return float(stat), float(2.0 * (1.0 - norm.cdf(abs(stat))))


def morans_i(vals, edge_index_np, N=196, n_perm=999):
    z = vals - vals.mean()
    denom = np.sum(z ** 2)
    if denom < 1e-12:
        return 0.0, 0.0, 1.0
    W = np.zeros((N, N), dtype=float)
    for u, v in zip(edge_index_np[0], edge_index_np[1]):
        if u != v:
            W[u, v] = 1.0
    rs = W.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    W /= rs
    I_obs = (N / W.sum()) * float(z @ W @ z) / denom
    rng = np.random.default_rng(42)
    perm = np.array([(N / W.sum()) * float((zp := rng.permutation(z)) @ W @ zp) / denom for _ in range(n_perm)])
    Z = (I_obs - perm.mean()) / max(perm.std(ddof=1), 1e-12)
    p = (np.sum(np.abs(perm) >= abs(I_obs)) + 1.0) / (n_perm + 1.0)
    return float(I_obs), float(Z), float(p)


def build_tabular_Xy(data, t_start, t_end):
    Xs, yreg, ycls = [], [], []
    for t in range(t_start, t_end):
        # 17 features actuales + 4 lags de casos normalizados
        f_cur = data["norm"][t - 1]
        lags = np.stack([data["norm"][t - 2, :, 0], data["norm"][t - 3, :, 0], data["norm"][t - 4, :, 0], data["norm"][t - 5, :, 0]], axis=-1)
        Xs.append(np.concatenate([f_cur, lags], axis=-1))
        yreg.append(data["Y_reg_norm"][t])
        ycls.append(data["Y_bin"][t])
    return np.concatenate(Xs, axis=0), np.concatenate(yreg, axis=0), np.concatenate(ycls, axis=0)


# ==============================================================================
# 5. ORQUESTACIÓN PRINCIPAL
# ==============================================================================
def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Ejecutando evaluación completa en dispositivo: {device}")
    data = load_all_data()

    _, _, yc_va, yca_va, q3_va = make_sequences(data, VAL_START, VAL_END)
    _, _, yc_te, yca_te, q3_te = make_sequences(data, TEST_START, TEST_END)
    T_te, N = yca_te.shape
    ob_mask = (yc_te == 1)

    # Almacén: model_name -> {"params": str, "seeds": list of dicts (te_pred, scores, alerts)}
    all_runs = {}

    # A. Modelos Neuronales (5 semillas)
    neural_configs = [
        ("ST-GNN (Full)", "ST-GNN", True),
        ("w/o PeakFocal", "ST-GNN", False),
        ("Pure GRU (w/o GAT)", "PURE_GRU", True),
        ("w/o Embedding", "NO_EMB", True),
        ("GCN+GRU", "GCN+GRU", True),
        ("GraphSAGE+GRU", "GraphSAGE+GRU", True),
        ("STGCN", "STGCN", True),
    ]

    for m_name, arch, pf in neural_configs:
        print(f"\n[MODELO] Entrenando {m_name} (5 semillas)...")
        runs = []
        attns = []
        n_par = 0
        for sd in SEEDS:
            n_par, va_p, va_pc, te_p, te_pc, attn = train_and_eval_neural(arch, data, sd, device, use_peak_focal=pf)
            params_cal = calibrate_gate(yc_va, va_pc, va_p, q3_va, data["sigma_train"], data["regions"], macro=True)
            sc, al = apply_gate(te_pc, te_p, q3_te, data["sigma_train"], data["regions"], params_cal, macro=True)
            runs.append({"te_pred": te_p, "te_pcls": te_pc, "scores": sc, "alerts": al, "va_pred": va_p, "va_pcls": va_pc})
            if attn is not None:
                attns.append(attn)
            print(f"  seed {sd}: MAE={np.mean(np.abs(yca_te - te_p)):.2f}, MAE_ob={np.mean(np.abs(yca_te[ob_mask] - te_p[ob_mask])):.2f}, F1={eval_tol1_week(yc_te, al)[2]:.4f}")

        all_runs[m_name] = {"params": f"{n_par:,}", "runs": runs}

        if m_name == "ST-GNN (Full)":
            # Ablación w/o Physical Gate (reutiliza predicciones ST-GNN Full)
            runs_nogate = []
            for r in runs:
                runs_nogate.append({"te_pred": r["te_pred"], "scores": r["te_pcls"], "alerts": (r["te_pcls"] >= 0.5).astype(int)})
            all_runs["w/o Physical Gate"] = {"params": f"{n_par:,}", "runs": runs_nogate}

            # Ablación w/o MacroCal
            runs_nomacro = []
            for r in runs:
                p_glob = calibrate_gate(yc_va, r["va_pcls"], r["va_pred"], q3_va, data["sigma_train"], data["regions"], macro=False)
                sc_m, al_m = apply_gate(r["te_pcls"], r["te_pred"], q3_te, data["sigma_train"], data["regions"], p_glob, macro=False)
                runs_nomacro.append({"te_pred": r["te_pred"], "scores": sc_m, "alerts": al_m})
            all_runs["w/o MacroCal"] = {"params": f"{n_par:,}", "runs": runs_nomacro}

            # Guardar Top 25 corredores del grafo Queen corregido
            attn_mat = np.stack(attns, axis=0)
            edge_np = data["edge_index"].numpy()
            cat = {c["ubigeo_prov"]: (c["provincia"], c["departamento"]) for c in data["meta"]["provinces_catalog"]}
            corr_rows = []
            for eid in range(edge_np.shape[1]):
                u, v = int(edge_np[0, eid]), int(edge_np[1, eid])
                if u == v:
                    continue
                uu, vv = data["ubigeos"][u], data["ubigeos"][v]
                pu, du = cat.get(uu, (uu, ""))
                pv, dv = cat.get(vv, (vv, ""))
                corr_rows.append({
                    "origin": f"{pu} ({du[:3]})", "dest": f"{pv} ({dv[:3]})",
                    "interdep": du != dv, "queen_adjacent": True,
                    "mean_alpha": float(attn_mat[:, eid].mean()), "std_alpha": float(attn_mat[:, eid].std()),
                })
            df_corr = pd.DataFrame(corr_rows).sort_values("mean_alpha", ascending=False).head(25)
            df_corr.insert(0, "rank", range(1, 26))
            df_corr.to_csv(os.path.join(REPORTS_DIR, "q1_rev_top25_corredores_queen.csv"), index=False)

    # B. Baselines Clásicos y ML
    print("\n[MODELO] Evaluando Persistence y Seasonal-AR(4)...")
    pers_pred = data["Y_cases"][TEST_START - 1:TEST_END - 1]
    pers_al = ((pers_pred > q3_te) & (pers_pred >= MIN_CASES)).astype(int)
    pers_sc = phys_prob(pers_pred, q3_te, data["sigma_train"])
    all_runs["Persistence (Naive)"] = {"params": "0", "runs": [{"te_pred": pers_pred, "scores": pers_sc, "alerts": pers_al}]}

    # Seasonal-AR(4)
    sar_va = np.zeros_like(yca_va)
    sar_te = np.zeros_like(yca_te)
    for i in range(N):
        X_ar_tr = np.column_stack([data["Y_cases"][TRAIN_START - k:TRAIN_END - k, i] for k in range(1, 5)] +
                                  [data["raw"][TRAIN_START:TRAIN_END, i, 13], data["raw"][TRAIN_START:TRAIN_END, i, 14]])
        reg_m = Ridge(alpha=1.0).fit(X_ar_tr, data["Y_cases"][TRAIN_START:TRAIN_END, i])
        X_ar_va = np.column_stack([data["Y_cases"][VAL_START - k:VAL_END - k, i] for k in range(1, 5)] +
                                  [data["raw"][VAL_START:VAL_END, i, 13], data["raw"][VAL_START:VAL_END, i, 14]])
        X_ar_te = np.column_stack([data["Y_cases"][TEST_START - k:TEST_END - k, i] for k in range(1, 5)] +
                                  [data["raw"][TEST_START:TEST_END, i, 13], data["raw"][TEST_START:TEST_END, i, 14]])
        sar_va[:, i] = np.maximum(reg_m.predict(X_ar_va), 0.0)
        sar_te[:, i] = np.maximum(reg_m.predict(X_ar_te), 0.0)
    p_sar = calibrate_gate(yc_va, phys_prob(sar_va, q3_va, data["sigma_train"]), sar_va, q3_va, data["sigma_train"], data["regions"], macro=True)
    sc_sar, al_sar = apply_gate(phys_prob(sar_te, q3_te, data["sigma_train"]), sar_te, q3_te, data["sigma_train"], data["regions"], p_sar, macro=True)
    all_runs["Seasonal-AR(4)"] = {"params": "1,372", "runs": [{"te_pred": sar_te, "scores": sc_sar, "alerts": al_sar}]}

    # Random Forest & XGBoost (5 semillas)
    Xtr_tab, yr_tab, yc_tab = build_tabular_Xy(data, TRAIN_START, TRAIN_END)
    Xva_tab, _, _ = build_tabular_Xy(data, VAL_START, VAL_END)
    Xte_tab, _, _ = build_tabular_Xy(data, TEST_START, TEST_END)

    for tab_name in (["Random Forest", "XGBoost"] if HAS_XGB else ["Random Forest"]):
        print(f"\n[MODELO] Entrenando {tab_name} (5 semillas)...")
        t_runs = []
        for sd in SEEDS:
            if tab_name == "Random Forest":
                rm = RandomForestRegressor(n_estimators=150, max_depth=16, n_jobs=-1, random_state=sd).fit(Xtr_tab, yr_tab)
                cm = RandomForestClassifier(n_estimators=150, max_depth=16, class_weight="balanced", n_jobs=-1, random_state=sd).fit(Xtr_tab, yc_tab)
            else:
                rm = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=sd).fit(Xtr_tab, yr_tab)
                cm = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, scale_pos_weight=W_POS, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=sd).fit(Xtr_tab, yc_tab)
            va_p = np.maximum(np.exp(rm.predict(Xva_tab).reshape(len(yca_va), N) * data["sd_y"] + data["mu_y"]) - 1.0, 0.0)
            te_p = np.maximum(np.exp(rm.predict(Xte_tab).reshape(T_te, N) * data["sd_y"] + data["mu_y"]) - 1.0, 0.0)
            va_pc = cm.predict_proba(Xva_tab)[:, 1].reshape(len(yca_va), N)
            te_pc = cm.predict_proba(Xte_tab)[:, 1].reshape(T_te, N)
            cal_p = calibrate_gate(yc_va, va_pc, va_p, q3_va, data["sigma_train"], data["regions"], macro=True)
            sc, al = apply_gate(te_pc, te_p, q3_te, data["sigma_train"], data["regions"], cal_p, macro=True)
            t_runs.append({"te_pred": te_p, "scores": sc, "alerts": al})
        all_runs[tab_name] = {"params": "Trees (150)" if tab_name == "Random Forest" else "GBT (d=6)", "runs": t_runs}

    # C. Consolidación de Métricas + Pruebas DM-HAC (lags 4,8,12) + Block Bootstrap (blocks 4,8,12)
    print("\n[ESTADÍSTICAS] Calculando tabla completa, DM-HAC, Block Bootstrap y Moran's I...")
    ref_runs = all_runs["ST-GNN (Full)"]["runs"]
    ref_pred_mean = np.mean([r["te_pred"] for r in ref_runs], axis=0)
    ref_mae_t = np.mean(np.abs(yca_te - ref_pred_mean), axis=1)
    ref_mae_ob_t = np.array([np.mean(np.abs(yca_te[t][yc_te[t] == 1] - ref_pred_mean[t][yc_te[t] == 1])) if np.any(yc_te[t] == 1) else np.nan for t in range(T_te)])
    valid_ob_t = ~np.isnan(ref_mae_ob_t)

    summary_rows, stat_rows, moran_rows = [], [], []
    edge_np = data["edge_index"].numpy()

    # Moran incidencia cruda
    I_raw, Z_raw, p_raw = morans_i(yca_te.mean(axis=0), edge_np, N=N)
    moran_rows.append({"Variable": "Raw Test Incidence", "Moran_I": round(I_raw, 4), "Z": round(Z_raw, 2), "p": p_raw})

    rng = np.random.default_rng(42)
    for m_name, info in all_runs.items():
        runs = info["runs"]
        r2s, maes, rmses, mae_obs, precs, recs, f1s, briers, alerts_r, fprs = [], [], [], [], [], [], [], [], [], []
        for r in runs:
            tp = r["te_pred"]
            sc = r["scores"]
            al = r["alerts"]
            ss_res = np.sum((yca_te - tp) ** 2)
            ss_tot = np.sum((yca_te - yca_te.mean()) ** 2)
            r2s.append(1.0 - ss_res / ss_tot)
            maes.append(np.mean(np.abs(yca_te - tp)))
            rmses.append(np.sqrt(np.mean((yca_te - tp) ** 2)))
            mae_obs.append(np.mean(np.abs(yca_te[ob_mask] - tp[ob_mask])))
            pr, rc, f1 = eval_tol1_week(yc_te, al)
            precs.append(pr); recs.append(rc); f1s.append(f1)
            briers.append(np.mean((sc - yc_te) ** 2))
            alerts_r.append(100.0 * al.mean())
            neg_m = (yc_te == 0)
            fprs.append(100.0 * (al[neg_m].sum() / max(neg_m.sum(), 1)))

        # Block bootstrap sobre el promedio de semillas (y diferencias vs ST-GNN Full)
        ens_pred = np.mean([r["te_pred"] for r in runs], axis=0)
        # Voto mayoritario / promedio de scores para predicción binaria de ensamble
        ens_al = (np.mean([r["alerts"] for r in runs], axis=0) >= 0.5).astype(int)

        boot_res = {}
        for bl in [4, 8, 12]:
            f1_b, df1_b, dpr_b, drc_b, dmo_b = [], [], [], [], []
            n_blk = int(np.ceil(T_te / bl))
            ref_al_ens = (np.mean([r["alerts"] for r in ref_runs], axis=0) >= 0.5).astype(int)
            for _ in range(500):
                starts = rng.integers(0, T_te - bl + 1, size=n_blk)
                idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:T_te]
                p_m, r_m, f_m = eval_tol1_week(yc_te[idx], ens_al[idx])
                p_ref, r_ref, f_ref = eval_tol1_week(yc_te[idx], ref_al_ens[idx])
                f1_b.append(f_m)
                df1_b.append(f_m - f_ref)
                dpr_b.append(p_m - p_ref)
                drc_b.append(r_m - r_ref)
                ob_idx = (yc_te[idx] == 1)
                if np.any(ob_idx):
                    dmo_b.append(np.mean(np.abs(yca_te[idx][ob_idx] - ens_pred[idx][ob_idx])) - np.mean(np.abs(yca_te[idx][ob_idx] - ref_pred_mean[idx][ob_idx])))
            boot_res[bl] = {
                "f1_ci": np.percentile(f1_b, [2.5, 97.5]),
                "df1_ci": np.percentile(df1_b, [2.5, 97.5]),
                "dprec_ci": np.percentile(dpr_b, [2.5, 97.5]),
                "drec_ci": np.percentile(drc_b, [2.5, 97.5]),
                "dmae_ob_ci": np.percentile(dmo_b, [2.5, 97.5]),
            }

        summary_rows.append({
            "Model": m_name, "Params": info["params"],
            "R2": f"{np.mean(r2s):.4f} +- {np.std(r2s):.4f}",
            "MAE": f"{np.mean(maes):.2f} +- {np.std(maes):.2f}",
            "RMSE": f"{np.mean(rmses):.2f} +- {np.std(rmses):.2f}",
            "MAE_outbreak": f"{np.mean(mae_obs):.2f} +- {np.std(mae_obs):.2f}",
            "Prec": f"{np.mean(precs):.2f} +- {np.std(precs):.2f}",
            "Rec": f"{np.mean(recs):.2f} +- {np.std(recs):.2f}",
            "F1": f"{np.mean(f1s):.4f} +- {np.std(f1s):.4f}",
            "F1_Ens_CI95_b4": f"[{boot_res[4]['f1_ci'][0]:.4f}, {boot_res[4]['f1_ci'][1]:.4f}]",
            "Brier": f"{np.mean(briers):.4f} +- {np.std(briers):.4f}",
            "Alert": f"{np.mean(alerts_r):.2f} +- {np.std(alerts_r):.2f}",
            "FPR": f"{np.mean(fprs):.2f} +- {np.std(fprs):.2f}",
        })

        # DM-HAC lags 4, 8, 12
        m_mae_t = np.mean(np.abs(yca_te - ens_pred), axis=1)
        m_mae_ob_t = np.array([np.mean(np.abs(yca_te[t][yc_te[t] == 1] - ens_pred[t][yc_te[t] == 1])) if np.any(yc_te[t] == 1) else np.nan for t in range(T_te)])
        for lag in [4, 8, 12]:
            dm_g, p_g = dm_hac(m_mae_t, ref_mae_t, lag=lag)
            dm_o, p_o = dm_hac(m_mae_ob_t[valid_ob_t], ref_mae_ob_t[valid_ob_t], lag=lag)
            stat_rows.append({
                "Model": m_name, "Lag_or_Block": lag,
                "DM_Global": round(dm_g, 3), "p_Global": f"{p_g:.2e}",
                "DM_Outbreak": round(dm_o, 3), "p_Outbreak": f"{p_o:.2e}",
                "dF1_CI95": f"[{boot_res[lag]['df1_ci'][0]:+.4f}, {boot_res[lag]['df1_ci'][1]:+.4f}]",
                "dMAE_ob_CI95": f"[{boot_res[lag]['dmae_ob_ci'][0]:+.2f}, {boot_res[lag]['dmae_ob_ci'][1]:+.2f}]",
            })

        if m_name in ["Persistence (Naive)", "Random Forest", "XGBoost", "Pure GRU (w/o GAT)", "STGCN", "ST-GNN (Full)"]:
            res_mean = (yca_te - ens_pred).mean(axis=0)
            I_m, Z_m, p_m = morans_i(res_mean, edge_np, N=N)
            moran_rows.append({"Variable": f"Residuals: {m_name}", "Moran_I": round(I_m, 4), "Z": round(Z_m, 2), "p": p_m})

    # D. Estratificado por macroregión en 5 semillas para ST-GNN (Full)
    strat_rows = []
    for reg in ["COSTA", "SIERRA", "SELVA"]:
        m_reg = (data["regions"] == reg)
        s_maes, s_precs, s_recs, s_f1s, s_als = [], [], [], [], []
        for r in ref_runs:
            s_maes.append(np.mean(np.abs(yca_te[:, m_reg] - r["te_pred"][:, m_reg])))
            pr, rc, f1 = eval_tol1_week(yc_te[:, m_reg], r["alerts"][:, m_reg])
            s_precs.append(pr); s_recs.append(rc); s_f1s.append(f1)
            s_als.append(100.0 * r["alerts"][:, m_reg].mean())
        strat_rows.append({
            "Region": reg,
            "Prevalence_Test (%)": round(100.0 * yc_te[:, m_reg].mean(), 2),
            "MAE": f"{np.mean(s_maes):.2f} +- {np.std(s_maes):.2f}",
            "Prec (%)": f"{np.mean(s_precs):.2f} +- {np.std(s_precs):.2f}",
            "Rec (%)": f"{np.mean(s_recs):.2f} +- {np.std(s_recs):.2f}",
            "F1": f"{np.mean(s_f1s):.4f} +- {np.std(s_f1s):.4f}",
            "Alert (%)": f"{np.mean(s_als):.2f} +- {np.std(s_als):.2f}",
        })

    pd.DataFrame(summary_rows).to_csv(os.path.join(REPORTS_DIR, "q1_rev_tabla_completa.csv"), index=False)
    pd.DataFrame(stat_rows).to_csv(os.path.join(REPORTS_DIR, "q1_rev_tests_estadisticos.csv"), index=False)
    pd.DataFrame(moran_rows).to_csv(os.path.join(REPORTS_DIR, "q1_rev_moran_espacial.csv"), index=False)
    pd.DataFrame(strat_rows).to_csv(os.path.join(REPORTS_DIR, "q1_rev_estratificado_5seeds.csv"), index=False)

    print("\n" + "=" * 72)
    print(f"[COMPLETADO en {time.time() - t0:.1f}s] Archivos guardados en {REPORTS_DIR}:")
    print(" - q1_rev_tabla_completa.csv")
    print(" - q1_rev_tests_estadisticos.csv")
    print(" - q1_rev_moran_espacial.csv")
    print(" - q1_rev_estratificado_5seeds.csv")
    print(" - q1_rev_top25_corredores_queen.csv")
    print("=" * 72)


if __name__ == "__main__":
    main()