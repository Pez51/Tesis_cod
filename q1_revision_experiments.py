import os, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from scipy.ndimage import maximum_filter1d
from scipy.stats import spearmanr, pearsonr, norm
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, brier_score_loss
from sklearn.ensemble import RandomForestRegressor
import networkx as nx
from src.utils import load_config, load_pickle
from src.step04_model_stgcn import SpatioTemporalGNN, TemporalAttention

warnings.filterwarnings("ignore")

SEEDS = [42, 101, 202, 303, 404]
SEQ_LEN = 8
EPOCHS = 60
PATIENCE = 15
LR = 1e-3

def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

# --- Modelos Baseline Modernos y Ablaciones ---
class GenericGNN_GRU(nn.Module):
    def __init__(self, conv_type="GCN", num_nodes=196, in_features=17, embed_dim=8, hidden_dim=64, dropout=0.15, use_embed=True):
        super().__init__()
        self.conv_type = conv_type
        self.use_embed = use_embed
        self.node_embeddings = nn.Embedding(num_nodes, embed_dim)
        in_d = in_features + (embed_dim if use_embed else 0)
        self.in_proj = nn.Linear(in_d, hidden_dim)
        if conv_type == "GCN":
            self.c1 = GCNConv(hidden_dim, hidden_dim)
            self.c2 = GCNConv(hidden_dim * 2, hidden_dim)
        elif conv_type == "SAGE":
            self.c1 = SAGEConv(hidden_dim, hidden_dim)
            self.c2 = SAGEConv(hidden_dim * 2, hidden_dim)
        elif conv_type == "STGCN":
            self.c1 = GCNConv(hidden_dim, hidden_dim)
            self.tconv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        elif conv_type == "NO_GAT":
            self.c1 = nn.Linear(hidden_dim, hidden_dim)
            self.c2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim * 2, hidden_dim, num_layers=1, batch_first=True)
        self.temp_attn = TemporalAttention(hidden_dim)
        self.regressor = nn.Sequential(nn.Linear(hidden_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))
        cls_in = hidden_dim + 1 + (embed_dim if use_embed else 0)
        self.classifier = nn.Sequential(nn.Linear(cls_in, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, 1))
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_seq, edge_index):
        B, P, N, _ = x_seq.shape
        node_ids = torch.arange(N, device=x_seq.device)
        emb = self.node_embeddings(node_ids)
        if self.use_embed:
            x_comb = torch.cat([x_seq, emb.unsqueeze(0).unsqueeze(0).expand(B, P, N, -1)], dim=-1)
        else:
            x_comb = x_seq
        if B > 1 and self.conv_type != "NO_GAT":
            off = torch.arange(B, device=x_seq.device).repeat_interleave(edge_index.size(1)) * N
            b_ei = torch.stack([edge_index[0].repeat(B) + off, edge_index[1].repeat(B) + off], dim=0)
        else:
            b_ei = edge_index
        outs = []
        for t in range(P):
            h0 = self.in_proj(x_comb[:, t].reshape(B * N, -1))
            if self.conv_type == "NO_GAT":
                h1 = self.norm1(h0 + self.gelu(self.c1(h0)))
                h2 = self.norm2(h1 + self.gelu(self.c2(torch.cat([h1, h0], dim=-1))))
            elif self.conv_type == "STGCN":
                h1 = self.norm1(h0 + self.gelu(self.c1(h0, b_ei)))
                h2 = h1
            else:
                h1 = self.norm1(h0 + self.gelu(self.c1(h0, b_ei)))
                h1 = self.dropout(h1)
                h2 = self.norm2(h1 + self.gelu(self.c2(torch.cat([h1, h0], dim=-1), b_ei)))
            h2_r = h2.reshape(B, N, -1)
            gw, _ = torch.max(h2_r, dim=1, keepdim=True)
            outs.append(torch.cat([h2_r, gw.expand(-1, N, -1)], dim=-1))
        seq = torch.stack(outs, dim=1).permute(0, 2, 1, 3).reshape(B * N, P, -1)
        if self.conv_type == "STGCN":
            seq_t = seq[:, :, :64].permute(0, 2, 1)
            seq = torch.cat([self.gelu(self.tconv(seq_t)).permute(0, 2, 1), seq[:, :, 64:]], dim=-1)
        g_out, _ = self.gru(seq)
        ctx = self.temp_attn(g_out)
        pr = self.regressor(ctx).reshape(B, N)
        if self.use_embed:
            ef = emb.unsqueeze(0).expand(B, N, -1).reshape(B * N, -1)
            ci = torch.cat([ctx, pr.reshape(B * N, 1), ef], dim=-1)
        else:
            ci = torch.cat([ctx, pr.reshape(B * N, 1)], dim=-1)
        pc = self.classifier(ci).reshape(B, N)
        return pr, pc

# --- Pérdidas y Métricas ---
def compute_losses(p_reg, p_cls, y_reg, y_cls, pos_weight, use_peak_focal=True):
    if use_peak_focal:
        w = torch.where(y_cls == 1, 2.5, 1.0)
        l_reg = torch.mean(w * F.huber_loss(p_reg, y_reg, reduction="none", delta=1.0))
        prob = torch.sigmoid(p_cls)
        pt = torch.where(y_cls == 1, prob, 1.0 - prob).clamp(1e-6, 1.0 - 1e-6)
        beta = torch.where(y_cls == 1, 0.60 * pos_weight, 0.40)
        l_cls = torch.mean(-beta * ((1.0 - pt) ** 2.0) * torch.log(pt))
        return l_reg + 1.2 * l_cls
    else:
        return F.huber_loss(p_reg, y_reg, delta=1.0) + F.binary_cross_entropy_with_logits(p_cls, y_cls)

def eval_classification(y_true, y_pred, tol=1):
    yt_exp = maximum_filter1d(y_true, size=2 * tol + 1, axis=0, mode="nearest")
    yp_exp = maximum_filter1d(y_pred, size=2 * tol + 1, axis=0, mode="nearest")
    tp = np.sum((y_pred == 1) & (yt_exp == 1))
    fp = np.sum((y_pred == 1) & (yt_exp == 0))
    fn = np.sum((y_true == 1) & (yp_exp == 0))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    f1_b = 2 * prec * rec / (prec + rec + 1e-9)
    f1_n = 2 * tn / (2 * tn + fp + fn + 1e-9)
    fpr = fp / (fp + tn + 1e-9)
    return {"prec": prec, "rec": rec, "f1_brote": f1_b, "f1_macro": 0.5 * (f1_b + f1_n), "fpr": fpr, "alert_rate": float(np.mean(y_pred))}

def diebold_mariano_hac(e1, e2, lag=4):
    # e1, e2: shape (T_test, N) -> promediar por semana para series temporales dependientes
    d = np.mean(e1, axis=1) - np.mean(e2, axis=1)
    T = len(d)
    d_mean = np.mean(d)
    gamma0 = np.var(d, ddof=1)
    var_hac = gamma0
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        cov = np.mean((d[k:] - d_mean) * (d[:-k] - d_mean))
        var_hac += 2.0 * w * cov
    se = np.sqrt(max(var_hac, 1e-12) / T)
    dm = d_mean / se
    p = 2.0 * (1.0 - norm.cdf(abs(dm)))
    return float(dm), float(p), float(d_mean)

def block_bootstrap_ci(y_true_mat, y_pred_mat, block_len=4, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    T = y_true_mat.shape[0]
    n_blocks = int(np.ceil(T / block_len))
    maes, f1s = [], []
    for _ in range(n_boot):
        starts = rng.integers(0, T - block_len + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:T]
        m = eval_classification(y_true_mat[idx], y_pred_mat[idx], tol=1)
        f1s.append(m["f1_brote"])
    return float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))

def moran_i_test(values, W, n_perm=999, seed=42):
    rng = np.random.default_rng(seed)
    z = values - np.mean(values)
    denom = np.sum(z ** 2) + 1e-12
    S0 = np.sum(W)
    N = len(values)
    I_obs = (N / S0) * (z @ W @ z) / denom
    perms = []
    for _ in range(n_perm):
        zp = rng.permutation(z)
        perms.append((N / S0) * (zp @ W @ zp) / denom)
    perms = np.array(perms)
    p = (np.sum(np.abs(perms) >= np.abs(I_obs)) + 1.0) / (n_perm + 1.0)
    z_score = (I_obs - np.mean(perms)) / (np.std(perms) + 1e-12)
    return float(I_obs), float(z_score), float(p)

def build_causal_splits(tensor_data, time_index, train_end=912, val_end=1108):
    # CAUSAL: Q3 y sigma_i calculados EXCLUSIVAMENTE sobre [0 : train_end]
    N = tensor_data.shape[1]
    T = tensor_data.shape[0]
    target_cases = tensor_data[:, :, 0]
    q3_train = np.zeros((53, N), dtype=np.float32)
    for s in range(1, 54):
        idx_s = [t for t in range(train_end) if time_index[t][1] == s]
        if idx_s:
            q3_train[s - 1] = np.percentile(target_cases[idx_s], 75, axis=0)
    q3_full = np.stack([q3_train[time_index[t][1] - 1] for t in range(T)], axis=0)
    outbreak_causal = ((target_cases > q3_full) & (target_cases >= 5.0)).astype(np.float32)
    sigma_train = np.std(target_cases[:train_end], axis=0)
    sigma_train[sigma_train < 1e-3] = 1.0

    # Transformación y Z-score SOLO con Train
    trans = np.copy(tensor_data).astype(np.float32)
    trans[:, :, 0:6] = np.log1p(np.maximum(trans[:, :, 0:6], 0.0))
    mean = np.mean(trans[:train_end], axis=(0, 1), keepdims=True)
    std = np.std(trans[:train_end], axis=(0, 1), keepdims=True)
    std[std < 1e-5] = 1.0
    norm_t = (trans - mean) / std
    return norm_t, outbreak_causal, q3_full, sigma_train, float(mean[0, 0, 0]), float(std[0, 0, 0])

def make_windows(norm_t, outbreak_m, q3_full, start_idx, end_idx, seq_len=8):
    X, Yr, Yc, Q3 = [], [], [], []
    for t in range(start_idx, end_idx):
        if t - seq_len < 0:
            continue
        X.append(norm_t[t - seq_len : t])
        Yr.append(norm_t[t, :, 0])
        Yc.append(outbreak_m[t])
        Q3.append(q3_full[t])
    return (torch.tensor(np.array(X), dtype=torch.float32),
            torch.tensor(np.array(Yr), dtype=torch.float32),
            torch.tensor(np.array(Yc), dtype=torch.float32),
            np.array(Q3))

def run_model_exp(name, model_fn, X_tr, Yr_tr, Yc_tr, X_va, Yr_va, Yc_va, Q3_va, X_te, Yr_te, Yc_te, Q3_te,
                  edge_index, sigma_train, node_regions, mean_t, std_t, pos_w, device,
                  use_gate=True, use_macro=True, use_peak_focal=True, seed=42):
    set_seed(seed)
    model = model_fn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20, eta_min=1e-5)
    ds_tr = torch.utils.data.TensorDataset(X_tr, Yr_tr, Yc_tr)
    ld_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)
    best_loss, best_state, wait = 1e9, None, 0
    for ep in range(EPOCHS):
        model.train()
        for bx, byr, byc in ld_tr:
            bx, byr, byc = bx.to(device), byr.to(device), byc.to(device)
            opt.zero_grad()
            pr, pc = model(bx, edge_index)
            loss = compute_losses(pr, pc, byr, byc, pos_w, use_peak_focal=use_peak_focal)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vp_r, vp_c = model(X_va.to(device), edge_index)
            vloss = compute_losses(vp_r, vp_c, Yr_va.to(device), Yc_va.to(device), pos_w, use_peak_focal=use_peak_focal).item()
        if vloss < best_loss:
            best_loss = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp_r, vp_c = model(X_va.to(device), edge_index)
        tp_r, tp_c = model(X_te.to(device), edge_index)

    def to_cases(z): return np.clip(np.expm1(z.cpu().numpy() * std_t + mean_t), 0, None)
    va_reg, te_reg = to_cases(vp_r), to_cases(tp_r)
    va_prob, te_prob = torch.sigmoid(vp_c).cpu().numpy(), torch.sigmoid(tp_c).cpu().numpy()
    va_true_reg = np.clip(np.expm1(Yr_va.numpy() * std_t + mean_t), 0, None)
    te_true_reg = np.clip(np.expm1(Yr_te.numpy() * std_t + mean_t), 0, None)
    va_true_cls, te_true_cls = Yc_va.numpy(), Yc_te.numpy()

    def phys_prob(reg, q3):
        z = np.where(reg < 5.0, -10.0, (reg - q3) / sigma_train[None, :])
        return 1.0 / (1.0 + np.exp(-1.5 * np.clip(z, -30, 30)))

    va_phys, te_phys = phys_prob(va_reg, Q3_va), phys_prob(te_reg, Q3_te)

    # Calibración en Val
    if not use_gate:
        te_score = te_prob
        te_pred_cls = (te_score >= 0.5).astype(int)
    elif not use_macro:
        best_f1, best_wc = -1, (0.5, 0.45)
        for w in [0.3, 0.4, 0.5, 0.6]:
            for c in np.arange(0.35, 0.60, 0.03):
                s = w * va_prob + (1 - w) * va_phys
                f1 = eval_classification(va_true_cls, (s >= c).astype(int))["f1_brote"]
                if f1 > best_f1:
                    best_f1, best_wc = f1, (w, c)
        te_score = best_wc[0] * te_prob + (1 - best_wc[0]) * te_phys
        te_pred_cls = (te_score >= best_wc[1]).astype(int)
    else:
        te_score = np.zeros_like(te_prob)
        te_pred_cls = np.zeros_like(te_prob, dtype=int)
        for reg_name in ["COSTA", "SIERRA", "SELVA"]:
            mask = (node_regions == reg_name)
            best_f1, best_wc = -1, (0.4, 0.44)
            for w in [0.3, 0.4, 0.5, 0.6]:
                for c in np.arange(0.36, 0.58, 0.02):
                    s = w * va_prob[:, mask] + (1 - w) * va_phys[:, mask]
                    f1 = eval_classification(va_true_cls[:, mask], (s >= c).astype(int))["f1_brote"]
                    if f1 > best_f1:
                        best_f1, best_wc = f1, (w, c)
            s_te = best_wc[0] * te_prob[:, mask] + (1 - best_wc[0]) * te_phys[:, mask]
            te_score[:, mask] = s_te
            te_pred_cls[:, mask] = (s_te >= best_wc[1]).astype(int)

    m_cls = eval_classification(te_true_cls, te_pred_cls, tol=1)
    r2 = r2_score(te_true_reg.flatten(), te_reg.flatten())
    mae = mean_absolute_error(te_true_reg.flatten(), te_reg.flatten())
    rmse = np.sqrt(mean_squared_error(te_true_reg.flatten(), te_reg.flatten()))
    brier = brier_score_loss(te_true_cls.flatten(), np.clip(te_score.flatten(), 0, 1))
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "r2": r2, "mae": mae, "rmse": rmse, "brier": brier, "params": n_params,
        **m_cls, "te_reg": te_reg, "te_true_reg": te_true_reg,
        "te_pred_cls": te_pred_cls, "te_true_cls": te_true_cls, "te_score": te_score, "model": model
    }

def main():
    os.makedirs("reports", exist_ok=True)
    cfg = load_config()
    proc = cfg["paths"]["processed_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor_data = np.load(os.path.join(proc, "tensor_eda_TNF.npy"))
    graph_data = torch.load(os.path.join(proc, "graph_topology.pt"), weights_only=False)
    edge_index = graph_data["edge_index"].to(device)
    meta = load_pickle(os.path.join(proc, "metadata.pkl"))
    time_index = meta["time_index"]
    ubigeos = meta["ubigeos"]
    T, N, F_dim = tensor_data.shape

    macro_def = {"COSTA": ["07","11","13","14","15","18","20","23","24"], "SELVA": ["01","16","17","22","25"]}
    node_regions = np.array(["COSTA" if u[:2] in macro_def["COSTA"] else ("SELVA" if u[:2] in macro_def["SELVA"] else "SIERRA") for u in ubigeos])

    # Partición exacta y continua sin fuga: Train [36..912) (2000-2017, 876 sem post warm-up), Val [912..1108) (2017-2021, 196 sem), Test [1108..1304) (2021-2024, 196 sem)
    train_end, val_end = 912, 1108
    norm_t, outb_c, q3_full, sigma_tr, mean_t, std_t = build_causal_splits(tensor_data, time_index, train_end, val_end)
    pos_w = float(np.sum(outb_c[36:train_end] == 0) / (np.sum(outb_c[36:train_end] == 1) + 1e-5))

    X_tr, Yr_tr, Yc_tr, _ = make_windows(norm_t, outb_c, q3_full, 36, train_end, SEQ_LEN)
    X_va, Yr_va, Yc_va, Q3_va = make_windows(norm_t, outb_c, q3_full, train_end, val_end, SEQ_LEN)
    X_te, Yr_te, Yc_te, Q3_te = make_windows(norm_t, outb_c, q3_full, val_end, T, SEQ_LEN)

    lines = []
    def log(s):
        print(s)
        lines.append(s)

    log(f"=== Q1 CAUSAL PARTITION (NO LEAKAGE) ===")
    log(f"T={T}, N={N}, F={F_dim}, Train={len(X_tr)} (t=36..{train_end-1}), Val={len(X_va)} (t={train_end}..{val_end-1}), Test={len(X_te)} (t={val_end}..{T-1}), pos_w={pos_w:.2f}")

    specs = [
        ("ST-GNN (Full)", lambda: SpatioTemporalGNN(N, F_dim, embed_dim=8, hidden_dim=64, num_heads=2, dropout=0.15), True, True, True),
        ("ST-GNN w/o Gate", lambda: SpatioTemporalGNN(N, F_dim, embed_dim=8, hidden_dim=64, num_heads=2, dropout=0.15), False, False, True),
        ("ST-GNN w/o MacroCal", lambda: SpatioTemporalGNN(N, F_dim, embed_dim=8, hidden_dim=64, num_heads=2, dropout=0.15), True, False, True),
        ("ST-GNN w/o PeakFocal", lambda: SpatioTemporalGNN(N, F_dim, embed_dim=8, hidden_dim=64, num_heads=2, dropout=0.15), True, True, False),
        ("Ablation: Pure GRU (w/o GAT)", lambda: GenericGNN_GRU("NO_GAT", N, F_dim), True, True, True),
        ("Ablation: w/o Embed", lambda: GenericGNN_GRU("GCN", N, F_dim, use_embed=False), True, True, True),
        ("Baseline: GCN+GRU", lambda: GenericGNN_GRU("GCN", N, F_dim), True, True, True),
        ("Baseline: GraphSAGE+GRU", lambda: GenericGNN_GRU("SAGE", N, F_dim), True, True, True),
        ("Baseline: STGCN", lambda: GenericGNN_GRU("STGCN", N, F_dim), True, True, True),
    ]

    log("\n=== MULTI-SEED RESULTS (5 SEEDS: mean +/- sd) ===")
    all_res = {}
    for name, fn, ug, um, upf in specs:
        runs = [run_model_exp(name, fn, X_tr, Yr_tr, Yc_tr, X_va, Yr_va, Yc_va, Q3_va, X_te, Yr_te, Yc_te, Q3_te,
                              edge_index, sigma_tr, node_regions, mean_t, std_t, pos_w, device, ug, um, upf, s) for s in SEEDS]
        all_res[name] = runs
        def ms(k): return f"{np.mean([r[k] for r in runs]):.4f} +/- {np.std([r[k] for r in runs]):.4f}"
        log(f"{name:28s} | Params={runs[0]['params']:6d} | R2={ms('r2')} | MAE={ms('mae')} | RMSE={ms('rmse')} | Prec={ms('prec')} | Rec={ms('rec')} | F1-B={ms('f1_brote')} | Brier={ms('brier')} | AlertRate={ms('alert_rate')}")

    # Diebold-Mariano HAC & Block Bootstrap vs Baselines (Seed 42)
    st_r = all_res["ST-GNN (Full)"][0]
    e_st = np.abs(st_r["te_true_reg"] - st_r["te_reg"])
    log("\n=== DIEBOLD-MARIANO (HAC lag=4) & BLOCK BOOTSTRAP 95% CI ===")
    ci_lo, ci_hi = block_bootstrap_ci(st_r["te_true_cls"], st_r["te_pred_cls"])
    log(f"ST-GNN F1-Outbreak 95% Block-Boot CI: [{ci_lo:.4f}, {ci_hi:.4f}]")
    for bname in ["Ablation: Pure GRU (w/o GAT)", "Baseline: GCN+GRU", "Baseline: GraphSAGE+GRU", "Baseline: STGCN"]:
        br = all_res[bname][0]
        e_b = np.abs(br["te_true_reg"] - br["te_reg"])
        dm, p_dm, diff = diebold_mariano_hac(e_st, e_b, lag=4)
        log(f"DM ST-GNN vs {bname:26s} | mean_MAE_diff={diff:+.4f} | DM={dm:+.3f} | p={p_dm:.4e}")

    # Desagregación por Macrorregión, Semanas de Brote y Ceros
    log("\n=== STRATIFIED METRICS (ST-GNN Seed 42) ===")
    for reg in ["COSTA", "SIERRA", "SELVA"]:
        m = (node_regions == reg)
        mc = eval_classification(st_r["te_true_cls"][:, m], st_r["te_pred_cls"][:, m])
        mae_r = mean_absolute_error(st_r["te_true_reg"][:, m].flatten(), st_r["te_reg"][:, m].flatten())
        log(f"Macroregion {reg:6s} | MAE={mae_r:.2f} | Prec={mc['prec']:.3f} | Rec={mc['rec']:.3f} | F1-B={mc['f1_brote']:.3f} | AlertRate={mc['alert_rate']:.3f}")
    out_mask = (st_r["te_true_cls"] == 1)
    log(f"Outbreak-only MAE (ST-GNN): {mean_absolute_error(st_r['te_true_reg'][out_mask], st_r['te_reg'][out_mask]):.2f} vs Pure GRU: {mean_absolute_error(all_res['Ablation: Pure GRU (w/o GAT)'][0]['te_true_reg'][out_mask], all_res['Ablation: Pure GRU (w/o GAT)'][0]['te_reg'][out_mask]):.2f}")

    # Moran's I de residuos del ST-GNN
    ei_cpu = edge_index.cpu().numpy()
    W = np.zeros((N, N), dtype=np.float64)
    for u, v in zip(ei_cpu[0], ei_cpu[1]):
        if u != v:
            W[u, v] = 1.0
    row_sum = W.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    W_std = W / row_sum
    mean_res_node = np.mean(st_r["te_true_reg"] - st_r["te_reg"], axis=0)
    mi_res, mz_res, mp_res = moran_i_test(mean_res_node, W_std)
    log(f"\n=== MORAN'S I ON ST-GNN TEST RESIDUALS ===")
    log(f"Moran I (residuals) = {mi_res:+.4f}, Z = {mz_res:+.2f}, p = {mp_res:.4e}")

    # Vulnerabilidad NO TAUTOLÓGICA (evaluada en Val+Test contra Q3_train) + Parcial Spearman
    vuln_oos = np.mean(outb_c[train_end:], axis=0) * 100.0
    pop_proxy = np.log1p(np.mean(tensor_data[:train_end, :, 0], axis=0))
    G_nx = nx.Graph()
    G_nx.add_nodes_from(range(N))
    for u, v in zip(ei_cpu[0], ei_cpu[1]):
        if u != v: G_nx.add_edge(int(u), int(v))
    deg = np.array([G_nx.degree(i) for i in range(N)], dtype=float)
    bet = np.array([nx.betweenness_centrality(G_nx)[i] for i in range(N)], dtype=float)
    clo = np.array([nx.closeness_centrality(G_nx)[i] for i in range(N)], dtype=float)
    clu = np.array([nx.clustering(G_nx, i) for i in range(N)], dtype=float)
    prk = np.array([nx.pagerank(G_nx)[i] for i in range(N)], dtype=float)

    log("\n=== NON-TAUTOLOGICAL VULNERABILITY (OOS 2017-2024 vs Q3_train) — SPEARMAN & PARTIAL SPEARMAN ===")
    for mname, vec in [("Degree", deg), ("Betweenness", bet), ("Closeness", clo), ("Clustering", clu), ("PageRank", prk)]:
        rs, ps = spearmanr(vec, vuln_oos)
        # Partial Spearman controlling for log(mean_train_cases)
        rx = pd.Series(vec).rank().values
        ry = pd.Series(vuln_oos).rank().values
        rz = pd.Series(pop_proxy).rank().values
        bx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
        by = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
        prs, pps = pearsonr(bx, by)
        log(f"{mname:12s} | Spearman rs={rs:+.4f} (p={ps:.3e}, Bonf={ps<0.01}) | Partial_rs={prs:+.4f} (p={pps:.3e})")

    # Estabilidad de corredores GAT en 5 semillas
    log("\n=== GAT CORRIDOR STABILITY ACROSS 5 SEEDS ===")
    cat = meta.get("provinces_catalog", [])
    names_p = [f"{cat[i]['provincia']} ({cat[i]['departamento'][:3]})" if i < len(cat) else f"P_{i}" for i in range(N)]
    edge_alphas_out, edge_alphas_bas = [], []
    out_idx_te = np.where(np.sum(Yc_te.numpy(), axis=1) > 0)[0]
    bas_idx_te = np.where(np.sum(Yc_te.numpy(), axis=1) == 0)[0]
    for r in all_res["ST-GNN (Full)"]:
        mdl = r["model"]
        mdl.eval()
        with torch.no_grad():
            # Extraer atención de gat1 en el último paso de la ventana
            x_in = X_te.to(device)
            node_ids = torch.arange(N, device=device)
            emb = mdl.node_embeddings(node_ids).unsqueeze(0).expand(len(X_te), N, -1)
            x_last = torch.cat([x_in[:, -1], emb], dim=-1)
            alphas_t = []
            for t in range(len(X_te)):
                h0 = mdl.in_proj(x_last[t])
                _, (ei_ret, att) = mdl.gat1(h0, edge_index, return_attention_weights=True)
                alphas_t.append(att.mean(dim=-1).cpu().numpy())
            alphas_t = np.array(alphas_t) # (T_te, E_ret)
            edge_alphas_out.append(np.mean(alphas_t[out_idx_te], axis=0))
            if len(bas_idx_te) > 0:
                edge_alphas_bas.append(np.mean(alphas_t[bas_idx_te], axis=0))
    ei_r = ei_ret.cpu().numpy()
    mean_out = np.mean(edge_alphas_out, axis=0)
    sd_out = np.std(edge_alphas_out, axis=0)
    mask_noloop = (ei_r[0] != ei_r[1])
    top_idx = np.argsort(-mean_out * mask_noloop)[:8]
    for idx in top_idx:
        u, v = ei_r[0, idx], ei_r[1, idx]
        log(f"{names_p[u]} -> {names_p[v]} | alpha_out={mean_out[idx]:.4f} +/- {sd_out[idx]:.4f}")

    import pandas as _pd
    top100_idx = np.argsort(-mean_out * mask_noloop)[:100]
    corr_rows = []
    for idx in top100_idx:
        u, v = int(ei_r[0, idx]), int(ei_r[1, idx])
        d_u = cat[u]["departamento"] if u < len(cat) else ""
        d_v = cat[v]["departamento"] if v < len(cat) else ""
        corr_rows.append({
            "src_idx": u, "dst_idx": v,
            "src_name": names_p[u], "dst_name": names_p[v],
            "is_inter": bool(d_u != d_v),
            "alpha_mean": float(mean_out[idx]), "alpha_sd": float(sd_out[idx]),
        })
    _pd.DataFrame(corr_rows).to_csv("reports/q1_top25_corridors.csv", index=False)
    print("[OK] Corredores guardados en reports/q1_top25_corridors.csv")

    with open("reports/q1_revision_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n[OK] Resultados guardados en reports/q1_revision_summary.txt")

if __name__ == "__main__":
    main()

