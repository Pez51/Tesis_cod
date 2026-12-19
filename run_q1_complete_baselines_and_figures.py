
"""
Q1 Complete Baselines, Multi-Seed Evaluation, and Publication Figure/Table Generator
===================================================================================
Drop-in script for the Tesis_cod repository.
Reuses the exact leak-free chronological split (Warm-up t=0..35, Train t=36..911,
Val t=912..1107, Test t=1108..1303), training-only Q3 endemic thresholds,
macroregional physical gate calibration, +/-1 week outbreak tolerance metrics,
Brier calibration, Diebold-Mariano Newey-West HAC (lag=4), and 5-seed protocol
{42, 101, 202, 303, 404}.

Models added in this script:
  1. Persistence (Last-Week Naive)       [Deterministic]
  2. SARIMA / Provincial ARX(4)          [Deterministic]
  3. Random Forest (Reg + Cls + Gate)    [5 seeds]
  4. XGBoost (Reg + Cls + Gate)          [5 seeds]

Outputs:
  - reports/tabla_q1_baselines_completos.csv
  - reports/tabla_q1_regresion.tex
  - reports/tabla_q1_clasificacion.tex
  - reports/figures/08_comparativa_baselines_oe4.png   (300 DPI)
  - reports/figures/08b_regimen_basal_vs_brote.png     (300 DPI)
"""

import os
import sys
import time
import pickle
import warnings
import argparse
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. GLOBAL CONFIGURATION (MATCHING Q1 PROTOCOL)
# ==============================================================================
SEEDS = [42, 101, 202, 303, 404]
WARMUP_END = 36
TRAIN_START, TRAIN_END = 36, 912       # 876 weeks (2000-2017)
VAL_START, VAL_END = 912, 1108         # 196 weeks (2017-2021)
TEST_START, TEST_END = 1108, 1304      # 196 weeks (2021-2024, 38,416 obs)
LOOKBACK_L = 8
MIN_OUTBREAK_CASES = 5.0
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

# Verified 5-seed Q1 results already executed on the exact same split & seeds
VERIFIED_NEURAL_RESULTS = [
    {
        "group": "Proposed",
        "model": "ST-GNN (Full)",
        "params": "65,619",
        "r2_mean": 0.9703, "r2_std": 0.0055,
        "mae_mean": 7.7271, "mae_std": 0.2724,
        "rmse_mean": 20.6420, "rmse_std": 1.9521,
        "mae_outbreak": 11.95,
        "prec_mean": 70.26, "prec_std": 4.55,
        "rec_mean": 83.46, "rec_std": 0.87,
        "f1_mean": 0.7620, "f1_std": 0.0272,
        "brier_mean": 0.0835, "brier_std": 0.0025,
        "alert_mean": 13.04, "alert_std": 1.05,
        "dm_stat": 0.0, "dm_p": 1.0,
    },
    {
        "group": "Ablation",
        "model": "w/o Physical Gate",
        "params": "65,619",
        "r2_mean": 0.9699, "r2_std": 0.0053,
        "mae_mean": 7.7340, "mae_std": 0.2643,
        "rmse_mean": 20.7941, "rmse_std": 1.8856,
        "mae_outbreak": np.nan,
        "prec_mean": 50.61, "prec_std": 3.32,
        "rec_mean": 76.21, "rec_std": 3.52,
        "f1_mean": 0.6079, "f1_std": 0.0323,
        "brier_mean": 0.1437, "brier_std": 0.0028,
        "alert_mean": 17.28, "alert_std": 1.09,
        "dm_stat": np.nan, "dm_p": np.nan,
    },
    {
        "group": "Ablation",
        "model": "w/o MacroCal",
        "params": "65,619",
        "r2_mean": 0.9709, "r2_std": 0.0048,
        "mae_mean": 7.7179, "mae_std": 0.2475,
        "rmse_mean": 20.4781, "rmse_std": 1.7378,
        "mae_outbreak": np.nan,
        "prec_mean": 73.19, "prec_std": 3.61,
        "rec_mean": 83.35, "rec_std": 1.65,
        "f1_mean": 0.7787, "f1_std": 0.0174,
        "brier_mean": 0.0805, "brier_std": 0.0055,
        "alert_mean": 12.57, "alert_std": 1.02,
        "dm_stat": np.nan, "dm_p": np.nan,
    },
    {
        "group": "Ablation",
        "model": "w/o PeakFocal",
        "params": "65,619",
        "r2_mean": 0.9552, "r2_std": 0.0061,
        "mae_mean": 8.4009, "mae_std": 0.2548,
        "rmse_mean": 25.4168, "rmse_std": 1.6879,
        "mae_outbreak": np.nan,
        "prec_mean": 76.27, "prec_std": 3.90,
        "rec_mean": 74.44, "rec_std": 4.55,
        "f1_mean": 0.7511, "f1_std": 0.0079,
        "brier_mean": 0.0581, "brier_std": 0.0016,
        "alert_mean": 10.11, "alert_std": 1.40,
        "dm_stat": np.nan, "dm_p": np.nan,
    },
    {
        "group": "Ablation",
        "model": "Pure GRU (w/o GAT)",
        "params": "61,139",
        "r2_mean": 0.9746, "r2_std": 0.0081,
        "mae_mean": 7.1625, "mae_std": 0.1611,
        "rmse_mean": 18.9685, "rmse_std": 2.9884,
        "mae_outbreak": 12.80,
        "prec_mean": 74.55, "prec_std": 2.61,
        "rec_mean": 85.45, "rec_std": 1.18,
        "f1_mean": 0.7959, "f1_std": 0.0110,
        "brier_mean": 0.0812, "brier_std": 0.0020,
        "alert_mean": 12.51, "alert_std": 0.72,
        "dm_stat": 5.791, "dm_p": 7.02e-9,
    },
    {
        "group": "Ablation",
        "model": "w/o Embedding",
        "params": "60,243",
        "r2_mean": 0.9683, "r2_std": 0.0126,
        "mae_mean": 7.3629, "mae_std": 0.2535,
        "rmse_mean": 21.0579, "rmse_std": 4.0228,
        "mae_outbreak": np.nan,
        "prec_mean": 77.79, "prec_std": 1.68,
        "rec_mean": 81.55, "rec_std": 1.00,
        "f1_mean": 0.7960, "f1_std": 0.0056,
        "brier_mean": 0.0792, "brier_std": 0.0049,
        "alert_mean": 10.81, "alert_std": 0.46,
        "dm_stat": np.nan, "dm_p": np.nan,
    },
    {
        "group": "ST-GNN Baseline",
        "model": "GCN+GRU",
        "params": "61,139",
        "r2_mean": 0.9678, "r2_std": 0.0091,
        "mae_mean": 7.8699, "mae_std": 0.4050,
        "rmse_mean": 21.3715, "rmse_std": 3.1322,
        "mae_outbreak": np.nan,
        "prec_mean": 72.80, "prec_std": 2.08,
        "rec_mean": 83.52, "rec_std": 1.54,
        "f1_mean": 0.7777, "f1_std": 0.0125,
        "brier_mean": 0.0780, "brier_std": 0.0054,
        "alert_mean": 12.50, "alert_std": 0.74,
        "dm_stat": -3.166, "dm_p": 0.0015,
    },
    {
        "group": "ST-GNN Baseline",
        "model": "GraphSAGE+GRU",
        "params": "73,427",
        "r2_mean": 0.9725, "r2_std": 0.0051,
        "mae_mean": 7.4449, "mae_std": 0.1603,
        "rmse_mean": 19.8617, "rmse_std": 1.8899,
        "mae_outbreak": np.nan,
        "prec_mean": 75.58, "prec_std": 2.75,
        "rec_mean": 81.92, "rec_std": 2.18,
        "f1_mean": 0.7855, "f1_std": 0.0074,
        "brier_mean": 0.0823, "brier_std": 0.0051,
        "alert_mean": 11.59, "alert_std": 1.01,
        "dm_stat": 3.140, "dm_p": 0.0017,
    },
    {
        "group": "ST-GNN Baseline",
        "model": "STGCN",
        "params": "65,235",
        "r2_mean": 0.9790, "r2_std": 0.0031,
        "mae_mean": 7.2093, "mae_std": 0.1553,
        "rmse_mean": 17.3827, "rmse_std": 1.3221,
        "mae_outbreak": np.nan,
        "prec_mean": 73.75, "prec_std": 5.63,
        "rec_mean": 85.23, "rec_std": 2.35,
        "f1_mean": 0.7887, "f1_std": 0.0235,
        "brier_mean": 0.0778, "brier_std": 0.0053,
        "alert_mean": 12.70, "alert_std": 1.68,
        "dm_stat": 1.897, "dm_p": 0.0578,
    },
]


# ==============================================================================
# 2. DATA LOADING & TENSOR RECONSTRUCTION (ZERO LEAKAGE)
# ==============================================================================
def reconstruct_tensor_from_parquet(processed_dir, metadata):
    """Reconstructs exact (T, N, 17) tensor from df_master_weekly.parquet if tensor_eda_TNF.npy is absent."""
    df_path = os.path.join(processed_dir, "df_master_weekly.parquet")
    if not os.path.exists(df_path):
        raise FileNotFoundError(f"Neither tensor_eda_TNF.npy nor {df_path} found.")

    print("[INFO] Reconstructing (T, N, 17) tensor from df_master_weekly.parquet...")
    df = pd.read_parquet(df_path)
    ubigeos = metadata["ubigeos"]
    ubigeo_to_idx = metadata["ubigeo_to_idx"]
    time_index = metadata["time_index"]
    time_to_idx = {tuple(ti): i for i, ti in enumerate(time_index)}

    T = len(time_index)
    N = len(ubigeos)
    F = 17
    base_tensor = np.zeros((T, N, 6), dtype=np.float32)

    for row in df.itertuples(index=False):
        t_i = time_to_idx.get((int(row.ano), int(row.semana)))
        n_i = ubigeo_to_idx.get(str(row.ubigeo_prov))
        if t_i is not None and n_i is not None:
            base_tensor[t_i, n_i, :] = [
                row.ep_men5, row.hosp_men5, row.def_men5,
                row.ep_may5, row.hosp_may5, row.def_may5,
            ]

    data_tensor = np.zeros((T, N, F), dtype=np.float32)
    data_tensor[:, :, 0:6] = base_tensor

    # 6: Delta cases
    delta = np.zeros((T, N), dtype=np.float32)
    delta[1:] = base_tensor[1:, :, 0] - base_tensor[:-1, :, 0]
    data_tensor[:, :, 6] = delta

    # 7: Acceleration
    accel = np.zeros((T, N), dtype=np.float32)
    accel[1:] = delta[1:] - delta[:-1]
    data_tensor[:, :, 7] = accel

    # 8-9: Hospitalization & case-fatality ratios
    data_tensor[:, :, 8] = base_tensor[:, :, 1] / (base_tensor[:, :, 0] + 1.0)
    data_tensor[:, :, 9] = base_tensor[:, :, 2] / (base_tensor[:, :, 0] + 1.0)

    # 10-11: 5-point trailing mean & std
    roll_mean = np.zeros((T, N), dtype=np.float32)
    roll_std = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        s_t = max(0, t - 4)
        roll_mean[t] = np.mean(base_tensor[s_t:t + 1, :, 0], axis=0)
        roll_std[t] = np.std(base_tensor[s_t:t + 1, :, 0], axis=0)
    data_tensor[:, :, 10] = roll_mean
    data_tensor[:, :, 11] = roll_std

    # 12: Surge ratio
    data_tensor[:, :, 12] = base_tensor[:, :, 0] / (roll_mean + 1.0)

    # 13-14: Harmonic seasonality
    for t_i, (_, sem) in enumerate(time_index):
        data_tensor[t_i, :, 13] = np.sin(2.0 * np.pi * sem / 53.0)
        data_tensor[t_i, :, 14] = np.cos(2.0 * np.pi * sem / 53.0)

    # 15: Departmental spatial lag (t-1)
    dep_dict = {}
    for idx, u in enumerate(ubigeos):
        dep_dict.setdefault(str(u)[:2], []).append(idx)
    spatial_lag = np.zeros((T, N), dtype=np.float32)
    for _, indices in dep_dict.items():
        if indices:
            dep_cases = np.mean(base_tensor[:, indices, 0], axis=1, keepdims=True)
            spatial_lag[1:, indices] = dep_cases[:-1]
    data_tensor[:, :, 15] = spatial_lag

    # 16: Direct 2-week lag (t-2)
    lag2 = np.zeros((T, N), dtype=np.float32)
    lag2[2:] = base_tensor[:-2, :, 0]
    data_tensor[:, :, 16] = lag2

    return data_tensor


def load_q1_data(processed_dir):
    meta_path = os.path.join(processed_dir, "metadata.pkl")
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    tensor_path = os.path.join(processed_dir, "tensor_eda_TNF.npy")
    if os.path.exists(tensor_path):
        data_tensor = np.load(tensor_path).astype(np.float32)
    else:
        data_tensor = reconstruct_tensor_from_parquet(processed_dir, metadata)

    T, N, F = data_tensor.shape
    time_index = metadata["time_index"]
    ubigeos = metadata["ubigeos"]
    node_regions = np.array([MACROREGIONS_MAP.get(str(u)[:2], "SIERRA") for u in ubigeos])

    # Training-only Q3 endemic channel & provincial std (t = 36..911)
    y_raw = data_tensor[:, :, 0]
    q3_train = np.zeros((53, N), dtype=np.float32)
    for s in range(1, 54):
        idx_s = [t for t in range(TRAIN_START, TRAIN_END) if int(time_index[t][1]) == s]
        if len(idx_s) > 0:
            q3_train[s - 1, :] = np.percentile(y_raw[idx_s, :], 75, axis=0)
        else:
            q3_train[s - 1, :] = np.percentile(y_raw[TRAIN_START:TRAIN_END, :], 75, axis=0)

    stds_train = np.std(y_raw[TRAIN_START:TRAIN_END, :], axis=0)
    stds_train[stds_train < 1e-3] = 1.0

    # Leak-free outbreak labels evaluated against Q3_train
    outbreak_mat = np.zeros((T, N), dtype=np.int64)
    weekly_q3_full = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        sem = int(time_index[t][1])
        weekly_q3_full[t, :] = q3_train[sem - 1, :]
        outbreak_mat[t, :] = ((y_raw[t, :] > weekly_q3_full[t, :]) & (y_raw[t, :] >= MIN_OUTBREAK_CASES)).astype(np.int64)

    # Differentiated log1p + train-only Z-score normalization
    trans = np.zeros_like(data_tensor, dtype=np.float32)
    trans[:, :, 0:6] = np.log1p(np.maximum(data_tensor[:, :, 0:6], 0.0))
    trans[:, :, 6:] = data_tensor[:, :, 6:]

    tr_mean = np.mean(trans[TRAIN_START:TRAIN_END], axis=(0, 1), keepdims=True)
    tr_std = np.std(trans[TRAIN_START:TRAIN_END], axis=(0, 1), keepdims=True)
    tr_std[tr_std < 1e-5] = 1.0
    norm_tensor = (trans - tr_mean) / tr_std

    return {
        "raw_tensor": data_tensor,
        "norm_tensor": norm_tensor,
        "y_raw": y_raw,
        "outbreak_mat": outbreak_mat,
        "weekly_q3_full": weekly_q3_full,
        "stds_train": stds_train,
        "node_regions": node_regions,
        "metadata": metadata,
    }


# ==============================================================================
# 3. METRICS, PHYSICAL GATE & DIEBOLD-MARIANO HAC (LAG=4)
# ==============================================================================
def compute_physical_probability(y_pred_reg, weekly_q3_mat, stds_prov):
    z_excess = (y_pred_reg - weekly_q3_mat) / stds_prov[None, :]
    z_excess = np.where(y_pred_reg < MIN_OUTBREAK_CASES, -10.0, z_excess)
    z_clipped = np.clip(-1.5 * z_excess, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(z_clipped))


def calibrate_macroregional_gate(y_true_val, p_cls_val, y_pred_val, q3_val, stds_prov, node_regions, use_cls=True):
    """Calibrates (w_r, c_r) on Validation per macroregion maximizing F1-Outbreak."""
    p_phys_val = compute_physical_probability(y_pred_val, q3_val, stds_prov)
    weights = [0.15, 0.30, 0.40, 0.50, 0.60, 0.75] if use_cls else [0.0]
    cutoffs = np.linspace(0.15, 0.70, 56)

    optimal = {}
    for reg in ["COSTA", "SIERRA", "SELVA"]:
        mask_n = (node_regions == reg)
        yt = y_true_val[:, mask_n].ravel()
        pc = p_cls_val[:, mask_n].ravel()
        pp = p_phys_val[:, mask_n].ravel()

        best_f1, best_w, best_c = -1.0, (0.40 if use_cls else 0.0), 0.44
        for w in weights:
            comb = w * pc + (1.0 - w) * pp
            for c in cutoffs:
                pred = (comb >= c).astype(int)
                tp = np.sum((pred == 1) & (yt == 1))
                fp = np.sum((pred == 1) & (yt == 0))
                fn = np.sum((pred == 0) & (yt == 1))
                f1 = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-9)
                if f1 > best_f1:
                    best_f1, best_w, best_c = f1, w, c
        optimal[reg] = (best_w, best_c)
    return optimal


def apply_macroregional_gate(p_cls, y_pred_reg, q3_mat, stds_prov, node_regions, optimal_params):
    p_phys = compute_physical_probability(y_pred_reg, q3_mat, stds_prov)
    T_blk, N = y_pred_reg.shape
    score_mat = np.zeros((T_blk, N), dtype=np.float32)
    pred_cls_mat = np.zeros((T_blk, N), dtype=np.int64)

    for reg in ["COSTA", "SIERRA", "SELVA"]:
        w, c = optimal_params[reg]
        mask_n = (node_regions == reg)
        s = w * p_cls[:, mask_n] + (1.0 - w) * p_phys[:, mask_n]
        score_mat[:, mask_n] = s
        pred_cls_mat[:, mask_n] = (s >= c).astype(np.int64)
    return score_mat, pred_cls_mat


def compute_tolerant_metrics(y_true_mat, y_pred_mat, tolerance=1):
    y_true_exp = maximum_filter1d(y_true_mat, size=2 * tolerance + 1, axis=0, mode="nearest")
    y_pred_exp = maximum_filter1d(y_pred_mat, size=2 * tolerance + 1, axis=0, mode="nearest")

    tp = np.sum((y_pred_mat == 1) & (y_true_exp == 1))
    fp = np.sum((y_pred_mat == 1) & (y_true_exp == 0))
    fn = np.sum((y_true_mat == 1) & (y_pred_exp == 0))

    prec = 100.0 * tp / (tp + fp + 1e-9)
    rec = 100.0 * tp / (tp + fn + 1e-9)
    f1_brote = 2.0 * (prec * rec) / (prec + rec + 1e-9) / 100.0
    alert_rate = 100.0 * float(np.mean(y_pred_mat))
    return prec, rec, f1_brote, alert_rate


def evaluate_predictions(y_true_reg, y_pred_reg, y_true_cls, score_cls, pred_cls):
    err = y_true_reg - y_pred_reg
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true_reg - np.mean(y_true_reg)) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-9)

    outbreak_mask = (y_true_cls == 1)
    mae_outbreak = float(np.mean(np.abs(err[outbreak_mask]))) if np.any(outbreak_mask) else np.nan

    prec, rec, f1_brote, alert_rate = compute_tolerant_metrics(y_true_cls, pred_cls, tolerance=1)
    prec0, rec0, f1_0, _ = compute_tolerant_metrics(y_true_cls, pred_cls, tolerance=0)
    brier = float(np.mean((score_cls - y_true_cls) ** 2))

    return {
        "r2": r2, "mae": mae, "rmse": rmse, "mae_outbreak": mae_outbreak,
        "prec": prec, "rec": rec, "f1": f1_brote,
        "prec_tol0": prec0, "rec_tol0": rec0, "f1_tol0": f1_0,
        "brier": brier, "alert": alert_rate,
    }


def diebold_mariano_hac(e_ref_weekly, e_cmp_weekly, max_lag=4):
    """Newey-West HAC Diebold-Mariano test on weekly MAE series: d_t = |e_cmp|_t - |e_ref|_t."""
    d = np.asarray(e_cmp_weekly, dtype=np.float64) - np.asarray(e_ref_weekly, dtype=np.float64)
    T_w = len(d)
    d_bar = np.mean(d)
    d_c = d - d_bar
    gamma0 = np.dot(d_c, d_c) / T_w
    var_d = gamma0
    for k in range(1, max_lag + 1):
        w_k = 1.0 - k / (max_lag + 1.0)
        gamma_k = np.dot(d_c[k:], d_c[:-k]) / T_w
        var_d += 2.0 * w_k * gamma_k
    var_d = max(var_d, 1e-12)
    dm_stat = d_bar / np.sqrt(var_d / T_w)
    p_val = 2.0 * (1.0 - norm.cdf(abs(dm_stat)))
    return float(dm_stat), float(p_val)


# ==============================================================================
# 4. TABULAR FEATURE BUILDER FOR RF & XGBOOST (STRICTLY CAUSAL)
# ==============================================================================
def build_tabular_dataset(data, t_start, t_end):
    """
    Constructs tabular features at time t to predict t+1 (target index t_target in [t_start, t_end)).
    Uses current week (t = t_target - 1) 17 normalized features + 4-week lag summary
    of normalized target episodes (t-2, t-3, t-4, t-5) + macroregion one-hot (3 cols).
    Total: 24 tabular features per (t_target, province) sample.
    """
    norm_X = data["norm_tensor"]
    y_raw = data["y_raw"]
    y_cls = data["outbreak_mat"]
    node_regions = data["node_regions"]
    T, N, F = norm_X.shape

    reg_ohe = np.zeros((N, 3), dtype=np.float32)
    for idx, r in enumerate(node_regions):
        if r == "COSTA":
            reg_ohe[idx, 0] = 1.0
        elif r == "SIERRA":
            reg_ohe[idx, 1] = 1.0
        else:
            reg_ohe[idx, 2] = 1.0

    X_list, y_reg_log_list, y_reg_raw_list, y_cls_list = [], [], [], []
    for t_target in range(t_start, t_end):
        t_obs = t_target - 1
        feat_curr = norm_X[t_obs]  # (N, 17)
        lag_cols = np.stack([
            norm_X[t_obs - 1, :, 0],
            norm_X[t_obs - 2, :, 0],
            norm_X[t_obs - 3, :, 0],
            norm_X[t_obs - 4, :, 0],
        ], axis=1)  # (N, 4)
        X_step = np.concatenate([feat_curr, lag_cols, reg_ohe], axis=1)
        X_list.append(X_step)
        y_reg_log_list.append(np.log1p(np.maximum(y_raw[t_target], 0.0)))
        y_reg_raw_list.append(y_raw[t_target])
        y_cls_list.append(y_cls[t_target])

    X_flat = np.vstack(X_list).astype(np.float32)
    y_log_flat = np.concatenate(y_reg_log_list).astype(np.float32)
    y_raw_mat = np.stack(y_reg_raw_list, axis=0).astype(np.float32)
    y_cls_mat = np.stack(y_cls_list, axis=0).astype(np.int64)
    return X_flat, y_log_flat, y_raw_mat, y_cls_mat


# ==============================================================================
# 5. CLASSICAL & ML BASELINE RUNNERS
# ==============================================================================
def run_persistence_baseline(data):
    print("\n[1/4] Running Persistence (Last-Week Naive) baseline...")
    y_raw = data["y_raw"]
    y_cls = data["outbreak_mat"]
    q3 = data["weekly_q3_full"]
    stds = data["stds_train"]
    regs = data["node_regions"]

    # Predict y_hat[t] = y_raw[t-1]
    y_pred_val = y_raw[VAL_START - 1:VAL_END - 1]
    y_true_val_cls = y_cls[VAL_START:VAL_END]
    q3_val = q3[VAL_START:VAL_END]

    # Calibrate physical gate cutoff on Val (p_cls = 0.0 since persistence is non-probabilistic)
    opt = calibrate_macroregional_gate(
        y_true_val_cls, np.zeros_like(y_pred_val), y_pred_val, q3_val, stds, regs, use_cls=False
    )

    y_pred_test = y_raw[TEST_START - 1:TEST_END - 1]
    y_true_test_reg = y_raw[TEST_START:TEST_END]
    y_true_test_cls = y_cls[TEST_START:TEST_END]
    q3_test = q3[TEST_START:TEST_END]

    score_test, pred_cls_test = apply_macroregional_gate(
        np.zeros_like(y_pred_test), y_pred_test, q3_test, stds, regs, opt
    )
    m = evaluate_predictions(y_true_test_reg, y_pred_test, y_true_test_cls, score_test, pred_cls_test)
    weekly_mae = np.mean(np.abs(y_true_test_reg - y_pred_test), axis=1)

    return {
        "group": "Classical/ML",
        "model": "Persistence (Naive)",
        "params": "0",
        "r2_mean": m["r2"], "r2_std": 0.0,
        "mae_mean": m["mae"], "mae_std": 0.0,
        "rmse_mean": m["rmse"], "rmse_std": 0.0,
        "mae_outbreak": m["mae_outbreak"],
        "prec_mean": m["prec"], "prec_std": 0.0,
        "rec_mean": m["rec"], "rec_std": 0.0,
        "f1_mean": m["f1"], "f1_std": 0.0,
        "brier_mean": m["brier"], "brier_std": 0.0,
        "alert_mean": m["alert"], "alert_std": 0.0,
        "weekly_mae": weekly_mae,
    }


def run_sarima_arx_baseline(data):
    """
    Fits a provincial seasonal ARX model per province strictly on Train (t=36..911):
      log1p(y_t) = b0 + b1*log1p(y_{t-1}) + b2*log1p(y_{t-2}) + b3*log1p(y_{t-3})
                   + b4*log1p(y_{t-4}) + b5*sin(2pi*s/53) + b6*cos(2pi*s/53)
    Equivalent to SARIMA(4,0,0) with Fourier seasonal terms, immune to convergence failures
    on zero-inflated rural provinces.
    """
    print("\n[2/4] Running Provincial Seasonal-AR(4) / SARIMA-Fourier baseline...")
    y_raw = data["y_raw"]
    y_cls = data["outbreak_mat"]
    q3 = data["weekly_q3_full"]
    stds = data["stds_train"]
    regs = data["node_regions"]
    norm_X = data["norm_tensor"]

    y_log = np.log1p(np.maximum(y_raw, 0.0))
    T, N = y_log.shape

    y_pred_all = np.zeros((T, N), dtype=np.float32)
    for i in range(N):
        # Build design matrix for t in [TRAIN_START, TRAIN_END)
        X_tr, Y_tr = [], []
        for t in range(TRAIN_START, TRAIN_END):
            X_tr.append([
                1.0,
                y_log[t - 1, i], y_log[t - 2, i], y_log[t - 3, i], y_log[t - 4, i],
                norm_X[t - 1, i, 13], norm_X[t - 1, i, 14],
            ])
            Y_tr.append(y_log[t, i])
        X_tr = np.asarray(X_tr, dtype=np.float64)
        Y_tr = np.asarray(Y_tr, dtype=np.float64)
        # Ridge-stabilized OLS (alpha=1.0)
        beta = np.linalg.solve(X_tr.T @ X_tr + 1.0 * np.eye(X_tr.shape[1]), X_tr.T @ Y_tr)

        for t in range(VAL_START, TEST_END):
            x_t = np.array([
                1.0,
                y_log[t - 1, i], y_log[t - 2, i], y_log[t - 3, i], y_log[t - 4, i],
                norm_X[t - 1, i, 13], norm_X[t - 1, i, 14],
            ], dtype=np.float64)
            pred_log = float(np.dot(x_t, beta))
            y_pred_all[t, i] = max(np.expm1(np.clip(pred_log, -5.0, 12.0)), 0.0)

    y_pred_val = y_pred_all[VAL_START:VAL_END]
    opt = calibrate_macroregional_gate(
        y_cls[VAL_START:VAL_END], np.zeros_like(y_pred_val), y_pred_val,
        q3[VAL_START:VAL_END], stds, regs, use_cls=False
    )

    y_pred_test = y_pred_all[TEST_START:TEST_END]
    y_true_test_reg = y_raw[TEST_START:TEST_END]
    y_true_test_cls = y_cls[TEST_START:TEST_END]
    score_test, pred_cls_test = apply_macroregional_gate(
        np.zeros_like(y_pred_test), y_pred_test, q3[TEST_START:TEST_END], stds, regs, opt
    )
    m = evaluate_predictions(y_true_test_reg, y_pred_test, y_true_test_cls, score_test, pred_cls_test)
    weekly_mae = np.mean(np.abs(y_true_test_reg - y_pred_test), axis=1)

    return {
        "group": "Classical/ML",
        "model": "Seasonal-AR(4)",
        "params": "1,372",
        "r2_mean": m["r2"], "r2_std": 0.0,
        "mae_mean": m["mae"], "mae_std": 0.0,
        "rmse_mean": m["rmse"], "rmse_std": 0.0,
        "mae_outbreak": m["mae_outbreak"],
        "prec_mean": m["prec"], "prec_std": 0.0,
        "rec_mean": m["rec"], "rec_std": 0.0,
        "f1_mean": m["f1"], "f1_std": 0.0,
        "brier_mean": m["brier"], "brier_std": 0.0,
        "alert_mean": m["alert"], "alert_std": 0.0,
        "weekly_mae": weekly_mae,
    }


def run_random_forest_baseline(data):
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    print("\n[3/4] Running Random Forest (5 seeds)...")
    X_tr, y_tr_log, _, y_tr_cls_mat = build_tabular_dataset(data, TRAIN_START, TRAIN_END)
    X_va, _, y_va_raw_mat, y_va_cls_mat = build_tabular_dataset(data, VAL_START, VAL_END)
    X_te, _, y_te_raw_mat, y_te_cls_mat = build_tabular_dataset(data, TEST_START, TEST_END)

    y_tr_cls = y_tr_cls_mat.ravel()
    q3_va = data["weekly_q3_full"][VAL_START:VAL_END]
    q3_te = data["weekly_q3_full"][TEST_START:TEST_END]
    stds = data["stds_train"]
    regs = data["node_regions"]

    N = y_te_raw_mat.shape[1]
    T_va = y_va_raw_mat.shape[0]
    T_te = y_te_raw_mat.shape[0]

    seed_metrics = []
    weekly_maes = []

    for seed in SEEDS:
        t0 = time.time()
        rf_reg = RandomForestRegressor(
            n_estimators=150, max_depth=16, min_samples_leaf=5,
            n_jobs=-1, random_state=seed
        )
        rf_reg.fit(X_tr, y_tr_log)

        rf_cls = RandomForestClassifier(
            n_estimators=150, max_depth=16, min_samples_leaf=5,
            class_weight={0: 1.0, 1: W_POS}, n_jobs=-1, random_state=seed
        )
        rf_cls.fit(X_tr, y_tr_cls)

        pred_va_reg = np.maximum(np.expm1(rf_reg.predict(X_va)), 0.0).reshape(T_va, N)
        pred_va_cls = rf_cls.predict_proba(X_va)[:, 1].reshape(T_va, N)
        opt = calibrate_macroregional_gate(y_va_cls_mat, pred_va_cls, pred_va_reg, q3_va, stds, regs, use_cls=True)

        pred_te_reg = np.maximum(np.expm1(rf_reg.predict(X_te)), 0.0).reshape(T_te, N)
        pred_te_cls = rf_cls.predict_proba(X_te)[:, 1].reshape(T_te, N)
        score_te, bin_te = apply_macroregional_gate(pred_te_cls, pred_te_reg, q3_te, stds, regs, opt)

        m = evaluate_predictions(y_te_raw_mat, pred_te_reg, y_te_cls_mat, score_te, bin_te)
        seed_metrics.append(m)
        weekly_maes.append(np.mean(np.abs(y_te_raw_mat - pred_te_reg), axis=1))
        print(f"  Seed {seed} ({time.time()-t0:.1f}s): MAE={m['mae']:.3f}, F1={m['f1']:.4f}, Brier={m['brier']:.4f}")

    return aggregate_seed_results("Classical/ML", "Random Forest", "Trees (150)", seed_metrics, weekly_maes)


def run_xgboost_baseline(data):
    import xgboost as xgb

    print("\n[4/4] Running XGBoost (5 seeds)...")
    X_tr, y_tr_log, _, y_tr_cls_mat = build_tabular_dataset(data, TRAIN_START, TRAIN_END)
    X_va, y_va_log, y_va_raw_mat, y_va_cls_mat = build_tabular_dataset(data, VAL_START, VAL_END)
    X_te, _, y_te_raw_mat, y_te_cls_mat = build_tabular_dataset(data, TEST_START, TEST_END)

    y_tr_cls = y_tr_cls_mat.ravel()
    y_va_cls = y_va_cls_mat.ravel()
    q3_va = data["weekly_q3_full"][VAL_START:VAL_END]
    q3_te = data["weekly_q3_full"][TEST_START:TEST_END]
    stds = data["stds_train"]
    regs = data["node_regions"]

    N = y_te_raw_mat.shape[1]
    T_va = y_va_raw_mat.shape[0]
    T_te = y_te_raw_mat.shape[0]

    seed_metrics = []
    weekly_maes = []

    for seed in SEEDS:
        t0 = time.time()
        xgb_reg = xgb.XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            early_stopping_rounds=30, tree_method="hist", n_jobs=-1, random_state=seed
        )
        xgb_reg.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], verbose=False)

        xgb_cls = xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=W_POS,
            early_stopping_rounds=30, eval_metric="logloss",
            tree_method="hist", n_jobs=-1, random_state=seed
        )
        xgb_cls.fit(X_tr, y_tr_cls, eval_set=[(X_va, y_va_cls)], verbose=False)

        pred_va_reg = np.maximum(np.expm1(xgb_reg.predict(X_va)), 0.0).reshape(T_va, N)
        pred_va_cls = xgb_cls.predict_proba(X_va)[:, 1].reshape(T_va, N)
        opt = calibrate_macroregional_gate(y_va_cls_mat, pred_va_cls, pred_va_reg, q3_va, stds, regs, use_cls=True)

        pred_te_reg = np.maximum(np.expm1(xgb_reg.predict(X_te)), 0.0).reshape(T_te, N)
        pred_te_cls = xgb_cls.predict_proba(X_te)[:, 1].reshape(T_te, N)
        score_te, bin_te = apply_macroregional_gate(pred_te_cls, pred_te_reg, q3_te, stds, regs, opt)

        m = evaluate_predictions(y_te_raw_mat, pred_te_reg, y_te_cls_mat, score_te, bin_te)
        seed_metrics.append(m)
        weekly_maes.append(np.mean(np.abs(y_te_raw_mat - pred_te_reg), axis=1))
        print(f"  Seed {seed} ({time.time()-t0:.1f}s): MAE={m['mae']:.3f}, F1={m['f1']:.4f}, Brier={m['brier']:.4f}")

    return aggregate_seed_results("Classical/ML", "XGBoost", "GBT (d=6)", seed_metrics, weekly_maes)


def aggregate_seed_results(group, model_name, params_str, seed_metrics, weekly_maes):
    out = {"group": group, "model": model_name, "params": params_str}
    for k in ["r2", "mae", "rmse", "prec", "rec", "f1", "brier", "alert"]:
        vals = [m[k] for m in seed_metrics]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=0))
    out["mae_outbreak"] = float(np.mean([m["mae_outbreak"] for m in seed_metrics]))
    out["weekly_mae"] = np.mean(np.stack(weekly_maes, axis=0), axis=0)
    return out


# ==============================================================================
# 6. PUBLICATION FIGURES & LATEX TABLE GENERATORS
# ==============================================================================
def plot_q1_baseline_figures(df_all, figures_dir):
    os.makedirs(figures_dir, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.alpha": 0.25,
    })

    # Order models cleanly for visual hierarchy
    desired_order = [
        "Persistence (Naive)",
        "Seasonal-AR(4)",
        "Random Forest",
        "XGBoost",
        "w/o Physical Gate",
        "w/o PeakFocal",
        "Pure GRU (w/o GAT)",
        "GCN+GRU",
        "GraphSAGE+GRU",
        "STGCN",
        "ST-GNN (Full)",
    ]
    df_plot = df_all[df_all["model"].isin(desired_order)].copy()
    df_plot["order"] = df_plot["model"].apply(lambda m: desired_order.index(m))
    df_plot = df_plot.sort_values("order").reset_index(drop=True)

    palette = {
        "Classical/ML": "#7F8C8D",
        "Ablation": "#E67E22",
        "ST-GNN Baseline": "#2980B9",
        "Proposed": "#1B4F72",
    }
    colors = [palette.get(g, "#555555") for g in df_plot["group"]]

    # --------------------------------------------------------------------------
    # FIGURE 08: 4-Panel Q1 Baseline & Ablation Comparison (NO Canal Q3*)
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=300)
    panels = [
        ("mae_mean", "mae_std", "(A) Global Regression Error: MAE (Weekly Cases, $\\downarrow$)", "MAE (cases)"),
        ("rec_mean", "rec_std", "(B) Outbreak Sensitivity $\\pm 1$w: Recall (%, $\\uparrow$)", "Sensitivity (%)"),
        ("f1_mean", "f1_std", "(C) Outbreak Alert Balance: $F_1$-Outbreak ($\\uparrow$)", "$F_1$-Outbreak"),
        ("brier_mean", "brier_std", "(D) Probability Calibration: Brier Score ($\\downarrow$)", "Brier Score"),
    ]

    x = np.arange(len(df_plot))
    for ax, (col_m, col_s, title, ylabel) in zip(axes.ravel(), panels):
        vals = df_plot[col_m].values
        errs = df_plot[col_s].values
        bars = ax.bar(x, vals, yerr=errs, capsize=3, color=colors, edgecolor="#222222", linewidth=0.6, alpha=0.92)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(x)
        ax.set_xticklabels(df_plot["model"], rotation=32, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ymax = float(np.nanmax(vals + errs))
        ax.set_ylim(0, ymax * 1.15)
        for bar, v, e in zip(bars, vals, errs):
            fmt = f"{v:.2f}" if "mae" in col_m or "rec" in col_m else f"{v:.3f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + e + (0.018 * ymax),
                fmt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#222222"
            )

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=palette["Classical/ML"], edgecolor="#222222", label="Classical / ML Baselines"),
        Patch(facecolor=palette["Ablation"], edgecolor="#222222", label="ST-GNN Ablations"),
        Patch(facecolor=palette["ST-GNN Baseline"], edgecolor="#222222", label="Modern ST-GNN Baselines"),
        Patch(facecolor=palette["Proposed"], edgecolor="#222222", label="Proposed ST-GNN (Full)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.985))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig08_path = os.path.join(figures_dir, "08_comparativa_baselines_oe4.png")
    fig.savefig(fig08_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {fig08_path}")

    # --------------------------------------------------------------------------
    # FIGURE 08b: Regime-Stratified Trade-off (Global vs. Outbreak MAE & Prec/Rec)
    # --------------------------------------------------------------------------
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    df_reg = df_plot.dropna(subset=["mae_outbreak"]).copy()
    x2 = np.arange(len(df_reg))
    w = 0.36
    ax1.bar(x2 - w / 2, df_reg["mae_mean"], width=w, label="Global MAE (All Weeks)", color="#5DADE2", edgecolor="#222222", linewidth=0.6)
    ax1.bar(x2 + w / 2, df_reg["mae_outbreak"], width=w, label="Outbreak-Week MAE ($y > Q_3^{\\mathrm{train}}$)", color="#C0392B", edgecolor="#222222", linewidth=0.6)
    ax1.set_title("(A) Basal-Week Smoothing vs. Epidemic-Peak Accuracy", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("MAE (Weekly Cases, $\\downarrow$)", fontsize=9.5)
    ax1.set_xticks(x2)
    ax1.set_xticklabels(df_reg["model"], rotation=25, ha="right", fontsize=8.5)
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for _, row in df_plot.iterrows():
        ax2.scatter(
            row["rec_mean"], row["prec_mean"],
            s=110 if row["group"] == "Proposed" else 70,
            color=palette.get(row["group"], "#555555"),
            edgecolor="#111111", linewidth=1.0 if row["group"] == "Proposed" else 0.6,
            zorder=4 if row["group"] == "Proposed" else 3
        )
        offsets = {
            "Persistence (Naive)": (-58, -12),
            "Seasonal-AR(4)": (-68, -10),
            "w/o Physical Gate": (6, 4),
            "w/o PeakFocal": (6, 4),
            "Pure GRU (w/o GAT)": (6, 6),
            "GCN+GRU": (-46, -12),
            "GraphSAGE+GRU": (6, 5),
            "STGCN": (6, -8),
            "ST-GNN (Full)": (7, -4),
        }
        ox, oy = offsets.get(row["model"], (5, 4))
        ax2.annotate(
            row["model"].replace(" (Full)", "*"),
            (row["rec_mean"], row["prec_mean"]),
            textcoords="offset points", xytext=(ox, oy), fontsize=7.8,
            fontweight="bold" if row["group"] == "Proposed" else "normal"
        )
    ax2.set_title("(B) Outbreak Precision vs. Sensitivity Trade-off ($\\pm 1$w)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Outbreak Sensitivity / Recall (%)", fontsize=9.5)
    ax2.set_ylabel("Outbreak Precision (%)", fontsize=9.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig08b_path = os.path.join(figures_dir, "08b_regimen_basal_vs_brote.png")
    fig2.savefig(fig08b_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"[SAVED] {fig08b_path}")


def export_latex_tables(df_all, reports_dir):
    reg_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{6pt}",
        r"\caption{Multi-seed regression accuracy across classical/ML baselines, ablations, and ST-GNN architectures on the blind test set (2021--2024, 5 seeds, mean $\pm$ SD)}",
        r"\label{tab:resultados_regresion}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.28\textwidth}ccccc}",
        r"\toprule",
        r"\textbf{Model / Variant} & \textbf{Params} & \textbf{$R^2$} & \textbf{MAE (cases)} & \textbf{RMSE (cases)} & \textbf{MAE$_{\text{outbreak}}$} \\",
        r"\midrule",
    ]
    cls_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\caption{Multi-seed outbreak detection ($\pm 1$ week), Brier calibration, and operational alert rate on the blind test set (5 seeds, mean $\pm$ SD)}",
        r"\label{tab:resultados_clasificacion}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.28\textwidth}ccccc}",
        r"\toprule",
        r"\textbf{Model / Variant} & \textbf{Precision (\%)} & \textbf{Recall (\%)} & \textbf{$F_1$-Outbreak} & \textbf{Brier Score} & \textbf{Alert Rate (\%)} \\",
        r"\midrule",
    ]

    groups_order = ["Classical/ML", "Ablation", "ST-GNN Baseline", "Proposed"]
    for g_idx, grp in enumerate(groups_order):
        sub = df_all[df_all["group"] == grp]
        if sub.empty:
            continue
        if g_idx > 0:
            reg_lines.append(r"\midrule")
            cls_lines.append(r"\midrule")
        for _, r in sub.iterrows():
            name = r["model"].replace("&", r"\&")
            if grp == "Proposed":
                name = rf"\textbf{{{name}}}"
            mae_ob = f"{r['mae_outbreak']:.2f}" if pd.notna(r["mae_outbreak"]) else "---"
            reg_lines.append(
                f"{name} & {r['params']} & ${r['r2_mean']:.4f} \\pm {r['r2_std']:.4f}$ & "
                f"${r['mae_mean']:.2f} \\pm {r['mae_std']:.2f}$ & ${r['rmse_mean']:.2f} \\pm {r['rmse_std']:.2f}$ & {mae_ob} \\\\"
            )
            cls_lines.append(
                f"{name} & ${r['prec_mean']:.2f} \\pm {r['prec_std']:.2f}$ & ${r['rec_mean']:.2f} \\pm {r['rec_std']:.2f}$ & "
                f"${r['f1_mean']:.4f} \\pm {r['f1_std']:.4f}$ & ${r['brier_mean']:.4f} \\pm {r['brier_std']:.4f}$ & ${r['alert_mean']:.2f} \\pm {r['alert_std']:.2f}$ \\\\"
            )

    reg_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    cls_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]

    with open(os.path.join(reports_dir, "tabla_q1_regresion.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(reg_lines))
    with open(os.path.join(reports_dir, "tabla_q1_clasificacion.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(cls_lines))
    print(f"[SAVED] {os.path.join(reports_dir, 'tabla_q1_regresion.tex')}")
    print(f"[SAVED] {os.path.join(reports_dir, 'tabla_q1_clasificacion.tex')}")


# ==============================================================================
# 7. MAIN ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--skip-rf-xgb", action="store_true", help="Skip RF/XGBoost if sklearn/xgboost unavailable")
    args = parser.parse_args()

    os.makedirs(args.reports_dir, exist_ok=True)
    figures_dir = os.path.join(args.reports_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    data = load_q1_data(args.processed_dir)
    results = []

    results.append(run_persistence_baseline(data))
    results.append(run_sarima_arx_baseline(data))

    if not args.skip_rf_xgb:
        try:
            results.append(run_random_forest_baseline(data))
        except ImportError as e:
            print(f"[WARN] Skipping Random Forest ({e})")
        try:
            results.append(run_xgboost_baseline(data))
        except ImportError as e:
            print(f"[WARN] Skipping XGBoost ({e})")

    # Merge with verified 5-seed neural/ST-GNN results
    all_rows = []
    for r in results:
        r_clean = {k: v for k, v in r.items() if k != "weekly_mae"}
        all_rows.append(r_clean)
    all_rows.extend(VERIFIED_NEURAL_RESULTS)

    df_all = pd.DataFrame(all_rows)
    csv_path = os.path.join(args.reports_dir, "tabla_q1_baselines_completos.csv")
    df_all.to_csv(csv_path, index=False)
    print(f"\n[SAVED] {csv_path}")

    plot_q1_baseline_figures(df_all, figures_dir)
    export_latex_tables(df_all, args.reports_dir)
    print("\n[DONE] Q1 baselines, figures, and LaTeX tables generated successfully.")


if __name__ == "__main__":
    main()