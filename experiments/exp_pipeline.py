# -*- coding: utf-8 -*-
"""
跨井随钻岩性识别 —— 论文级实验重构（Experiment A/B）共享管线。

复用 src/data_processing.py 的函数与 src/transformer_sample.py 的模型，
仅实现编排层差异（详见 EXPERIMENT_REPORT.md 的 Original/Correction/Impact 表）：
  1. 不使用缺失的 FCN 模块（原代码中该 import 未被使用）。
  2. Wavelet 只作用于 DP 列，GR 保持原始（按任务书定义；原代码对全部特征列做小波）。
  3. 验证集改为训练井内部 15% 分层抽样（原代码用 F11A 整井做验证，
     跨井实验中 F11A 是目标井，不能沿用）。
  4. 固定全局随机种子 42（torch/np/random）。
  5. 训练数据整体驻留 GPU、手动 batch（等价于 DataLoader shuffle，仅工程加速）。
  6. 指标增加 macro-F1 / weighted-F1 / Cohen's kappa。
"""
import json
import os
import random
import sys

import numpy as np
import pandas as pd

# 依赖见 requirements.txt（PyWavelets 等）；.deps 为可选的本地依赖目录
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, '.deps'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score)
from sklearn.model_selection import train_test_split

from data_processing import apply_wavelet_transform, calculate_global_statistics, load_data
from transformer_sample import SimpleTransformerClassifier

# ---------------------------------------------------------------- 常量
WELLS = ['F1', 'F1A', 'F1B', 'F1C', 'F11A', 'F11B', 'F11T2', 'F15D']
TARGET_WELLS = ['F11A', 'F11T2', 'F15D']
DATA_DIR = os.path.join(ROOT, 'data')
RESULTS_DIR = os.path.join(ROOT, 'results')
PREDS_DIR = os.path.join(RESULTS_DIR, 'preds')
METRICS_DIR = os.path.join(RESULTS_DIR, 'metrics')

LABEL_COL = 'LITH'
DEPTH_COL = 'TDEP'
DROP_COLS = ['TDEP', 'UCS']
GR_COL = 'GRCFM'
# DP = 除 TDEP/UCS/LITH/GRCFM 外的 15 列（保持 CSV 原始列序）
ALL_FEATURE_COLS = ['GRCFM', 'ROPA', 'HKLA', 'WOBA', 'TQA', 'RPMB', 'SPPA',
                    'TVA', 'MFOA', 'MFIA', 'BDTI', 'BDDI', 'BRTI', 'BRVC',
                    'TCTI', 'GASA']
DP_COLS = [c for c in ALL_FEATURE_COLS if c != GR_COL]

NUM_CLASSES = 8
WINDOW_SIZE = 60
WAVELET = 'sym8'
LEVEL = 2
HIDDEN_DIM = 32
NUM_HEADS = 2
NUM_LAYERS = 2
DROPOUT = 0.2
EPOCHS = 200
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-5
VAL_SIZE = 0.15
SEED = 42

# 5 种输入表征配置：唯一实验变量
FEATURE_CONFIGS = {
    'GR': {'use_gr': True, 'use_dp': False, 'use_wavelet': False},
    'DP': {'use_gr': False, 'use_dp': True, 'use_wavelet': False},
    'GR+DP': {'use_gr': True, 'use_dp': True, 'use_wavelet': False},
    'DP+Wavelet': {'use_gr': False, 'use_dp': True, 'use_wavelet': True},
    'GR+DP+Wavelet': {'use_gr': True, 'use_dp': True, 'use_wavelet': True},
}
CONFIG_ORDER = ['GR', 'DP', 'GR+DP', 'DP+Wavelet', 'GR+DP+Wavelet']

# wavedec(level=2) 系数顺序为 [cA2, cD2, cD1]，逐 DP 列 stack，
# 故每个 DP 列的 3 个 wavelet 特征列按此索引取 band（用于 scale-wise ablation）。
BAND_IDX = {'A2': 0, 'D2': 1, 'D1': 2}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def raw_cols_for(cfg):
    cols = []
    if cfg['use_gr']:
        cols.append(GR_COL)
    if cfg['use_dp']:
        cols.extend(DP_COLS)
    return cols


def select_wavelet_bands(wav, bands):
    """从 (window, n_dp*(LEVEL+1)) 的 wavelet 特征中按 band 选列。

    每个 DP 列占连续 LEVEL+1 列，顺序 [A2, D2, D1]（见 BAND_IDX）。
    """
    n_bands = LEVEL + 1
    cols = [j * n_bands + BAND_IDX[b]
            for j in range(wav.shape[1] // n_bands) for b in bands]
    return wav[:, cols]


def input_dim_for(cfg):
    dim = len(raw_cols_for(cfg))
    if cfg['use_wavelet']:
        bands = cfg.get('wavelet_bands')
        dim += len(DP_COLS) * (len(bands) if bands else LEVEL + 1)
    return dim


def build_windows(df, cfg, median, iqr, all_cols):
    """逐井构建因果滑动窗口样本（窗口末端=当前深度，label=当前深度岩性）。

    返回 X (n, window, dim), y (n,), depths (n,)
    """
    feats = df[all_cols].values.astype(np.float32)
    labels = df[LABEL_COL].values
    depths = df[DEPTH_COL].values
    feats_scaled = (feats - median) / iqr

    raw_idx = [all_cols.index(c) for c in raw_cols_for(cfg)]
    dp_idx = [all_cols.index(c) for c in DP_COLS]

    n = feats.shape[0]
    X, y, d = [], [], []
    for i in range(WINDOW_SIZE - 1, n):
        window = feats_scaled[i - WINDOW_SIZE + 1:i + 1, :]
        parts = [window[:, raw_idx]]
        if cfg['use_wavelet']:
            wav = apply_wavelet_transform(window[:, dp_idx], WAVELET, LEVEL)
            if cfg.get('wavelet_bands'):
                wav = select_wavelet_bands(wav, cfg['wavelet_bands'])
            parts.append(wav)
        X.append(np.concatenate(parts, axis=1))
        y.append(labels[i])
        d.append(depths[i])
    return (np.asarray(X, dtype=np.float32),
            np.asarray(y, dtype=np.int64),
            np.asarray(d, dtype=np.float64))


def make_model(input_dim, device):
    return SimpleTransformerClassifier(
        input_dim=input_dim, num_classes=NUM_CLASSES,
        num_layers=NUM_LAYERS, num_heads=NUM_HEADS,
        hidden_dim=HIDDEN_DIM, dropout=DROPOUT).to(device)


def batch_iterate(X, y, batch_size, shuffle, device):
    n = len(X)
    idx = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    for s in range(0, n, batch_size):
        b = idx[s:s + batch_size]
        yield X[b], y[b]


def compute_metrics(y_true, y_pred):
    """macro/weighted F1 只统计真实出现的类别，显式记录有效类别数。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    present = np.unique(y_true)
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=present, average='macro',
                                   zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, labels=present, average='weighted',
                                      zero_division=0)),
        'kappa': float(cohen_kappa_score(y_true, y_pred)),
        'n_classes_present': int(len(present)),
        'n_samples': int(len(y_true)),
    }


def train_and_eval(Xtr, ytr, Xval, yval, Xte, yte, input_dim, device, log=print,
                   seed=SEED):
    """固定 200 epoch；按训练井内部验证集准确率选最佳 epoch；返回测试预测与指标。"""
    set_seed(seed)
    model = make_model(input_dim, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    Xtr_t = torch.as_tensor(Xtr, device=device)
    ytr_t = torch.as_tensor(ytr, device=device)
    Xval_t = torch.as_tensor(Xval, device=device)
    yval_t = torch.as_tensor(yval, device=device)
    Xte_t = torch.as_tensor(Xte, device=device)

    best_val_acc, best_state, best_epoch = -1.0, None, -1
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in batch_iterate(Xtr_t, ytr_t, BATCH_SIZE, True, device):
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            correct, total = 0, 0
            for xb, yb in batch_iterate(Xval_t, yval_t, 1024, False, device):
                pred = model(xb).max(1)[1]
                correct += pred.eq(yb).sum().item()
                total += len(yb)
            val_acc = correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 20 == 0:
            log(f'    epoch {epoch + 1}/{EPOCHS}  val_acc={val_acc * 100:.2f}%  '
                f'best={best_val_acc * 100:.2f}% @ep{best_epoch}')

    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in batch_iterate(Xte_t, torch.zeros(len(Xte_t), dtype=torch.int64,
                                                    device=device), 1024, False, device):
            preds.append(model(xb).max(1)[1].cpu().numpy())
    y_pred = np.concatenate(preds)
    metrics = compute_metrics(yte, y_pred)
    metrics['best_epoch'] = best_epoch
    metrics['best_val_acc'] = best_val_acc
    return y_pred, metrics


def run_crosswell(config_name, test_well, log=print):
    """留一井 cross-well 训练：train=其余 7 井，scaler 只 fit 训练井。"""
    return run_crosswell_cfg(FEATURE_CONFIGS[config_name], config_name,
                             test_well, log)


def run_crosswell_cfg(cfg, config_name, test_well, log=print, seed=SEED):
    """run_crosswell 的主体，接受显式 cfg dict（供 scale-wise ablation 等
    新增配置复用，不必加入冻结的 FEATURE_CONFIGS）。

    seed 只控制训练随机性（模型初始化 + batch 顺序）；train/val 划分始终
    固定 random_state=SEED，保证不同 seed 下协议完全一致。"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_wells = [w for w in WELLS if w != test_well]

    dfs = {w: load_data(os.path.join(DATA_DIR, f'{w}.csv')) for w in WELLS}
    # scaler 只 fit 训练井（ALL_FEATURE_COLS 全列，保证各配置统计一致）
    median, iqr = calculate_global_statistics([dfs[w] for w in train_wells],
                                              ALL_FEATURE_COLS)

    Xtr_list, ytr_list = [], []
    for w in train_wells:
        X, y, _ = build_windows(dfs[w], cfg, median, iqr, ALL_FEATURE_COLS)
        Xtr_list.append(X)
        ytr_list.append(y)
    Xtr_all = np.concatenate(Xtr_list)
    ytr_all = np.concatenate(ytr_list)

    # 训练井内部 15% 分层验证集（仅用于选最佳 epoch，不含目标井任何信息）
    # 最小修复：当训练井合并后某类别样本数 <2（如 test=F11T2 时 coal 仅剩
    # F11B 的 1 条）分层抽样不可行，退化为同 seed 的普通随机划分。
    counts = np.bincount(ytr_all, minlength=NUM_CLASSES)
    stratify = ytr_all if counts[counts > 0].min() >= 2 else None
    if stratify is None:
        log('  [note] 某类别训练样本 <2，验证集退化为非分层随机划分')
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_all, ytr_all, test_size=VAL_SIZE, random_state=SEED, stratify=stratify)

    Xte, yte, dte = build_windows(dfs[test_well], cfg, median, iqr, ALL_FEATURE_COLS)

    log(f'  train={len(Xtr)} val={len(Xval)} test={len(Xte)} '
        f'input_dim={input_dim_for(cfg)}')
    y_pred, metrics = train_and_eval(Xtr, ytr, Xval, yval, Xte, yte,
                                     input_dim_for(cfg), device, log, seed=seed)
    metrics.update({'config': config_name, 'test_well': test_well,
                    'split_type': 'cross-well', 'input_dim': input_dim_for(cfg),
                    'seed': seed})
    pred_df = pd.DataFrame({'well': test_well, 'depth': dte,
                            'true_label': yte, 'pred_label': y_pred})
    return pred_df, metrics


def run_random_split(config_name='DP', log=print):
    """Experiment A1：8 井合并后分层 80/20 random split（沿用原 sample-based 思路）。

    注意：scaler fit 全部 8 井（含测试样本所在井）是 random-split 设定本身的
    性质，与 cross-well 协议不同，此处仅用于展示 within-distribution 性能上界。
    """
    cfg = FEATURE_CONFIGS[config_name]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dfs = {w: load_data(os.path.join(DATA_DIR, f'{w}.csv')) for w in WELLS}
    median, iqr = calculate_global_statistics(list(dfs.values()), ALL_FEATURE_COLS)

    X_list, y_list, d_list, w_list = [], [], [], []
    for w in WELLS:
        X, y, d = build_windows(dfs[w], cfg, median, iqr, ALL_FEATURE_COLS)
        X_list.append(X)
        y_list.append(y)
        d_list.append(d)
        w_list.append(np.array([w] * len(y)))
    X_all = np.concatenate(X_list)
    y_all = np.concatenate(y_list)
    d_all = np.concatenate(d_list)
    w_all = np.concatenate(w_list)

    idx_tr, idx_te = train_test_split(
        np.arange(len(X_all)), test_size=0.2, random_state=SEED, stratify=y_all)
    # 从训练部分再分 15% 验证（选最佳 epoch）
    idx_tr, idx_val = train_test_split(
        idx_tr, test_size=VAL_SIZE, random_state=SEED, stratify=y_all[idx_tr])

    log(f'  train={len(idx_tr)} val={len(idx_val)} test={len(idx_te)} '
        f'input_dim={input_dim_for(cfg)}')
    y_pred, metrics = train_and_eval(
        X_all[idx_tr], y_all[idx_tr], X_all[idx_val], y_all[idx_val],
        X_all[idx_te], y_all[idx_te], input_dim_for(cfg), device, log)
    metrics.update({'config': config_name, 'test_well': 'ALL(random)',
                    'split_type': 'random', 'input_dim': input_dim_for(cfg)})
    pred_df = pd.DataFrame({'well': w_all[idx_te], 'depth': d_all[idx_te],
                            'true_label': y_all[idx_te], 'pred_label': y_pred})
    return pred_df, metrics


def save_run(pred_df, metrics, tag):
    os.makedirs(PREDS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)
    pred_df.to_csv(os.path.join(PREDS_DIR, f'{tag}.csv'), index=False)
    with open(os.path.join(METRICS_DIR, f'{tag}.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def run_exists(tag):
    return (os.path.exists(os.path.join(PREDS_DIR, f'{tag}.csv'))
            and os.path.exists(os.path.join(METRICS_DIR, f'{tag}.json')))
