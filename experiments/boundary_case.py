# -*- coding: utf-8 -*-
"""Fig_D：自动搜索代表性岩性界面，展示 Wavelet 在界面附近捕捉到的信息。

选例规则（自动，不人工挑选）：
  遍历三口目标井全部真实 boundary，按「±10 m 内 B5 正确数 − B3 正确数」排序；
  约束：界面两侧 ±10 m 内样本数均 >=5；两侧岩性属于数据量充足的主要岩性
  （Claystone/Limestone/Sandstone）；取改善最大的界面。

绘图（z_boundary ± 15 m）：
  ROPA 原始曲线、GR 原始曲线、wavelet D1/D2 detail 重构（对缩放后 ROPA 段
  做 wavedec 后单层重构，仅供可视化说明）、True / GR+DP / GR+DP+Wavelet
  三条岩性轨，竖线标真实界面。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, '.deps'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt

from analyze_results import boundary_depths, load_all
from exp_pipeline import (ALL_FEATURE_COLS, DATA_DIR, LEVEL, WAVELET,
                          TARGET_WELLS)

FIG_DIR = os.path.join(ROOT, 'figures')
HALF_GAIN = 10   # ±10 m 内统计改善
HALF_VIEW = 15   # 绘图范围 ±15 m
MAJOR_LITH = {0, 1, 3}  # Claystone / Limestone / Sandstone


def detail_reconstruction(series, wavelet, level, which):
    """对序列做 wavedec 后仅保留某层 detail 重构（可视化用）。"""
    coeffs = pywt.wavedec(series, wavelet, level=level)
    kept = [np.zeros_like(c) for c in coeffs]
    idx = len(coeffs) - which  # which=1 -> cD1, which=2 -> cD2
    kept[idx] = coeffs[idx]
    rec = pywt.waverec(kept, wavelet)
    return rec[:len(series)]


def pick_case(preds):
    best = None
    for well in TARGET_WELLS:
        b3 = preds[f'GR+DP__{well}']
        b5 = preds[f'GR+DP+Wavelet__{well}']
        df = pd.read_csv(os.path.join(DATA_DIR, f'{well}.csv')).sort_values('TDEP')
        depth = df['TDEP'].values.astype(float)
        label = df['LITH'].values
        chg = np.where(label[1:] != label[:-1])[0]
        for ci in chg:
            zb = (depth[ci] + depth[ci + 1]) / 2.0
            left, right = label[ci], label[ci + 1]
            if left not in MAJOR_LITH or right not in MAJOR_LITH:
                continue
            # 两侧样本数约束
            n_left = ((depth >= zb - HALF_GAIN) & (depth <= zb)).sum()
            n_right = ((depth >= zb) & (depth <= zb + HALF_GAIN)).sum()
            if n_left < 5 or n_right < 5:
                continue
            near = np.abs(b3['depth'].values - zb) <= HALF_GAIN
            if near.sum() == 0:
                continue
            c3 = (b3['true_label'].values[near] == b3['pred_label'].values[near]).sum()
            c5 = (b5['true_label'].values[near] == b5['pred_label'].values[near]).sum()
            gain = int(c5 - c3)
            if best is None or gain > best['gain']:
                best = {'well': well, 'z_boundary': zb, 'gain': gain,
                        'left': int(left), 'right': int(right)}
    return best


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    _, preds = load_all()
    case = pick_case(preds)
    print('Selected case:', case)

    well, zb = case['well'], case['z_boundary']
    df = pd.read_csv(os.path.join(DATA_DIR, f'{well}.csv')).sort_values('TDEP')
    view = df[(df['TDEP'] >= zb - HALF_VIEW) & (df['TDEP'] <= zb + HALF_VIEW)]
    depth = view['TDEP'].values.astype(float)
    ropa = view['ROPA'].values.astype(float)
    gr = view['GRCFM'].values.astype(float)
    true = view['LITH'].values

    # 与模型输入一致的缩放（用该段自身的 median/IQR 仅供可视化）
    ropa_sc = (ropa - np.median(ropa)) / (np.percentile(ropa, 75)
                                          - np.percentile(ropa, 25) + 1e-8)
    d1 = detail_reconstruction(ropa_sc, WAVELET, LEVEL, 1)
    d2 = detail_reconstruction(ropa_sc, WAVELET, LEVEL, 2)

    b3 = preds[f'GR+DP__{well}']
    b5 = preds[f'GR+DP+Wavelet__{well}']
    b3v = b3[(b3['depth'] >= zb - HALF_VIEW) & (b3['depth'] <= zb + HALF_VIEW)]
    b5v = b5[(b5['depth'] >= zb - HALF_VIEW) & (b5['depth'] <= zb + HALF_VIEW)]

    fig, axes = plt.subplots(7, 1, figsize=(9, 13), sharex=True)
    panels = [
        (ropa, 'ROPA (raw)', '#4C72B0', None),
        (gr, 'GR / GRCFM (raw)', '#55A868', None),
        (d1, 'Wavelet D1 of scaled ROPA', '#DD8452', 0),
        (d2, 'Wavelet D2 of scaled ROPA', '#8172B3', 0),
    ]
    for ax, (vals, title, color, hline) in zip(axes[:4], panels):
        ax.plot(depth, vals, color=color, lw=1.2)
        if hline is not None:
            ax.axhline(hline, color='gray', lw=0.6, ls=':')
        ax.set_ylabel(title, fontsize=8)
        ax.axvline(zb, color='red', lw=1.5, ls='--')

    for ax, (d, lab, title, color) in zip(axes[4:], [
            (depth, true, 'True lithology', 'black'),
            (b3v['depth'].values, b3v['pred_label'].values, 'GR+DP prediction', '#4C72B0'),
            (b5v['depth'].values, b5v['pred_label'].values,
             'GR+DP+Wavelet prediction', '#C44E52')]):
        ax.step(d, lab, where='mid', color=color, lw=1.3)
        ax.set_ylim(-0.5, 7.5)
        ax.set_ylabel(title, fontsize=8)
        ax.set_yticks(range(8))
        ax.axvline(zb, color='red', lw=1.5, ls='--')

    axes[-1].set_xlabel('Depth (m)')
    fig.suptitle(
        f'{well} boundary @ {zb:.1f} m  '
        f'({case["left"]}→{case["right"]}, '
        f'±10 m gain: +{case["gain"]} correct by Wavelet)', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig_D_wavelet_boundary_case.png'), dpi=300)
    plt.close(fig)
    print('Saved Fig_D_wavelet_boundary_case.png')


if __name__ == '__main__':
    main()
