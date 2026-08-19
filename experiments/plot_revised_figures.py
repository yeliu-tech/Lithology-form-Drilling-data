# -*- coding: utf-8 -*-
"""重构主文图 Fig.1–Fig.5：scale-dependent transferability 主线（仅绘图）。

数据源全部为冻结结果（只读）：
  Fig.1  results/exp_A_crosswell_gap.csv          DP-only random vs cross-well
  Fig.2  results/exp_scale_ablation.csv           4 配置 × 3 井 + mean（seed 42）
  Fig.3  results/exp_scale_transition_gain.csv    D1/D2/Full 分区 ΔWeighted-F1
  Fig.4  results/all_predictions.csv + results/preds/GR+DP+D2__*.csv
  Fig.5  同 Fig.4 + results/selected_boundary_cases.csv + 原始井 CSV

不做任何平滑 / 后处理；色板与 plot_lithology_tracks.py 冻结色板完全一致。
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, '.deps'))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))

from plot_lithology_tracks import (LITH_COLORS, LITH_NAMES, draw_track,
                                   layout, save_all)  # noqa: E402
from boundary_case import detail_reconstruction  # noqa: E402
from exp_pipeline import DATA_DIR, LEVEL, WAVELET  # noqa: E402

RESULTS = os.path.join(ROOT, 'results')
PREDS = os.path.join(RESULTS, 'preds')

TARGET_WELLS = ['F11A', 'F11T2', 'F15D']
CONFIGS4 = ['GR+DP', 'GR+DP+D1', 'GR+DP+D2', 'GR+DP+Wavelet']
CFG_COLORS = {'GR+DP': '#4C72B0', 'GR+DP+D1': '#55A868',
              'GR+DP+D2': '#DD8452', 'GR+DP+Wavelet': '#C44E52'}
CFG_LABELS = {'GR+DP': 'GR+DP', 'GR+DP+D1': 'GR+DP+D1',
              'GR+DP+D2': 'GR+DP+D2', 'GR+DP+Wavelet': 'GR+DP+Full'}
REGIONS = ['Overall', '±1 m', '±3 m', '±5 m', 'Interior']
TRACK4 = ['True', 'GR+DP', 'GR+DP+D2', 'GR+DP+Wavelet']

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9,
    'axes.linewidth': 0.8,
    'axes.edgecolor': '0.2',
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
})


# ---------------------------------------------------------------- data
def load_track_data():
    """三口井 × [True, GR+DP, GR+DP+D2, GR+DP+Wavelet]，逐行深度对齐校验。"""
    allp = pd.read_csv(os.path.join(RESULTS, 'all_predictions.csv'))
    out = {}
    for well in TARGET_WELLS:
        base = allp[allp['model_configuration'] == f'GR+DP__{well}'] \
            .sort_values('depth').reset_index(drop=True)
        full = allp[allp['model_configuration'] == f'GR+DP+Wavelet__{well}'] \
            .sort_values('depth').reset_index(drop=True)
        d2 = pd.read_csv(os.path.join(PREDS, f'GR+DP+D2__{well}.csv')) \
            .sort_values('depth').reset_index(drop=True)
        n = len(base)
        assert len(full) == len(d2) == n, well
        assert (base['depth'].values == full['depth'].values).all(), well
        assert (base['depth'].values == d2['depth'].values).all(), well
        assert (base['true_label'].values == full['true_label'].values).all(), well
        assert (base['true_label'].values == d2['true_label'].values).all(), well
        out[well] = {
            'depth': base['depth'].values.astype(float),
            'True': base['true_label'].values.astype(int),
            'GR+DP': base['pred_label'].values.astype(int),
            'GR+DP+D2': d2['pred_label'].values.astype(int),
            'GR+DP+Wavelet': full['pred_label'].values.astype(int),
        }
        print(f'[data] {well}: n={n}  depth aligned across GR+DP/D2/Full')
    return out


def lith_legend(fig, x=0.845):
    handles = [Patch(facecolor=LITH_COLORS[c], edgecolor='0.4', lw=0.4,
                     label=LITH_NAMES[c]) for c in range(8)]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(x, 0.5),
               frameon=False, fontsize=8.5, title='Lithology', title_fontsize=9.5)


# ---------------------------------------------------------------- Fig.1
def fig1_crosswell_gap():
    df = pd.read_csv(os.path.join(RESULTS, 'exp_A_crosswell_gap.csv'))
    labels = ['Random\nsplit', 'F11A', 'F11T2', 'F15D']
    acc = df['accuracy'].values * 100
    mf1 = df['macro_f1'].values
    colors = ['#7F7F7F', '#4C72B0', '#4C72B0', '#4C72B0']

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for ax, vals, fmt, ylab, tag in [
            (axes[0], acc, '%.1f', 'Accuracy (%)', '(A)'),
            (axes[1], mf1, '%.3f', 'Macro-F1', '(B)')]:
        bars = ax.bar(labels, vals, color=colors, width=0.62,
                      edgecolor='0.2', linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt % v,
                    ha='center', va='bottom', fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_title(tag, loc='left', fontsize=10, weight='bold')
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis='y', alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].text(-0.0, -0.22, 'DP-only input; unseen-well testing',
                 transform=axes[0].transAxes, fontsize=8, color='0.35')
    fig.tight_layout()
    save_all(fig, 'Fig1_crosswell_gap_revised')


# ---------------------------------------------------------------- Fig.2
def fig2_scale_ablation():
    df = pd.read_csv(os.path.join(RESULTS, 'exp_scale_ablation.csv'))
    df = df[df['test_well'].isin(TARGET_WELLS + ['mean3'])]
    groups = TARGET_WELLS + ['Mean']
    piv = df.pivot(index='test_well', columns='feature_configuration',
                   values='accuracy').loc[
        ['F11A', 'F11T2', 'F15D', 'mean3'], CONFIGS4] * 100

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    n_g, n_c = len(groups), len(CONFIGS4)
    w = 0.19
    x = np.arange(n_g) + np.array([0, 0, 0, 0.35])  # Mean 组前留空隙
    for ci, cfg in enumerate(CONFIGS4):
        vals = piv[cfg].values
        bars = ax.bar(x + (ci - 1.5) * w, vals, width=w * 0.92,
                      color=CFG_COLORS[cfg], edgecolor='0.2', linewidth=0.5,
                      label=CFG_LABELS[cfg])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f'{v:.1f}',
                    ha='center', va='bottom', fontsize=6.4, rotation=90)
    ax.axvline(x[3] - 0.35 - 0.5 + 0.5 * (x[3] - 0.35 - x[2]), color='0.5',
               lw=0.7, ls='--')
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc='lower center',
              bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    save_all(fig, 'Fig2_scale_ablation')


# ---------------------------------------------------------------- Fig.3
def fig3_transition_gain():
    df = pd.read_csv(os.path.join(RESULTS, 'exp_scale_transition_gain.csv'))
    df = df[df['test_well'] == 'mean']
    models = ['GR+DP+D1', 'GR+DP+D2', 'GR+DP+Wavelet']
    piv = df.pivot(index='region', columns='model',
                   values='delta_weighted_f1').loc[REGIONS, models]

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    n_g, n_c = len(REGIONS), len(models)
    w = 0.24
    x = np.arange(n_g)
    for ci, m in enumerate(models):
        vals = piv[m].values
        bars = ax.bar(x + (ci - 1) * w, vals, width=w * 0.9,
                      color=CFG_COLORS[m], edgecolor='0.2', linewidth=0.5,
                      label=CFG_LABELS[m] + ' − GR+DP')
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2,
                    v + 0.004 if v >= 0 else v - 0.006,
                    f'{v:+.3f}', ha='center',
                    va='bottom' if v >= 0 else 'top',
                    fontsize=6.4, rotation=90)
    ax.axhline(0, color='k', lw=0.9, ls='--')
    ax.set_xticks(x)
    ax.set_xticklabels(REGIONS)
    ax.set_ylabel('ΔWeighted-F1 vs GR+DP\n(mean of three wells)')
    ax.set_ylim(piv.values.min() - 0.045, piv.values.max() + 0.045)
    ax.grid(axis='y', alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc='lower center',
              bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    save_all(fig, 'Fig3_transition_gain_by_scale')


# ---------------------------------------------------------------- Fig.4
def fig4_lithology_tracks(data):
    fig = plt.figure(figsize=(11.0, 11.5))
    bottom, top = 0.045, 0.895
    track_w, inner_gap, group_gap = 0.042, 0.009, 0.055
    xs, _ = layout(3, 4, track_w, inner_gap, group_gap, left=0.05)
    labels = ['True', 'GR+DP', 'GR+DP+D2', 'GR+DP+Full']
    for gi, well in enumerate(TARGET_WELLS):
        d = data[well]
        for ti, name in enumerate(TRACK4):
            ax = fig.add_axes([xs[gi][ti], bottom, track_w, top - bottom])
            draw_track(ax, d['depth'], d[name])
            if ti > 0:
                ax.set_yticklabels([])
            ax.text(0.5, 1.01, labels[ti], transform=ax.transAxes, rotation=40,
                    ha='left', va='bottom', fontsize=7.5)
        cx = xs[gi][0] + (4 * track_w + 3 * inner_gap) / 2
        fig.text(cx, 0.93, well, ha='center', va='bottom',
                 fontsize=13, weight='bold')
    fig.text(0.018, (top + bottom) / 2, 'Depth (m)', rotation=90,
             ha='center', va='center', fontsize=11)
    lith_legend(fig, x=0.80)
    save_all(fig, 'Fig4_lithology_tracks_threewells')


# ---------------------------------------------------------------- Fig.5
HALF_VIEW = 20.0
TRACK5 = ['True', 'GR+DP', 'GR+DP+D2', 'GR+DP+Wavelet']
TRACK5_LABELS = ['True', 'GR+DP', 'GR+DP+D2', 'GR+DP+Full']


def fig5_zoomed_cases(data):
    cases = pd.read_csv(os.path.join(RESULTS, 'selected_boundary_cases.csv'))
    case_order = [('a', 'F11A'), ('b', 'F15D'), ('c', 'F11T2')]

    fig = plt.figure(figsize=(13.8, 5.6))
    bottom, top = 0.16, 0.80
    curve_w, track_w, inner_gap, group_gap = 0.068, 0.024, 0.007, 0.045
    x = 0.045
    for tag, well in case_order:
        row = cases[cases['well'] == well].iloc[0]
        zb = row['boundary_depth']
        trans = f"{row['lithology_before']} → {row['lithology_after']}"

        raw = pd.read_csv(os.path.join(DATA_DIR, f'{well}.csv')) \
            .sort_values('TDEP')
        view = raw[(raw['TDEP'] >= zb - HALF_VIEW) & (raw['TDEP'] <= zb + HALF_VIEW)]
        depth = view['TDEP'].values.astype(float)
        ropa = view['ROPA'].values.astype(float)
        # 与 boundary_case.py 一致：段内 median/IQR 缩放，仅供可视化
        ropa_sc = (ropa - np.median(ropa)) / \
            (np.percentile(ropa, 75) - np.percentile(ropa, 25) + 1e-8)
        d2_curve = detail_reconstruction(ropa_sc, WAVELET, LEVEL, 2)

        d = data[well]
        mask = (d['depth'] >= zb - HALF_VIEW) & (d['depth'] <= zb + HALF_VIEW)
        pdepth = d['depth'][mask]
        ylim = (zb + HALF_VIEW, zb - HALF_VIEW)

        panels = []
        # ROPA 曲线
        ax = fig.add_axes([x, bottom, curve_w, top - bottom])
        ax.plot(ropa, depth, color='#4C72B0', lw=1.0)
        ax.set_ylim(ylim)
        ax.set_xlabel('ROPA (raw)', fontsize=7.5)
        ax.tick_params(labelsize=7)
        panels.append(ax)
        x += curve_w + inner_gap
        # D2 detail 曲线
        ax = fig.add_axes([x, bottom, curve_w, top - bottom])
        ax.plot(d2_curve, depth, color='#DD8452', lw=1.0)
        ax.axvline(0, color='0.6', lw=0.5, ls=':')
        ax.set_ylim(ylim)
        ax.set_yticklabels([])
        ax.set_xlabel('D2 detail of ROPA\n(visualization only)', fontsize=7.5)
        ax.tick_params(labelsize=7)
        panels.append(ax)
        x += curve_w + inner_gap
        # 4 条岩性轨迹
        for ti, name in enumerate(TRACK5):
            ax = fig.add_axes([x, bottom, track_w, top - bottom])
            draw_track(ax, pdepth, d[name][mask], ylim=ylim)
            ax.set_yticklabels([])
            ax.tick_params(axis='y', labelsize=7)
            ax.text(0.5, 1.02, TRACK5_LABELS[ti], transform=ax.transAxes,
                    rotation=40, ha='left', va='bottom', fontsize=6.8)
            panels.append(ax)
            x += track_w + inner_gap
        # 界面虚线 + 深度标注
        for ax in panels:
            ax.axhline(zb, color='red', lw=1.3, ls='--', zorder=5)
        panels[0].text(0.03, zb, f' {zb:.1f} m', color='red', fontsize=7,
                       ha='left', va='bottom',
                       transform=panels[0].get_yaxis_transform())
        # case 标题
        gx0 = panels[0].get_position().x0
        gx1 = panels[-1].get_position().x1
        fig.text((gx0 + gx1) / 2, 0.87,
                 f'({tag}) {well} @ {zb:.1f} m: {trans}',
                 ha='center', va='bottom', fontsize=10, weight='bold')
        x += group_gap - inner_gap

    fig.text(0.012, (top + bottom) / 2, 'Depth (m)', rotation=90,
             ha='center', va='center', fontsize=10)
    handles = [Patch(facecolor=LITH_COLORS[c], edgecolor='0.4', lw=0.4,
                     label=LITH_NAMES[c]) for c in range(8)]
    fig.legend(handles=handles, loc='lower center', ncol=8, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.005))
    save_all(fig, 'Fig5_zoomed_cases')


if __name__ == '__main__':
    fig1_crosswell_gap()
    fig2_scale_ablation()
    fig3_transition_gain()
    data = load_track_data()
    fig4_lithology_tracks(data)
    fig5_zoomed_cases(data)
    print('done.')
