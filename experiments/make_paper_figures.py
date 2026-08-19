# -*- coding: utf-8 -*-
"""生成论文最终主图 Fig1–Fig5 与 Supplementary Fig S1/S2。
数据全部来自 results/ 原始输出（经 MASTER_RESULTS 同源逻辑计算）。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, '.deps'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import pywt
from sklearn.metrics import confusion_matrix

from analyze_results import LITH_NAMES, load_all
from analyze_transition import region_mask
from boundary_case import detail_reconstruction
from exp_pipeline import (CONFIG_ORDER, DATA_DIR, LEVEL, WAVELET, TARGET_WELLS)

FIG_DIR = os.path.join(ROOT, 'figures')
BASELINE, WAVELET_CFG = 'GR+DP', 'GR+DP+Wavelet'
C_BASE, C_WAV = '#4C72B0', '#C44E52'
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11,
                     'axes.labelsize': 10, 'figure.dpi': 100})


# ------------------------------------------------------------- Fig. 1
def fig1(metrics):
    labels = ['Random split\n(8 wells)'] + TARGET_WELLS
    acc = [metrics['DP__randomsplit']['accuracy']] + \
          [metrics[f'DP__{w}']['accuracy'] for w in TARGET_WELLS]
    mf1 = [metrics['DP__randomsplit']['macro_f1']] + \
          [metrics[f'DP__{w}']['macro_f1'] for w in TARGET_WELLS]
    x = np.arange(4)
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b1 = ax.bar(x - w / 2, acc, w, label='Accuracy', color='#4C72B0')
    b2 = ax.bar(x + w / 2, mf1, w, label='Macro-F1', color='#DD8452')
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012,
                    f'{r.get_height():.2f}', ha='center', fontsize=9)
    # 标注下降幅度
    for i, well in enumerate(TARGET_WELLS):
        drop = (acc[0] - acc[i + 1]) * 100
        ax.annotate(f'−{drop:.1f} pp', xy=(i + 1 - w / 2, acc[i + 1] + 0.09),
                    ha='center', fontsize=9, color='#C44E52')
    ax.set_xticks(x)
    ax.set_xticklabels(['Random split\n(8 wells)', 'Unseen well\nF11A',
                        'Unseen well\nF11T2', 'Unseen well\nF15D'])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('Score')
    ax.set_title('DP-only lithology identification:\nwithin-distribution vs unseen-well performance')
    ax.legend(loc='lower left')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig1_crosswell_gap.png'), dpi=300)
    plt.close(fig)


# ------------------------------------------------------------- Fig. 2
def fig2():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axis('off')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)

    def box(x, y, w, h, text, fc, fs=9, tc='black'):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
                     boxstyle='round,pad=0.08', fc=fc, ec='#555555', lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
                fontsize=fs, color=tc)

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='-|>', color='#333333', lw=1.4))

    # 三个信息源
    box(0.2, 3.5, 2.4, 1.0, 'GR (gamma ray)\nGeophysical observation\n(independent geological\nconstraint)', '#E8F0E8')
    box(0.2, 2.0, 2.4, 1.0, 'Raw drilling parameters\nDrilling state\n(what the response is)', '#E4EBF5')
    box(0.2, 0.5, 2.4, 1.0, 'Wavelet(DP), Sym8 L2\nMultiscale change\n(how the response varies\nacross depth scales)', '#F5E9E4')

    # 预处理
    box(3.4, 1.6, 2.0, 1.8, 'Causal sliding\nwindow (60)\n+ robust scaling\n(median/IQR,\ntrain wells only)', '#F2F2F2')
    # 融合
    box(6.0, 1.6, 1.7, 1.8, 'Feature\nintegration\n(sequence\nmatrix)', '#F2F2F2')
    # 编码器
    box(8.1, 1.6, 1.7, 1.8, 'Unified\nTransformer\nencoder\n(shared across\nall configs)', '#F2F2F2')
    # 输出
    box(8.1, 3.9, 1.7, 0.8, 'Lithology\n(8 classes)', '#DCE8DC')

    arrow(2.6, 4.0, 3.4, 3.0)
    arrow(2.6, 2.5, 3.4, 2.5)
    arrow(2.6, 1.0, 3.4, 2.0)
    arrow(5.4, 2.5, 6.0, 2.5)
    arrow(7.7, 2.5, 8.1, 2.5)
    arrow(8.95, 3.4, 8.95, 3.9)

    ax.text(5.0, 4.7, 'Same encoder, training protocol and hyperparameters for all configurations;\n'
                      'the only variable is the input representation.',
            ha='center', fontsize=9, style='italic', color='#444444')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig2_framework.png'), dpi=300,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)


# ------------------------------------------------------------- Fig. 3
def fig3(metrics):
    x = np.arange(len(CONFIG_ORDER))
    width = 0.25
    colors = ['#4C72B0', '#DD8452', '#55A868']
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, well in enumerate(TARGET_WELLS):
        vals = [metrics[f'{cfg}__{well}']['accuracy'] for cfg in CONFIG_ORDER]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=well, color=colors[i])
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.008,
                    f'{r.get_height():.2f}', ha='center', fontsize=7.5)
    # 标出 Wavelet 相对 GR+DP 的增减
    for i, well in enumerate(TARGET_WELLS):
        base = metrics[f'{BASELINE}__{well}']['accuracy']
        full = metrics[f'{WAVELET_CFG}__{well}']['accuracy']
        d = (full - base) * 100
        color = '#2E7D32' if d >= 0 else '#C62828'
        ax.annotate(f'{d:+.1f} pp', xy=(4 + (i - 1) * width, full + 0.055),
                    ha='center', fontsize=9, color=color, weight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['GR', 'DP', 'GR+DP', 'DP+Wavelet', 'GR+DP+Wavelet'])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Accuracy')
    ax.set_title('Cross-well feature ablation (unseen-well accuracy;\n'
                 'annotations: change of GR+DP+Wavelet relative to GR+DP)')
    ax.legend(title='Test well', loc='lower left')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig3_feature_ablation.png'), dpi=300)
    plt.close(fig)


# ------------------------------------------------------------- Fig. 4
def fig4(preds):
    frames = []
    for model in [BASELINE, WAVELET_CFG]:
        for well in TARGET_WELLS:
            df = preds[f'{model}__{well}'].copy()
            df['model'] = model
            frames.append(df)
    from analyze_results import attach_boundary_info
    data = attach_boundary_info(pd.concat(frames, ignore_index=True))

    from sklearn.metrics import f1_score
    regions = [('Overall', 'Overall'), ('±1 m', '±1 m'), ('±3 m', '±3 m'),
               ('±5 m', '±5 m'), ('Interior', 'Interior')]
    xlabels = ['Overall', '±1 m', '±3 m', '±5 m', 'Interior']
    deltas_mean, per_well = [], {w: [] for w in TARGET_WELLS}
    for region_cn, _ in regions:
        vals = []
        for well in TARGET_WELLS:
            wf1 = {}
            for model in [BASELINE, WAVELET_CFG]:
                sub = data[(data['well'] == well) & (data['model'] == model)]
                mask = region_mask(sub, region_cn)
                yt, yp = sub['true_label'].values[mask], sub['pred_label'].values[mask]
                wf1[model] = f1_score(yt, yp, labels=np.unique(yt),
                                      average='weighted', zero_division=0)
            d = wf1[WAVELET_CFG] - wf1[BASELINE]
            per_well[well].append(d)
            vals.append(d)
        deltas_mean.append(np.mean(vals))

    x = np.arange(len(xlabels))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    colors = ['#2E7D32' if v >= 0 else '#C62828' for v in deltas_mean]
    bars = ax.bar(x, deltas_mean, 0.5, color=colors, alpha=0.85, zorder=3)
    for well, marker in zip(TARGET_WELLS, ['o', 's', '^']):
        ax.plot(x, per_well[well], marker=marker, ls='--', lw=1, ms=5,
                alpha=0.7, label=well, zorder=4)
    mean_patch = mpatches.Patch(facecolor='gray', alpha=0.85,
                                label='Mean of 3 wells (bar)')
    for xi, v in zip(x, deltas_mean):
        if v >= 0.02:
            ax.text(xi, 0.008, f'{v:+.3f}', ha='center', va='bottom',
                    fontsize=10, weight='bold', color='white', zorder=5)
        else:
            ax.text(xi, v - 0.014, f'{v:+.3f}', ha='center', va='top',
                    fontsize=10, weight='bold', zorder=5,
                    bbox=dict(facecolor='white', edgecolor='none',
                              alpha=0.75, pad=1))
    ax.axhline(0, color='black', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(-0.13, 0.27)
    ax.set_ylabel('Δ Weighted-F1\n(GR+DP+Wavelet − GR+DP)')
    ax.set_xlabel('Distance to nearest true lithological boundary')
    ax.set_title('Wavelet gain is localized around lithological transitions')
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=[mean_patch] + handles,
              labels=['Mean of 3 wells (bar)'] + labels,
              fontsize=8, loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig4_transition_gain.png'), dpi=300)
    plt.close(fig)


# ------------------------------------------------------------- Fig. 5
def fig5(preds):
    well, zb = 'F11A', 3604.5
    HALF_VIEW = 15
    df = pd.read_csv(os.path.join(DATA_DIR, f'{well}.csv')).sort_values('TDEP')
    view = df[(df['TDEP'] >= zb - HALF_VIEW) & (df['TDEP'] <= zb + HALF_VIEW)]
    depth = view['TDEP'].values.astype(float)
    ropa = view['ROPA'].values.astype(float)
    gr = view['GRCFM'].values.astype(float)
    true = view['LITH'].values

    ropa_sc = (ropa - np.median(ropa)) / (np.percentile(ropa, 75)
                                          - np.percentile(ropa, 25) + 1e-8)
    d1 = detail_reconstruction(ropa_sc, WAVELET, LEVEL, 1)
    d2 = detail_reconstruction(ropa_sc, WAVELET, LEVEL, 2)

    b3 = preds[f'{BASELINE}__{well}']
    b5 = preds[f'{WAVELET_CFG}__{well}']
    b3v = b3[(b3['depth'] >= zb - HALF_VIEW) & (b3['depth'] <= zb + HALF_VIEW)]
    b5v = b5[(b5['depth'] >= zb - HALF_VIEW) & (b5['depth'] <= zb + HALF_VIEW)]

    fig, axes = plt.subplots(7, 1, figsize=(8.5, 12.5), sharex=True)
    curves = [(ropa, '(a) ROPA (raw)', '#4C72B0', None),
              (gr, '(b) GR / GRCFM (raw)', '#55A868', None),
              (d1, '(c) Wavelet D1 (scaled ROPA)', '#DD8452', 0),
              (d2, '(d) Wavelet D2 (scaled ROPA)', '#8172B3', 0)]
    for ax, (vals, title, color, hline) in zip(axes[:4], curves):
        ax.plot(depth, vals, color=color, lw=1.3)
        if hline is not None:
            ax.axhline(hline, color='gray', lw=0.6, ls=':')
        ax.set_ylabel(title, fontsize=8.5)
    tracks = [(depth, true, '(e) True lithology', 'black'),
              (b3v['depth'].values, b3v['pred_label'].values,
               '(f) GR+DP prediction', C_BASE),
              (b5v['depth'].values, b5v['pred_label'].values,
               '(g) GR+DP+Wavelet prediction', C_WAV)]
    for ax, (d, lab, title, color) in zip(axes[4:], tracks):
        ax.step(d, lab, where='mid', color=color, lw=1.4)
        ax.set_ylim(-0.5, 7.5)
        ax.set_yticks(range(8))
        ax.set_ylabel(title, fontsize=8.5)
    for ax in axes:
        ax.axvline(zb, color='red', lw=1.6, ls='--')
    axes[0].text(zb + 0.2, axes[0].get_ylim()[1], 'true boundary\n(Sandstone→Claystone)',
                 color='red', fontsize=8.5, va='top')
    axes[-1].set_xlabel('Depth (m)')
    fig.suptitle(f'Representative boundary case: {well} @ {zb:.1f} m '
                 f'(Sandstone → Claystone)', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig5_boundary_case.png'), dpi=300)
    plt.close(fig)


# ------------------------------------------------------------- Fig. S1
def fig_s1():
    df = pd.read_csv(os.path.join(ROOT, 'results', 'MASTER_RESULTS.csv'))
    pc = df[df['sheet'] == 'PerClass_Analysis'].copy()
    pc = pc[pc['support'] >= 30]  # 主要岩性
    wells = TARGET_WELLS
    liths = sorted(pc['lithology'].unique())
    names = [LITH_NAMES[int(c)] for c in liths]
    x = np.arange(len(liths))
    width = 0.25
    colors = ['#4C72B0', '#DD8452', '#55A868']
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, well in enumerate(wells):
        sub = pc[pc['test_well'] == well].set_index('lithology')
        vals = [sub.loc[c, 'delta_f1'] if c in sub.index else 0 for c in liths]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=well, color=colors[i])
        for r, v in zip(bars, vals):
            if abs(v) >= 0.02:
                ax.text(r.get_x() + r.get_width() / 2,
                        v + (0.006 if v >= 0 else -0.014),
                        f'{v:+.2f}', ha='center', fontsize=7.5)
    ax.axhline(0, color='black', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('ΔF1 (Wavelet − Baseline)')
    ax.set_title('Per-class ΔF1 by unseen well (classes with support ≥ 30)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Supplementary_Fig_S1_PerClass_DeltaF1.png'),
                dpi=300)
    plt.close(fig)


# ------------------------------------------------------------- Fig. S2
def fig_s2(preds):
    well = 'F11T2'
    a = preds[f'{BASELINE}__{well}']
    b = preds[f'{WAVELET_CFG}__{well}']
    yt = a['true_label'].values
    cm_a = confusion_matrix(yt, a['pred_label'].values, labels=range(8))
    cm_b = confusion_matrix(yt, b['pred_label'].values, labels=range(8))
    delta = cm_b.astype(int) - cm_a.astype(int)
    np.fill_diagonal(delta, 0)  # 只展示错误重分配

    vmax = np.abs(delta).max()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(delta, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    names = [LITH_NAMES[i] for i in range(8)]
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    for i in range(8):
        for j in range(8):
            if delta[i, j] != 0:
                ax.text(j, i, f'{delta[i, j]:+d}', ha='center', va='center',
                        fontsize=8, color='black')
    ax.set_title('F11T2 error redistribution induced by Wavelet\n'
                 '(Δ confusion matrix = CM$_{GR+DP+Wavelet}$ − CM$_{GR+DP}$, '
                 'diagonal removed)')
    fig.colorbar(im, ax=ax, label='Δ count (red = increase under Wavelet)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Supplementary_Fig_S2_F11T2_DeltaConfusion.png'),
                dpi=300)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    metrics, preds = load_all()
    fig1(metrics)
    fig2()
    fig3(metrics)
    fig4(preds)
    fig5(preds)
    fig_s1()
    fig_s2(preds)
    print('All paper figures saved to', FIG_DIR)


if __name__ == '__main__':
    main()
