# -*- coding: utf-8 -*-
"""汇总 Experiment A/B 结果：CSV 主表、Fig_A、Fig_B、深度轨迹图、all_predictions.csv。

boundary 距离用真实 TDEP 米值计算：相邻样本真实岩性变化处记为一个 boundary，
其深度取两相邻样本深度的中点；d_boundary(z)=min|z−z_boundary|。
"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exp_pipeline import (CONFIG_ORDER, DATA_DIR, METRICS_DIR, PREDS_DIR,
                          RESULTS_DIR, ROOT, TARGET_WELLS, WELLS)

FIG_DIR = os.path.join(ROOT, 'figures')
LITH_NAMES = {0: 'Claystone', 1: 'Limestone', 2: 'Dolomite', 3: 'Sandstone',
              4: 'Chalk', 5: 'Coal', 6: 'Siltstone', 7: 'Marl'}
REGION_ORDER = ['Overall', '±1 m', '±3 m', '±5 m', 'Interior']


def boundary_depths(well):
    """用完整原始井数据（真实 TDEP）求真实岩性界面深度。"""
    df = pd.read_csv(os.path.join(DATA_DIR, f'{well}.csv')).sort_values('TDEP')
    y = df['LITH'].values
    d = df['TDEP'].values.astype(float)
    chg = np.where(y[1:] != y[:-1])[0]
    return (d[chg] + d[chg + 1]) / 2.0  # 界面深度=两相邻样本深度中点


def attach_boundary_info(pred_df):
    """为 prediction 增加 distance_to_boundary 与 boundary_region。"""
    out = []
    for well in pred_df['well'].unique():
        sub = pred_df[pred_df['well'] == well].copy()
        zb = boundary_depths(well)
        if len(zb) == 0:
            dist = np.full(len(sub), np.inf)
        else:
            dist = np.abs(sub['depth'].values[:, None] - zb[None, :]).min(axis=1)
        sub['distance_to_boundary'] = dist
        sub['boundary_region'] = np.where(
            dist <= 1, '±1 m', np.where(
                dist <= 3, '±3 m', np.where(
                    dist <= 5, '±5 m', 'Interior')))
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def load_all():
    metrics = {}
    preds = {}
    for path in glob.glob(os.path.join(METRICS_DIR, '*.json')):
        tag = os.path.basename(path)[:-5]
        with open(path, encoding='utf-8') as f:
            metrics[tag] = json.load(f)
    for path in glob.glob(os.path.join(PREDS_DIR, '*.csv')):
        tag = os.path.basename(path)[:-4]
        preds[tag] = pd.read_csv(path)
    return metrics, preds


def make_exp_A(metrics):
    rows = []
    m = metrics['DP__randomsplit']
    rows.append({'split_type': 'random', 'test_well': 'ALL(random)',
                 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                 'weighted_f1': m['weighted_f1'], 'kappa': m['kappa']})
    for well in TARGET_WELLS:
        m = metrics[f'DP__{well}']  # A2 复用 B2 的 DP-only cross-well 结果
        rows.append({'split_type': 'cross-well', 'test_well': well,
                     'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                     'weighted_f1': m['weighted_f1'], 'kappa': m['kappa']})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp_A_crosswell_gap.csv'), index=False)
    return df


def fig_A(exp_A):
    labels = ['Random split\n(8 wells)'] + [f'Cross-well\n{w}' for w in TARGET_WELLS]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    w = 0.35
    acc = exp_A['accuracy'].values
    mf1 = exp_A['macro_f1'].values
    ax.bar(x - w / 2, acc, w, label='Accuracy', color='#4C72B0')
    ax.bar(x + w / 2, mf1, w, label='Macro-F1', color='#DD8452')
    for xi, v in zip(x - w / 2, acc):
        ax.text(xi, v + 0.01, f'{v:.2f}', ha='center', fontsize=8)
    for xi, v in zip(x + w / 2, mf1):
        ax.text(xi, v + 0.01, f'{v:.2f}', ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Experiment A: Random Split vs Cross-Well (DP only)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig_A_crosswell_gap.png'), dpi=300)
    plt.close(fig)


def make_exp_B(metrics):
    rows = []
    for well in TARGET_WELLS:
        for cfg in CONFIG_ORDER:
            m = metrics[f'{cfg}__{well}']
            rows.append({'test_well': well, 'feature_configuration': cfg,
                         'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                         'weighted_f1': m['weighted_f1'], 'kappa': m['kappa'],
                         'n_classes_present': m['n_classes_present'],
                         'best_epoch': m['best_epoch']})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp_B_feature_ablation.csv'), index=False)

    # 论文主表：指标 × 配置 透视 + mean/std
    tables = []
    for metric in ['accuracy', 'macro_f1', 'weighted_f1', 'kappa']:
        piv = df.pivot(index='test_well', columns='feature_configuration',
                       values=metric)[CONFIG_ORDER]
        piv.loc['mean'] = piv.mean()
        piv.loc['std'] = piv.std()
        piv.insert(0, 'metric', metric)
        tables.append(piv.reset_index())
    table = pd.concat(tables)
    table.to_csv(os.path.join(RESULTS_DIR, 'Table_B_Feature_Ablation.csv'),
                 index=False)
    return df


def fig_B(exp_B):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(CONFIG_ORDER))
    width = 0.25
    colors = ['#4C72B0', '#DD8452', '#55A868']
    for i, well in enumerate(TARGET_WELLS):
        sub = exp_B[exp_B['test_well'] == well].set_index('feature_configuration')
        vals = sub.loc[CONFIG_ORDER, 'weighted_f1'].values
        ax.bar(x + (i - 1) * width, vals, width, label=well, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(CONFIG_ORDER, fontsize=9)
    ax.set_ylabel('Weighted-F1')
    ax.set_ylim(0, 1.0)
    ax.set_title('Experiment B: Feature Representation Ablation (cross-well)')
    ax.legend(title='Test well')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig_B_ablation.png'), dpi=300)
    plt.close(fig)


def fig_depth_tracks(preds):
    """三口目标井：True vs GR+DP vs GR+DP+Wavelet 深度轨迹。"""
    for well in TARGET_WELLS:
        base = preds[f'GR+DP__{well}'].sort_values('depth')
        full = preds[f'GR+DP+Wavelet__{well}'].sort_values('depth')
        depth = base['depth'].values
        tracks = [('True', base['true_label'].values),
                  ('GR+DP', base['pred_label'].values),
                  ('GR+DP+Wavelet', full['pred_label'].values)]
        fig, axes = plt.subplots(1, 3, figsize=(5.5, 10), sharey=True)
        for ax, (name, labels) in zip(axes, tracks):
            ax.step(labels, depth, where='mid', lw=1.2)
            ax.set_title(name, fontsize=9)
            ax.set_xlim(-0.5, 7.5)
            ax.invert_yaxis()
            ax.set_xticks(range(8))
            ax.tick_params(labelsize=7)
        axes[0].set_ylabel('Depth (m)')
        fig.suptitle(f'{well}: True vs Predicted Lithology Track', fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f'Fig_B_depthtrack_{well}.png'), dpi=300)
        plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    metrics, preds = load_all()
    exp_A = make_exp_A(metrics)
    fig_A(exp_A)
    exp_B = make_exp_B(metrics)
    fig_B(exp_B)
    fig_depth_tracks(preds)

    # all_predictions.csv（15 个 cross-well run + random split）
    frames = []
    for tag, df in preds.items():
        d = df.copy()
        d['model_configuration'] = tag
        frames.append(d)
    all_preds = pd.concat(frames, ignore_index=True)
    all_preds = attach_boundary_info(all_preds)
    all_preds.to_csv(os.path.join(RESULTS_DIR, 'all_predictions.csv'), index=False)

    print('exp_A:\n', exp_A.round(4))
    print('\nexp_B summary (mean over wells):')
    print(exp_B.groupby('feature_configuration')[['accuracy', 'macro_f1',
                                                  'weighted_f1', 'kappa']].mean().round(4))
    print('\nall_predictions:', all_preds.shape)


if __name__ == '__main__':
    main()
