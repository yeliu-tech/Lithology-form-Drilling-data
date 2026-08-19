# -*- coding: utf-8 -*-
"""Experiment C：Transition-Zone Analysis（纯后处理，不重新训练）。

只比较 GR+DP (B3) 与 GR+DP+Wavelet (B5) 两组 prediction，
按真实岩性界面距离划分 Overall / ±1 m / ±3 m / ±5 m / Interior(>5 m) 区域。
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from analyze_results import attach_boundary_info, load_all
from exp_pipeline import RESULTS_DIR, ROOT, TARGET_WELLS

FIG_DIR = os.path.join(ROOT, 'figures')
REGIONS = ['Overall', '±1 m', '±3 m', '±5 m', 'Interior']
MODELS = ['GR+DP', 'GR+DP+Wavelet']


def region_mask(df, region):
    if region == 'Overall':
        return np.ones(len(df), dtype=bool)
    if region == '±1 m':
        return df['distance_to_boundary'].values <= 1
    if region == '±3 m':
        return df['distance_to_boundary'].values <= 3
    if region == '±5 m':
        return df['distance_to_boundary'].values <= 5
    return df['distance_to_boundary'].values > 5  # Interior


def region_metrics(y_true, y_pred):
    present = np.unique(y_true)
    return {
        'n_samples': len(y_true),
        'n_classes_present': len(present),
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, labels=present, average='macro',
                             zero_division=0),
        'weighted_f1': f1_score(y_true, y_pred, labels=present, average='weighted',
                                zero_division=0),
    }


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    _, preds = load_all()

    frames = []
    for model in MODELS:
        for well in TARGET_WELLS:
            df = preds[f'{model}__{well}'].copy()
            df['model'] = model
            frames.append(df)
    data = attach_boundary_info(pd.concat(frames, ignore_index=True))

    rows = []
    for well in TARGET_WELLS:
        for model in MODELS:
            sub = data[(data['well'] == well) & (data['model'] == model)]
            for region in REGIONS:
                mask = region_mask(sub, region)
                if mask.sum() == 0:
                    rows.append({'test_well': well, 'model': model, 'region': region,
                                 'n_samples': 0, 'n_classes_present': 0,
                                 'accuracy': np.nan, 'macro_f1': np.nan,
                                 'weighted_f1': np.nan})
                    continue
                m = region_metrics(sub['true_label'].values[mask],
                                   sub['pred_label'].values[mask])
                rows.append({'test_well': well, 'model': model, 'region': region, **m})
    exp_C = pd.DataFrame(rows)
    exp_C.to_csv(os.path.join(RESULTS_DIR, 'exp_C_transition_zone.csv'), index=False)

    # ΔMetric = Wavelet − baseline
    deltas = []
    for well in TARGET_WELLS + ['mean']:
        for region in REGIONS:
            if well == 'mean':
                vals = exp_C[exp_C['region'] == region].groupby('model')[
                    ['accuracy', 'macro_f1', 'weighted_f1']].mean()
            else:
                vals = exp_C[(exp_C['test_well'] == well)
                             & (exp_C['region'] == region)].set_index('model')[
                    ['accuracy', 'macro_f1', 'weighted_f1']]
            diff = vals.loc['GR+DP+Wavelet'] - vals.loc['GR+DP']
            deltas.append({'test_well': well, 'region': region,
                           'delta_accuracy': diff['accuracy'],
                           'delta_macro_f1': diff['macro_f1'],
                           'delta_weighted_f1': diff['weighted_f1']})
    delta_df = pd.DataFrame(deltas)
    delta_df.to_csv(os.path.join(RESULTS_DIR, 'exp_C_transition_gain.csv'), index=False)

    # Fig_C：三口井 mean，Weighted-F1 两条曲线
    mean_vals = exp_C.groupby(['model', 'region'])[
        ['accuracy', 'macro_f1', 'weighted_f1']].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(REGIONS))
    for model, color, marker in [('GR+DP', '#4C72B0', 'o'),
                                 ('GR+DP+Wavelet', '#C44E52', 's')]:
        vals = mean_vals[mean_vals['model'] == model].set_index('region').loc[
            REGIONS, 'weighted_f1'].values
        ax.plot(x, vals, marker=marker, color=color, label=model, lw=2)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.008, f'{v:.3f}', ha='center', fontsize=8, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(REGIONS)
    ax.set_ylabel('Weighted-F1')
    ax.set_title('Experiment C: Performance vs Distance to Lithological Boundary\n'
                 '(mean over F11A / F11T2 / F15D)')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig_C_transition_performance.png'), dpi=300)
    plt.close(fig)

    # 补充：per-well 图
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, well in zip(axes, TARGET_WELLS):
        for model, color, marker in [('GR+DP', '#4C72B0', 'o'),
                                     ('GR+DP+Wavelet', '#C44E52', 's')]:
            sub = exp_C[(exp_C['test_well'] == well) & (exp_C['model'] == model)]
            vals = sub.set_index('region').loc[REGIONS, 'weighted_f1'].values
            ax.plot(x, vals, marker=marker, color=color, label=model, lw=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(REGIONS, fontsize=8)
        ax.set_title(well)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Weighted-F1')
    axes[-1].legend(fontsize=8)
    fig.suptitle('Experiment C: per-well transition-zone performance')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig_C_transition_per_well.png'), dpi=300)
    plt.close(fig)

    print(exp_C.round(4).to_string())
    print('\nDelta (Wavelet - baseline):')
    print(delta_df.round(4).to_string())


if __name__ == '__main__':
    main()
