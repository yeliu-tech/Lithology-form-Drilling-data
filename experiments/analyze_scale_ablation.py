# -*- coding: utf-8 -*-
"""Scale-wise Wavelet ablation 分析（纯后处理，不重新训练）。

比较 4 种输入表征在三口 unseen wells 上的 Overall 与 transition-zone 性能：
  GR+DP  /  GR+DP+D1  /  GR+DP+D2  /  GR+DP+Wavelet (Full = A2+D2+D1)

回答：
  Q1 D1 是否更偏向局部突变（±1 m 增益最大）？
  Q2 D2 是否更偏向更宽的过渡区（±3/±5 m）？
  Q3 多尺度联合（Full）是否比单尺度更稳定？

输出：
  results/exp_scale_ablation.csv          Overall 指标（4 配置 × 3 井 + mean/std）
  results/exp_scale_transition.csv        分区指标（4 配置 × 3 井 × 5 区域）
  results/exp_scale_transition_gain.csv   相对 GR+DP 的 Δmetric
  figures/Supplementary_Fig_S3_Scale_Ablation.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from analyze_results import attach_boundary_info, load_all
from analyze_transition import REGIONS, region_mask
from exp_pipeline import RESULTS_DIR, ROOT, TARGET_WELLS

FIG_DIR = os.path.join(ROOT, 'figures')
CONFIGS = ['GR+DP', 'GR+DP+D1', 'GR+DP+D2', 'GR+DP+Wavelet']
NEW_CONFIGS = ['GR+DP+D1', 'GR+DP+D2', 'GR+DP+Wavelet']
STYLE = {'GR+DP': ('#4C72B0', 'o'),
         'GR+DP+D1': ('#55A868', '^'),
         'GR+DP+D2': ('#DD8452', 'v'),
         'GR+DP+Wavelet': ('#C44E52', 's')}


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
    metrics, preds = load_all()

    # ---------- 1) Overall 指标表 ----------
    rows = []
    for cfg in CONFIGS:
        for well in TARGET_WELLS:
            m = metrics[f'{cfg}__{well}']
            rows.append({'feature_configuration': cfg, 'test_well': well,
                         'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                         'weighted_f1': m['weighted_f1'], 'kappa': m['kappa'],
                         'n_samples': m['n_samples'],
                         'n_classes_present': m['n_classes_present'],
                         'input_dim': m['input_dim'],
                         'best_epoch': m['best_epoch']})
    overall = pd.DataFrame(rows)
    summary = []
    for cfg in CONFIGS:
        sub = overall[overall['feature_configuration'] == cfg]
        for stat in ['mean', 'std']:
            agg = getattr(sub[['accuracy', 'macro_f1', 'weighted_f1', 'kappa']],
                          stat)()
            summary.append({'feature_configuration': cfg,
                            'test_well': f'mean3' if stat == 'mean' else 'std3',
                            **{k: float(v) for k, v in agg.items()}})
    overall_out = pd.concat([overall, pd.DataFrame(summary)], ignore_index=True)
    overall_out.to_csv(os.path.join(RESULTS_DIR, 'exp_scale_ablation.csv'),
                       index=False)

    # ---------- 2) Transition-zone 分区指标 ----------
    frames = []
    for cfg in CONFIGS:
        for well in TARGET_WELLS:
            df = preds[f'{cfg}__{well}'].copy()
            df['model'] = cfg
            frames.append(df)
    data = attach_boundary_info(pd.concat(frames, ignore_index=True))

    rows = []
    for well in TARGET_WELLS:
        for cfg in CONFIGS:
            sub = data[(data['well'] == well) & (data['model'] == cfg)]
            for region in REGIONS:
                mask = region_mask(sub, region)
                if mask.sum() == 0:
                    rows.append({'test_well': well, 'model': cfg, 'region': region,
                                 'n_samples': 0, 'n_classes_present': 0,
                                 'accuracy': np.nan, 'macro_f1': np.nan,
                                 'weighted_f1': np.nan})
                    continue
                m = region_metrics(sub['true_label'].values[mask],
                                   sub['pred_label'].values[mask])
                rows.append({'test_well': well, 'model': cfg, 'region': region,
                             **m})
    trans = pd.DataFrame(rows)
    trans.to_csv(os.path.join(RESULTS_DIR, 'exp_scale_transition.csv'),
                 index=False)

    # ---------- 3) Δmetric vs GR+DP ----------
    deltas = []
    for well in TARGET_WELLS + ['mean']:
        for region in REGIONS:
            if well == 'mean':
                vals = trans[trans['region'] == region].groupby('model')[
                    ['accuracy', 'macro_f1', 'weighted_f1']].mean()
            else:
                vals = trans[(trans['test_well'] == well)
                             & (trans['region'] == region)].set_index('model')[
                    ['accuracy', 'macro_f1', 'weighted_f1']]
            base = vals.loc['GR+DP']
            for cfg in NEW_CONFIGS:
                diff = vals.loc[cfg] - base
                deltas.append({'test_well': well, 'model': cfg, 'region': region,
                               'delta_accuracy': diff['accuracy'],
                               'delta_macro_f1': diff['macro_f1'],
                               'delta_weighted_f1': diff['weighted_f1']})
    delta_df = pd.DataFrame(deltas)
    delta_df.to_csv(os.path.join(RESULTS_DIR, 'exp_scale_transition_gain.csv'),
                    index=False)

    # ---------- 4) Figure ----------
    mean_vals = trans.groupby(['model', 'region'])[
        ['weighted_f1']].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(REGIONS))
    for cfg in CONFIGS:
        color, marker = STYLE[cfg]
        vals = mean_vals[mean_vals['model'] == cfg].set_index('region').loc[
            REGIONS, 'weighted_f1'].values
        axes[0].plot(x, vals, marker=marker, color=color, label=cfg, lw=2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(REGIONS)
    axes[0].set_ylabel('Weighted-F1')
    axes[0].set_title('(a) Transition-zone Weighted-F1 (mean of 3 wells)')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    dmean = delta_df[delta_df['test_well'] == 'mean']
    for ci, cfg in enumerate(NEW_CONFIGS):
        color, marker = STYLE[cfg]
        vals = dmean[dmean['model'] == cfg].set_index('region').loc[
            REGIONS, 'delta_weighted_f1'].values
        axes[1].plot(x, vals, marker=marker, color=color,
                     label=f'{cfg} − GR+DP', lw=2)
        dx = (ci - 1) * 0.16  # 横向错开标注，避免重叠
        for xi, v in zip(x, vals):
            axes[1].text(xi + dx, v + 0.005 if v >= 0 else v - 0.013,
                         f'{v:+.3f}', ha='center', fontsize=7, color=color)
    axes[1].axhline(0, color='k', lw=0.8, ls='--')
    axes[1].set_xlim(-0.5, len(REGIONS) - 0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(REGIONS)
    axes[1].set_ylabel('ΔWeighted-F1 vs GR+DP')
    axes[1].set_title('(b) Gain over GR+DP baseline (mean of 3 wells)')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Supplementary_Fig_S3_Scale_Ablation.png'),
                dpi=300)
    plt.close(fig)

    # ---------- 5) 文字结论 ----------
    print('=== Overall (mean of 3 wells) ===')
    print(overall_out[overall_out['test_well'].isin(['mean3', 'std3'])]
          .round(4).to_string(index=False))
    print('\n=== ΔWeighted-F1 vs GR+DP (mean of 3 wells) ===')
    print(dmean.pivot(index='region', columns='model',
                      values='delta_weighted_f1').loc[REGIONS].round(4)
          .to_string())
    print('\n=== per-well ΔWeighted-F1 ===')
    for well in TARGET_WELLS:
        sub = delta_df[delta_df['test_well'] == well]
        print(f'--- {well} ---')
        print(sub.pivot(index='region', columns='model',
                        values='delta_weighted_f1').loc[REGIONS].round(4)
              .to_string())


if __name__ == '__main__':
    main()
