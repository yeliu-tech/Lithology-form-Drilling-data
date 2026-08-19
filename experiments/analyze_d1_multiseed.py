# -*- coding: utf-8 -*-
"""D1 多随机种子稳健性分析（纯后处理，不重新训练）。

汇总 GR+DP / GR+DP+D1 / GR+DP+D2 / GR+DP+Wavelet × F11A/F11T2/F15D
× seeds {42,123,2024} 共 36 组 metrics，聚合口径与 analyze_seed_robustness.py
完全一致：
  - config × well：对 3 seeds 求 mean / std（pandas .std，ddof=1）
  - mean3wells：先逐 seed 对 3 井求均值，再对 3 seeds 求 mean / std
    （numpy .std，ddof=0，与既有冻结实现一致）

输出：
  results/d1_multiseed_metrics.csv        D1 per-seed 明细 + mean±std
  results/predictions_D1_seed{42,123,2024}.csv   逐样本 prediction（纯合并）
  results/scale_multiseed_comparison.csv  四配置统一对比表
  figures/Fig_scale_multiseed_robustness.{png,pdf,svg}
  figures/Fig_scale_multiseed_perwell.{png,pdf,svg}
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_results import load_all
from exp_pipeline import PREDS_DIR, RESULTS_DIR, ROOT, TARGET_WELLS

FIG_DIR = os.path.join(ROOT, 'figures')

CONFIGS = ['GR+DP', 'GR+DP+D1', 'GR+DP+D2', 'GR+DP+Wavelet']
CFG_LABELS = {'GR+DP': 'GR+DP\n(Baseline)', 'GR+DP+D1': 'GR+DP+D1',
              'GR+DP+D2': 'GR+DP+D2', 'GR+DP+Wavelet': 'GR+DP+Full\n(A2+D2+D1)'}
CFG_COLORS = {'GR+DP': '#4C72B0', 'GR+DP+D1': '#55A868',
              'GR+DP+D2': '#DD8452', 'GR+DP+Wavelet': '#C44E52'}
SEEDS = [42, 123, 2024]
METRIC_COLS = ['accuracy', 'macro_f1', 'weighted_f1', 'kappa']

# 任务书冻结参考值（seed=42 D1 accuracy）
FROZEN_REF_D1 = {'F11A': 0.868, 'F11T2': 0.644, 'F15D': 0.562}

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.edgecolor': 'black',
    'axes.linewidth': 0.8,
    'savefig.facecolor': 'white',
})


def tag_for(cfg, well, seed):
    return f'{cfg}__{well}' if seed == 42 else f'{cfg}__{well}__s{seed}'


def check_frozen_seed42(metrics):
    print('=== seed-42 D1 一致性复核 ===')
    ok = True
    for well, ref in FROZEN_REF_D1.items():
        acc = metrics[tag_for('GR+DP+D1', well, 42)]['accuracy']
        match = abs(acc - ref) <= 0.001
        ok &= match
        print(f'  {well}: acc={acc * 100:.2f}%  ref={ref * 100:.1f}%  '
              f'{"PASS" if match else "FAIL"}')
    if not ok:
        raise SystemExit('[FATAL] seed-42 D1 与冻结参考不一致，停止后续分析。')
    return ok


def build_detail(metrics):
    rows = []
    for cfg in CONFIGS:
        for well in TARGET_WELLS:
            for seed in SEEDS:
                m = metrics[tag_for(cfg, well, seed)]
                rows.append({'feature_configuration': cfg, 'test_well': well,
                             'seed': seed,
                             **{k: m[k] for k in METRIC_COLS},
                             'n_samples': m['n_samples'],
                             'input_dim': m['input_dim'],
                             'best_epoch': m['best_epoch']})
    return pd.DataFrame(rows)


def aggregate(detail):
    """与 analyze_seed_robustness.py 完全相同的聚合口径。"""
    summ = []
    for (cfg, well), sub in detail.groupby(['feature_configuration', 'test_well'],
                                           sort=False):
        for stat in ['mean', 'std']:
            agg = getattr(sub[METRIC_COLS], stat)()
            summ.append({'feature_configuration': cfg, 'test_well': well,
                         'stat': stat, **{k: float(v) for k, v in agg.items()}})
    for cfg in CONFIGS:
        per_seed_means = []
        for seed in SEEDS:
            sub = detail[(detail['feature_configuration'] == cfg)
                         & (detail['seed'] == seed)]
            per_seed_means.append(sub[METRIC_COLS].mean().values)
        arr = np.asarray(per_seed_means)
        for stat, vals in [('mean', arr.mean(axis=0)),
                           ('std', arr.std(axis=0))]:
            summ.append({'feature_configuration': cfg, 'test_well': 'mean3wells',
                         'stat': stat, **dict(zip(METRIC_COLS, vals))})
    return pd.DataFrame(summ)


def save_d1_outputs(detail, preds):
    d1 = detail[detail['feature_configuration'] == 'GR+DP+D1']
    out = d1[['seed', 'test_well', 'feature_configuration'] + METRIC_COLS].rename(
        columns={'test_well': 'well', 'feature_configuration': 'configuration'})
    # mean±std 行（per well）
    extra = []
    for well in TARGET_WELLS:
        sub = d1[d1['test_well'] == well]
        for stat in ['mean', 'std']:
            row = {'seed': f'all_{stat}', 'well': well,
                   'configuration': 'GR+DP+D1'}
            row.update({k: float(getattr(sub[k], stat)()) for k in METRIC_COLS})
            extra.append(row)
    pd.concat([out, pd.DataFrame(extra)], ignore_index=True).to_csv(
        os.path.join(RESULTS_DIR, 'd1_multiseed_metrics.csv'), index=False)

    # predictions 合并（纯 concat，不重算）
    for seed in SEEDS:
        frames = []
        for well in TARGET_WELLS:
            df = preds[tag_for('GR+DP+D1', well, seed)].copy()
            df['seed'] = seed
            frames.append(df)
        merged = pd.concat(frames, ignore_index=True)[
            ['seed', 'well', 'depth', 'true_label', 'pred_label']]
        merged.to_csv(os.path.join(RESULTS_DIR, f'predictions_D1_seed{seed}.csv'),
                      index=False)


def save_comparison(summ):
    """四配置统一对比表：每井 Accuracy mean±std + mean3wells 三指标。"""
    mean_t = summ[summ['stat'] == 'mean'].set_index(
        ['feature_configuration', 'test_well'])
    std_t = summ[summ['stat'] == 'std'].set_index(
        ['feature_configuration', 'test_well'])

    def cell(cfg, well, metric, scale=1.0, nd=4):
        m = mean_t.loc[(cfg, well), metric] * scale
        s = std_t.loc[(cfg, well), metric] * scale
        return f'{m:.{nd}f}±{s:.{nd}f}'

    rows = []
    for cfg in CONFIGS:
        row = {'Input': cfg}
        for well in TARGET_WELLS:
            row[f'{well} Acc(%) mean±std'] = cell(cfg, well, 'accuracy', 100, 1)
        row['Mean Acc(%) mean±std'] = cell(cfg, 'mean3wells', 'accuracy', 100, 1)
        row['Mean wF1 mean±std'] = cell(cfg, 'mean3wells', 'weighted_f1')
        row['Mean Kappa mean±std'] = cell(cfg, 'mean3wells', 'kappa')
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS_DIR, 'scale_multiseed_comparison.csv'), index=False)
    return mean_t, std_t


def fig_robustness(mean_t, std_t):
    means = [mean_t.loc[(c, 'mean3wells'), 'accuracy'] * 100 for c in CONFIGS]
    stds = [std_t.loc[(c, 'mean3wells'), 'accuracy'] * 100 for c in CONFIGS]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(CONFIGS))
    ax.bar(x, means, yerr=stds, capsize=5, width=0.62,
           color=[CFG_COLORS[c] for c in CONFIGS],
           error_kw={'elinewidth': 1.2, 'ecolor': 'black'})
    for xi, m, s in zip(x, means, stds):
        ax.text(xi, m + s + 1.0, f'{m:.1f}', ha='center', va='bottom', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([CFG_LABELS[c] for c in CONFIGS], fontsize=10)
    ax.set_ylabel('Three-well mean Accuracy (%)')
    ax.set_ylim(50, 85)
    ax.text(0.01, -0.16, 'Note: y-axis starts at 50%. Bars = 3-seed mean; '
            'error bars = ±1 std (seeds 42, 123, 2024).',
            transform=ax.transAxes, fontsize=8.5, color='0.35')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(os.path.join(FIG_DIR, f'Fig_scale_multiseed_robustness.{ext}'),
                    dpi=300, bbox_inches='tight')
    plt.close(fig)


def fig_perwell(mean_t, std_t):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    n = len(CONFIGS)
    width = 0.19
    x = np.arange(len(TARGET_WELLS))
    for i, cfg in enumerate(CONFIGS):
        means = [mean_t.loc[(cfg, w), 'accuracy'] * 100 for w in TARGET_WELLS]
        stds = [std_t.loc[(cfg, w), 'accuracy'] * 100 for w in TARGET_WELLS]
        ax.bar(x + (i - (n - 1) / 2) * width, means, width, yerr=stds, capsize=3,
               color=CFG_COLORS[cfg], label=cfg.replace('GR+DP+Wavelet', 'GR+DP+Full'),
               error_kw={'elinewidth': 1.0, 'ecolor': 'black'})
    ax.set_xticks(x)
    ax.set_xticklabels(TARGET_WELLS)
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(40, 100)
    ax.legend(ncol=4, fontsize=9, frameon=False, loc='upper center',
              bbox_to_anchor=(0.5, 1.14))
    ax.text(0.01, -0.14, 'Note: y-axis starts at 40%. Bars = 3-seed mean; '
            'error bars = ±1 std (seeds 42, 123, 2024).',
            transform=ax.transAxes, fontsize=8.5, color='0.35')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(os.path.join(FIG_DIR, f'Fig_scale_multiseed_perwell.{ext}'),
                    dpi=300, bbox_inches='tight')
    plt.close(fig)


def print_summary(mean_t, std_t):
    print('\n=== Accuracy mean±std (3 seeds) ===')
    for cfg in CONFIGS:
        for well in TARGET_WELLS + ['mean3wells']:
            m = mean_t.loc[(cfg, well), 'accuracy']
            sd = std_t.loc[(cfg, well), 'accuracy']
            print(f'  {cfg:16s} {well:10s} {m * 100:5.2f} ± {sd * 100:4.2f}%')
        print()
    print('=== 关键对比（mean3wells，D1 相对差值）===')
    for other in ['GR+DP', 'GR+DP+D2', 'GR+DP+Wavelet']:
        for metric in ['accuracy', 'weighted_f1', 'kappa']:
            diff = (mean_t.loc[('GR+DP+D1', 'mean3wells'), metric]
                    - mean_t.loc[(other, 'mean3wells'), metric])
            unit = ' pp' if metric == 'accuracy' else ''
            scale = 100 if metric == 'accuracy' else 1
            print(f'  D1 - {other:16s} {metric:12s}: {diff * scale:+.2f}{unit}')
        print()


def main():
    metrics, preds = load_all()
    check_frozen_seed42(metrics)
    detail = build_detail(metrics)
    summ = aggregate(detail)
    save_d1_outputs(detail, preds)
    mean_t, std_t = save_comparison(summ)
    fig_robustness(mean_t, std_t)
    fig_perwell(mean_t, std_t)
    print_summary(mean_t, std_t)
    print('输出完成：d1_multiseed_metrics.csv / predictions_D1_seed*.csv / '
          'scale_multiseed_comparison.csv / Fig_scale_multiseed_*.png|pdf|svg')


if __name__ == '__main__':
    main()
