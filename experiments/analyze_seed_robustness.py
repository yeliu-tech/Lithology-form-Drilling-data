# -*- coding: utf-8 -*-
"""Seed 稳健性验证分析（纯后处理，不重新训练）。

汇总 GR+DP / GR+DP+D2 / GR+DP+Wavelet × F11A/F11T2/F15D × seeds {42,123,2024}
共 27 组 metrics（seed=42 复用冻结 run），输出 mean±std。

输出：results/exp_seed_robustness.csv
  - per-seed 明细行
  - config × well 的 3-seed mean / std 行
  - 3 井平均行（先逐 seed 对 3 井求均值，再对 3 seeds 求 mean±std）
"""
import os

import numpy as np
import pandas as pd

from analyze_results import load_all
from exp_pipeline import RESULTS_DIR, TARGET_WELLS

CONFIGS = ['GR+DP', 'GR+DP+D2', 'GR+DP+Wavelet']
SEEDS = [42, 123, 2024]
METRIC_COLS = ['accuracy', 'macro_f1', 'weighted_f1', 'kappa']


def tag_for(cfg, well, seed):
    return f'{cfg}__{well}' if seed == 42 else f'{cfg}__{well}__s{seed}'


def main():
    metrics, _ = load_all()

    # ---------- per-seed 明细 ----------
    rows = []
    for cfg in CONFIGS:
        for well in TARGET_WELLS:
            for seed in SEEDS:
                m = metrics[tag_for(cfg, well, seed)]
                rows.append({'feature_configuration': cfg, 'test_well': well,
                             'seed': seed, 'stat': 'seed',
                             **{k: m[k] for k in METRIC_COLS},
                             'n_samples': m['n_samples'],
                             'input_dim': m['input_dim'],
                             'best_epoch': m['best_epoch']})
    detail = pd.DataFrame(rows)

    # ---------- config × well 的 3-seed mean / std ----------
    summ = []
    for (cfg, well), sub in detail.groupby(['feature_configuration', 'test_well'],
                                           sort=False):
        for stat in ['mean', 'std']:
            agg = getattr(sub[METRIC_COLS], stat)()
            summ.append({'feature_configuration': cfg, 'test_well': well,
                         'seed': 'all', 'stat': stat,
                         **{k: float(v) for k, v in agg.items()}})

    # ---------- 3 井平均（逐 seed 先平均，再对 seeds 求 mean±std） ----------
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
                         'seed': 'all', 'stat': stat,
                         **dict(zip(METRIC_COLS, vals))})

    out = pd.concat([detail, pd.DataFrame(summ)], ignore_index=True)
    out.to_csv(os.path.join(RESULTS_DIR, 'exp_seed_robustness.csv'), index=False)

    # ---------- 控制台汇总 ----------
    s = pd.DataFrame(summ)
    mean_t = s[s['stat'] == 'mean'].set_index(
        ['feature_configuration', 'test_well'])[METRIC_COLS]
    std_t = s[s['stat'] == 'std'].set_index(
        ['feature_configuration', 'test_well'])[METRIC_COLS]

    print('=== Accuracy mean±std (3 seeds) ===')
    for cfg in CONFIGS:
        for well in TARGET_WELLS + ['mean3wells']:
            m, sd = mean_t.loc[(cfg, well), 'accuracy'], std_t.loc[(cfg, well), 'accuracy']
            print(f'  {cfg:16s} {well:10s} {m * 100:5.2f} ± {sd * 100:4.2f}%')
        print()

    print('=== Weighted-F1 mean±std (3 seeds) ===')
    for cfg in CONFIGS:
        for well in TARGET_WELLS + ['mean3wells']:
            m, sd = mean_t.loc[(cfg, well), 'weighted_f1'], std_t.loc[(cfg, well), 'weighted_f1']
            print(f'  {cfg:16s} {well:10s} {m:.4f} ± {sd:.4f}')
        print()

    print('=== Kappa mean±std (3 seeds) ===')
    for cfg in CONFIGS:
        for well in TARGET_WELLS + ['mean3wells']:
            m, sd = mean_t.loc[(cfg, well), 'kappa'], std_t.loc[(cfg, well), 'kappa']
            print(f'  {cfg:16s} {well:10s} {m:.4f} ± {sd:.4f}')
        print()

    print('=== 关键对比（3 井 mean accuracy，mean±std over seeds）===')
    for cfg in CONFIGS:
        m = mean_t.loc[(cfg, 'mean3wells'), 'accuracy']
        sd = std_t.loc[(cfg, 'mean3wells'), 'accuracy']
        print(f'  {cfg:16s} {m * 100:5.2f} ± {sd * 100:4.2f}%')
    d2_minus_base = (mean_t.loc[('GR+DP+D2', 'mean3wells'), 'accuracy']
                     - mean_t.loc[('GR+DP', 'mean3wells'), 'accuracy'])
    d2_minus_full = (mean_t.loc[('GR+DP+D2', 'mean3wells'), 'accuracy']
                     - mean_t.loc[('GR+DP+Wavelet', 'mean3wells'), 'accuracy'])
    print(f'\n  D2 - GR+DP (3well mean acc): {d2_minus_base * 100:+.2f} pp')
    print(f'  D2 - Full  (3well mean acc): {d2_minus_full * 100:+.2f} pp')


if __name__ == '__main__':
    main()
