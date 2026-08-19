# -*- coding: utf-8 -*-
"""从原始实验输出（metrics/*.json + preds/*.csv）重建唯一可信 Master Result Sheet。

输出：
  results/MASTER_RESULTS.xlsx  —— 4 个 sheet
  results/MASTER_RESULTS.csv   —— 长表（含 sheet 列）

不从 EXPERIMENT_REPORT.md 或任何论文文本复制数字。
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)

from analyze_results import LITH_NAMES, attach_boundary_info, load_all
from analyze_transition import region_mask
from exp_pipeline import (CONFIG_ORDER, RESULTS_DIR, ROOT, TARGET_WELLS)

BASELINE = 'GR+DP'
WAVELET = 'GR+DP+Wavelet'
REGION_NAMES = {'Overall': 'Overall', '±1 m': 'Boundary_1m', '±3 m': 'Boundary_3m',
                '±5 m': 'Boundary_5m', 'Interior': 'Interior'}


def metrics_row(m):
    return {'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
            'weighted_f1': m['weighted_f1'], 'kappa': m['kappa'],
            'n_samples': m['n_samples']}


def sheet1(metrics):
    rows = []
    m = metrics['DP__randomsplit']
    rows.append({'split_type': 'random', 'test_well': 'ALL(random)', **metrics_row(m)})
    for well in TARGET_WELLS:
        m = metrics[f'DP__{well}']
        rows.append({'split_type': 'cross-well', 'test_well': well, **metrics_row(m)})
    return pd.DataFrame(rows)


def sheet2(metrics):
    rows = []
    for well in TARGET_WELLS:
        for cfg in CONFIG_ORDER:
            m = metrics[f'{cfg}__{well}']
            rows.append({'test_well': well, 'feature_configuration': cfg,
                         **metrics_row(m)})
    return pd.DataFrame(rows)


def sheet3(preds):
    frames = []
    for model in [BASELINE, WAVELET]:
        for well in TARGET_WELLS:
            df = preds[f'{model}__{well}'].copy()
            df['model'] = model
            frames.append(df)
    data = attach_boundary_info(pd.concat(frames, ignore_index=True))

    rows = []
    for well in TARGET_WELLS:
        for model in [BASELINE, WAVELET]:
            sub = data[(data['well'] == well) & (data['model'] == model)]
            for region_cn, region in REGION_NAMES.items():
                mask = region_mask(sub, region_cn)
                if mask.sum() == 0:
                    rows.append({'test_well': well, 'model': model, 'region': region,
                                 'n_samples': 0, 'accuracy': np.nan,
                                 'macro_f1': np.nan, 'weighted_f1': np.nan})
                    continue
                yt = sub['true_label'].values[mask]
                yp = sub['pred_label'].values[mask]
                present = np.unique(yt)
                rows.append({'test_well': well, 'model': model, 'region': region,
                             'n_samples': int(len(yt)),
                             'accuracy': accuracy_score(yt, yp),
                             'macro_f1': f1_score(yt, yp, labels=present,
                                                  average='macro', zero_division=0),
                             'weighted_f1': f1_score(yt, yp, labels=present,
                                                     average='weighted',
                                                     zero_division=0)})
    df = pd.DataFrame(rows)
    # delta 列（Wavelet − baseline，按 well×region）
    for metric in ['accuracy', 'macro_f1', 'weighted_f1']:
        piv = df.pivot_table(index=['test_well', 'region'], columns='model',
                             values=metric)
        df[f'delta_{metric}'] = df.apply(
            lambda r: (piv.loc[(r['test_well'], r['region']), WAVELET]
                       - piv.loc[(r['test_well'], r['region']), BASELINE])
            if (r['test_well'], r['region']) in piv.index else np.nan, axis=1)
    return df


def sheet4(preds):
    rows = []
    for well in TARGET_WELLS:
        a = preds[f'{BASELINE}__{well}'].sort_values('depth').reset_index(drop=True)
        b = preds[f'{WAVELET}__{well}'].sort_values('depth').reset_index(drop=True)
        yt = a['true_label'].values
        ya = a['pred_label'].values
        yb = b['pred_label'].values
        classes = np.unique(yt)
        for c in classes:
            mask = yt == c
            kw = dict(labels=[c], average='macro', zero_division=0)
            rows.append({
                'test_well': well, 'lithology': int(c),
                'lith_name': LITH_NAMES[int(c)], 'support': int(mask.sum()),
                'f1_baseline': f1_score(yt, ya, **kw),
                'f1_wavelet': f1_score(yt, yb, **kw),
                'delta_f1': f1_score(yt, yb, **kw) - f1_score(yt, ya, **kw),
                'precision_baseline': precision_score(yt, ya, **kw),
                'precision_wavelet': precision_score(yt, yb, **kw),
                'recall_baseline': recall_score(yt, ya, **kw),
                'recall_wavelet': recall_score(yt, yb, **kw)})
    return pd.DataFrame(rows)


def main():
    metrics, preds = load_all()
    sheets = {
        'CrossWell_Gap': sheet1(metrics),
        'Feature_Ablation': sheet2(metrics),
        'Transition_Analysis': sheet3(preds),
        'PerClass_Analysis': sheet4(preds),
    }
    xlsx = os.path.join(RESULTS_DIR, 'MASTER_RESULTS.xlsx')
    with pd.ExcelWriter(xlsx, engine='openpyxl') as w:
        for name, df in sheets.items():
            df.round(6).to_excel(w, sheet_name=name, index=False)

    long = pd.concat([df.assign(sheet=name) for name, df in sheets.items()],
                     ignore_index=True)
    long.to_csv(os.path.join(RESULTS_DIR, 'MASTER_RESULTS.csv'), index=False)

    for name, df in sheets.items():
        print(f'\n===== {name} =====')
        print(df.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
