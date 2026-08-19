# -*- coding: utf-8 -*-
"""Per-class ΔF1 分析：GR+DP vs GR+DP+Wavelet（纯后处理，不训练）。

回答：F11T2 的 -8.4 pp 是所有岩性一起下降，还是个别主要岩性的 confusion 爆了？
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from analyze_results import LITH_NAMES, load_all
from exp_pipeline import RESULTS_DIR, TARGET_WELLS

MODEL_A = 'GR+DP'
MODEL_B = 'GR+DP+Wavelet'


def per_class_f1(y_true, y_pred):
    classes = np.unique(y_true)
    f1s = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    support = np.bincount(y_true, minlength=8)[classes]
    return classes, f1s, support


def main():
    _, preds = load_all()
    rows = []
    per_well = {}
    for well in TARGET_WELLS:
        a = preds[f'{MODEL_A}__{well}'].sort_values('depth').reset_index(drop=True)
        b = preds[f'{MODEL_B}__{well}'].sort_values('depth').reset_index(drop=True)
        assert (a['true_label'].values == b['true_label'].values).all()
        yt = a['true_label'].values
        ya = a['pred_label'].values
        yb = b['pred_label'].values

        classes, f1a, sup = per_class_f1(yt, ya)
        _, f1b, _ = per_class_f1(yt, yb)
        per_well[well] = (yt, ya, yb, classes)
        for c, s, fa, fb in zip(classes, sup, f1a, f1b):
            rows.append({'test_well': well, 'lithology': int(c),
                         'lith_name': LITH_NAMES[int(c)], 'n_support': int(s),
                         'f1_grdp': round(float(fa), 4),
                         'f1_grdp_wavelet': round(float(fb), 4),
                         'delta_f1': round(float(fb - fa), 4)})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp_C_per_class_deltaF1.csv'), index=False)
    print(df.to_string(index=False))

    # F11T2 confusion 转移分析：找出 ΔF1 下降最大的类别
    print('\n=== F11T2 confusion shift ===')
    yt, ya, yb, classes = per_well['F11T2']
    sub = df[df['test_well'] == 'F11T2'].sort_values('delta_f1')
    worst = sub['lithology'].tolist()
    for c in worst:
        mask = yt == c
        n = mask.sum()
        correct_a = mask & (ya == c)
        # baseline 中对、Wavelet 中错的样本去了哪里
        lost = correct_a & (yb != c)
        gained = mask & (ya != c) & (yb == c)
        dest = pd.Series(yb[lost]).value_counts().head(3)
        dest_str = ', '.join(f'{LITH_NAMES[int(k)]}({int(k)}): {v}'
                             for k, v in dest.items()) or '-'
        # Wavelet 模型里该类的错误去向（整体）
        err_b = mask & (yb != c)
        dest_b = pd.Series(yb[err_b]).value_counts().head(3)
        dest_b_str = ', '.join(f'{LITH_NAMES[int(k)]}({int(k)}): {v}'
                               for k, v in dest_b.items()) or '-'
        print(f'{LITH_NAMES[c]}({c}) n={n}: lost_by_wavelet={lost.sum()} '
              f'(-> {dest_str}), gained={gained.sum()}, '
              f'wavelet 全部错误去向: {dest_b_str}')

    # 各井一并给出简要判定
    print('\n=== Verdict per well ===')
    for well in TARGET_WELLS:
        sub = df[df['test_well'] == well]
        neg = sub[sub['delta_f1'] < -0.02]
        pos = sub[sub['delta_f1'] > 0.02]
        print(f'{well}: down>{len(neg)}类 up>{len(pos)}类 | '
              f'worst: ' + ', '.join(f"{r.lith_name} {r.delta_f1:+.3f}"
                                     for r in sub.itertuples() if r.delta_f1 < -0.02))


if __name__ == '__main__':
    main()
