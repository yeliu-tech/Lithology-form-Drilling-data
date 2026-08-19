# -*- coding: utf-8 -*-
"""串行运行全部 16 次训练（Experiment B 15 次 + Experiment A1 random split 1 次）。
Experiment A2（DP-only cross-well）与 B2 是完全相同的训练，直接复用其结果。

支持断点续跑：已存在 prediction+metrics 的 run 自动跳过。
用法: python experiments/run_all.py
"""
import time
import traceback

from exp_pipeline import (CONFIG_ORDER, TARGET_WELLS, run_crosswell,
                          run_random_split, run_exists, save_run)


def main():
    t0 = time.time()

    # Experiment A1: random split, DP-only
    tag = 'DP__randomsplit'
    if run_exists(tag):
        print(f'[skip] {tag}')
    else:
        print(f'[run ] {tag} (Experiment A1, random split)')
        try:
            pred_df, metrics = run_random_split('DP')
            save_run(pred_df, metrics, tag)
            print(f'  -> acc={metrics["accuracy"] * 100:.2f}%  '
                  f'macroF1={metrics["macro_f1"]:.4f}')
        except Exception:
            traceback.print_exc()

    # Experiment B: 5 configs x 3 target wells（其中 DP×3井 同时充当 A2）
    for test_well in TARGET_WELLS:
        for cfg_name in CONFIG_ORDER:
            tag = f'{cfg_name}__{test_well}'
            if run_exists(tag):
                print(f'[skip] {tag}')
                continue
            print(f'[run ] {tag}')
            t1 = time.time()
            try:
                pred_df, metrics = run_crosswell(cfg_name, test_well)
                save_run(pred_df, metrics, tag)
                print(f'  -> acc={metrics["accuracy"] * 100:.2f}%  '
                      f'macroF1={metrics["macro_f1"]:.4f}  '
                      f'({time.time() - t1:.0f}s)')
            except Exception:
                traceback.print_exc()

    print(f'\nAll done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
