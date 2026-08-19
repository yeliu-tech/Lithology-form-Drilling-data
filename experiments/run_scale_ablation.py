# -*- coding: utf-8 -*-
"""Scale-wise Wavelet ablation：GR+DP+D1 / GR+DP+D2 跨井训练（6 组）。

固定全部模型设置（与 Experiment B 完全相同的 Transformer、epoch、优化器、
学习率、batch、seed、scaler 与 train/val 划分），唯一变量是 wavelet 系数
的尺度成分：
  GR+DP+D1 = GR+DP + 15 个 DP 列的 level-1 detail 系数（input_dim=31）
  GR+DP+D2 = GR+DP + 15 个 DP 列的 level-2 detail 系数（input_dim=31）
基线 GR+DP 与 Full（GR+DP+Wavelet = A2+D2+D1，input_dim=61）复用已有结果。

支持断点续跑。用法: python experiments/run_scale_ablation.py
"""
import time
import traceback

from exp_pipeline import TARGET_WELLS, run_crosswell_cfg, run_exists, save_run

SCALE_CONFIGS = {
    'GR+DP+D1': {'use_gr': True, 'use_dp': True, 'use_wavelet': True,
                 'wavelet_bands': ('D1',)},
    'GR+DP+D2': {'use_gr': True, 'use_dp': True, 'use_wavelet': True,
                 'wavelet_bands': ('D2',)},
}


def main():
    t0 = time.time()
    for test_well in TARGET_WELLS:
        for cfg_name, cfg in SCALE_CONFIGS.items():
            tag = f'{cfg_name}__{test_well}'
            if run_exists(tag):
                print(f'[skip] {tag}')
                continue
            print(f'[run ] {tag}', flush=True)
            t1 = time.time()
            try:
                pred_df, metrics = run_crosswell_cfg(cfg, cfg_name, test_well)
                save_run(pred_df, metrics, tag)
                print(f'  -> acc={metrics["accuracy"] * 100:.2f}%  '
                      f'macroF1={metrics["macro_f1"]:.4f}  '
                      f'({time.time() - t1:.0f}s)', flush=True)
            except Exception:
                traceback.print_exc()
    print(f'\nAll done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
