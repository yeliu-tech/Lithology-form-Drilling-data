# -*- coding: utf-8 -*-
"""Seed 稳健性验证：GR+DP / GR+DP+D2 / GR+DP+Wavelet × 3 井 × seeds {123, 2024}。

seed=42 的 9 组结果复用已有冻结 run（不重训）。train/val 划分固定 seed=42，
仅训练随机性（模型初始化 + batch 顺序）随 seed 变化，协议与冻结实验一致。

支持断点续跑。用法: python experiments/run_seed_robustness.py
"""
import time
import traceback

from exp_pipeline import (FEATURE_CONFIGS, TARGET_WELLS, run_crosswell_cfg,
                          run_exists, save_run)
from run_scale_ablation import SCALE_CONFIGS

ROBUST_CONFIGS = {
    'GR+DP': FEATURE_CONFIGS['GR+DP'],
    'GR+DP+D2': SCALE_CONFIGS['GR+DP+D2'],
    'GR+DP+Wavelet': FEATURE_CONFIGS['GR+DP+Wavelet'],
}
NEW_SEEDS = [123, 2024]


def main():
    t0 = time.time()
    for seed in NEW_SEEDS:
        for test_well in TARGET_WELLS:
            for cfg_name, cfg in ROBUST_CONFIGS.items():
                tag = f'{cfg_name}__{test_well}__s{seed}'
                if run_exists(tag):
                    print(f'[skip] {tag}')
                    continue
                print(f'[run ] {tag}', flush=True)
                t1 = time.time()
                try:
                    pred_df, metrics = run_crosswell_cfg(
                        cfg, cfg_name, test_well, seed=seed)
                    save_run(pred_df, metrics, tag)
                    print(f'  -> acc={metrics["accuracy"] * 100:.2f}%  '
                          f'macroF1={metrics["macro_f1"]:.4f}  '
                          f'({time.time() - t1:.0f}s)', flush=True)
                except Exception:
                    traceback.print_exc()
    print(f'\nAll done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
