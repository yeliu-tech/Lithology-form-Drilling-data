# -*- coding: utf-8 -*-
"""D1 多随机种子稳健性实验：GR+DP+D1 × 3 井 × seeds {123, 2024}（6 组）。

与 run_seed_robustness.py 完全相同的协议：
  train/val 划分固定 random_state=42，seed 只控制训练随机性（模型初始化
  + batch 顺序）；scaler 只 fit 训练井；wavelet sym8 level-2 取 first-level
  detail 系数（wavelet_bands=('D1',)），input_dim=31，与 D2 matched。

seed=42 的 3 组结果复用已有冻结 run（GR+DP+D1__{well}，不重训）。
运行前校验冻结 seed-42 结果与任务书参考值一致（偏差 <0.1pp），不一致立即停止。

支持断点续跑。用法: python experiments/run_d1_multiseed.py
"""
import json
import os
import sys
import time
import traceback

from exp_pipeline import METRICS_DIR, TARGET_WELLS, run_crosswell_cfg, run_exists, save_run
from run_scale_ablation import SCALE_CONFIGS

CFG_NAME = 'GR+DP+D1'
NEW_SEEDS = [123, 2024]

# 任务书冻结参考值（seed=42, accuracy）
FROZEN_REF = {'F11A': 0.868, 'F11T2': 0.644, 'F15D': 0.562}


def check_frozen_seed42():
    """校验已有 seed-42 D1 结果与冻结参考一致，否则拒绝继续训练。"""
    for well, ref in FROZEN_REF.items():
        path = os.path.join(METRICS_DIR, f'{CFG_NAME}__{well}.json')
        if not os.path.exists(path):
            sys.exit(f'[FATAL] 缺少冻结 seed-42 结果: {path}')
        with open(path, encoding='utf-8') as f:
            acc = json.load(f)['accuracy']
        if abs(acc - ref) > 0.001:
            sys.exit(f'[FATAL] seed-42 {well} accuracy={acc * 100:.2f}% '
                     f'与冻结参考 {ref * 100:.1f}% 偏差 >0.1pp，停止。')
        print(f'[ok] seed-42 {well} acc={acc * 100:.2f}% 与冻结参考一致')


def main():
    check_frozen_seed42()
    t0 = time.time()
    for seed in NEW_SEEDS:
        for test_well in TARGET_WELLS:
            tag = f'{CFG_NAME}__{test_well}__s{seed}'
            if run_exists(tag):
                print(f'[skip] {tag}')
                continue
            print(f'[run ] {tag}', flush=True)
            t1 = time.time()
            try:
                pred_df, metrics = run_crosswell_cfg(
                    SCALE_CONFIGS[CFG_NAME], CFG_NAME, test_well, seed=seed)
                save_run(pred_df, metrics, tag)
                print(f'  -> acc={metrics["accuracy"] * 100:.2f}%  '
                      f'macroF1={metrics["macro_f1"]:.4f}  '
                      f'({time.time() - t1:.0f}s)', flush=True)
            except Exception:
                traceback.print_exc()
    print(f'\nAll done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
