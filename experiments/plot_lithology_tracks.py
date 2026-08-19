# -*- coding: utf-8 -*-
"""
论文级沿深度岩性轨迹对比图（仅绘图）。

数据源：results/all_predictions.csv（冻结的最终 prediction，只读）。
不做任何平滑 / majority filtering / 后处理；不重训练、不重算 prediction。
连续相同标签仅做"视觉合并"（run-length 色块），不改变任何取值。

输出：
  figures/Fig_Lithology_Tracks_ThreeWells.{png,pdf,svg}
  figures/Fig_Lithology_Tracks_Zoomed.{png,pdf,svg}
  figures/Fig_Lithology_Tracks_FullModel.{png,pdf,svg}
  results/selected_boundary_cases.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_FILE = os.path.join(ROOT, 'results', 'all_predictions.csv')
FIG_DIR = os.path.join(ROOT, 'figures')
CASE_FILE = os.path.join(ROOT, 'results', 'selected_boundary_cases.csv')

TARGET_WELLS = ['F11A', 'F11T2', 'F15D']
BASELINE, FULL = 'GR+DP', 'GR+DP+Wavelet'

LITH_NAMES = {0: 'Claystone', 1: 'Limestone', 2: 'Dolomite', 3: 'Sandstone',
              4: 'Chalk', 5: 'Coal', 6: 'Siltstone', 7: 'Marl'}
LITH_COLORS = {0: '#66A61E', 1: '#3288BD', 2: '#7B3294', 3: '#FDD835',
               4: '#D9D9D9', 5: '#252525', 6: '#A6611A', 7: '#E7298A'}

TRACK_NAMES = ['True', 'GR+DP', 'GR+DP+Wavelet']


# ---------------------------------------------------------------- data
def load_data():
    df = pd.read_csv(PRED_FILE)
    print('[field mapping] columns =', df.columns.tolist())
    print('[field mapping] well/depth/true_label/pred_label/model_configuration '
          '与任务书要求完全一致，无需映射')
    out = {}
    for well in TARGET_WELLS:
        base = df[df['model_configuration'] == f'{BASELINE}__{well}'] \
            .sort_values('depth').reset_index(drop=True)
        full = df[df['model_configuration'] == f'{FULL}__{well}'] \
            .sort_values('depth').reset_index(drop=True)
        assert len(base) == len(full), well
        assert (base['depth'].values == full['depth'].values).all(), well
        assert (base['true_label'].values == full['true_label'].values).all(), well
        out[well] = {
            'depth': base['depth'].values.astype(float),
            'True': base['true_label'].values.astype(int),
            BASELINE: base['pred_label'].values.astype(int),
            FULL: full['pred_label'].values.astype(int),
        }
        print(f'[data] {well}: n={len(base)}, depth '
              f'{base["depth"].min():.0f}-{base["depth"].max():.0f} m, '
              f'true labels={sorted(base["true_label"].unique())}')
    return out


# ------------------------------------------------------------- segments
def segments(depth, labels):
    """把 label 序列合并为连续 run；run 边界取相邻样本深度中点。
    纯视觉合并，不改动任何标签值。"""
    depth = np.asarray(depth, float)
    labels = np.asarray(labels, int)
    edges = (depth[:-1] + depth[1:]) / 2.0
    change = np.where(labels[1:] != labels[:-1])[0]
    starts = np.r_[0, change + 1]
    ends = np.r_[change, len(labels) - 1]
    segs = []
    for s, e in zip(starts, ends):
        y_top = depth[0] - 0.5 * (depth[1] - depth[0]) if s == 0 else edges[s - 1]
        y_bot = depth[-1] + 0.5 * (depth[-1] - depth[-2]) if e == len(labels) - 1 \
            else edges[e]
        segs.append((y_top, y_bot, labels[s]))
    return segs


def draw_track(ax, depth, labels, ylim=None):
    for y0, y1, lab in segments(depth, labels):
        ax.add_patch(Rectangle((0, y0), 1, y1 - y0,
                               facecolor=LITH_COLORS[lab],
                               edgecolor='none', zorder=2))
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    if ylim is None:
        ylim = (depth[-1] + 0.5 * (depth[-1] - depth[-2]),
                depth[0] - 0.5 * (depth[1] - depth[0]))
    ax.set_ylim(ylim[0], ylim[1])          # 浅上深下（inverted）
    ax.tick_params(axis='y', labelsize=8)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    return ylim


def add_legend(fig, x=0.845):
    handles = [Patch(facecolor=LITH_COLORS[c], edgecolor='0.4', lw=0.4,
                     label=LITH_NAMES[c]) for c in range(8)]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(x, 0.5),
               frameon=False, fontsize=9, title='Lithology', title_fontsize=10)


def save_all(fig, name):
    for ext, kw in [('png', dict(dpi=300)), ('pdf', {}), ('svg', {})]:
        fig.savefig(os.path.join(FIG_DIR, f'{name}.{ext}'), **kw)
    plt.close(fig)
    print(f'[saved] figures/{name}.png/.pdf/.svg')


def layout(n_groups, tracks_per_group, track_w, inner_gap, group_gap, left):
    """返回每组内各 track 的 x 起始位置（figure 坐标）。"""
    xs, x = [], left
    for _ in range(n_groups):
        group = []
        for _ in range(tracks_per_group):
            group.append(x)
            x += track_w + inner_gap
        xs.append(group)
        x += group_gap - inner_gap
    return xs, x - group_gap + inner_gap  # 各组track x、总右边界


# ------------------------------------------------------ Fig: three wells
def fig_three_wells(data):
    fig = plt.figure(figsize=(10.5, 11.5))
    bottom, top = 0.045, 0.90
    track_w, inner_gap, group_gap = 0.052, 0.010, 0.065
    xs, _ = layout(3, 3, track_w, inner_gap, group_gap, left=0.055)
    for gi, well in enumerate(TARGET_WELLS):
        d = data[well]
        for ti, name in enumerate(TRACK_NAMES):
            ax = fig.add_axes([xs[gi][ti], bottom, track_w, top - bottom])
            draw_track(ax, d['depth'], d[name])
            if ti > 0:
                ax.set_yticklabels([])
            ax.text(0.5, 1.01, name, transform=ax.transAxes, rotation=40,
                    ha='left', va='bottom', fontsize=7.5)
        cx = xs[gi][0] + (3 * track_w + 2 * inner_gap) / 2
        fig.text(cx, 0.935, well, ha='center', va='bottom',
                 fontsize=13, weight='bold')
    fig.text(0.02, (top + bottom) / 2, 'Depth (m)', rotation=90,
             ha='center', va='center', fontsize=11)
    add_legend(fig)
    save_all(fig, 'Fig_Lithology_Tracks_ThreeWells')


# ------------------------------------------------- zoom case selection
def find_boundaries(depth, true):
    chg = np.where(true[1:] != true[:-1])[0]
    return [(0.5 * (depth[i] + depth[i + 1]), true[i], true[i + 1])
            for i in chg]


def boundary_gain(d, zb, half=5.0, min_side=5):
    mask = np.abs(d['depth'] - zb) <= half
    left = mask & (d['depth'] < zb)
    right = mask & ~left & mask
    if left.sum() < min_side or right.sum() < min_side:
        return None
    bc = int((d[BASELINE][mask] == d['True'][mask]).sum())
    fc = int((d[FULL][mask] == d['True'][mask]).sum())
    return bc, fc, fc - bc


def select_zoom_cases(data):
    rows = []
    # (a) F11A 固定案例：最接近 3604.5 m 的真实界面
    d = data['F11A']
    bounds = find_boundaries(d['depth'], d['True'])
    zb, lb, la = min(bounds, key=lambda b: abs(b[0] - 3604.5))
    bc, fc, g = boundary_gain(d, zb)
    rows.append(dict(well='F11A', boundary_depth=round(zb, 1),
                     lithology_before=LITH_NAMES[lb], lithology_after=LITH_NAMES[la],
                     baseline_correct=bc, full_correct=fc, gain=g, role='success_fixed'))
    # (b) F15D：gain 最大的界面
    d = data['F15D']
    best = None
    for zb, lb, la in find_boundaries(d['depth'], d['True']):
        r = boundary_gain(d, zb)
        if r is None:
            continue
        if best is None or r[2] > best[3][2]:
            best = (zb, lb, la, r)
    zb, lb, la, (bc, fc, g) = best
    rows.append(dict(well='F15D', boundary_depth=round(zb, 1),
                     lithology_before=LITH_NAMES[lb], lithology_after=LITH_NAMES[la],
                     baseline_correct=bc, full_correct=fc, gain=g, role='success_auto'))
    # (c) F11T2：gain 最小的界面
    d = data['F11T2']
    worst = None
    for zb, lb, la in find_boundaries(d['depth'], d['True']):
        r = boundary_gain(d, zb)
        if r is None:
            continue
        if worst is None or r[2] < worst[3][2]:
            worst = (zb, lb, la, r)
    zb, lb, la, (bc, fc, g) = worst
    rows.append(dict(well='F11T2', boundary_depth=round(zb, 1),
                     lithology_before=LITH_NAMES[lb], lithology_after=LITH_NAMES[la],
                     baseline_correct=bc, full_correct=fc, gain=g, role='failure_auto'))
    cases = pd.DataFrame(rows)
    cases.to_csv(CASE_FILE, index=False)
    print('[zoom cases]\n', cases.to_string(index=False))
    return cases


def fig_zoomed(data, cases, half_view=20.0):
    fig = plt.figure(figsize=(10.5, 7.5))
    bottom, top = 0.07, 0.74
    track_w, inner_gap, group_gap = 0.052, 0.010, 0.075
    xs, _ = layout(3, 3, track_w, inner_gap, group_gap, left=0.055)
    tags = ['(a)', '(b)', '(c)']
    for gi, (_, row) in enumerate(cases.iterrows()):
        well, zb = row['well'], row['boundary_depth']
        d = data[well]
        m = np.abs(d['depth'] - zb) <= half_view
        ylim = (zb + half_view, zb - half_view)
        for ti, name in enumerate(TRACK_NAMES):
            ax = fig.add_axes([xs[gi][ti], bottom, track_w, top - bottom])
            draw_track(ax, d['depth'][m], d[name][m], ylim=ylim)
            ax.axhline(zb, color='black', ls='--', lw=1.0, zorder=3)
            if ti > 0:
                ax.set_yticklabels([])
            ax.text(0.5, 1.01, name, transform=ax.transAxes, rotation=40,
                    ha='left', va='bottom', fontsize=7.5)
        cx = xs[gi][0] + (3 * track_w + 2 * inner_gap) / 2
        fig.text(cx, 0.955, f"{tags[gi]} {well} @ {zb:.1f} m",
                 ha='center', va='bottom', fontsize=11, weight='bold')
        fig.text(cx, 0.925,
                 f"{row['lithology_before']} → {row['lithology_after']}",
                 ha='center', va='bottom', fontsize=9)
    fig.text(0.02, (top + bottom) / 2, 'Depth (m)', rotation=90,
             ha='center', va='center', fontsize=11)
    add_legend(fig)
    save_all(fig, 'Fig_Lithology_Tracks_Zoomed')


# ------------------------------------------------------- Fig: full model
def fig_full_model(data):
    fig = plt.figure(figsize=(8.5, 11.5))
    bottom, top = 0.045, 0.90
    track_w, inner_gap, group_gap = 0.075, 0.014, 0.10
    xs, _ = layout(3, 2, track_w, inner_gap, group_gap, left=0.065)
    names = ['True', 'GR+DP+Wavelet']
    for gi, well in enumerate(TARGET_WELLS):
        d = data[well]
        for ti, name in enumerate(names):
            ax = fig.add_axes([xs[gi][ti], bottom, track_w, top - bottom])
            draw_track(ax, d['depth'], d[name])
            if ti > 0:
                ax.set_yticklabels([])
            ax.text(0.5, 1.01, 'True' if ti == 0 else 'Pred',
                    transform=ax.transAxes, ha='center', va='bottom',
                    fontsize=9)
        cx = xs[gi][0] + (2 * track_w + inner_gap) / 2
        fig.text(cx, 0.935, well, ha='center', va='bottom',
                 fontsize=13, weight='bold')
    fig.text(0.025, (top + bottom) / 2, 'Depth (m)', rotation=90,
             ha='center', va='center', fontsize=11)
    add_legend(fig, x=0.80)
    save_all(fig, 'Fig_Lithology_Tracks_FullModel')


if __name__ == '__main__':
    data = load_data()
    fig_three_wells(data)
    cases = select_zoom_cases(data)
    fig_zoomed(data, cases)
    fig_full_model(data)
    print('done.')
