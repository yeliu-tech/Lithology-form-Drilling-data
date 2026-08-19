import matplotlib
import os  # 新增：导入os模块（原代码中创建目录时需用到，之前可能遗漏）
from collections import defaultdict
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

matplotlib.use('Agg')  # 指定后端为Agg，避免GUI依赖


def calculate_lithology_accuracy(results, all_lithologies):
    """计算每种岩性的准确率"""
    # 统计每个岩性的总样本数和正确样本数
    lith_stats = defaultdict(lambda: {'total': 0, 'correct': 0})

    for item in results:
        true_label = item['true_label']
        lith_stats[true_label]['total'] += 1
        if item['correct']:
            lith_stats[true_label]['correct'] += 1

    # 计算每种岩性的准确率
    lith_accuracy = {}
    for lith in all_lithologies:
        stats = lith_stats.get(lith, {})
        if stats.get('total', 0) == 0:
            lith_accuracy[lith] = '无此岩性'
        else:
            acc = 100.0 * stats['correct'] / stats['total']
            lith_accuracy[lith] = f'{acc:.2f}%'

    return lith_accuracy, lith_stats  # 新增：返回lith_stats（包含数量统计）


def save_results_to_txt(results, accuracy, all_lithologies, save_path):
    """将结果保存到TXT文件，包含：总准确率、各岩性数量、各岩性准确率、详细预测结果"""
    # 创建保存目录（确保目录存在）
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 计算每种岩性的准确率和样本数量（调用修改后的函数，获取两个返回值）
    lith_accuracy, lith_stats = calculate_lithology_accuracy(results, all_lithologies)

    with open(save_path, 'w', encoding='utf-8') as f:
        # 1. 总准确率
        f.write(f"==================== 整体结果 ====================\n")
        f.write(f"总样本数: {len(results)} 条\n")
        f.write(f"总准确率: {accuracy:.4f}%\n\n")

        # 2. 各岩性样本数量统计（新增部分）
        f.write(f"==================== 各岩性样本数量 ====================\n")
        for lith in sorted(all_lithologies):  # 按岩性编号排序，确保输出有序
            total = lith_stats.get(lith, {}).get('total', 0)
            if total == 0:
                f.write(f"岩性 {lith}: 0 条（无此岩性）\n")
            else:
                f.write(f"岩性 {lith}: {total} 条\n")
        f.write("\n")

        # 3. 各岩性准确率统计
        f.write(f"==================== 各岩性准确率 ====================\n")
        for lith in sorted(all_lithologies):  # 按岩性编号排序
            acc = lith_accuracy[lith]
            total = lith_stats.get(lith, {}).get('total', 0)
            correct = lith_stats.get(lith, {}).get('correct', 0)
            if total == 0:
                f.write(f"岩性 {lith}: {acc}\n")
            else:
                f.write(f"岩性 {lith}: {acc}（正确{correct}条/总{total}条）\n")
        f.write("\n")

        # 4. 详细预测结果（深度、真实值、预测值、错误标记）
        f.write(f"==================== 详细预测结果 ====================\n")
        f.write(f"深度\t真实岩性\t预测岩性\t预测结果\n")  # 表头优化，更清晰
        for item in results:
            result_mark = "✓（正确）" if item['correct'] else "×（错误）"
            f.write(f"{item['depth']:.2f}\t{item['true_label']}\t{item['pred_label']}\t{result_mark}\n")

    print(f"结果已保存至: {save_path}")


def plot_confusion_matrix(y_true, y_pred, classes, save_path, title='Confusion Matrix'):
    """绘制混淆矩阵并保存"""
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    # 创建画布
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes,
                yticklabels=classes)

    # 设置标题和标签
    plt.title(title, fontsize=12)
    plt.xlabel('Predicted Label', fontsize=10)
    plt.ylabel('True Label', fontsize=10)

    # 确保目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 保存图片
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"混淆矩阵已保存至: {save_path}")


def plot_lithology_comparison(results, depth_col='depth', true_label_col='true_label',
                              pred_label_col='pred_label', save_path=None, figsize=(10, 16)):
    """绘制真实岩性与预测岩性对比图"""
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常

    # 按深度排序（确保深度递增）
    sorted_results = sorted(results, key=lambda x: x[depth_col])
    depths = [item[depth_col] for item in sorted_results]
    true_labels = [item[true_label_col] for item in sorted_results]
    pred_labels = [item[pred_label_col] for item in sorted_results]

    # 岩性颜色映射
    all_labels = sorted(list(set(true_labels + pred_labels)))
    cmap = plt.cm.get_cmap('tab10', len(all_labels))
    label_color = {label: cmap(i) for i, label in enumerate(all_labels)}

    # 创建画布
    plt.figure(figsize=figsize)

    # 柱状图参数
    true_x, pred_x = 0, 1
    bar_height = 1  # 柱高=1，确保无缝连接
    total_items = len(depths)

    # 绘制真实岩性（左侧）
    for i in range(total_items):
        plt.bar(
            true_x, bar_height, bottom=i, width=0.8,
            color=label_color[true_labels[i]], edgecolor='none'
        )

    # 绘制预测岩性（右侧）
    for i in range(total_items):
        plt.bar(
            pred_x, bar_height, bottom=i, width=0.8,
            color=label_color[pred_labels[i]], edgecolor='none'
        )

    # 坐标轴设置
    plt.ylim(-0.5, total_items - 0.5)
    plt.xlim(-0.5, 1.5)
    plt.xticks([true_x, pred_x], ['真实岩性', '模型预测'], fontsize=12)

    # 深度刻度（避免过于密集）
    tick_interval = max(1, total_items // 20)  # 最多显示20个刻度
    plt.yticks(
        range(0, total_items, tick_interval),
        [f'{depths[i]:.1f}' for i in range(0, total_items, tick_interval)],
        fontsize=8
    )
    plt.ylabel('深度', fontsize=12)

    # 标题和图例
    plt.title('真实岩性与模型预测岩性对比', fontsize=14, pad=20)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=label_color[label]) for label in all_labels]
    plt.legend(
        handles, [f'岩性{label}' for label in all_labels],
        title='岩性类别', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10
    )

    # 保存图片
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"岩性对比图已保存至: {save_path}")
    plt.close()