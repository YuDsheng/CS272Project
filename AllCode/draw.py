import matplotlib.pyplot as plt
import numpy as np

# ================= 配置区域 =================
# 设置通用字体大小，确保在 PPT 里看得清
plt.rcParams.update({
    'font.size': 14,
    'font.weight': 'bold',
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'figure.dpi': 300  # 高清分辨率
})

# 颜色定义 (PPT 风格)
COLOR_GRAY = '#bdc3c7'  # 灰色 (对照组)
COLOR_BLUE = '#2980b9'  # 蓝色 (Chart A 改进组)
COLOR_RED = '#e74c3c'  # 红色 (Chart B 改进组)


def autolabel(rects, ax, format_str='{:.2f}'):
    """在柱状图上方自动添加数值标签"""
    for rect in rects:
        height = rect.get_height()
        ax.annotate(format_str.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 垂直偏移
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, color='black')


# ================= 绘图 1: Impact of Loss Function =================
def plot_chart_a():
    # 数据准备
    labels = ['Fixed Weights', 'Learnable Weights\n(Ours)']
    values = [10.91, 6.98]  # Median Rotation Error (deg)

    fig, ax = plt.subplots(figsize=(6, 5))

    # 绘制柱状图
    bars = ax.bar(labels, values, color=[COLOR_GRAY, COLOR_BLUE], width=0.6, edgecolor='black', linewidth=1)

    # 设置标题和标签
    ax.set_ylabel('Median Rotation Error (°)')
    ax.set_title('Impact of Loss Function\n(Lower is Better)')

    # 移除顶部和右侧边框，更美观
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 添加数值标签
    autolabel(bars, ax, format_str='{:.2f}°')

    # 添加箭头或注释 (可选)
    # 计算降低幅度
    reduction = (10.91 - 6.98) / 10.91 * 100
    ax.text(0.5, 9, f"↓ Error Reduced\nby {reduction:.1f}%",
            ha='center', va='center', color=COLOR_BLUE, fontweight='bold')

    plt.tight_layout()
    plt.savefig('Chart_A_Loss_Impact.png', transparent=True)
    print("✅ Chart A 生成完毕: Chart_A_Loss_Impact.png")
    plt.show()


# ================= 绘图 2: Success Rate Improvement =================
def plot_chart_b():
    # 数据准备
    labels = ['Baseline\n(ResNet18)', 'Ours\n(Best Config)']
    values = [37.90, 70.30]  # Accuracy (%)

    fig, ax = plt.subplots(figsize=(6, 5))

    # 绘制柱状图
    bars = ax.bar(labels, values, color=[COLOR_GRAY, COLOR_RED], width=0.6, edgecolor='black', linewidth=1)

    # 设置标题和标签
    ax.set_ylabel('Accuracy @ 5m, 10° (%)')
    ax.set_title('Robustness Improvement\n(Higher is Better)')

    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 设置 Y 轴范围 (留出空间给箭头)
    ax.set_ylim(0, 85)

    # 添加数值标签
    autolabel(bars, ax, format_str='{:.1f}%')

    # 绘制提升箭头
    # 从第一个柱子顶部指向第二个柱子顶部
    x0 = 0
    y0 = values[0]
    x1 = 1
    y1 = values[1]

    # 画线
    ax.annotate('', xy=(x1, y1), xytext=(x1, y0),
                arrowprops=dict(arrowstyle='|-|', color='black', lw=1.5))

    # 标数值
    improvement = values[1] - values[0]
    ax.text(1.1, (y0 + y1) / 2, f"+{improvement:.1f}%",
            ha='left', va='center', color=COLOR_RED, fontweight='bold', fontsize=14)

    plt.tight_layout()
    plt.savefig('Chart_B_Accuracy_Improvement.png', transparent=True)
    print("✅ Chart B 生成完毕: Chart_B_Accuracy_Improvement.png")
    plt.show()


if __name__ == "__main__":
    plot_chart_a()
    plot_chart_b()