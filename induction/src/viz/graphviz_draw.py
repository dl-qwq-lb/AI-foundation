# src/viz/mpl_trace_drawer.py

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ArrowStyle, FancyArrowPatch


def draw_step(ax, x, y, text, boxstyle="round,pad=0.3", fc="white"):
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文黑体
    """
    画一个矩形盒子（规则、条件或结论）
    """
    box = FancyBboxPatch(
        (x - 1.5, y - 0.4),
        3, 0.8,
        boxstyle=boxstyle,
        linewidth=1,
        edgecolor="black",
        facecolor=fc
    )
    ax.add_patch(box)
    ax.text(
        x, y, text,
        ha="center", va="center", fontsize=10
    )


def draw_arrow(ax, x1, y1, x2, y2):
    """
    在 (x1, y1) 到 (x2, y2) 之间画箭头
    """
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=ArrowStyle.Simple(head_width=5, head_length=7),
        linewidth=1
    )
    ax.add_patch(arrow)


def draw_trace_matplotlib(trace, initial_facts, out_path="inference_mpl.png"):
    """
    使用 matplotlib 绘制推理步骤流程图（替代 Graphviz）
    trace: inference_engine.forward_chain 返回的 trace 列表
    initial_facts: 初始事实列表（显示在图顶部）
    out_path: 输出 PNG 文件路径
    """

    fig, ax = plt.subplots(figsize=(10, 2 + 1.2 * len(trace)))

    y = len(trace) * 1.2 + 1.5

    # --- 1. 绘制初始事实 ---
    init_text = "Initial Facts: " + ", ".join(initial_facts)
    draw_step(ax, x=5, y=y, text=init_text, fc="#DDDDDD")

    # --- 2. 绘制每一步 ---
    y -= 1.5
    for step in trace:
        rule_id = step["rule"]
        conditions = step["conditions"]
        conclusion = step["conclusion"]

        cond_text = "\n".join(conditions)
        rule_text = f"Rule {rule_id}"
        concl_text = conclusion

        # 三个盒子：Conditions → Rule → Conclusion
        draw_step(ax, 2, y, cond_text)
        draw_step(ax, 5, y, rule_text, fc="#F0F0F0")
        draw_step(ax, 8, y, concl_text)

        # 箭头
        draw_arrow(ax, 3.5, y, 4.5, y)  # Conditions → Rule
        draw_arrow(ax, 6.5, y, 7.5, y)  # Rule → Conclusion

        y -= 1.2

    # --- 3. 布局设置 ---
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(trace) * 1.2 + 3)
    ax.axis("off")

    # --- 4. 确保路径存在并保存 ---
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    return os.path.abspath(out_path)
