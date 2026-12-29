#!/usr/bin/env python3
"""
Generate the four-stage method flowchart for the thesis proposal,
with a detailed sub-flowchart for the two-phase Novelty-Gated Bellman Backup.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── Global style ──────────────────────────────────────────────
plt.rcParams["font.family"] = "SimHei"
plt.rcParams["axes.unicode_minus"] = False

# ── Color palette ─────────────────────────────────────────────
C_STAGE1 = "#E8F4FD"
C_STAGE2 = "#FFF3E0"
C_STAGE3 = "#E8F5E9"
C_STAGE4 = "#F3E5F5"
C_BORDER1 = "#1976D2"
C_BORDER2 = "#E65100"
C_BORDER3 = "#2E7D32"
C_BORDER4 = "#7B1FA2"
C_ARROW = "#455A64"
C_SUB = "#ECEFF1"
C_HIGHLIGHT = "#FFF9C4"

def rounded_box(ax, xy, w, h, text, fc, ec, fontsize=9, lw=1.5, text_color="black", bold=False):
    """Draw a rounded rectangle with centered text."""
    x, y = xy
    box = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.15",
                          facecolor=fc, edgecolor=ec, linewidth=lw,
                          transform=ax.transData, zorder=2)
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    ax.text(x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize,
            color=text_color, fontweight=weight, zorder=3,
            wrap=True,
            linespacing=1.4)

def arrow(ax, start, end, color=C_ARROW, lw=1.8, style="->"):
    """Draw an arrow between two points."""
    ax.annotate("",
                xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color=color,
                                lw=lw, shrinkA=2, shrinkB=2),
                zorder=4)

def arrow_label(ax, start, end, label, color=C_ARROW, lw=1.8, fontsize=7):
    """Draw an arrow with a label near its midpoint."""
    arrow(ax, start, end, color=color, lw=lw)
    mx = (start[0] + end[0]) / 2
    my = (start[1] + end[1]) / 2
    ax.text(mx + 0.15, my, label, fontsize=fontsize, color=color,
            ha="left", va="center", zorder=5)

# ══════════════════════════════════════════════════════════════
#  FIGURE 1 — Four-stage overview
# ══════════════════════════════════════════════════════════════
fig1, ax1 = plt.subplots(figsize=(16, 11))
ax1.set_xlim(-1, 17)
ax1.set_ylim(-1, 12)
ax1.axis("off")

# ── Title ─────────────────────────────────────────────────────
ax1.text(8, 11.3, "方法全景：四阶段 Continue-Value 驱动的搜索智能体优化框架",
         ha="center", va="center", fontsize=14, fontweight="bold")

# ── Stage 1 ───────────────────────────────────────────────────
s1_x, s1_y = 0.3, 7.5
s1_w, s1_h = 15.4, 3.2
ax1.add_patch(FancyBboxPatch((s1_x, s1_y), s1_w, s1_h,
              boxstyle="round,pad=0.2", facecolor=C_STAGE1,
              edgecolor=C_BORDER1, linewidth=2, zorder=1, alpha=0.5))
ax1.text(s1_x + 0.3, s1_y + s1_h - 0.3,
         "阶段一：关键节点反事实监督构造", fontsize=11, fontweight="bold",
         color=C_BORDER1, va="top")

# Stage 1 boxes
rounded_box(ax1, (0.8, 8.6), 2.5, 1.2,
            "多轮搜索轨迹\n$\\tau = (s_1,...,s_T)$",
            "white", C_BORDER1, fontsize=9)
rounded_box(ax1, (4.0, 8.6), 2.5, 1.2,
            "关键节点筛选\n(边界节点优先)",
            "white", C_BORDER1, fontsize=9)
rounded_box(ax1, (7.2, 8.6), 2.8, 1.2,
            "Stop/Continue\n反事实分支比较\n→ per-step $\\Delta Q_t$",
            "white", C_BORDER1, fontsize=9)
rounded_box(ax1, (10.7, 8.6), 4.5, 1.2,
            "两阶段新颖度门控 Bellman Backup\n"
            "Phase 1: 无断裂后向传播 → $V_{backup}$\n"
            "Phase 2: 标签层面新颖度插值 → $V_{label}$",
            C_HIGHLIGHT, C_BORDER1, fontsize=8.5, lw=2.2)

# Arrows stage 1
arrow(ax1, (3.3, 9.2), (4.0, 9.2), C_BORDER1)
arrow(ax1, (6.5, 9.2), (7.2, 9.2), C_BORDER1)
arrow(ax1, (10.0, 9.2), (10.7, 9.2), C_BORDER1)

# Stage 1 output
rounded_box(ax1, (6.0, 7.7), 4.0, 0.7,
            "输出：continue-value 标签 $V_{label}(s_t)$",
            "#BBDEFB", C_BORDER1, fontsize=9, bold=True)
arrow(ax1, (12.95, 8.6), (8.0, 8.4), C_BORDER1, lw=1.5)

# ── Stage 2 ───────────────────────────────────────────────────
s2_x, s2_y = 0.3, 5.2
s2_w, s2_h = 15.4, 2.0
ax1.add_patch(FancyBboxPatch((s2_x, s2_y), s2_w, s2_h,
              boxstyle="round,pad=0.2", facecolor=C_STAGE2,
              edgecolor=C_BORDER2, linewidth=2, zorder=1, alpha=0.5))
ax1.text(s2_x + 0.3, s2_y + s2_h - 0.25,
         "阶段二：Value-aware 模型训练", fontsize=11, fontweight="bold",
         color=C_BORDER2, va="top")

rounded_box(ax1, (1.0, 5.5), 3.5, 1.0,
            "$V_{label}(s_t)$ 标签\n+ 置信度加权",
            "white", C_BORDER2, fontsize=9)
rounded_box(ax1, (5.5, 5.5), 3.5, 1.0,
            "Value Head 训练\n预测 continue-value",
            "white", C_BORDER2, fontsize=9)
rounded_box(ax1, (10.0, 5.5), 3.0, 1.0,
            "Quality Head 训练\n预测答案质量",
            "white", C_BORDER2, fontsize=9)

arrow(ax1, (4.5, 6.0), (5.5, 6.0), C_BORDER2)
arrow(ax1, (9.0, 6.0), (10.0, 6.0), C_BORDER2)

# Arrow from stage 1 to stage 2
arrow_label(ax1, (8.0, 7.7), (2.75, 6.5), "反事实标签",
            C_ARROW, fontsize=8)

# ── Stage 3 ───────────────────────────────────────────────────
s3_x, s3_y = 0.3, 2.8
s3_w, s3_h = 15.4, 2.0
ax1.add_patch(FancyBboxPatch((s3_x, s3_y), s3_w, s3_h,
              boxstyle="round,pad=0.2", facecolor=C_STAGE3,
              edgecolor=C_BORDER3, linewidth=2, zorder=1, alpha=0.5))
ax1.text(s3_x + 0.3, s3_y + s3_h - 0.25,
         "阶段三：Value-guided GRPO 在线优化", fontsize=11, fontweight="bold",
         color=C_BORDER3, va="top")

rounded_box(ax1, (1.0, 3.1), 3.2, 1.0,
            "Value Head → $\\hat{V}_{cont}(s_t)$\n→ 局部过程奖励",
            "white", C_BORDER3, fontsize=9)
rounded_box(ax1, (5.0, 3.1), 3.8, 1.0,
            "GRPO 策略优化\n$R = R_{final} + \\eta \\sum r_{local}$",
            "white", C_BORDER3, fontsize=9)
rounded_box(ax1, (9.8, 3.1), 3.5, 1.0,
            "优化 continue/stop\n决策边界子策略",
            "white", C_BORDER3, fontsize=9)

arrow(ax1, (4.2, 3.6), (5.0, 3.6), C_BORDER3)
arrow(ax1, (8.8, 3.6), (9.8, 3.6), C_BORDER3)

# Arrow from stage 2 to stage 3
arrow_label(ax1, (7.25, 5.5), (2.6, 4.1), "奖励信号",
            C_ARROW, fontsize=8)

# ── Stage 4 ───────────────────────────────────────────────────
s4_x, s4_y = 0.3, 0.2
s4_w, s4_h = 15.4, 2.2
ax1.add_patch(FancyBboxPatch((s4_x, s4_y), s4_w, s4_h,
              boxstyle="round,pad=0.2", facecolor=C_STAGE4,
              edgecolor=C_BORDER4, linewidth=2, zorder=1, alpha=0.5))
ax1.text(s4_x + 0.3, s4_y + s4_h - 0.25,
         "阶段四：测试时双层决策增强", fontsize=11, fontweight="bold",
         color=C_BORDER4, va="top")

rounded_box(ax1, (1.0, 0.5), 3.0, 1.2,
            "第一层：Continue/Stop\nRL策略 + Value Head\n显式校验",
            "white", C_BORDER4, fontsize=9)
rounded_box(ax1, (5.0, 0.5), 3.5, 1.2,
            "第二层(若Continue):\n证据缺口感知查询生成\n+ Quality Head 排序",
            "white", C_BORDER4, fontsize=9)
rounded_box(ax1, (9.5, 0.5), 3.0, 1.2,
            "Best-of-N\n候选查询选择\n→ 执行搜索",
            "white", C_BORDER4, fontsize=9)
rounded_box(ax1, (13.2, 0.5), 2.2, 1.2,
            "最终答案\n生成",
            "white", C_BORDER4, fontsize=9, bold=True)

arrow(ax1, (4.0, 1.1), (5.0, 1.1), C_BORDER4)
arrow(ax1, (8.5, 1.1), (9.5, 1.1), C_BORDER4)
arrow(ax1, (12.5, 1.1), (13.2, 1.1), C_BORDER4)

# Arrow from stage 3 to stage 4
arrow_label(ax1, (11.55, 3.1), (2.5, 1.7), "优化后的策略",
            C_ARROW, fontsize=8)

fig1.tight_layout(pad=0.5)
fig1.savefig("/home/qianxiyu/project/fig_method_overview.png", dpi=200, bbox_inches="tight")
print("Saved: fig_method_overview.png")
plt.close(fig1)

# ══════════════════════════════════════════════════════════════
#  FIGURE 2 — Two-phase Novelty-Gated Bellman Backup detail
# ══════════════════════════════════════════════════════════════
fig2, ax2 = plt.subplots(figsize=(15, 9))
ax2.set_xlim(-0.5, 15.5)
ax2.set_ylim(-0.5, 9.5)
ax2.axis("off")

ax2.text(7.5, 9.2, "两阶段新颖度门控 Bellman Backup 标签构造流程",
         ha="center", va="center", fontsize=14, fontweight="bold")

# ── Input ─────────────────────────────────────────────────────
rounded_box(ax2, (5.2, 8.0), 5.0, 0.8,
            "输入：轨迹 $\\tau$，per-step $\\Delta Q_t$，查询序列 $\\{q_1,...,q_T\\}$",
            "#E3F2FD", C_BORDER1, fontsize=10, bold=True)

# ── Phase 1 area ──────────────────────────────────────────────
p1_x, p1_y = 0.5, 4.5
p1_w, p1_h = 14.5, 3.2
ax2.add_patch(FancyBboxPatch((p1_x, p1_y), p1_w, p1_h,
              boxstyle="round,pad=0.2", facecolor="#E8F4FD",
              edgecolor=C_BORDER1, linewidth=2, zorder=1, alpha=0.5))
ax2.text(p1_x + 0.3, p1_y + p1_h - 0.2,
         "Phase 1：无断裂 Bellman Backup（完整保留铺垫步长期贡献）",
         fontsize=10.5, fontweight="bold", color=C_BORDER1, va="top")

# Phase 1 boxes (right to left to show backward propagation)
rounded_box(ax2, (10.5, 5.0), 4.0, 1.1,
            "末步初始化\n$V_{backup}(s_T) = \\Delta Q_T - \\lambda C$",
            "white", C_BORDER1, fontsize=9)
rounded_box(ax2, (5.5, 5.0), 4.2, 1.1,
            "从后向前递推\n$V_{backup}(s_t) = \\Delta Q_t$\n$+ \\gamma [V_{backup}(s_{t+1})]^+ - \\lambda C$",
            "white", C_BORDER1, fontsize=9)
rounded_box(ax2, (1.0, 5.0), 3.8, 1.1,
            "截断算子 $[\\cdot]^+$\n防止负值向上传播\n→ 铺垫步获得正值",
            C_HIGHLIGHT, C_BORDER1, fontsize=9)

arrow(ax2, (10.5, 5.55), (9.7, 5.55), C_BORDER1, lw=2)
arrow(ax2, (5.5, 5.55), (4.8, 5.55), C_BORDER1, lw=2)

# ── Phase 2 area ──────────────────────────────────────────────
p2_x, p2_y = 0.5, 1.0
p2_w, p2_h = 14.5, 3.2
ax2.add_patch(FancyBboxPatch((p2_x, p2_y), p2_w, p2_h,
              boxstyle="round,pad=0.2", facecolor="#FFF3E0",
              edgecolor=C_BORDER2, linewidth=2, zorder=1, alpha=0.5))
ax2.text(p2_x + 0.3, p2_y + p2_h - 0.2,
         "Phase 2：标签层面新颖度插值（冗余步退回局部值，不断裂上游链）",
         fontsize=10.5, fontweight="bold", color=C_BORDER2, va="top")

rounded_box(ax2, (1.0, 1.4), 3.5, 1.2,
            "计算新颖度权重\n$w_t = 1 - \\max_{j<t} sim(q_t, q_j)$\n新颖 → $w_t$≈1，冗余 → $w_t$≈0",
            "white", C_BORDER2, fontsize=8.5)
rounded_box(ax2, (5.3, 1.4), 4.5, 1.2,
            "标签插值\n$V_{label}(s_t) = w_t \\cdot V_{backup}(s_t)$\n$+ (1-w_t) \\cdot (\\Delta Q_t - \\lambda C)$",
            "white", C_BORDER2, fontsize=9)
rounded_box(ax2, (10.5, 1.4), 4.2, 1.2,
            "效果：\n铺垫步(新颖) → 保留完整backup值\n冗余步(重复) → 仅保留局部$\\Delta Q$\n上游传播链完全不受影响",
            C_HIGHLIGHT, C_BORDER2, fontsize=8.5)

arrow(ax2, (4.5, 2.0), (5.3, 2.0), C_BORDER2, lw=2)
arrow(ax2, (9.8, 2.0), (10.5, 2.0), C_BORDER2, lw=2)

# ── Connecting arrows ─────────────────────────────────────────
arrow(ax2, (7.7, 8.0), (7.7, 7.7), C_ARROW, lw=2)
arrow_label(ax2, (7.7, 7.7), (12.5, 6.1), "$\\Delta Q_t$, 轨迹",
            C_ARROW, fontsize=9)
arrow_label(ax2, (7.7, 4.5), (3.0, 2.6), "$V_{backup}(s_t)$",
            C_ARROW, fontsize=9, lw=2)
arrow_label(ax2, (7.7, 4.5), (7.5, 2.6), "$V_{backup}(s_t)$",
            C_ARROW, fontsize=9, lw=2)

# ── Output ────────────────────────────────────────────────────
rounded_box(ax2, (5.2, -0.2), 5.0, 0.7,
            "输出：$V_{label}(s_t)$ → Value Head 训练标签",
            "#C8E6C9", C_BORDER3, fontsize=10, bold=True)
arrow(ax2, (7.55, 1.4), (7.55, 0.5), C_BORDER3, lw=2)

fig2.tight_layout(pad=0.5)
fig2.savefig("/home/qianxiyu/project/fig_bellman_backup.png", dpi=200, bbox_inches="tight")
print("Saved: fig_bellman_backup.png")
plt.close(fig2)

# ══════════════════════════════════════════════════════════════
#  FIGURE 3 — Concrete numerical example: chain-breaking vs two-phase
# ══════════════════════════════════════════════════════════════
fig3, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(16, 7))

for ax in (ax_left, ax_right):
    ax.set_xlim(-0.5, 8)
    ax.set_ylim(-0.5, 7)
    ax.axis("off")

# ── Left: chain-breaking (old approach) ──────────────────────
ax_left.set_title("链内门控（旧方案）—— 链断裂问题", fontsize=12, fontweight="bold", color="#C62828")

steps_old = [
    ("$s_1$\n新颖 w=1.0\n$\\Delta Q$=0", 1, 5.5, "#C8E6C9"),
    ("$s_2$\n新颖 w=0.7\n$\\Delta Q$=0", 3, 5.5, "#C8E6C9"),
    ("$s_3$\n冗余 w=0.1\n$\\Delta Q$=0", 5, 5.5, "#FFCDD2"),
    ("$s_4$\n突破 w=1.0\n$\\Delta Q$=0.5", 7, 5.5, "#C8E6C9"),
]
for text, x, y, fc in steps_old:
    rounded_box(ax_left, (x - 0.7, y - 0.5), 1.6, 1.2, text, fc, "#455A64", fontsize=8)

# Arrows with gating in propagation
for i in range(3):
    x1 = steps_old[i][1] + 0.9
    x2 = steps_old[i + 1][1] - 0.7
    arrow(ax_left, (x1, 5.5), (x2, 5.5), "#C62828" if i == 1 else C_ARROW)

# Values computed
vals_old = [
    ("$V(s_4)=0.5-0.05=0.45$", 7, 4.3, "#C8E6C9"),
    ("$V(s_3)=0+0.9×\\mathbf{0.1}×0.45-0.05$\n$=-0.01$→截断为0", 5, 3.5, "#FFCDD2"),
    ("$V(s_2)=0+0.9×0.7×0$\n$-0.05=-0.05$→截断为0", 3, 2.5, "#FFCDD2"),
    ("$V(s_1)=0+0.9×1.0×0$\n$-0.05=-0.05$→截断为0", 1, 1.5, "#FFCDD2"),
]
for text, x, y, fc in vals_old:
    rounded_box(ax_left, (x - 1.0, y - 0.45), 2.2, 0.9, text, fc, "#C62828", fontsize=7)

ax_left.text(4, 0.3, "铺垫步 $s_1, s_2$ 全部丢失价值！", fontsize=11,
             ha="center", color="#C62828", fontweight="bold",
             bbox=dict(boxstyle="round", facecolor="#FFEBEE", edgecolor="#C62828"))

# ── Right: two-phase (new approach) ──────────────────────────
ax_right.set_title("两阶段标签插值（新方案）—— 链不断裂", fontsize=12, fontweight="bold", color="#2E7D32")

steps_new = [
    ("$s_1$\n新颖 w=1.0\n$\\Delta Q$=0", 1, 5.5, "#C8E6C9"),
    ("$s_2$\n新颖 w=0.7\n$\\Delta Q$=0", 3, 5.5, "#C8E6C9"),
    ("$s_3$\n冗余 w=0.1\n$\\Delta Q$=0", 5, 5.5, "#FFCDD2"),
    ("$s_4$\n突破 w=1.0\n$\\Delta Q$=0.5", 7, 5.5, "#C8E6C9"),
]
for text, x, y, fc in steps_new:
    rounded_box(ax_right, (x - 0.7, y - 0.5), 1.6, 1.2, text, fc, "#455A64", fontsize=8)

for i in range(3):
    x1 = steps_new[i][1] + 0.9
    x2 = steps_new[i + 1][1] - 0.7
    arrow(ax_right, (x1, 5.5), (x2, 5.5), "#2E7D32")

# Phase 1 values (unbroken)
ax_right.text(4, 4.5, "Phase 1: 无断裂 Bellman backup", fontsize=9,
              ha="center", fontweight="bold", color=C_BORDER1)
vals_p1 = [
    ("$V_b(s_4)=0.45$", 7, 3.9, "#BBDEFB"),
    ("$V_b(s_3)=0+0.9×0.45-0.05$\n$=0.355$", 5, 3.5, "#BBDEFB"),
    ("$V_b(s_2)=0+0.9×0.355-0.05$\n$=0.270$", 3, 2.8, "#BBDEFB"),
    ("$V_b(s_1)=0+0.9×0.270-0.05$\n$=0.193$", 1, 2.1, "#BBDEFB"),
]
for text, x, y, fc in vals_p1:
    rounded_box(ax_right, (x - 1.0, y - 0.35), 2.2, 0.7, text, fc, C_BORDER1, fontsize=7)

# Phase 2 labels
ax_right.text(4, 1.2, "Phase 2: 标签层面插值", fontsize=9,
              ha="center", fontweight="bold", color=C_BORDER2)
vals_p2 = [
    ("$V_L(s_1)=0.193$", 1, 0.5, "#C8E6C9"),
    ("$V_L(s_2)=0.239$", 3, 0.5, "#C8E6C9"),
    ("$V_L(s_3)=-0.014$", 5, 0.5, "#FFCDD2"),
    ("$V_L(s_4)=0.45$", 7, 0.5, "#C8E6C9"),
]
for text, x, y, fc in vals_p2:
    rounded_box(ax_right, (x - 0.8, y - 0.25), 1.8, 0.55, text, fc, "#2E7D32", fontsize=8, bold=True)

ax_right.text(4, -0.3, "铺垫步 $s_1, s_2$ 正确保留正值！冗余步 $s_3$ 降至局部值", fontsize=10,
              ha="center", color="#2E7D32", fontweight="bold",
              bbox=dict(boxstyle="round", facecolor="#E8F5E9", edgecolor="#2E7D32"))

fig3.suptitle("链内门控 vs 两阶段标签插值：数值对比", fontsize=14, fontweight="bold", y=0.98)
fig3.tight_layout(pad=1.0)
fig3.savefig("/home/qianxiyu/project/fig_chain_comparison.png", dpi=200, bbox_inches="tight")
print("Saved: fig_chain_comparison.png")
plt.close(fig3)

print("\nAll 3 figures saved successfully!")
