#!/usr/bin/env python3
"""图3-10  RecDCL与ItemKNN命中用户的重叠关系（韦恩图）

数据源：表3-14（IS测试集，Recall@20）
    - 仅RecDCL命中 2,201（4.32%）
    - 仅ItemKNN命中 622（1.22%）
    - 两者均命中 412（0.81%）
    - 两者均未命中 47,750（93.66%）
    - 至少一路命中（Oracle上界） 3,235（6.34%）
    - HMRC（RRF）命中 2,715（5.33%）

输出：figures/thesis/fig3_10_overlap.{png,pdf}
"""
import os
import sys

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import apply_style

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures', 'thesis')
os.makedirs(OUT, exist_ok=True)

BLUE = '#4C6EF5'    # RecDCL
ORANGE = '#F08C00'  # ItemKNN
INK = '#333333'
MUTED = '#666666'

apply_style()

fig, ax = plt.subplots(figsize=(7.0, 6.2))
fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02)

ax.set_aspect('equal')
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-2.9, 2.15)
ax.axis('off')

R = 1.45
CY = 0.25
C1, C2 = (-0.62, CY), (0.62, CY)

# 两个集合：浅填充 + 实线描边，交叠区自然叠色
for (cx, cy), color in [(C1, BLUE), (C2, ORANGE)]:
    ax.add_patch(Circle((cx, cy), R, facecolor=mcolors.to_rgba(color, 0.13),
                        edgecolor=color, linewidth=2.0, zorder=2))

ax.text(C1[0], CY + R + 0.10, 'RecDCL', ha='center', va='bottom',
        fontsize=12, fontweight='bold', color=BLUE)
ax.text(C2[0], CY + R + 0.10, 'ItemKNN', ha='center', va='bottom',
        fontsize=12, fontweight='bold', color=ORANGE)

# 圆内：仅一侧命中与交集区的用户数（数字来自表3-14）
ax.text(-1.45, CY, '仅RecDCL命中\n2,201\n（4.32%）', ha='center', va='center',
        fontsize=9.5, color=INK, linespacing=1.45)
ax.text(0.0, CY, '两者均命中\n412\n（0.81%）', ha='center', va='center',
        fontsize=9.5, color=INK, linespacing=1.45)
ax.text(1.45, CY, '仅ItemKNN命中\n622\n（1.22%）', ha='center', va='center',
        fontsize=9.5, color=INK, linespacing=1.45)

# 汇总：Oracle上界、HMRC实际命中、均未命中
ax.axhline(-1.55, xmin=0.10, xmax=0.90, color='#CCCCCC', linewidth=0.8)
ax.text(0.0, -1.90, '至少一路命中（Oracle上界）：3,235（6.34%）',
        ha='center', va='center', fontsize=9.5, color=MUTED)
ax.text(0.0, -2.28, 'HMRC（RRF）命中：2,715（5.33%）',
        ha='center', va='center', fontsize=9.5, color=MUTED)
ax.text(0.0, -2.66, '两者均未命中：47,750（93.66%）',
        ha='center', va='center', fontsize=9.5, color=MUTED)

fig.text(0.5, 0.95, '图3-10  RecDCL与ItemKNN命中用户的重叠关系（IS测试集，Recall@20）',
         ha='center', va='center', fontsize=11.5)

fig.savefig(os.path.join(OUT, 'fig3_10_overlap.png'), dpi=300, bbox_inches='tight')
fig.savefig(os.path.join(OUT, 'fig3_10_overlap.pdf'), bbox_inches='tight')
print(f'saved -> {OUT}/fig3_10_overlap.png  /  .pdf')