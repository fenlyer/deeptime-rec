#!/usr/bin/env python3
"""图3-7  RRF平滑常数k对融合效果的影响（NDCG@20）

数据源：表3-12
横轴 k 对数刻度；k=0 等权排名无法取 log，单独标注于轴上。
输出：figures/thesis/fig3_7_rrf_k.{png,pdf}
"""
import os
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', 'figures', 'thesis')
os.makedirs(OUT, exist_ok=True)

# 表3-12 数据：RecDCL + ItemKNN, NDCG@20
k_all = [0, 1, 10, 30, 60, 100]
val = [0.03134, 0.03162, 0.03412, 0.03709, 0.03840, 0.03862]
test = [0.02058, 0.02069, 0.02194, 0.02371, 0.02453, 0.02461]

# k=0 在 log 轴上放不进去，用一个比 1 更小的位置 + 虚线间隔表示
k_plot = [0.3, 1, 10, 30, 60, 100]   # 0.3 仅用于绘图占位
k_labels = ['0', '1', '10', '30', '60', '100']

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

fig, ax = plt.subplots(figsize=(6.4, 4.0))

ax.plot(k_plot, val,  'o-', color='#1f77b4', lw=2, ms=7, label='Validation')
ax.plot(k_plot, test, 's-', color='#d62728', lw=2, ms=7, label='Test')

# 标注每个点数值（紧凑排版，偏移在点上方）
# 右侧两点 k=60/k=100 的值过于接近，分别错开 y 偏移避免重叠
val_yoff  = [0.00035, 0.00035, 0.00035, 0.00035, 0.00065, 0.00095]
test_yoff = [-0.00035, -0.00035, -0.00035, -0.00035, -0.00090, -0.00035]
for x, v, yoff in zip(k_plot, val,  val_yoff):
    ax.text(x, v + yoff, f'{v:.5f}', ha='center', va='bottom', fontsize=7.5,
            color='#1f77b4')
for x, v, yoff in zip(k_plot, test, test_yoff):
    ax.text(x, v + yoff, f'{v:.5f}', ha='center', va='top', fontsize=7.5,
            color='#d62728')

# 横轴：对数刻度，k=0 位置用真实 '0' 替换
ax.set_xscale('log')
ax.set_xticks(k_plot)
ax.set_xticklabels(k_labels, fontsize=9)
ax.set_xlim(0.22, 160)

ax.set_ylim(0.018, 0.041)
ax.set_xlabel(r'Smoothing constant $k$  (0 = equal-weight rank voting)', fontsize=10)
ax.set_ylabel('NDCG@20', fontsize=10)
ax.set_title('Fig. 3-7   RRF smoothing constant k', fontsize=11, pad=8)
ax.legend(loc='lower right', frameon=False, fontsize=9)

fig.tight_layout()
fig.savefig(f'{OUT}/fig3_7_rrf_k.png', dpi=220, bbox_inches='tight')
fig.savefig(f'{OUT}/fig3_7_rrf_k.pdf', bbox_inches='tight')
print(f'saved -> {OUT}/fig3_7_rrf_k.png  /  .pdf')
