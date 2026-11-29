#!/usr/bin/env python3
"""生成论文用的 4 张图（基于 docs/tables_and_figures_for_thesis.md 的数据）。"""
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
OUT = 'figures/thesis'

# ---------------------------------------------------------------- 图 3-1 骨干对比
def fig_backbone():
    models = ['Pop', 'ItemKNN', 'BPR-MF', 'NGCF', 'LightGCN', 'SGL', 'XSimGCL']
    n20 = [0.01102, 0.01765, 0.02380, 0.02490, 0.02953, 0.03220, 0.03287]
    colors = ['#888888']*4 + ['#4C72B0']*3   # 锚点灰色，对比学习骨干蓝色
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(range(len(models)), n20, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.set_ylabel('NDCG@20')
    ax.set_title('Backbone Comparison (3-seed mean)')
    for b, v in zip(bars, n20):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.0005, f'{v:.4f}',
                ha='center', va='bottom', fontsize=8)
    ax.set_ylim(0, max(n20) * 1.15)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig3_1_backbone.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT}/fig3_1_backbone.pdf', bbox_inches='tight')
    print('fig3_1 saved')

# ---------------------------------------------------------------- 图 3-2 融合对比
def fig_fusion():
    schemes = ['SGL', 'ItemKNN', 'Static Fusion\n(w=0.8)']
    metrics = {
        'R@10':  [0.04745, 0.02781, 0.05313],
        'R@20':  [0.06918, 0.03803, 0.07512],
        'R@100': [0.14887, 0.08185, 0.15442],
        'N@20':  [0.03211, 0.01925, 0.03640],
    }
    x = np.arange(len(schemes))
    width = 0.18
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (name, vals) in enumerate(metrics.items()):
        ax.bar(x + i*width - 1.5*width, vals, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(schemes)
    ax.set_ylabel('Score')
    ax.set_title('Single-channel vs Static Fusion')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig3_2_fusion.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT}/fig3_2_fusion.pdf', bbox_inches='tight')
    print('fig3_2 saved')

# ---------------------------------------------------------------- 图 3-3 W 扫描
def fig_w_scan():
    ws = ['Global', 'W=3', 'W=6', 'W=12', 'W=24', 'W=48']
    r100 = [0.07589, 0.07949, 0.08626, 0.08858, 0.08383, 0.07398]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(len(ws)), r100, 'o-', color='#C44E52', linewidth=2, markersize=8)
    ax.set_xticks(range(len(ws)))
    ax.set_xticklabels(ws)
    ax.set_xlabel('Window W')
    ax.set_ylabel('Recall@100')
    ax.set_title('User-aligned Local Popularity (W-scan)')
    ax.set_ylim(min(r100)*0.95, max(r100)*1.05)
    for i, v in enumerate(r100):
        ax.text(i, v + 0.0005, f'{v:.4f}', ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig3_3_w_scan.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT}/fig3_3_w_scan.pdf', bbox_inches='tight')
    print('fig3_3 saved')

# ---------------------------------------------------------------- 图 3-4 β 扫描
def fig_beta_scan():
    betas = ['0.0', '0.02', '0.05', '0.1', '0.2']
    n20 = [0.03200, 0.03180, 0.03180, 0.03170, 0.03130]
    sgl_baseline = 0.03220
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(len(betas)), n20, 's-', color='#4C72B0', linewidth=2, markersize=8, label='SemSGL')
    ax.axhline(sgl_baseline, color='gray', linestyle='--', linewidth=1.5, label='SGL baseline')
    ax.set_xticks(range(len(betas)))
    ax.set_xticklabels(betas)
    ax.set_xlabel(r'$\beta$')
    ax.set_ylabel('NDCG@20')
    ax.set_title('Semantic Edge Ablation')
    ax.legend()
    ax.set_ylim(min(n20)*0.995, max(n20)*1.005)
    for i, v in enumerate(n20):
        ax.text(i, v + 0.00005, f'{v:.5f}', ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig3_4_beta_scan.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT}/fig3_4_beta_scan.pdf', bbox_inches='tight')
    print('fig3_4 saved')

# ---------------------------------------------------------------- 图 4-1 DIN 排序对比
def fig_din():
    schemes = ['DIN', 'DIN+γ=0.031', 'DIN+γ=0.1', 'DIN+γ=0.3', 'DIN+γ=0.1\n+UM(avg)']
    auc = [0.62010, 0.62472, 0.62572, 0.62527, 0.61726]
    colors = ['#4C72B0']*4 + ['#C44E52']   # UM 红色（负向）
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(range(len(schemes)), auc, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(schemes)))
    ax.set_xticklabels(schemes, fontsize=9)
    ax.set_ylabel('Validation AUC')
    ax.set_title('DIN variants (ranking probe)')
    ax.set_ylim(min(auc) - 0.005, max(auc) + 0.003)
    for b, v in zip(bars, auc):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.0005, f'{v:.5f}',
                ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig4_1_din.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT}/fig4_1_din.pdf', bbox_inches='tight')
    print('fig4_1 saved')

fig_backbone()
fig_fusion()
fig_w_scan()
fig_beta_scan()
fig_din()
print(f'\n所有图保存在 {OUT}/')