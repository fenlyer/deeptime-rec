"""误差分析：SGL / XSimGCL 在哪些用户上失败、失败原因是什么。

这是找"新算法点"的事实基础，不做任何模型改动。
输出：
  - 按训练交互数分层的 Recall@K（论文表 3-11 口径）
  - 按物品流行度分层的召回率（模型是否只会推热门）
  - 目标物品的流行度名次分布（模型在"该推冷门时"是否推得动）
  - 各层用户的 Top-10 与 Pop 的重叠率
"""
import json
from collections import defaultdict

import numpy as np
import pandas as pd

D = 'data/processed/IS'
N_ITEMS = 25848

train = pd.read_parquet(f'{D}/train.parquet', columns=['user_idx', 'item_idx'])
val = pd.read_parquet(f'{D}/val.parquet', columns=['user_idx', 'item_idx'])
test = pd.read_parquet(f'{D}/test.parquet', columns=['user_idx', 'item_idx'])

deg = train.groupby('user_idx').size().reindex(range(50985), fill_value=0)

pop_count = pd.concat([train, val]).groupby('item_idx').size().reindex(
    range(N_ITEMS), fill_value=0).to_numpy()
pop_rank_inv = np.empty(N_ITEMS, dtype=np.int64)
pop_rank_inv[np.argsort(-pop_count, kind='stable')] = np.arange(N_ITEMS)
# 目标物品的流行度分位（0=最热）
target_pop_pct = pop_rank_inv / N_ITEMS

LAYERS = [('0-4', 0, 4), ('5-9', 5, 9), ('10-29', 10, 29), ('>=30', 30, 10 ** 9)]


def load(name):
    p = f'results/diag/per_user/per_user_{name}.parquet'
    return pd.read_parquet(p).set_index('user_id')


def analyze(name):
    d = load(name)
    d = d.join(deg.rename('deg'), how='left')
    d['deg'] = d['deg'].fillna(0).astype(int)
    # 每个用户目标物品的流行度分位
    d['tgt_pop_pct'] = [target_pop_pct[int(i)] for i in d['test_item']]
    print(f'\n=== {name} ===')
    print(f'{"layer":>7s} {"n":>6s} {"share":>6s} {"R@10":>7s} {"R@100":>7s} '
          f'{"R@100(热目标)":>14s} {"R@100(冷目标)":>14s}')
    rows = {}
    for lname, lo, hi in LAYERS:
        sub = d[(d['deg'] >= lo) & (d['deg'] <= hi)]
        if len(sub) == 0:
            continue
        hot = sub[sub['tgt_pop_pct'] < 0.2]
        cold = sub[sub['tgt_pop_pct'] > 0.8]
        r = {
            'n': len(sub),
            'share': round(len(sub) / len(d), 4),
            'R@10': round(float((sub['rank'] <= 10).mean()), 5),
            'R@100': round(float((sub['rank'] <= 100).mean()), 5),
            'R@100_hot': round(float((hot['rank'] <= 100).mean()), 5) if len(hot) else None,
            'R@100_cold': round(float((cold['rank'] <= 100).mean()), 5) if len(cold) else None,
            'n_cold': len(cold),
        }
        rows[lname] = r
        print(f'{lname:>7s} {r["n"]:>6d} {r["share"]:>6.3f} {r["R@10"]:>7.5f} '
              f'{r["R@100"]:>7.5f} {str(r["R@100_hot"]):>14s} {str(r["R@100_cold"]):>14s}')
    # 全局目标流行度分位分布
    print(f'  目标物品流行度分位: 热(<20%)={float((d["tgt_pop_pct"]<0.2).mean()):.3f}  '
          f'冷(>80%)={float((d["tgt_pop_pct"]>0.8).mean()):.3f}')
    return rows


out = {}
for n in ['lightgcn_s0', 'sgl_s0', 'tisgl_s0']:
    try:
        out[n] = analyze(n)
    except FileNotFoundError:
        print(f'{n}: per_user 不存在，跳过')

with open('results/diag/error_analysis.json', 'w') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)