"""离线复算融合结果（复用已导出的分数矩阵，不重训）。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path('/root/autodl-tmp/deeptime-rec')
D = REPO / 'data' / 'processed' / 'IS'
N_USERS, N_ITEMS = 50985, 25848

train_df = pd.read_parquet(D / 'train.parquet', columns=['user_idx', 'item_idx'])
val_df = pd.read_parquet(D / 'val.parquet', columns=['user_idx', 'item_idx'])

R = sp.csr_matrix((np.ones(len(train_df)), (train_df.user_idx, train_df.item_idx)),
                  shape=(N_USERS, N_ITEMS))
Rv = sp.csr_matrix((np.ones(len(val_df)), (val_df.user_idx, val_df.item_idx)),
                   shape=(N_USERS, N_ITEMS))
Rfull = (R + Rv).tocsr()
pop = np.asarray(Rfull.sum(0)).ravel().astype(np.float64)
pop_rank_inv = np.empty(N_ITEMS, dtype=np.int64)
pop_rank_inv[np.argsort(-pop, kind='stable')] = np.arange(N_ITEMS)

shield = {}
for u, i in zip(train_df.user_idx, train_df.item_idx):
    shield.setdefault(int(u), []).append(int(i))

val_target = val_df.drop_duplicates('user_idx').set_index('user_idx')['item_idx'].astype(int)
val_target_np = val_target.reindex(range(N_USERS)).to_numpy(dtype=np.int64)

sgl = np.load(REPO / 'results/diag/scores_sgl_val.npy')
knn = np.load(REPO / 'results/diag/scores_knn_val.npy')


def eval_scores(scores, tag=''):
    ranks = np.empty(N_USERS, dtype=np.float64)
    for u in range(N_USERS):
        t = int(val_target_np[u])
        s = scores[u].copy()
        sh = shield.get(u)
        if sh:
            s[np.asarray(sh, dtype=np.int64)] = -np.inf
        st = s[t]
        better = int((s > st).sum())
        eq = (s == st)
        eq[t] = False
        if eq.any():
            ei = np.nonzero(eq)[0]
            better += int((pop_rank_inv[ei] < pop_rank_inv[t]).sum())
        ranks[u] = 1 + better
    out = {}
    for k in (10, 20, 100):
        hit = ranks <= k
        out[f'R@{k}'] = round(float(hit.mean()), 5)
        out[f'N@{k}'] = round(float(np.where(hit, 1.0 / np.log2(ranks + 1), 0.0).mean()), 5)
    print(f'{tag:16s} ' + '  '.join(f'{k}={v:.5f}' for k, v in out.items()), flush=True)
    return out, ranks


print('=== 单通道（离线复算）===')
m_sgl, r_sgl = eval_scores(sgl, 'SGL')
m_knn, r_knn = eval_scores(knn, 'ItemKNN')

# 合理性检查：SGL 的打分里，目标物品的排名分布应接近之前的 R@100=0.15
print(f'  SGL 中位排名: {np.median(r_sgl):.0f}   R@100={m_sgl["R@100"]}')
print(f'  ItemKNN 中位排名: {np.median(r_knn):.0f}')

print('\n=== 静态融合（逐用户 min-max 归一）===')
def norm_rows(a):
    lo = a.min(1, keepdims=True); hi = a.max(1, keepdims=True)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    return (a - lo) / span

ns, nk = norm_rows(sgl), norm_rows(knn)
res = {}
for w in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
    m, _ = eval_scores(w * ns + (1 - w) * nk, f'w_sgl={w}')
    res[f'static_{w}'] = m

print('\n=== 冷门感知 ===')
pop_pct = pop_rank_inv / N_ITEMS
for w_hot, w_cold in [(0.7, 0.3), (0.8, 0.4), (0.9, 0.5)]:
    wv = np.where(pop_pct > 0.8, w_cold, w_hot).astype(np.float32)
    m, _ = eval_scores(ns * wv + nk * (1 - wv), f'hot{w_hot}/cold{w_cold}')
    res[f'cold_{w_hot}_{w_cold}'] = m

(REPO / 'results/diag/fusion_test.json').write_text(
    json.dumps({'sgl': m_sgl, 'knn': m_knn, **res}, indent=2, ensure_ascii=False))
print('\n-> results/diag/fusion_test.json')