"""检验：最优融合权重 w 是否随用户活跃度变化。

若不同层的 w* 显著不同，则"按用户分层调权重"有数据支撑；
若各层 w* 一致，则 w 只是一个全局超参。

复用 fusion7 已导出的分数矩阵，不做训练。
"""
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
                  shape=(N_USERS, N_ITEMS)).tocsr()
Rfull = (R + sp.csr_matrix((np.ones(len(val_df)), (val_df.user_idx, val_df.item_idx)),
                           shape=(N_USERS, N_ITEMS))).tocsr()
pop = np.asarray(Rfull.sum(0)).ravel().astype(np.float64)
pop_rank_inv = np.empty(N_ITEMS, dtype=np.int64)
pop_rank_inv[np.argsort(-pop, kind='stable')] = np.arange(N_ITEMS)

deg = np.asarray(R.sum(1)).ravel().astype(int)

shield = {}
for u, i in zip(train_df.user_idx, train_df.item_idx):
    shield.setdefault(int(u), []).append(int(i))

val_t = (val_df.drop_duplicates('user_idx').set_index('user_idx')['item_idx']
         .astype(int).reindex(range(N_USERS)).to_numpy())

sgl = np.load(REPO / 'results/diag/scores_sgl_val.npy')
knn = np.load(REPO / 'results/diag/scores_knn_val.npy')
print('sgl', sgl.shape, 'knn', knn.shape, flush=True)


def norm_rows(a):
    lo = a.min(1, keepdims=True); hi = a.max(1, keepdims=True)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    return (a - lo) / span


ns, nk = norm_rows(sgl), norm_rows(knn)

LAYERS = [('0-4', 0, 4), ('5-9', 5, 9), ('10-29', 10, 29), ('>=30', 30, 10 ** 9)]


def eval_users(users, w):
    """给定用户集合和一个 w，算这些用户的 Recall@10 / NDCG@20。"""
    r10 = r100 = n20 = 0.0
    for u in users:
        t = int(val_t[u])
        s = w * ns[u] + (1 - w) * nk[u]
        s = s.copy()
        sh = shield.get(u)
        if sh:
            s[np.asarray(sh, dtype=np.int64)] = -np.inf
        st = s[t]
        rank = 1 + int((s > st).sum()) + int((s == st).sum()) - 1
        r10 += rank <= 10
        r100 += rank <= 100
        n20 += (1.0 / np.log2(rank + 1)) if rank <= 20 else 0.0
    n = len(users)
    return {'R@10': r10 / n, 'R@100': r100 / n, 'N@20': n20 / n}


WS = [0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
out = {}
for lname, lo, hi in LAYERS:
    users = np.nonzero((deg >= lo) & (deg <= hi))[0]
    if len(users) == 0:
        continue
    # 抽样上限，控制运行时间
    if len(users) > 8000:
        users = np.random.default_rng(0).choice(users, 8000, replace=False)
    print(f'\n=== 层 {lname}  (n={len(users)}, 抽样) ===', flush=True)
    print(f'{"w":>5s} {"R@10":>8s} {"R@100":>8s} {"N@20":>8s}')
    best_w, best_v = None, -1
    layer_res = {}
    for w in WS:
        m = eval_users(users, w)
        layer_res[w] = m
        print(f'{w:>5.2f} {m["R@10"]:>8.5f} {m["R@100"]:>8.5f} {m["N@20"]:>8.5f}', flush=True)
        if m['N@20'] > best_v:
            best_v, best_w = m['N@20'], w
    print(f'  → 最优 w* = {best_w}  (N@20={best_v:.5f})', flush=True)
    out[lname] = {'best_w': best_w, 'best_n20': round(best_v, 5),
                  'n': len(users), 'curve': {str(k): v for k, v in layer_res.items()}}

best_ws = [v['best_w'] for v in out.values()]
print('\n=== 各层最优 w* ===')
for k, v in out.items():
    print(f'  {k:>6s}: w*={v["best_w"]}  N@20={v["best_n20"]}')
print(f'  取值范围: {min(best_ws)} ~ {max(best_ws)}  跨度={max(best_ws) - min(best_ws)}')

(REPO / 'results/diag/w_by_layer.json').write_text(
    json.dumps(out, indent=2, ensure_ascii=False))
print('\n-> results/diag/w_by_layer.json')