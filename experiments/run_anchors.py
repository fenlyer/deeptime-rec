"""Pop / ItemKNN 锚点（与 eval/ 同口径：屏蔽训练∩验证、悲观并列、全排序）。

Pop 的同分处理：按物品流行度定序（更热者在先），这是标准做法；
若像模型那样纯悲观并列，全部零分物品都会排在目标前，指标会被压成噪声。
ItemKNN 同理：非零相似度按分数，零分块按流行度。

输出 results/ch3_recall/anchors/{pop,itemknn}.json。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

D = Path('data/processed/IS')
OUT = Path('results/ch3_recall/anchors')
OUT.mkdir(parents=True, exist_ok=True)

N_USERS, N_ITEMS = 50985, 25848
train = pd.read_parquet(D / 'train.parquet', columns=['user_idx', 'item_idx', 'rating', 'timestamp'])
val = pd.read_parquet(D / 'val.parquet', columns=['user_idx', 'item_idx'])
test = pd.read_parquet(D / 'test.parquet', columns=['user_idx', 'item_idx'])

R = sp.csr_matrix((np.ones(len(train)), (train['user_idx'], train['item_idx'])),
                  shape=(N_USERS, N_ITEMS))
Rv = sp.csr_matrix((np.ones(len(val)), (val['user_idx'], val['item_idx'])),
                   shape=(N_USERS, N_ITEMS))
Rfull = (R + Rv).tocsr()

pop = np.asarray(Rfull.sum(0)).ravel().astype(np.float64)
pop_rank_inv = np.empty(N_ITEMS, dtype=np.int64)
pop_rank_inv[np.argsort(-pop, kind='stable')] = np.arange(N_ITEMS)

test_item = test.drop_duplicates('user_idx').set_index('user_idx')['item_idx'].astype(int)
test_item = test_item.reindex(range(N_USERS))
test_item_np = test_item.to_numpy(dtype=np.int64)   # 长度 N_USERS，按 user_idx 索引
shield = {}
for u, i in zip(pd.concat([train, val])['user_idx'], pd.concat([train, val])['item_idx']):
    shield.setdefault(int(u), []).append(int(i))

# ItemKNN 相似度
X = Rfull.T.tocsr().astype(np.float32)
norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
norm[norm == 0] = 1.0
Xn = sp.diags(1.0 / norm) @ X           # (n_items, n_users)，每行是一个物品的用户集合
S = (Xn @ Xn.T).tocsr()                 # 物品×物品余弦相似度 (n_items, n_items)
S.setdiag(0)
S.eliminate_zeros()


def ranks_for(score_fn):
    ranks = []
    for u in range(N_USERS):
        t = int(test_item_np[u])
        if t < 0 or t >= N_ITEMS:
            continue
        sh = shield.get(u, [])
        s = score_fn(u)
        n_cand = N_ITEMS - len(sh)
        if s.shape[0] != N_ITEMS:
            raise ValueError(f'user {u}: score len {s.shape[0]} != {N_ITEMS}')
        if sh:
            s = s.copy()
            s[sh] = -np.inf
        if not np.isfinite(s[t]):
            ranks.append(float(n_cand + 1))
            continue
        st = s[t]
        better = int((s > st).sum())
        eq = (s == st)
        eq[t] = False
        # 同分块内按流行度：只数流行的同分物品
        if eq.any():
            eq_idx = np.nonzero(eq)[0]
            better += int((pop_rank_inv[eq_idx] < pop_rank_inv[t]).sum())
        ranks.append(1 + better)
    return np.asarray(ranks, dtype=np.float64)


def metrics(r):
    out = {}
    for k in (10, 20, 50, 100):
        hit = r <= k
        out[f'Recall@{k}'] = float(hit.mean())
        out[f'NDCG@{k}'] = float(np.where(hit, 1.0 / np.log2(r + 1), 0.0).mean())
    return out


pop_score = pop
m_pop = metrics(ranks_for(lambda u: pop_score))
print('Pop:', {k: round(v, 5) for k, v in m_pop.items()}, flush=True)


def itemknn_score(u):
    hist = Rfull[u].indices
    if len(hist) == 0:
        return np.zeros(N_ITEMS)
    return np.asarray(S[hist].sum(0)).ravel()


m_knn = metrics(ranks_for(itemknn_score))
print('ItemKNN:', {k: round(v, 5) for k, v in m_knn.items()}, flush=True)

(OUT / 'pop.json').write_text(json.dumps({'metrics': m_pop, 'seeds': 'deterministic'},
                                         indent=2))
(OUT / 'itemknn.json').write_text(json.dumps({'metrics': m_knn, 'seeds': 'deterministic'},
                                             indent=2))
print('->', OUT)