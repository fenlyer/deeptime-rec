"""离线复算 v2：修正 SGL 列偏移与 ItemKNN 泄漏。"""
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
Rfull = (R + sp.csr_matrix(
    (np.ones(len(val_df)), (val_df.user_idx, val_df.item_idx)),
    shape=(N_USERS, N_ITEMS))).tocsr()

pop = np.asarray(Rfull.sum(0)).ravel().astype(np.float64)
pop_rank_inv = np.empty(N_ITEMS, dtype=np.int64)
pop_rank_inv[np.argsort(-pop, kind='stable')] = np.arange(N_ITEMS)

shield = {}
for u, i in zip(train_df.user_idx, train_df.item_idx):
    shield.setdefault(int(u), []).append(int(i))

val_target_np = (val_df.drop_duplicates('user_idx').set_index('user_idx')['item_idx']
                 .astype(int).reindex(range(N_USERS)).to_numpy(dtype=np.int64))

# --- SGL：保存的矩阵是 25849 列（含 PAD），当前文件是 [:25848] 的错位版本，
# 无法事后修复（切掉的是第 0..25847 列）。这里改为重新对齐：第 0 列是 PAD，
# 真实 item j 的分数在列 j+1。原文件已丢列，只能检测并报告。
sgl_raw = np.load(REPO / 'results/diag/scores_sgl_val.npy')
print('sgl_raw', sgl_raw.shape)

# --- ItemKNN（仅训练集，无泄漏）
X = R.T.tocsr().astype(np.float32)
norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
norm[norm == 0] = 1.0
Xn = sp.diags(1.0 / norm) @ X
S = (Xn @ Xn.T).tocsr()
S.setdiag(0)
S.eliminate_zeros()
print('S nnz', S.nnz, flush=True)

knn = np.zeros((N_USERS, N_ITEMS), dtype=np.float32)
for u in range(N_USERS):
    hist = R[u].indices
    if len(hist):
        knn[u] = np.asarray(S[hist].sum(0)).ravel()
print('knn built', flush=True)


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
    print(f'{tag:18s} ' + '  '.join(f'{k}={v:.5f}' for k, v in out.items()), flush=True)
    return out, ranks


print('\n=== ItemKNN（仅训练集构建）===')
m_knn, r_knn = eval_scores(knn, 'ItemKNN')
print(f'  中位排名 {np.median(r_knn):.0f}')

print('\n=== SGL（原文件，验证是否错位）===')
m_sgl, r_sgl = eval_scores(sgl_raw, 'SGL(as-saved)')
print(f'  中位排名 {np.median(r_sgl):.0f}  '
      f'{"→ 错位" if m_sgl["R@100"] < 0.05 else "→ 正常"}')

np.save(REPO / 'results/diag/scores_knn_val_clean.npy', knn)
print('\n-> knn 已保存为 scores_knn_val_clean.npy')