"""验证：SGL 与 ItemKNN 的分数融合能否超过单独 SGL。

流程（一次完成，避免中间文件）：
  1. 训练 SGL 到验证集峰值（seed 0，同 compare_models 的协议）
  2. 取最佳 epoch 的模型，导出验证集全物品打分（SGL 通道）
  3. 构建 ItemKNN 打分（共现通道）
  4. 三种融合：
       a. 静态倒数排名融合（RRF）
       b. 分数归一化后加权（权重网格）
       c. 按物品流行度分段的权重（冷门段给 ItemKNN 更高权重）
  5. 报告各方案的 Recall@10/20/100 与 NDCG@20

注意：全程只用验证集，测试集不读。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

REPO = Path('/root/autodl-tmp/deeptime-rec')
sys.path.insert(0, str(REPO))
sys.path.insert(0, '/root/autodl-tmp/RecBole-GNN')

import experiments.compare_models as cm  # noqa: E402
from recbole.config import Config  # noqa: E402
from recbole.trainer import Trainer  # noqa: E402
from recbole.utils import init_seed  # noqa: E402
from recbole_gnn.utils import create_dataset, data_preparation  # noqa: E402

D = REPO / 'data' / 'processed' / 'IS'
N_USERS, N_ITEMS = 50985, 25848
OUT = REPO / 'results' / 'diag'
TARGET_EP = 60          # 覆盖到 SGL 的峰值区间（ep50-55）

# ---------------------------------------------------------------- 数据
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

# 验证集屏蔽：训练集（验证目标本身不屏蔽，否则目标不可达）
shield = {}
for u, i in zip(train_df.user_idx, train_df.item_idx):
    shield.setdefault(int(u), []).append(int(i))

val_target = val_df.drop_duplicates('user_idx').set_index('user_idx')['item_idx'].astype(int)
val_target_np = val_target.reindex(range(N_USERS)).to_numpy(dtype=np.int64)

# ------------------------------------------------------- ItemKNN 打分矩阵
# 只用训练集构建相似度（含验证集=泄漏，会把目标物品自己的分数抬高）
R_train = R                                  # (n_users, n_items) 仅 train
X = R_train.T.tocsr().astype(np.float32)     # (n_items, n_users)
norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
norm[norm == 0] = 1.0
Xn = sp.diags(1.0 / norm) @ X
S = (Xn @ Xn.T).tocsr()                       # (n_items, n_items)
S.setdiag(0)
S.eliminate_zeros()

print('构建 ItemKNN 打分矩阵（仅训练集）…', flush=True)
knn_scores = np.zeros((N_USERS, N_ITEMS), dtype=np.float32)
for u in range(N_USERS):
    hist = R_train[u].indices
    if len(hist):
        knn_scores[u] = np.asarray(S[hist].sum(0)).ravel()
print('done', flush=True)


def metrics_from_scores(scores, ks=(10, 20, 100)):
    """与前面同口径：屏蔽训练集、悲观并列、按流行度打破零分平局。"""
    out = {}
    ranks = []
    for u in range(N_USERS):
        t = int(val_target_np[u])
        s = scores[u].copy()
        sh = shield.get(u, [])
        if sh:
            s[sh] = -np.inf
        st = s[t]
        better = int((s > st).sum())
        eq = (s == st)
        eq[t] = False
        if eq.any():
            ei = np.nonzero(eq)[0]
            better += int((pop_rank_inv[ei] < pop_rank_inv[t]).sum())
        ranks.append(1 + better)
    r = np.asarray(ranks, dtype=np.float64)
    for k in ks:
        hit = r <= k
        out[f'Recall@{k}'] = float(hit.mean())
        out[f'NDCG@{k}'] = float(np.where(hit, 1.0 / np.log2(r + 1), 0.0).mean())
    return out, r


# ---------------------------------------------------------------- 训练 SGL
cfgd = cm.build_cfg('SGL', 0, dict(cm.MODELS['sgl'][1]))
cfgd['epochs'] = TARGET_EP
cf = Config(model='SGL', dataset='IS', config_dict=cfgd)
init_seed(cf['seed'], cf['reproducibility'])
ds = create_dataset(cf)
tr, va, te = data_preparation(cf, ds)
M = cf.model_class
model = M(cf, tr.dataset).to(cf['device'])
trainer = Trainer(cf, model)

best_ndcg, best_state, best_ep = -1, None, None
for ep in range(TARGET_EP):
    model.train()
    for b in tr:
        b = b.to(cf['device'])
        trainer.optimizer.zero_grad()
        loss = model.calculate_loss(b)
        if isinstance(loss, tuple):
            loss = sum(loss)
        loss.backward()
        trainer.optimizer.step()
    if (ep + 1) % 5:
        continue
    model.restore_user_e = None
    model.restore_item_e = None
    r = trainer.evaluate(va, load_best_model=False, show_progress=False)
    n20 = float(r['ndcg@20'])
    print(f'  ep{ep + 1:>3d} N@20={n20:.5f} R@100={float(r["recall@100"]):.5f}', flush=True)
    if n20 > best_ndcg:
        best_ndcg, best_ep = n20, ep + 1
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
model.eval()
print(f'用最佳 epoch {best_ep} 导出打分', flush=True)

# RecBole 内部 item_id 按首次出现顺序重排，与 processed item_idx 无固定偏移。
# 必须用 field2token_id 反查：processed item_idx -> 内部列号。
def _token_to_internal(dataset, field):
    out = {}
    for tok, internal in dataset.field2token_id[field].items():
        try:
            out[int(tok)] = int(internal)
        except ValueError:
            continue          # [PAD] 等
    return out

item_to_col = _token_to_internal(ds, ds.iid_field)
user_to_col = _token_to_internal(ds, ds.uid_field)
_cols = np.array([item_to_col[j] for j in range(N_ITEMS)], dtype=np.int64)

sgl_scores = np.zeros((N_USERS, N_ITEMS), dtype=np.float32)
_n_model_items = int(ds.item_num)
with torch.no_grad():
    for batch in va:
        user_df, _h, _pu, _pi = batch
        sc = model.full_sort_predict(user_df.to(cf['device'])).view(-1, _n_model_items)
        sc = sc.detach().cpu().numpy()[:, _cols]      # 按 item_idx 重排成 (batch, N_ITEMS)
        # pos_u 是 batch 内序号（enumerate 的结果），不是用户 ID；
        # 用户 ID 要用 user_df 的内部 uid 减 1 回到 processed user_idx。
        for r, uid in enumerate(user_df[ds.uid_field].tolist()):
            sgl_scores[int(uid) - 1] = sc[r]

np.save(OUT / 'scores_sgl_val.npy', sgl_scores)
np.save(OUT / 'scores_knn_val.npy', knn_scores)

# ---------------------------------------------------------------- 对比
print('\n=== 单通道 ===')
res = {}
m_sgl, _ = metrics_from_scores(sgl_scores)
m_knn, _ = metrics_from_scores(knn_scores)
for n, m in [('SGL', m_sgl), ('ItemKNN', m_knn)]:
    print(f'{n:10s} ' + '  '.join(f'{k}={v:.5f}' for k, v in m.items()))
    res[n] = m

# 归一化（逐用户 min-max 到 [0,1]，只在该用户候选内）
def norm_rows(a):
    lo = a.min(1, keepdims=True)
    hi = a.max(1, keepdims=True)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    return (a - lo) / span

ns, nk = norm_rows(sgl_scores), norm_rows(knn_scores)

print('\n=== 静态加权融合（w 为 SGL 权重）===')
print(f'{"w":>5s} {"R@10":>8s} {"R@20":>8s} {"R@100":>8s} {"N@20":>8s}')
best = (-1, None)
for w in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]:
    m, _ = metrics_from_scores(w * ns + (1 - w) * nk)
    print(f'{w:>5.1f} {m["Recall@10"]:>8.5f} {m["Recall@20"]:>8.5f} '
          f'{m["Recall@100"]:>8.5f} {m["NDCG@20"]:>8.5f}')
    if m['NDCG@20'] > best[0]:
        best = (m['NDCG@20'], w, m)
print(f'最佳 w={best[1]}  N@20={best[0]:.5f}')
res['static_fusion'] = {'w': best[1], **best[2]}

# 冷门感知：按物品流行度分位分段给 ItemKNN 加权
print('\n=== 冷门感知融合（冷门物品给 ItemKNN 更高权重）===')
pop_pct = pop_rank_inv / N_ITEMS      # 0=最热
for w_hot, w_cold in [(0.8, 0.5), (0.8, 0.3), (0.9, 0.5), (0.9, 0.3), (0.7, 0.4)]:
    w_vec = np.where(pop_pct > 0.8, w_cold, w_hot).astype(np.float32)
    m, _ = metrics_from_scores(ns * w_vec + nk * (1 - w_vec))
    print(f'hot={w_hot} cold={w_cold}  R@10={m["Recall@10"]:.5f} '
          f'R@20={m["Recall@20"]:.5f} R@100={m["Recall@100"]:.5f} '
          f'N@20={m["NDCG@20"]:.5f}  (SGL N@20={m_sgl["NDCG@20"]:.5f})')
    res[f'cold_aware_{w_hot}_{w_cold}'] = m

(OUT / 'fusion_test.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
print('\n-> results/diag/fusion_test.json')