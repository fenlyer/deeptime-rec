"""P1：在 XSimGCL 打分上加入"用户时刻局部热度"校准。

s(u,i) = U·I + β(d_u) · φ_i(τ_u)

扫参：
  β0 = c × std(U·I) 的规模，c ∈ {0.25, 0.5, 1, 2, 4}
  W  ∈ {3, 6, 12, 24}
  门控 ∈ {关(const), β0/(1+d/d0), d0 ∈ {2, 5, 10}}
     另测"反向门控" β0·(1 - d/d_max)，因为 P0 显示活跃层增益更大

只做验证集，不碰测试集。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path('/root/autodl-tmp/deeptime-rec')
sys.path.insert(0, str(REPO))
sys.path.insert(0, '/root/autodl-tmp/RecBole-GNN')

import experiments.compare_models as cm
from recbole.config import Config
from recbole.trainer import Trainer
from recbole.utils import init_seed
from recbole_gnn.utils import create_dataset, data_preparation

D = REPO / 'data' / 'processed' / 'IS'
N_USERS, N_ITEMS = 50985, 25848
OUT = REPO / 'results' / 'diag'

# ---------------------------------------------------------------- 数据
train = pd.read_parquet(D / 'train.parquet',
                        columns=['user_idx', 'item_idx', 'timestamp'])
val = pd.read_parquet(D / 'val.parquet', columns=['user_idx', 'item_idx'])


def month_id(ts):
    d = pd.to_datetime(np.asarray(ts), unit='s')
    return np.asarray(d.year.astype(int) * 12 + d.month.astype(int) - 1)


m = month_id(train['timestamp'].to_numpy())
m0 = int(m.min())
n_months = int(m.max()) - m0 + 1
C = np.zeros((n_months + 1, N_ITEMS), dtype=np.float32)
np.add.at(C, (m - m0 + 1, train['item_idx'].to_numpy()), 1.0)
np.cumsum(C, axis=0, out=C)

tau_k = np.clip(month_id(train.groupby('user_idx')['timestamp'].max()
                         .reindex(range(N_USERS)).to_numpy()) - m0, 0, n_months).astype(np.int64)
deg = np.bincount(train['user_idx'].to_numpy(), minlength=N_USERS).astype(np.float32)

shield = {}
for u, i in zip(train.user_idx.to_numpy(), train.item_idx.to_numpy()):
    shield.setdefault(int(u), []).append(int(i))

val_t = (val.drop_duplicates('user_idx').set_index('user_idx')['item_idx']
         .astype(int).reindex(range(N_USERS)).to_numpy())

g_rank = np.empty(N_ITEMS, dtype=np.int32)
g_rank[np.argsort(-C[-1], kind='stable')] = np.arange(N_ITEMS)


def heat_row(u, W):
    hi, lo = tau_k[u], max(0, tau_k[u] - W)
    v = np.log1p(C[hi] - C[lo])
    mx = v.max()
    return v / mx if mx > 0 else v


# ---------------------------------------------------------------- 训练 XSimGCL
cfgd = cm.build_cfg('XSimGCL', 0, dict(cm.MODELS['xsimgcl'][1]))
cfgd['epochs'] = 40
cf = Config(model='XSimGCL', dataset='IS', config_dict=cfgd)
init_seed(cf['seed'], cf['reproducibility'])
ds = create_dataset(cf)
tr, va, te = data_preparation(cf, ds)
M = cf.model_class
model = M(cf, tr.dataset).to(cf['device'])
trainer = Trainer(cf, model)

best_n, best_state, best_ep = -1, None, None
for ep in range(40):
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
    print(f'  ep{ep+1:>3d} N@20={n20:.5f} R@100={float(r["recall@100"]):.5f}', flush=True)
    if n20 > best_n:
        best_n, best_ep = n20, ep + 1
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
model.eval()
print(f'\n用最佳 epoch {best_ep} 导出向量', flush=True)

# 导出用户/商品最终表示
with torch.no_grad():
    ue, ie = model.forward()
U = ue.detach().cpu().numpy()      # (n_users_internal, d)
I = ie.detach().cpu().numpy()
print('U', U.shape, 'I', I.shape, flush=True)

# 内部 id -> processed idx
def tok2int(field):
    out = {}
    for tok, internal in ds.field2token_id[field].items():
        try:
            out[int(tok)] = int(internal)
        except ValueError:
            pass
    return out

uid2int = tok2int(ds.uid_field)
iid2int = tok2int(ds.iid_field)
cols = np.array([iid2int[j] for j in range(N_ITEMS)], dtype=np.int64)

np.save(OUT / 'xsimgcl_U.npy', U)
np.save(OUT / 'xsimgcl_I.npy', I)
np.save(OUT / 'xsimgcl_cols.npy', cols)

# ---------------------------------------------------------------- 评估
base_scores = U @ I[cols].T        # (n_users_internal, N_ITEMS)，行号是内部 uid
SCALE = float(np.std(base_scores))
print(f'base score std = {SCALE:.4f}', flush=True)


def eval_mat(mat, tag=''):
    ranks = np.empty(N_USERS, dtype=np.float64)
    for u in range(N_USERS):
        s = mat[u].copy()
        t = int(val_t[u])
        sh = shield.get(u)
        if sh:
            s[np.asarray(sh, dtype=np.int64)] = -np.inf
        st = s[t]
        better = int((s > st).sum())
        eq = (s == st)
        eq[t] = False
        if eq.any():
            ei = np.nonzero(eq)[0]
            better += int((g_rank[ei] < g_rank[t]).sum())
        ranks[u] = 1 + better
    out = {}
    for k in (10, 20, 100):
        hit = ranks <= k
        out[f'R@{k}'] = float(hit.mean())
        out[f'N@{k}'] = float(np.where(hit, 1.0 / np.log2(ranks + 1), 0.0).mean())
    if tag:
        print(f'{tag:34s} R@10={out["R@10"]:.5f} R@20={out["R@20"]:.5f} '
              f'R@100={out["R@100"]:.5f} N@20={out["N@20"]:.5f}', flush=True)
    return out, ranks


# 内部 uid 1..50985 对应 processed 0..50984
base = base_scores[1:N_USERS + 1]
print('\n=== 基线 ===', flush=True)
m_base, r_base = eval_mat(base, 'XSimGCL (无校准)')

# ---------------------------------------------------------------- 扫参
# 缓存各 W 的热度行（按用户），避免重复计算
cache = {}

def heat_matrix(W):
    if W not in cache:
        H = np.empty((N_USERS, N_ITEMS), dtype=np.float32)
        for u in range(N_USERS):
            H[u] = heat_row(u, W)
        cache[W] = H
    return cache[W]


results = {'base': m_base}
WS = [3, 6, 12, 24]
CS = [0.25, 0.5, 1.0, 2.0, 4.0]

print('\n=== 常数门控（β 对所有用户相同）===', flush=True)
best_const = (-1, None)
for W in WS:
    H = heat_matrix(W)
    for c in CS:
        beta = c * SCALE
        m, _ = eval_mat(base + beta * H, f'W={W} c={c} β={beta:.3f}')
        results[f'const_W{W}_c{c}'] = m
        if m['N@20'] > best_const[0]:
            best_const = (m['N@20'], (W, c, beta))
print(f'\n常数门控最优: W={best_const[1][0]} c={best_const[1][1]} N@20={best_const[0]:.5f}')

print('\n=== 递减门控 β0/(1+d/d0) ===', flush=True)
best_dec = (-1, None)
for W in WS:
    H = heat_matrix(W)
    for c in (0.5, 1.0, 2.0):
        for d0 in (2, 5, 10):
            gate = (c * SCALE) / (1.0 + deg / d0)
            m, _ = eval_mat(base + gate[:, None] * H, f'W={W} c={c} d0={d0}')
            results[f'dec_W{W}_c{c}_d0{d0}'] = m
            if m['N@20'] > best_dec[0]:
                best_dec = (m['N@20'], (W, c, d0))
print(f'递减门控最优: W={best_dec[1][0]} c={best_dec[1][1]} d0={best_dec[1][2]} '
      f'N@20={best_dec[0]:.5f}')

print('\n=== 递增门控 β0·d/mean(d)（P0 暗示活跃层增益更大）===', flush=True)
best_inc = (-1, None)
d_mean = float(deg.mean())
for W in WS:
    H = heat_matrix(W)
    for c in (0.5, 1.0, 2.0):
        gate = (c * SCALE) * (deg / d_mean)
        m, _ = eval_mat(base + gate[:, None] * H, f'W={W} c={c}')
        results[f'inc_W{W}_c{c}'] = m
        if m['N@20'] > best_inc[0]:
            best_inc = (m['N@20'], (W, c))
print(f'递增门控最优: W={best_inc[1][0]} c={best_inc[1][1]} N@20={best_inc[0]:.5f}')

print('\n=== 汇总对比 ===', flush=True)
print(f'XSimGCL 基线      N@20={m_base["N@20"]:.5f} R@100={m_base["R@100"]:.5f}')
for tag, v in [('常数门控', best_const), ('递减门控', best_dec), ('递增门控', best_inc)]:
    print(f'{tag:10s}    N@20={v[0]:.5f}  '
          f'相对基线 {(v[0]/m_base["N@20"]-1)*100:+.1f}%')

(OUT / 'p1_calib.json').write_text(json.dumps(
    {'base': m_base, 'best_const': best_const[1:], 'best_dec': best_dec[1:],
     'best_inc': best_inc[1:], 'all': results}, indent=2, ensure_ascii=False))
print('\n-> results/diag/p1_calib.json')