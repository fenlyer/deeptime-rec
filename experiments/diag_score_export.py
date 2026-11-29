"""诊断：为何导出的 SGL 分数与 trainer.evaluate 的结果不符。

最小复现：训练 SGL 到 ep20，然后
  1. trainer.evaluate(va) 得到 N@20（应约 0.0299）
  2. 手工遍历 va，用 full_sort_predict 导分数，按 processed user_idx 存
  3. 用两种假设（u / u-1）评估，看哪个复现 1
"""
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

cfgd = cm.build_cfg('SGL', 0, dict(cm.MODELS['sgl'][1]))
cfgd['epochs'] = 20
cf = Config(model='SGL', dataset='IS', config_dict=cfgd)
init_seed(cf['seed'], cf['reproducibility'])
ds = create_dataset(cf)
tr, va, te = data_preparation(cf, ds)
M = cf.model_class
model = M(cf, tr.dataset).to(cf['device'])
trainer = Trainer(cf, model)

for ep in range(20):
    model.train()
    for b in tr:
        b = b.to(cf['device'])
        trainer.optimizer.zero_grad()
        loss = model.calculate_loss(b)
        if isinstance(loss, tuple):
            loss = sum(loss)
        loss.backward()
        trainer.optimizer.step()
model.restore_user_e = None
model.restore_item_e = None
r = trainer.evaluate(va, load_best_model=False, show_progress=False)
print('trainer.evaluate:', {k: round(float(v), 5) for k, v in r.items()}, flush=True)

# ---- 导出（全物品列，含 PAD）
n_cols = int(ds.item_num)
model.eval()
scores = np.zeros((N_USERS, n_cols), dtype=np.float32)
uid_seen = []
with torch.no_grad():
    for batch in va:
        user_df, hist, _pu, _pi = batch
        sc = model.full_sort_predict(user_df.to(cf['device'])).view(-1, n_cols)
        users = user_df[ds.uid_field].tolist()
        uid_seen.extend(users)
        for rr, u in enumerate(users):
            scores[int(u) - 1] = sc[rr].cpu().numpy()   # 内部 id = token+1，减 1 回 processed

print('uid_seen[:5]', uid_seen[:5], 'min', min(uid_seen), 'max', max(uid_seen), flush=True)

# ---- 用 trainer 的口径（屏蔽 history_index）评估
train_df = pd.read_parquet(D / 'train.parquet', columns=['user_idx', 'item_idx'])
val_df = pd.read_parquet(D / 'val.parquet', columns=['user_idx', 'item_idx'])
val_t = (val_df.drop_duplicates('user_idx').set_index('user_idx')['item_idx']
         .astype(int).reindex(range(N_USERS)).to_numpy())
shield = {}
for u, i in zip(train_df.user_idx, train_df.item_idx):
    shield.setdefault(int(u), []).append(int(i))


def eval_with_offset(off, tag):
    ranks = []
    for u in range(N_USERS):
        row = scores[u + off] if u + off < N_USERS else scores[u]
        t = int(val_t[u]) + 1          # 内部列号 = item_idx + 1
        s = row.copy()
        sh = shield.get(u)
        if sh:
            s[np.asarray(sh, dtype=np.int64) + 1] = -np.inf
        st = s[t]
        ranks.append(1 + int((s > st).sum()) + int((s == st).sum()) - 1)
    rk = np.asarray(ranks, float)
    print(f'{tag:12s} R@10={(rk<=10).mean():.5f} R@20={(rk<=20).mean():.5f} '
          f'R@100={(rk<=100).mean():.5f} 中位={np.median(rk):.0f}', flush=True)


print('\n=== 两种行假设 ===')
eval_with_offset(0, 'row=user')
eval_with_offset(-1, 'row=user-1')

# ---- 用 trainer 的 history_index 直接核对第一个 batch
print('\n=== 第一个 batch 的 history_index 检查 ===')
batch = next(iter(va))
user_df, hist, _pu, _pi = batch
print('user_df cols', list(user_df.interaction.keys()))
print('hist type', type(hist), 'len', len(hist))
print('hist[0] %d cols' % len(hist[0]))
empty = sum(1 for h in hist[0] if len(h) == 0)
print('第一个 batch 中 history 为空的用户数:', empty, '/', len(hist[0]))