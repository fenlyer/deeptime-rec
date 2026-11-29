"""最小验证：用 trainer 的 positive_i 核对分数矩阵的列对齐。

不训练，直接构造：随机初始化模型，比较
  - full_sort_predict 输出中 positive_i 位置的分数排名
  - trainer.evaluate 得到的指标
两者必须一致，否则说明导出代码错了。
"""
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path('/root/autodl-tmp/deeptime-rec')
sys.path.insert(0, str(REPO))
sys.path.insert(0, '/root/autodl-tmp/RecBole-GNN')

import experiments.compare_models as cm
from recbole.config import Config
from recbole.trainer import Trainer
from recbole.utils import init_seed
from recbole_gnn.utils import create_dataset, data_preparation

cfgd = cm.build_cfg('LightGCN', 0, {})
cfgd['epochs'] = 1
cf = Config(model='LightGCN', dataset='IS', config_dict=cfgd)
init_seed(cf['seed'], cf['reproducibility'])
ds = create_dataset(cf)
tr, va, te = data_preparation(cf, ds)
model = cf.model_class(cf, tr.dataset).to(cf['device'])
trainer = Trainer(cf, model)
model.eval()

n_cols = int(ds.item_num)
print('item_num', n_cols, 'n_items(ctx)', model.n_items)

batch = next(iter(va))
user_df, hist, pos_u, pos_i = batch
print('user_df user ids:', user_df[ds.uid_field].tolist()[:5])
print('pos_u[:5]:', pos_u.tolist()[:5])
print('pos_i[:5]:', pos_i.tolist()[:5])

sc = model.full_sort_predict(user_df.to(cf['device'])).view(-1, n_cols).detach().cpu().numpy()
print('score shape', sc.shape)

# 用官方 history_index 屏蔽后，看每个正样本的排名
print('\n用 hist[0]（每列一个用户的屏蔽张量）计算正样本排名：')
hist_mat = hist[0]           # (n_items, n_users)，True 表示要屏蔽
print('hist_mat shape', tuple(hist_mat.shape), 'dtype', hist_mat.dtype)
for r in range(5):
    s = sc[r].copy()
    masked = hist_mat[:, r].bool().numpy()
    s[masked] = -np.inf
    t = int(pos_i[r])
    rank = 1 + int((s > s[t]).sum()) + int((s == s[t]).sum()) - 1
    print(f'  user={user_df[ds.uid_field][r].item()} pos_item={t} rank={rank} ({masked.sum()} masked)')