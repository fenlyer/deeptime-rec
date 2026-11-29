"""DIN vs DIN+时间偏置 的最小化验证（修正版）。

训练样本：每个用户的训练集历史行为中，按 item 抽样正负样本构造 (u, i, label)
评估样本：val.parquet 的 (u, i, rating) 视为正（留一法），并抽样同数量负样本

正样本定义：评分 ≥ 4；负样本：评分 ≤ 3。

注意：训练/评估的输入序列都用 train.parquet（不能含 val 数据）。
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = '/root/autodl-tmp/deeptime-rec'
sys.path.insert(0, REPO)
D = f'{REPO}/data/processed/IS'
OUT = f'{REPO}/results/ch4_rank/din_probe'
os.makedirs(OUT, exist_ok=True)

train = pd.read_parquet(f'{D}/train.parquet')
val = pd.read_parquet(f'{D}/val.parquet')


def build_seqs(df, max_n=50):
    seqs = defaultdict(list)
    for u, i, r, t in zip(df['user_idx'], df['item_idx'], df['rating'], df['timestamp']):
        seqs[int(u)].append((int(i), int(r), int(t)))
    for u in seqs:
        seqs[u] = sorted(seqs[u], key=lambda x: x[2])[-max_n:]
    return dict(seqs)


# 用训练集构造训练样本（leave-one-out in-training）
# 对每个用户：最后 1 条交互留作验证（训练集内），前面的作为序列
rng = np.random.default_rng(0)
train_examples = []
train_val_examples = []    # 训练期验证
n_users = train.user_idx.nunique()
user_grp = train.groupby('user_idx')
n_items = int(train.item_idx.max()) + 1
NEG_PER_USER = 3           # 每个用户抽 3 个负样本

for u, grp in user_grp:
    grp = grp.sort_values('timestamp')
    rows = list(zip(grp['item_idx'].tolist(), grp['rating'].tolist(), grp['timestamp'].tolist()))
    if len(rows) < 2:
        continue
    # 序列 = 前 N-1 条，最后 1 条做训练期验证
    seq = rows[:-1]
    pos_item, pos_rating, pos_t = rows[-1]
    if pos_rating >= 4:
        train_val_examples.append((int(u), int(pos_item), 1, int(pos_t), seq))
    else:
        train_val_examples.append((int(u), int(pos_item), 0, int(pos_t), seq))
    # 训练样本：序列内的每条行为作为正样本
    for item, rating, t in seq:
        label = 1 if rating >= 4 else 0
        train_examples.append((int(u), int(item), label, int(t), seq))
    # 抽负样本：随机 item，且不在该用户历史里
    hist = set(r[0] for r in rows)
    for _ in range(min(NEG_PER_USER, len(seq))):
        for _ in range(50):     # 重试
            ni = int(rng.integers(0, n_items))
            if ni not in hist:
                train_examples.append((int(u), ni, 0, int(pos_t), seq))
                break

print(f'train examples: {len(train_examples)}  (pos {sum(1 for e in train_examples if e[2]==1)}, '
      f'neg {sum(1 for e in train_examples if e[2]==0)})', flush=True)
print(f'train-val examples: {len(train_val_examples)}', flush=True)

# val 集：留一法正样本 + 同数量随机负样本
train_seqs_lookup = build_seqs(train)
val_examples = []
for u, i, r, t in zip(val['user_idx'], val['item_idx'], val['rating'], val['timestamp']):
    val_examples.append((int(u), int(i), 1 if r >= 4 else 0, int(t),
                         train_seqs_lookup.get(int(u), [])))
# 为 val 负样本：每个用户抽 NEG_PER_USER 个不在其 train 历史里的 item
train_user_hist = {int(u): set(grp.item_idx.tolist()) for u, grp in user_grp}
for u, i, _, t in zip(val['user_idx'], val['item_idx'], val['rating'], val['timestamp']):
    u = int(u); hist = train_user_hist.get(u, set())
    for _ in range(NEG_PER_USER):
        for _ in range(50):
            ni = int(rng.integers(0, n_items))
            if ni not in hist and ni != int(i):
                val_examples.append((u, ni, 0, int(t),
                                      train_seqs_lookup.get(u, [])))
                break
print(f'val examples: {len(val_examples)}  (pos {sum(1 for e in val_examples if e[2]==1)}, '
      f'neg {sum(1 for e in val_examples if e[2]==0)})', flush=True)


# ---------------------------------------------------------------- 模型
class DIN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64, use_time_bias=False, gamma=0.3,
                 max_seq=50):
        super().__init__()
        self.use_time_bias = use_time_bias
        self.gamma = gamma
        self.max_seq = max_seq
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.attn = nn.Sequential(
            nn.Linear(4 * emb_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.out = nn.Sequential(
            nn.Linear(2 * emb_dim, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, u, seq_items, seq_times, cand_item, cand_time):
        u_e = self.user_emb(u)
        cand_e = self.item_emb(cand_item)
        hist_e = self.item_emb(seq_items)
        diff = hist_e - cand_e.unsqueeze(1)
        prod = hist_e * cand_e.unsqueeze(1)
        attn_in = torch.cat([hist_e, cand_e.unsqueeze(1).expand_as(hist_e), diff, prod], dim=-1)
        a = self.attn(attn_in).squeeze(-1)
        if self.use_time_bias:
            delta = (cand_time.unsqueeze(1) - seq_times).float() / 86400.0
            delta = delta.clamp(min=0)
            a = a - self.gamma * delta
        mask = (seq_items != 0).float()
        a = a.masked_fill(mask == 0, -1e9)
        alpha = torch.softmax(a, dim=-1) * mask
        hist_sum = (hist_e * alpha.unsqueeze(-1)).sum(dim=1)
        out = torch.cat([hist_sum, cand_e], dim=-1)
        return torch.sigmoid(self.out(out).squeeze(-1))


# ---------------------------------------------------------------- 批次构造
def pad(seqs_list, users, max_n=50):
    B = len(users)
    items = np.zeros((B, max_n), dtype=np.int64)
    times = np.zeros((B, max_n), dtype=np.int64)
    for b, u in enumerate(users):
        s = seqs_list[b][-max_n:]
        L = len(s)
        if L == 0:
            continue
        items[b, -L:] = [x[0] for x in s]
        times[b, -L:] = [x[2] for x in s]
    return items, times


def batches(examples, bs=1024):
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    out = []
    for s in range(0, len(idx), bs):
        sub = [examples[i] for i in idx[s:s + bs]]
        users = [e[0] for e in sub]
        cand_items = [e[1] for e in sub]
        labels = [e[2] for e in sub]
        cand_times = [e[3] for e in sub]
        seqs = [e[4] for e in sub]
        si, st = pad(seqs, users)
        out.append((
            torch.tensor(users, dtype=torch.long),
            torch.tensor(si, dtype=torch.long),
            torch.tensor(st, dtype=torch.long),
            torch.tensor(cand_items, dtype=torch.long),
            torch.tensor(cand_times, dtype=torch.long),
            torch.tensor(labels, dtype=torch.float32),
        ))
    return out


def eval_auc(model, examples, dev):
    from sklearn.metrics import roc_auc_score
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for s in range(0, len(examples), 2048):
            sub = examples[s:s + 2048]
            users = [e[0] for e in sub]
            cand_items = [e[1] for e in sub]
            cand_times = [e[3] for e in sub]
            seqs = [e[4] for e in sub]
            si, st = pad(seqs, users)
            u = torch.tensor(users, dtype=torch.long, device=dev)
            s_i = torch.tensor(si, dtype=torch.long, device=dev)
            s_t = torch.tensor(st, dtype=torch.long, device=dev)
            c_i = torch.tensor(cand_items, dtype=torch.long, device=dev)
            c_t = torch.tensor(cand_times, dtype=torch.long, device=dev)
            p = model(u, s_i, s_t, c_i, c_t).cpu().numpy()
            probs.append(p)
            labels.append([e[2] for e in sub])
    return roc_auc_score(np.concatenate(labels), np.concatenate(probs))


# ---------------------------------------------------------------- 主流程
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_USERS = int(train.user_idx.max()) + 1
N_ITEMS = int(train.item_idx.max()) + 1
print(f'dev={dev}  n_users={N_USERS}  n_items={N_ITEMS}', flush=True)

# 把 train-val（训练期留一）也加到训练集的序列构造里
# 注意：train-val 的序列是 seq（不含最后 1 条），标签是最后 1 条的 rating
# 把它当作额外的训练样本，和 train_examples 一起训练
all_train_examples = train_examples + train_val_examples
rng.shuffle(all_train_examples)
print(f'total train: {len(all_train_examples)}', flush=True)

def run(label, use_time_bias, gamma, epochs=20):
    print(f'\n=== {label} ===', flush=True)
    torch.manual_seed(0)
    np.random.seed(0)
    model = DIN(N_USERS, N_ITEMS, emb_dim=64,
                use_time_bias=use_time_bias, gamma=gamma).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_auc, best_ep = -1, -1
    for ep in range(epochs):
        rng.shuffle(all_train_examples)
        bs = batches(all_train_examples, bs=2048)
        model.train()
        losses = []
        for b in bs:
            b = [x.to(dev) for x in b]
            u, s_i, s_t, c_i, c_t, y = b
            opt.zero_grad()
            p = model(u, s_i, s_t, c_i, c_t)
            loss = F.binary_cross_entropy(p, y)
            loss.backward()
            opt.step()
            losses.append(float(loss))
        val_auc = eval_auc(model, val_examples, dev)
        tv_auc = eval_auc(model, train_val_examples, dev)
        if val_auc > best_auc:
            best_auc, best_ep = val_auc, ep
        print(f'  ep{ep + 1:>3d} loss={np.mean(losses):.4f} '
              f'train-val AUC={tv_auc:.5f} val AUC={val_auc:.5f} '
              f'{"*" if val_auc == best_auc else ""}', flush=True)
    return {'best_val_auc': best_auc, 'best_ep': best_ep}


results = {}
results['DIN'] = run('DIN', False, 0)
results['DIN+γ=0.031'] = run('DIN+γ=0.031/天（γ₀）', True, 0.0313)
results['DIN+γ=0.1'] = run('DIN+γ=0.1/天', True, 0.1)
results['DIN+γ=0.3'] = run('DIN+γ=0.3/天（论文现稿）', True, 0.3)

print('\n=== 汇总 ===', flush=True)
for k, v in results.items():
    print(f'{k:25s} val AUC={v["best_val_auc"]:.5f}  ep={v["best_ep"]}', flush=True)

open(f'{OUT}/din_probe.json', 'w').write(json.dumps(results, indent=2, ensure_ascii=False))
print(f'-> {OUT}/din_probe.json')