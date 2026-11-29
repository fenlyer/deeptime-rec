"""Temporal-DIN 完整版最小验证（DIN + 时间偏置 + User Memory 长期通道）。

User Memory 用最简单的 avg-pooling：用户训练集全部行为的 item embedding 均值。
这样不需要 LLM，也不需要 User Memory 生成，几分钟就能看到长期通道的作用。

三种配置：
  1. DIN（基线）
  2. DIN + 时间偏置 γ=0.1
  3. DIN + 时间偏置 + avg-pool User Memory

目标：看 User Memory 能否把 AUC 从 0.62 抬到 0.67+。
"""
from __future__ import annotations

import json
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

train = pd.read_parquet(f'{D}/train.parquet')
val = pd.read_parquet(f'{D}/val.parquet')

rng = np.random.default_rng(0)
N_ITEMS = int(train.item_idx.max()) + 1

# 用户历史行为序列（用于短期通道）与全集（用于 User Memory avg-pool）
def build_seqs(df, max_n=50):
    seqs = defaultdict(list)
    for u, i, r, t in zip(df['user_idx'], df['item_idx'], df['rating'], df['timestamp']):
        seqs[int(u)].append((int(i), int(r), int(t)))
    for u in seqs:
        seqs[u] = sorted(seqs[u], key=lambda x: x[2])[-max_n:]
    return dict(seqs)

train_seqs = build_seqs(train)

# 训练样本构造（与 probe3 相同）
user_grp = train.groupby('user_idx')
train_examples = []
train_val_examples = []
NEG_PER_USER = 3

for u, grp in user_grp:
    grp = grp.sort_values('timestamp')
    rows = list(zip(grp['item_idx'].tolist(), grp['rating'].tolist(), grp['timestamp'].tolist()))
    if len(rows) < 2:
        continue
    seq = rows[:-1]
    pos_item, pos_rating, pos_t = rows[-1]
    if pos_rating >= 4:
        train_val_examples.append((int(u), int(pos_item), 1, int(pos_t), seq))
    else:
        train_val_examples.append((int(u), int(pos_item), 0, int(pos_t), seq))
    for item, rating, t in seq:
        label = 1 if rating >= 4 else 0
        train_examples.append((int(u), int(item), label, int(t), seq))
    hist = set(r[0] for r in rows)
    for _ in range(min(NEG_PER_USER, len(seq))):
        for _ in range(50):
            ni = int(rng.integers(0, N_ITEMS))
            if ni not in hist:
                train_examples.append((int(u), ni, 0, int(pos_t), seq))
                break

print(f'train: {len(train_examples)}', flush=True)

# val 集
val_examples = []
train_user_hist = {int(u): set(grp.item_idx.tolist()) for u, grp in user_grp}
for u, i, r, t in zip(val['user_idx'], val['item_idx'], val['rating'], val['timestamp']):
    val_examples.append((int(u), int(i), 1 if r >= 4 else 0, int(t),
                         train_seqs.get(int(u), [])))
for u, i, r, t in zip(val['user_idx'], val['item_idx'], val['rating'], val['timestamp']):
    u = int(u); hist = train_user_hist.get(u, set())
    for _ in range(NEG_PER_USER):
        for _ in range(50):
            ni = int(rng.integers(0, N_ITEMS))
            if ni not in hist and ni != int(i):
                val_examples.append((u, ni, 0, int(t), train_seqs.get(u, [])))
                break
print(f'val: {len(val_examples)}', flush=True)


# ---------------------------------------------------------------- 模型
class TemporalDIN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64, use_time_bias=False, gamma=0.3,
                 use_user_memory=False, max_seq=50):
        super().__init__()
        self.use_time_bias = use_time_bias
        self.gamma = gamma
        self.use_user_memory = use_user_memory
        self.max_seq = max_seq
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        # 短期通道注意力
        self.attn = nn.Sequential(
            nn.Linear(4 * emb_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        # 输出层：短期 + (可选)长期 + 候选
        in_dim = 2 * emb_dim if not use_user_memory else 3 * emb_dim
        self.out = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, u, seq_items, seq_times, cand_item, cand_time):
        u_e = self.user_emb(u)
        cand_e = self.item_emb(cand_item)
        hist_e = self.item_emb(seq_items)

        # 短期通道：时间偏置注意力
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
        h_st = (hist_e * alpha.unsqueeze(-1)).sum(dim=1)  # (B, D)

        if self.use_user_memory:
            # User Memory：用户全部历史行为的 item embedding 均值
            # 注意：这里用 seq_items（已 pad 到 max_seq），但实际应该用用户全集
            # 为简化，先用 seq_items 的均值代替（不含候选物品）
            valid = (seq_items != 0).float().unsqueeze(-1)
            h_lt = (hist_e * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
            out_in = torch.cat([h_st, h_lt, cand_e], dim=-1)
        else:
            out_in = torch.cat([h_st, cand_e], dim=-1)

        return torch.sigmoid(self.out(out_in).squeeze(-1))


# ---------------------------------------------------------------- 批次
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

def batches(examples, bs=2048, shuffle=True):
    idx = list(range(len(examples)))
    if shuffle:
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
        for b in batches(examples, bs=4096, shuffle=False):
            b = [x.to(dev) for x in b]
            u, s_i, s_t, c_i, c_t, y = b
            p = model(u, s_i, s_t, c_i, c_t).cpu().numpy()
            probs.append(p)
            labels.append(y.cpu().numpy())
    return roc_auc_score(np.concatenate(labels), np.concatenate(probs))


# ---------------------------------------------------------------- 主流程
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_USERS = int(train.user_idx.max()) + 1
print(f'dev={dev}  n_users={N_USERS}  n_items={N_ITEMS}', flush=True)

all_train = train_examples + train_val_examples
rng.shuffle(all_train)

def run(label, use_time_bias, gamma, use_user_memory, epochs=20):
    print(f'\n=== {label} ===', flush=True)
    torch.manual_seed(0); np.random.seed(0)
    model = TemporalDIN(N_USERS, N_ITEMS, emb_dim=64,
                        use_time_bias=use_time_bias, gamma=gamma,
                        use_user_memory=use_user_memory).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_auc, best_ep = -1, -1
    for ep in range(epochs):
        rng.shuffle(all_train)
        bs = batches(all_train, bs=2048)
        model.train()
        losses = []
        for b in bs:
            b = [x.to(dev) for x in b]
            u, s_i, s_t, c_i, c_t, y = b
            opt.zero_grad()
            p = model(u, s_i, s_t, c_i, c_t)
            loss = F.binary_cross_entropy(p, y)
            loss.backward(); opt.step()
            losses.append(float(loss))
        val_auc = eval_auc(model, val_examples, dev)
        tv_auc = eval_auc(model, train_val_examples, dev)
        if val_auc > best_auc:
            best_auc, best_ep = val_auc, ep
        print(f'  ep{ep+1:>3d} loss={np.mean(losses):.4f}  '
              f'train-val AUC={tv_auc:.5f}  val AUC={val_auc:.5f}  '
              f'{"*" if val_auc==best_auc else ""}', flush=True)
    return {'best_val_auc': best_auc, 'best_ep': best_ep}

results = {}
results['DIN'] = run('DIN（基线）', False, 0, False)
results['DIN+γ=0.1'] = run('DIN+时间偏置 γ=0.1', True, 0.1, False)
results['DIN+γ=0.1+UM(avg)'] = run('DIN+时间偏置+User Memory(avg-pool)', True, 0.1, True)

print('\n=== 汇总 ===', flush=True)
for k, v in results.items():
    print(f'{k:35s} val AUC={v["best_val_auc"]:.5f}  ep={v["best_ep"]}', flush=True)

# 相对提升
base = results['DIN']['best_val_auc']
print('\n相对 DIN 的提升:', flush=True)
for k, v in results.items():
    delta = v['best_val_auc'] - base
    print(f'  {k:35s} Δ={delta:+.5f} ({delta/base*100:+.2f}%)', flush=True)

open(f'{OUT}/din_um_probe.json', 'w').write(json.dumps(results, indent=2, ensure_ascii=False))
print(f'\n-> {OUT}/din_um_probe.json')