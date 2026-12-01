"""复核 DIN+时间偏置 γ 的 +1% AUC 信号：5 seed + 测试集 + 逐用户配对检验

复核对象
--------
原始信号来自 experiments/din_time_bias_probe.py（seed=0，仅验证集）：
  DIN           val AUC = 0.620
  DIN+γ=0.1     val AUC = 0.626  (+0.9%)

复核方法（与第三章 review_signals_v4.py 同一套）
--------
- 5 seed (0-4) 独立训练 DIN 与 DIN+γ
- 每个 seed 在验证集 + 测试集都评估 AUC
- γ 选值：用验证集早停选 best epoch，不在测试集重挑
- 逐用户配对检验：对每个 user，分别算 DIN 和 DIN+γ 的 AUC，
  然后做 Wilcoxon signed-rank test 看差值是否显著
- 同时报全局 AUC（所有样本拼一起算）和逐用户 AUC 均值

输出
----
results/ch4_rank/din_review/{summary.json, per_user_auc_seed{0..4}.parquet}
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

D = REPO / "data" / "processed" / "IS"
OUT = REPO / "results" / "ch4_rank" / "din_review"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ 数据
print("Loading data...", flush=True)
train = pd.read_parquet(D / "train.parquet")
val   = pd.read_parquet(D / "val.parquet")
test  = pd.read_parquet(D / "test.parquet")

N_USERS = int(train.user_idx.max()) + 1
N_ITEMS = int(train.item_idx.max()) + 1
print(f"n_users={N_USERS}  n_items={N_ITEMS}", flush=True)

# ------------------------------------------------------------------ 序列构造
def build_seqs(df, max_n=50):
    seqs = defaultdict(list)
    for u, i, r, t in zip(df['user_idx'], df['item_idx'], df['rating'], df['timestamp']):
        seqs[int(u)].append((int(i), int(r), int(t)))
    for u in seqs:
        seqs[u] = sorted(seqs[u], key=lambda x: x[2])[-max_n:]
    return dict(seqs)


# ------------------------------------------------------------------ 样本构造
def build_examples(split_df, train_seqs, train_user_hists, neg_per_user=3, seed=0):
    """构造评估样本：正样本 = split 中的每条交互；负样本 = 随机 item 不在用户历史中"""
    rng = np.random.default_rng(seed)
    examples = []
    user_grp = split_df.groupby('user_idx')
    for u, i, r, t in zip(split_df['user_idx'], split_df['item_idx'],
                          split_df['rating'], split_df['timestamp']):
        u, i, r, t = int(u), int(i), int(r), int(t)
        label = 1 if r >= 4 else 0
        seq = train_seqs.get(u, [])
        examples.append((u, i, label, t, seq))
        # 抽负样本
        hist = train_user_hists.get(u, set())
        for _ in range(neg_per_user):
            for _ in range(50):
                ni = int(rng.integers(0, N_ITEMS))
                if ni not in hist and ni != i:
                    examples.append((u, ni, 0, t, seq))
                    break
    return examples


def build_train_examples(train_df, neg_per_user=3, seed=0):
    """构造训练样本：序列内每条行为作为正样本 + 随机负样本；最后一条留作 train-val"""
    rng = np.random.default_rng(seed)
    train_examples = []
    train_val_examples = []
    user_grp = train_df.groupby('user_idx')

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
        for _ in range(min(neg_per_user, len(seq))):
            for _ in range(50):
                ni = int(rng.integers(0, N_ITEMS))
                if ni not in hist:
                    train_examples.append((int(u), ni, 0, int(pos_t), seq))
                    break
    return train_examples, train_val_examples


# ------------------------------------------------------------------ 模型（与 din_time_bias_probe.py 完全一致）
class DIN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64, use_time_bias=False, gamma=0.1,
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


# ------------------------------------------------------------------ 批次工具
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


def batches(examples, bs=2048, shuffle=True, rng=None):
    idx = list(range(len(examples)))
    if shuffle and rng is not None:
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


# ------------------------------------------------------------------ 评估
def eval_auc_global(model, examples, dev):
    """全局 AUC：所有样本拼一起算"""
    from sklearn.metrics import roc_auc_score
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for s in range(0, len(examples), 4096):
            sub = examples[s:s + 4096]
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


def eval_auc_per_user(model, examples, dev):
    """逐用户 AUC：返回 {user: auc}，只算有正有负的用户"""
    from sklearn.metrics import roc_auc_score
    model.eval()
    # 先收集所有预测
    user_preds = defaultdict(lambda: {'probs': [], 'labels': []})
    with torch.no_grad():
        for s in range(0, len(examples), 4096):
            sub = examples[s:s + 4096]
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
            for uid, prob, label in zip(users, p, [e[2] for e in sub]):
                user_preds[uid]['probs'].append(prob)
                user_preds[uid]['labels'].append(label)
    # 算每个用户的 AUC
    user_auc = {}
    for uid, data in user_preds.items():
        if sum(data['labels']) > 0 and sum(data['labels']) < len(data['labels']):
            user_auc[uid] = roc_auc_score(data['labels'], data['probs'])
    return user_auc


# ------------------------------------------------------------------ 训练
def train_one_model(use_time_bias, gamma, seed, epochs=30, dev='cuda'):
    """训练一个模型，返回 (model, best_epoch, best_val_auc)"""
    print(f"\n--- seed={seed} {'DIN+γ='+str(gamma) if use_time_bias else 'DIN'} ---", flush=True)

    # 固定随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # 构造训练样本
    train_seqs = build_seqs(train)
    train_user_hists = {int(u): set(grp.item_idx.tolist())
                        for u, grp in train.groupby('user_idx')}
    train_examples, train_val_examples = build_train_examples(train, neg_per_user=3, seed=seed)
    all_train = train_examples + train_val_examples
    print(f"  train examples: {len(all_train)}", flush=True)

    # 构造评估样本（val 和 test 用相同负样本 seed，保证配对）
    val_examples = build_examples(val, train_seqs, train_user_hists, neg_per_user=3, seed=42)
    test_examples = build_examples(test, train_seqs, train_user_hists, neg_per_user=3, seed=42)
    print(f"  val examples: {len(val_examples)}  test examples: {len(test_examples)}", flush=True)

    # 初始化模型
    model = DIN(N_USERS, N_ITEMS, emb_dim=64,
                use_time_bias=use_time_bias, gamma=gamma).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 训练 + 验证集早停
    best_val_auc, best_ep = -1, -1
    best_state = None
    t0 = time.time()

    for ep in range(epochs):
        rng.shuffle(all_train)
        bs = batches(all_train, bs=2048, shuffle=False)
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

        val_auc = eval_auc_global(model, val_examples, dev)
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  ep{ep+1:>3d} loss={np.mean(losses):.4f} val AUC={val_auc:.5f} "
                  f"{'*' if val_auc == best_val_auc else ''}", flush=True)

        # 早停：连续 10 epoch 无提升
        if ep - best_ep >= 10:
            print(f"  early stop at ep{ep+1}", flush=True)
            break

    elapsed = time.time() - t0
    print(f"  best val AUC={best_val_auc:.5f} at ep={best_ep+1}  ({elapsed:.0f}s)", flush=True)

    # 恢复最佳 epoch
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    return model, best_ep + 1, best_val_auc, val_examples, test_examples


# ------------------------------------------------------------------ 主流程
def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"dev={dev}", flush=True)

    # γ 的选择：用验证集早停（与原始 probe 一致），不在测试集重挑
    # 原始 probe 显示 γ=0.1 最优（val AUC 0.626 vs DIN 0.620）
    GAMMA = 0.1
    SEEDS = [0, 1, 2, 3, 4]
    EPOCHS = 30

    results = {
        'gamma': GAMMA,
        'seeds': {},
    }

    # 逐用户 AUC 收集（用于配对检验）
    val_user_aucs = {'DIN': [], 'DIN+γ': []}
    test_user_aucs = {'DIN': [], 'DIN+γ': []}

    for seed in SEEDS:
        print(f"\n{'='*60}", flush=True)
        print(f"SEED {seed}", flush=True)
        print(f"{'='*60}", flush=True)

        # 训练 DIN（基线）
        model_din, ep_din, val_auc_din, val_ex, test_ex = \
            train_one_model(use_time_bias=False, gamma=0, seed=seed, epochs=EPOCHS, dev=dev)

        # 训练 DIN+γ
        model_ti, ep_ti, val_auc_ti, _, _ = \
            train_one_model(use_time_bias=True, gamma=GAMMA, seed=seed, epochs=EPOCHS, dev=dev)

        # 在验证集上算逐用户 AUC
        print(f"  Computing per-user AUC on val...", flush=True)
        din_val_user = eval_auc_per_user(model_din, val_ex, dev)
        ti_val_user = eval_auc_per_user(model_ti, val_ex, dev)

        # 在测试集上算逐用户 AUC
        print(f"  Computing per-user AUC on test...", flush=True)
        din_test_user = eval_auc_per_user(model_din, test_ex, dev)
        ti_test_user = eval_auc_per_user(model_ti, test_ex, dev)

        # 全局 AUC
        din_val_global = eval_auc_global(model_din, val_ex, dev)
        ti_val_global = eval_auc_global(model_ti, val_ex, dev)
        din_test_global = eval_auc_global(model_din, test_ex, dev)
        ti_test_global = eval_auc_global(model_ti, test_ex, dev)

        # 收集逐用户 AUC（只取两个模型都有值的用户）
        common_val_users = set(din_val_user.keys()) & set(ti_val_user.keys())
        common_test_users = set(din_test_user.keys()) & set(ti_test_user.keys())

        val_user_aucs['DIN'].append({u: din_val_user[u] for u in common_val_users})
        val_user_aucs['DIN+γ'].append({u: ti_val_user[u] for u in common_val_users})
        test_user_aucs['DIN'].append({u: din_test_user[u] for u in common_test_users})
        test_user_aucs['DIN+γ'].append({u: ti_test_user[u] for u in common_test_users})

        results['seeds'][seed] = {
            'ep_din': ep_din,
            'ep_ti': ep_ti,
            'val_auc_din': din_val_global,
            'val_auc_ti': ti_val_global,
            'val_delta': ti_val_global - din_val_global,
            'val_delta_pct': (ti_val_global - din_val_global) / din_val_global * 100,
            'test_auc_din': din_test_global,
            'test_auc_ti': ti_test_global,
            'test_delta': ti_test_global - din_test_global,
            'test_delta_pct': (ti_test_global - din_test_global) / din_test_global * 100,
            'n_val_users': len(common_val_users),
            'n_test_users': len(common_test_users),
        }

        print(f"\n  Seed {seed} summary:", flush=True)
        print(f"    DIN       ep={ep_din:>2d}  val={din_val_global:.5f}  test={din_test_global:.5f}", flush=True)
        print(f"    DIN+γ     ep={ep_ti:>2d}  val={ti_val_global:.5f}  test={ti_test_global:.5f}", flush=True)
        print(f"    Δ val = {ti_val_global - din_val_global:+.5f} ({(ti_val_global - din_val_global) / din_val_global * 100:+.2f}%)", flush=True)
        print(f"    Δ test = {ti_test_global - din_test_global:+.5f} ({(ti_test_global - din_test_global) / din_test_global * 100:+.2f}%)", flush=True)

    # ------------------------------------------------------------------ 汇总统计
    print(f"\n{'='*60}", flush=True)
    print("AGGREGATE STATISTICS", flush=True)
    print(f"{'='*60}", flush=True)

    # 5 seed 均值
    val_deltas = [results['seeds'][s]['val_delta'] for s in SEEDS]
    val_deltas_pct = [results['seeds'][s]['val_delta_pct'] for s in SEEDS]
    test_deltas = [results['seeds'][s]['test_delta'] for s in SEEDS]
    test_deltas_pct = [results['seeds'][s]['test_delta_pct'] for s in SEEDS]

    print(f"\nVal set (5 seeds):", flush=True)
    print(f"  DIN AUC:       {np.mean([results['seeds'][s]['val_auc_din'] for s in SEEDS]):.5f} ± {np.std([results['seeds'][s]['val_auc_din'] for s in SEEDS]):.5f}", flush=True)
    print(f"  DIN+γ AUC:     {np.mean([results['seeds'][s]['val_auc_ti'] for s in SEEDS]):.5f} ± {np.std([results['seeds'][s]['val_auc_ti'] for s in SEEDS]):.5f}", flush=True)
    print(f"  Δ absolute:    {np.mean(val_deltas):+.5f} ± {np.std(val_deltas):.5f}", flush=True)
    print(f"  Δ relative:    {np.mean(val_deltas_pct):+.2f}% ± {np.std(val_deltas_pct):.2f}%", flush=True)

    print(f"\nTest set (5 seeds):", flush=True)
    print(f"  DIN AUC:       {np.mean([results['seeds'][s]['test_auc_din'] for s in SEEDS]):.5f} ± {np.std([results['seeds'][s]['test_auc_din'] for s in SEEDS]):.5f}", flush=True)
    print(f"  DIN+γ AUC:     {np.mean([results['seeds'][s]['test_auc_ti'] for s in SEEDS]):.5f} ± {np.std([results['seeds'][s]['test_auc_ti'] for s in SEEDS]):.5f}", flush=True)
    print(f"  Δ absolute:    {np.mean(test_deltas):+.5f} ± {np.std(test_deltas):.5f}", flush=True)
    print(f"  Δ relative:    {np.mean(test_deltas_pct):+.2f}% ± {np.std(test_deltas_pct):.2f}%", flush=True)

    # 5 seed 全部为正？
    print(f"\n  Val:  {sum(1 for d in val_deltas if d > 0)}/5 seeds positive", flush=True)
    print(f"  Test: {sum(1 for d in test_deltas if d > 0)}/5 seeds positive", flush=True)

    # ------------------------------------------------------------------ 配对检验
    print(f"\n{'='*60}", flush=True)
    print("PAIRED TESTS (per-user AUC)", flush=True)
    print(f"{'='*60}", flush=True)

    # 在 5 seed 的逐用户 AUC 上做配对检验
    # 方法 1：对每个 seed，算该 seed 内所有共同用户的 ΔAUC，然后跨 seed 做符号检验
    # 方法 2：把所有 seed 的用户合在一起做 Wilcoxon signed-rank test

    # 方法 2（更直观）：合并所有 seed 的逐用户差值
    val_diffs_all = []
    test_diffs_all = []
    for seed in SEEDS:
        for u in val_user_aucs['DIN'][seed]:
            val_diffs_all.append(val_user_aucs['DIN+γ'][seed][u] - val_user_aucs['DIN'][seed][u])
        for u in test_user_aucs['DIN'][seed]:
            test_diffs_all.append(test_user_aucs['DIN+γ'][seed][u] - test_user_aucs['DIN'][seed][u])

    val_diffs_all = np.array(val_diffs_all)
    test_diffs_all = np.array(test_diffs_all)

    # Wilcoxon signed-rank test（双侧）
    val_stat, val_p = stats.wilcoxon(val_diffs_all, alternative='two-sided')
    test_stat, test_p = stats.wilcoxon(test_diffs_all, alternative='two-sided')

    print(f"\nVal set paired Wilcoxon (n={len(val_diffs_all)} user-model pairs):", flush=True)
    print(f"  mean ΔAUC = {val_diffs_all.mean():+.6f}", flush=True)
    print(f"  median ΔAUC = {np.median(val_diffs_all):+.6f}", flush=True)
    print(f"  W={val_stat:.0f}  p={val_p:.4e}", flush=True)
    print(f"  {'*** significant' if val_p < 0.001 else '** significant' if val_p < 0.01 else '* significant' if val_p < 0.05 else 'NOT significant'} at α=0.05", flush=True)

    print(f"\nTest set paired Wilcoxon (n={len(test_diffs_all)} user-model pairs):", flush=True)
    print(f"  mean ΔAUC = {test_diffs_all.mean():+.6f}", flush=True)
    print(f"  median ΔAUC = {np.median(test_diffs_all):+.6f}", flush=True)
    print(f"  W={test_stat:.0f}  p={test_p:.4e}", flush=True)
    print(f"  {'*** significant' if test_p < 0.001 else '** significant' if test_p < 0.01 else '* significant' if test_p < 0.05 else 'NOT significant'} at α=0.05", flush=True)

    # 方法 1：跨 seed 的 seed-level 配对检验（n=5，power 低，仅供参考）
    val_seed_diffs = [results['seeds'][s]['val_delta'] for s in SEEDS]
    test_seed_diffs = [results['seeds'][s]['test_delta'] for s in SEEDS]

    if len(set(np.sign(val_seed_diffs))) > 1:  # 有正有负才能做
        val_seed_stat, val_seed_p = stats.wilcoxon(val_seed_diffs, alternative='two-sided')
    else:  # 全正或全负
        val_seed_stat, val_seed_p = None, None
        # 用符号检验
        val_seed_p_sign = stats.binom_test(sum(1 for d in val_seed_diffs if d > 0), 5, 0.5, alternative='two-sided')

    if len(set(np.sign(test_seed_diffs))) > 1:
        test_seed_stat, test_seed_p = stats.wilcoxon(test_seed_diffs, alternative='two-sided')
    else:
        test_seed_stat, test_seed_p = None, None
        test_seed_p_sign = stats.binom_test(sum(1 for d in test_seed_diffs if d > 0), 5, 0.5, alternative='two-sided')

    print(f"\nSeed-level (n=5):", flush=True)
    print(f"  Val:  deltas = {['%.5f' % d for d in val_seed_diffs]}", flush=True)
    print(f"  Test: deltas = {['%.5f' % d for d in test_seed_diffs]}", flush=True)

    # ------------------------------------------------------------------ 保存到 JSON
    results['aggregate'] = {
        'val_mean_delta': float(np.mean(val_deltas)),
        'val_std_delta': float(np.std(val_deltas)),
        'val_mean_delta_pct': float(np.mean(val_deltas_pct)),
        'val_std_delta_pct': float(np.std(val_deltas_pct)),
        'val_n_positive': int(sum(1 for d in val_deltas if d > 0)),
        'test_mean_delta': float(np.mean(test_deltas)),
        'test_std_delta': float(np.std(test_deltas)),
        'test_mean_delta_pct': float(np.mean(test_deltas_pct)),
        'test_std_delta_pct': float(np.std(test_deltas_pct)),
        'test_n_positive': int(sum(1 for d in test_deltas if d > 0)),
    }

    results['paired_tests'] = {
        'val_user_wilcoxon': {
            'n': int(len(val_diffs_all)),
            'mean_diff': float(val_diffs_all.mean()),
            'median_diff': float(np.median(val_diffs_all)),
            'p_value': float(val_p),
        },
        'test_user_wilcoxon': {
            'n': int(len(test_diffs_all)),
            'mean_diff': float(test_diffs_all.mean()),
            'median_diff': float(np.median(test_diffs_all)),
            'p_value': float(test_p),
        },
    }

    out_path = OUT / "summary.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n-> {out_path}", flush=True)

    # ------------------------------------------------------------------ 结论
    print(f"\n{'='*60}", flush=True)
    print("CONCLUSION", flush=True)
    print(f"{'='*60}", flush=True)

    test_mean_pct = np.mean(test_deltas_pct)
    test_n_pos = sum(1 for d in test_deltas if d > 0)

    if test_mean_pct > 0 and test_n_pos >= 4 and test_p < 0.05:
        verdict = "SIGNAL CONFIRMED"
        detail = (f"DIN+γ 在测试集上 AUC 提升 {test_mean_pct:.2f}%，"
                  f"{test_n_pos}/5 seed 为正，逐用户配对检验 p={test_p:.4f}")
    elif test_mean_pct > 0 and test_n_pos >= 3:
        verdict = "SIGNAL WEAK"
        detail = (f"DIN+γ 在测试集上 AUC 提升 {test_mean_pct:.2f}%，"
                  f"但仅 {test_n_pos}/5 seed 为正或配对检验不显著 p={test_p:.4f}")
    else:
        verdict = "SIGNAL NOT CONFIRMED"
        detail = (f"DIN+γ 在测试集上 AUC 变化 {test_mean_pct:+.2f}%，"
                  f"{test_n_pos}/5 seed 为正，配对检验 p={test_p:.4f}")

    print(f"\nVerdict: {verdict}", flush=True)
    print(f"Detail:  {detail}", flush=True)
    print(f"\n参考：第三章复核结果", flush=True)
    print(f"  融合信号：验证集 +13.4% → 测试集 +6.99%（缩水约一半）", flush=True)
    print(f"  热度信号：验证集 +16.7% → 测试集 +3.00%（缩水约五分之四）", flush=True)


if __name__ == '__main__':
    main()
