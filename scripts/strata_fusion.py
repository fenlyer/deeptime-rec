"""分层评估：RecDCL / ItemKNN / HMRC(RRF) 按用户活跃度的 NDCG@20 对比。

对应论文表 3-13。

数据来源：
  - RecDCL / HMRC(RRF)：results/ch3_recall/ablation_v2/seed{0-4}/per_user__recdcl__*.parquet
  - ItemKNN：本地复算（与 experiments/run_anchors.py 同口径）

口径：
  - 分层依据：训练集交互数（不含验证/测试）
  - 层边界：0-4 / 5-9 / 10-29 / >=30（与 eval/strata.py 一致）
  - ItemKNN 使用 Rfull = R_train + R_val 构建相似度，屏蔽 train ∪ val

输出：results/strata/fusion_recdcl_itemknn_rrf.json

用法：
  python scripts/strata_fusion.py
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / 'data' / 'processed' / 'IS'
OUT = REPO / 'results' / 'strata' / 'fusion_recdcl_itemknn_rrf.json'
ABLATION = REPO / 'results' / 'ch3_recall' / 'ablation_v2'
N_USERS, N_ITEMS = 50985, 25848

LAYERS = [
    ("0-4",   0,  4,  "超冷启动"),
    ("5-9",   5,  9,  "冷启动"),
    ("10-29", 10, 29, "普通"),
    (">=30",  30, None, "重度"),
]


def assign_layer(n: int) -> str:
    for name, lo, hi, _ in LAYERS:
        if n >= lo and (hi is None or n <= hi):
            return name
    raise ValueError(f"交互数 {n} 不在任何层内")


def compute_ndcg20_from_parquet(per_user_dir: Path, prefix: str, seeds: range) -> dict:
    """Compute stratified NDCG@20 from per-user parquet files across seeds."""
    strata_ndcg = {name: [] for name, _, _, _ in LAYERS}
    strata_ndcg['all'] = []

    train = pd.read_parquet(DATA / 'train.parquet', columns=['user_idx'])
    user_counts = train.groupby('user_idx').size()
    user_layer = np.array([assign_layer(user_counts.get(u, 0)) for u in range(N_USERS)])

    for seed in seeds:
        f = per_user_dir / f'seed{seed}' / f'per_user__{prefix}.parquet'
        df = pq.read_table(str(f)).to_pandas()
        df['layer'] = user_layer[df['user_id'].values]

        for layer_name, _, _, _ in LAYERS:
            sub = df[df['layer'] == layer_name]
            if len(sub) == 0:
                continue
            ranks = sub['rank'].values
            hits = ranks <= 20
            ndcg = np.where(hits, 1.0 / np.log2(ranks + 1), 0.0).mean()
            strata_ndcg[layer_name].append(ndcg)

        ranks = df['rank'].values
        hits = ranks <= 20
        ndcg = np.where(hits, 1.0 / np.log2(ranks + 1), 0.0).mean()
        strata_ndcg['all'].append(ndcg)

    return {k: {'mean': float(np.mean(v)), 'std': float(np.std(v))} for k, v in strata_ndcg.items()}


def compute_itemknn_strata() -> dict:
    """Compute stratified ItemKNN metrics matching experiments/run_anchors.py."""
    train = pd.read_parquet(DATA / 'train.parquet', columns=['user_idx', 'item_idx'])
    val = pd.read_parquet(DATA / 'val.parquet', columns=['user_idx', 'item_idx'])
    test = pd.read_parquet(DATA / 'test.parquet', columns=['user_idx', 'item_idx'])

    R_train = sp.csr_matrix((np.ones(len(train)), (train['user_idx'].values, train['item_idx'].values)),
                            shape=(N_USERS, N_ITEMS))
    R_val = sp.csr_matrix((np.ones(len(val)), (val['user_idx'].values, val['item_idx'].values)),
                          shape=(N_USERS, N_ITEMS))
    Rfull = (R_train + R_val).tocsr()

    # Popularity for tie-breaking
    pop = np.asarray(Rfull.sum(0)).ravel()
    pop_rank_inv = np.empty(N_ITEMS, dtype=np.int64)
    pop_rank_inv[np.argsort(-pop, kind='stable')] = np.arange(N_ITEMS)

    # Shield = train ∪ val
    shield = {}
    for u, i in zip(
        np.concatenate([train['user_idx'].values, val['user_idx'].values]),
        np.concatenate([train['item_idx'].values, val['item_idx'].values])
    ):
        shield.setdefault(int(u), set()).add(int(i))

    # Test items
    test_item_np = test.drop_duplicates('user_idx').set_index('user_idx')['item_idx'].astype(int)
    test_item_np = test_item_np.reindex(range(N_USERS)).to_numpy(dtype=np.int64)

    # ItemKNN similarity
    X = Rfull.T.tocsr().astype(np.float32)
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    norm[norm == 0] = 1.0
    Xn = sp.diags(1.0 / norm) @ X
    S = (Xn @ Xn.T).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()

    scores = (Rfull @ S).tocsr()

    # Per-user ranks
    ranks = np.empty(N_USERS, dtype=np.float64)
    for u in range(N_USERS):
        t = int(test_item_np[u])
        sh = list(shield.get(u, set()))
        s = scores[u].toarray().ravel().copy()
        n_cand = N_ITEMS - len(sh)
        if sh:
            s[np.asarray(sh, dtype=np.int64)] = -np.inf
        if not np.isfinite(s[t]):
            ranks[u] = n_cand + 1
            continue
        st = s[t]
        better = int((s > st).sum())
        eq = (s == st)
        eq[t] = False
        if eq.any():
            eq_idx = np.nonzero(eq)[0]
            better += int((pop_rank_inv[eq_idx] < pop_rank_inv[t]).sum())
        ranks[u] = 1 + better

    # Stratify
    user_counts = train.groupby('user_idx').size()
    result = {}
    for layer_name, _, _, label in LAYERS:
        mask = np.array([assign_layer(user_counts.get(u, 0)) == layer_name for u in range(N_USERS)])
        sub_ranks = ranks[mask]
        n_users = int(mask.sum())
        h10, h20 = sub_ranks <= 10, sub_ranks <= 20
        result[layer_name] = {
            'n': n_users,
            'label': label,
            'NDCG@10': float(np.where(h10, 1.0 / np.log2(sub_ranks + 1), 0.0).mean()),
            'NDCG@20': float(np.where(h20, 1.0 / np.log2(sub_ranks + 1), 0.0).mean()),
            'Recall@10': float(h10.mean()),
            'Recall@20': float(h20.mean()),
        }

    # All users
    h10, h20 = ranks <= 10, ranks <= 20
    result['all'] = {
        'n': N_USERS,
        'label': '全体用户',
        'NDCG@10': float(np.where(h10, 1.0 / np.log2(ranks + 1), 0.0).mean()),
        'NDCG@20': float(np.where(h20, 1.0 / np.log2(ranks + 1), 0.0).mean()),
        'Recall@10': float(h10.mean()),
        'Recall@20': float(h20.mean()),
    }
    return result


def main():
    seeds = range(5)

    # RecDCL alone
    print("Computing RecDCL strata...")
    recdcl = compute_ndcg20_from_parquet(ABLATION, 'recdcl__main', seeds)

    # HMRC (RRF)
    print("Computing HMRC(RRF) strata...")
    hmrc = compute_ndcg20_from_parquet(ABLATION, 'recdcl__itemknn_rrf', seeds)

    # ItemKNN
    print("Computing ItemKNN strata (this takes a few minutes)...")
    itemknn = compute_itemknn_strata()

    # Fusion gain
    gain = {}
    for layer in ['0-4', '5-9', '10-29', '>=30', 'all']:
        r_mean = recdcl[layer]['mean']
        h_mean = hmrc[layer]['mean']
        gain[layer] = f"+{(h_mean - r_mean) / r_mean * 100:.1f}%"

    result = {
        "description": "按用户活跃度分层的召回性能：RecDCL / ItemKNN / HMRC(RRF) 对比",
        "dataset": "IS",
        "split": "test",
        "stratification": {
            "source": "train.parquet 的 user_idx 交互计数",
            "layers": {name: {"label": label} for name, _, _, label in LAYERS}
        },
        "RecDCL": recdcl,
        "ItemKNN": itemknn,
        "HMRC_RRF": hmrc,
        "fusion_gain_by_stratum": gain,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved to {OUT}")


if __name__ == '__main__':
    main()
