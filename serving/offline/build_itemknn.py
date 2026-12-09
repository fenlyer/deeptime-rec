"""
离线脚本：构建 ItemKNN 共现相似度矩阵与 top-10 近邻表。

产出：
- itemknn_sim.npz: 物品共现余弦相似度矩阵（CSR 稀疏格式）
- itemknn_top10.npy: 每物品前 10 近邻索引（25848, 10）
- item_pop.json: 训练集物品热度榜（频次降序）

关键点：
- 只用训练集，不掺 val/test（与 experiments/fusion_offline2.py 口径一致）
- 相似度 = 物品 × 物品余弦，对角置 0，清 0 元素
- top-10 用 argpartition（O(n) 而非 O(n log n)）

用法：
    python serving/offline/build_itemknn.py --out artifacts/v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_itemknn(train_df: pd.DataFrame, n_users: int, n_items: int) -> sp.csr_matrix:
    """构造物品共现余弦相似度矩阵。

    口径与 experiments/fusion_offline2.py:40-46 完全一致。
    """
    # 用户-物品交互矩阵（one-hot）
    R = sp.csr_matrix(
        (np.ones(len(train_df), dtype=np.float32),
         (train_df.user_idx.to_numpy(np.int64),
          train_df.item_idx.to_numpy(np.int64))),
        shape=(n_users, n_items)
    )

    # 物品-物品共现矩阵 R^T · R
    X = R.T.tocsr()
    # 行归一化（每个物品的 L2 范数）
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    norm[norm == 0] = 1.0
    Xn = sp.diags(1.0 / norm) @ X

    # 余弦相似度
    S = (Xn @ Xn.T).tocsr()
    S.setdiag(0)  # 对角置 0
    S.eliminate_zeros()

    return S


def get_top_k(S: sp.csr_matrix, k: int = 10) -> np.ndarray:
    """每物品取前 k 近邻（argpartition，O(n)）。

    返回 (n_items, k) 的 int32 数组，列按相似度降序。
    """
    n_items = S.shape[0]
    top_k = np.full((n_items, k), -1, dtype=np.int32)

    for i in range(n_items):
        lo, hi = S.indptr[i], S.indptr[i + 1]
        if hi == lo:
            continue  # 无邻居

        indices = S.indices[lo:hi]
        data = S.data[lo:hi]

        if len(indices) <= k:
            # 不足 k 个，全取
            order = np.argsort(-data)
            top_k[i, :len(indices)] = indices[order].astype(np.int32)
        else:
            # argpartition 取 top k
            top_idx = np.argpartition(-data, k)[:k]
            indices_k = indices[top_idx]
            data_k = data[top_idx]
            order = np.argsort(-data_k)
            top_k[i] = indices_k[order].astype(np.int32)

    return top_k


def build_popularity(train_df: pd.DataFrame, n_items: int) -> list[int]:
    """构造训练集物品热度榜（频次降序）。"""
    counts = np.bincount(train_df.item_idx.to_numpy(np.int64), minlength=n_items)
    # 按频次降序排序，返回物品索引列表
    order = np.argsort(-counts)
    return order.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="产物输出目录")
    ap.add_argument("--dataset", default="IS")
    ap.add_argument("--k", type=int, default=10, help="近邻数（默认 10）")
    args = ap.parse_args()

    # 加载训练集
    data_dir = REPO_ROOT / "data" / "processed" / args.dataset
    train = pd.read_parquet(data_dir / "train.parquet")

    n_users = int(train.user_idx.max()) + 1
    n_items = int(train.item_idx.max()) + 1
    print(f"训练集：{len(train)} 条交互，{n_users} 用户，{n_items} 物品")

    # 构造 ItemKNN
    print("构造共现相似度矩阵...")
    S = build_itemknn(train, n_users, n_items)
    print(f"  非零元素：{S.nnz:,}")

    # top-k 近邻
    print(f"提取 top-{args.k} 近邻...")
    top_k = get_top_k(S, k=args.k)

    # 热度榜
    print("构造热度榜...")
    pop = build_popularity(train, n_items)

    # 保存
    args.out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(args.out / "itemknn_sim.npz", S)
    np.save(args.out / f"itemknn_top{args.k}.npy", top_k)
    with open(args.out / "item_pop.json", "w") as f:
        json.dump(pop, f)

    # 校验
    top_k_loaded = np.load(args.out / f"itemknn_top{args.k}.npy")
    assert top_k_loaded.shape == (n_items, args.k), f"top_k shape {top_k_loaded.shape} != {(n_items, args.k)}"
    assert top_k_loaded.dtype == np.int32

    # 统计
    items_with_neighbors = (S.indptr[1:] > S.indptr[:-1]).sum()
    print(f"\n✓ 导出完成")
    print(f"  itemknn_sim.npz: {S.nnz:,} 非零元素")
    print(f"  itemknn_top{args.k}.npy: {top_k.shape}")
    print(f"  item_pop.json: {len(pop)} 物品")
    print(f"  有邻居的物品：{items_with_neighbors}/{n_items}")
    print(f"  输出目录：{args.out}")


if __name__ == "__main__":
    main()
