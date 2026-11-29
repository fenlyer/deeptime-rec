# -*- coding: utf-8 -*-
"""语义补边的图对比召回（M1）

在 SGL / XSimGCL 的二部图邻接上并入商品—商品语义近邻图：
    A⁺ = [[0,   R  ],
          [Rᵀ, βS ]]
对称归一化后传播，其余（对比损失、BPR）不变。

边权实现与 models/edge_weight.py 共用归一化逻辑。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch


def load_semantic_graph(path: Path, n_items: int) -> sp.csr_matrix:
    """读 item_knn_k10.npz，返回 (n_items, n_items) 对称稀疏矩阵。"""
    S = sp.load_npz(path)
    if S.shape[0] != n_items:
        raise ValueError(f'语义图维度 {S.shape} 与物品数 {n_items} 不符')
    return S.tocsr()


def build_augmented_adj(
    inter_matrix: sp.csr_matrix,
    S: sp.csr_matrix,
    beta: float,
) -> torch.Tensor:
    """构建 [[0, R], [Rᵀ, βS]] 的对称归一化稀疏张量。

    参数
    ----
    inter_matrix : (n_users, n_items) 训练交互矩阵，二值
    S : (n_items, n_items) 语义近邻图
    beta : 语义边相对交互边的强度（论文式 3-x 的混合系数）

    返回 torch.sparse_coo_tensor，形状 (n_users+n_items, n_users+n_items)。
    孤立节点的行置 0，保证谱范数 ≤ 1（论文命题 2）。
    """
    n_users, n_items = inter_matrix.shape
    N = n_users + n_items

    R = inter_matrix.tocoo()
    A = sp.bmat([
        [None, R],
        [R.T, sp.csr_matrix(beta * S)],
    ], format='csr').astype(np.float32)

    deg = np.asarray(A.sum(axis=1)).ravel()
    d_inv_sqrt = np.zeros(N, dtype=np.float32)
    nz = deg > 0
    d_inv_sqrt[nz] = deg[nz] ** -0.5
    L = sp.diags(d_inv_sqrt) @ A @ sp.diags(d_inv_sqrt)
    L = L.tocoo()

    idx = torch.LongTensor(np.vstack([L.row, L.col]))
    val = torch.FloatTensor(L.data)
    return torch.sparse_coo_tensor(idx, val, torch.Size(L.shape)).coalesce()