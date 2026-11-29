# -*- coding: utf-8 -*-
"""SemSGL：语义补边的图对比学习召回

在 SGL 基础上把商品语义近邻图并入邻接矩阵：
    A⁺ = [[0, R], [Rᵀ, βS]]

- 主图：用 A⁺ 做 L 层传播
- 对比视图：仍在 A⁺ 上做随机删边（只删用户—物品边，语义边保留）
- 其余超参与 SGL 相同

与 SGL 的差别仅在于邻接矩阵，便于消融（β=0 应退化为 SGL）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from recbole_gnn.model.general_recommender.sgl import SGL

from models.semantic_graph import build_augmented_adj, load_semantic_graph


class SemSGL(SGL):
    """SGL + 语义补边。"""

    def __init__(self, config, dataset):
        # 父类 __init__ 会调 get_norm_adj_mat()，语义图需先就位
        self._beta = float(config['beta'] if 'beta' in config else 0.2)
        self._sem_path = Path(
            config['semantic_graph_path'] if 'semantic_graph_path' in config
            else Path(__file__).resolve().parent.parent
            / 'artifacts_static' / 'IS' / 'item_knn_k10.npz'
        )
        self._sem_S = load_semantic_graph(self._sem_path, dataset.item_num - 1)
        super().__init__(config, dataset)
        # 语义边的 (row, col, w)，用于在删边时保留
        coo = self._sem_S.tocoo()
        self._sem_rows = torch.from_numpy(coo.row + self.n_users)
        self._sem_cols = torch.from_numpy(coo.col + self.n_users)
        self._sem_vals = torch.from_numpy(coo.data.astype(np.float32))

    def get_norm_adj_mat(self):
        """用 [0, R; Rᵀ, βS] 替换 SGL 继承的二值邻接。"""
        inter = self.dataset.inter_matrix(form='coo').astype(np.float32)
        return build_augmented_adj(inter, self._sem_S, self._beta)

    # ---------------------------------------------------------- 对比视图
    def random_graph_augment(self):
        """在补边图上做删边：只删用户—物品边，语义边完整保留。

        语义边的权重按 β 计入归一化，与被删的交互边共同决定度数。
        """
        def rand_sample(high, size=None, replace=True):
            return np.random.choice(np.arange(high), size=size, replace=replace)

        keep = rand_sample(len(self._user),
                           size=int(len(self._user) * (1 - self.drop_ratio)),
                           replace=False)
        row = self._user[keep]
        col = self._item[keep] + self.n_users

        # 交互边（对称）
        ui_row = torch.cat([row, col])
        ui_col = torch.cat([col, row])
        ui_w = torch.ones(ui_row.numel(), dtype=torch.float32)

        # 语义边（对称，权重 β·s_ij）
        sem_row = torch.cat([self._sem_rows, self._sem_cols])
        sem_col = torch.cat([self._sem_cols, self._sem_rows])
        sem_w = torch.cat([self._sem_vals, self._sem_vals]) * self._beta

        edge_index = torch.stack([
            torch.cat([ui_row, sem_row]),
            torch.cat([ui_col, sem_col]),
        ])
        edge_weight = torch.cat([ui_w, sem_w])

        num_nodes = self.n_users + self.n_items
        if self.use_sparse:
            adj_t = self.dataset.edge_index_to_adj_t(
                edge_index.to(self.device), edge_weight.to(self.device),
                num_nodes, num_nodes)
            return gcn_norm(adj_t, None, num_nodes, add_self_loops=False), None

        edge_index = edge_index.to(self.device)
        edge_weight = edge_weight.to(self.device)
        # 对称归一化 1/√d_row · w · 1/√d_col，与 gcn_norm 完全一致。
        # 早期版本只乘 1/√d_row（非对称），会让 β=0 时的子图与 SGL 不等价。
        # 边索引已含双向，故按 edge_index[0] 累加即得每个节点的度。
        deg = torch.zeros(num_nodes, dtype=edge_weight.dtype, device=edge_weight.device)
        deg.scatter_add_(0, edge_index[0], edge_weight)
        d_inv = torch.where(deg > 0, deg ** -0.5, torch.zeros_like(deg))
        return edge_index, d_inv[edge_index[0]] * edge_weight * d_inv[edge_index[1]]