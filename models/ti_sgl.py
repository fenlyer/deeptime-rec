# -*- coding: utf-8 -*-
"""TISGL：时间感知反馈加权的 SGL

在 SGL（对比学习骨干）上，把**主图**与**两个增强视图**的边权都换成
统一边权重函数 w(u,i) = α_r × exp(-λ(T_now - t)/T)。

与 TILightGCN 的差别：
  - 骨干是对比学习（SGL，随机删边 + InfoNCE），不是纯 BPR
  - 保留 SGL 的随机删边视图，只是视图里的边再按时间/反馈加权

边权实现复用 models/edge_weight.py（唯一实现）。
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from recbole_gnn.model.general_recommender.sgl import SGL

from models.edge_weight import TimeWeightedGraphMixin, row_normalize_keep


class TISGL(TimeWeightedGraphMixin, SGL):
    """时间感知反馈加权的 SGL。

    config 需含：lambda_（默认 0.001）、可选 alpha_override / alpha5。
    其余超参与 SGL 相同（type / drop_ratio / ssl_tau / ssl_weight / reg_weight）。
    """

    def __init__(self, config, dataset):
        # 父类 __init__ 会调 get_norm_adj_mat()，边数据必须先就位
        self._init_time_weights(config, dataset)
        super().__init__(config, dataset)
        # (u, i) → 权重查表，供增强视图使用
        self._wmap = self._edge_weight_by_pair()

    # ------------------------------------------------------------------ 主图
    def get_norm_adj_mat(self):
        """加权归一化邻接（覆盖 SGL 继承自父类的方法）。"""
        return TimeWeightedGraphMixin.get_norm_adj_mat(self)

    def _weighted_edge_index(self, row: torch.Tensor, col: torch.Tensor):
        """把 SGL 的 (user, item+n_users) 边索引转成对称边索引并附权重。

        子图 edges：row=user 内部 ID，col=item 内部 ID + n_users。
        """
        rows = row.cpu().numpy()
        cols = (col.cpu().numpy() - self.n_users)
        w = np.array([self._wmap.get((int(u), int(i)), 1.0)
                      for u, i in zip(rows, cols)], dtype=np.float32)
        w_t = torch.from_numpy(w)

        edge_index1 = torch.stack([row, col])
        edge_index2 = torch.stack([col, row])
        edge_index = torch.cat([edge_index1, edge_index2], dim=1)
        edge_weight = torch.cat([w_t, w_t])
        return edge_index, edge_weight

    # -------------------------------------------------------------- 增强视图
    def random_graph_augment(self):
        """SGL 的随机删边，但边权用时间×反馈加权而不是全 1。"""
        def rand_sample(high, size=None, replace=True):
            return np.random.choice(np.arange(high), size=size, replace=replace)

        if self.aug_type == 'ND':
            drop_user = rand_sample(self.n_users, size=int(self.n_users * self.drop_ratio), replace=False)
            drop_item = rand_sample(self.n_items, size=int(self.n_items * self.drop_ratio), replace=False)
            mask = np.isin(self._user.numpy(), drop_user)
            mask |= np.isin(self._item.numpy(), drop_item)
            keep = np.where(~mask)
            row = self._user[keep]
            col = self._item[keep] + self.n_users
        else:  # ED / RW
            keep = rand_sample(len(self._user),
                               size=int(len(self._user) * (1 - self.drop_ratio)),
                               replace=False)
            row = self._user[keep]
            col = self._item[keep] + self.n_users

        edge_index, edge_weight = self._weighted_edge_index(row, col)
        edge_weight = edge_weight.to(self.device)

        if self.use_sparse:
            adj_t = self.dataset.edge_index_to_adj_t(
                edge_index.to(self.device), edge_weight,
                self.n_users + self.n_items, self.n_users + self.n_items)
            return gcn_norm(adj_t, None, self.n_users + self.n_items,
                            add_self_loops=False), None

        edge_index = edge_index.to(self.device)
        # 用自定义权重的度做归一化（不能走 gcn_norm，它会把权重丢掉）
        edge_weight = row_normalize_keep(edge_index, edge_weight)
        return edge_index, edge_weight