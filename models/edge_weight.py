# -*- coding: utf-8 -*-
"""时间感知反馈加权边权（唯一实现）

本模块是全仓库边权构造的唯一实现，TILightGCN 与 TISGL 都复用它。
不要在别处复制这段公式。

    w(u,i) = α_r × exp(-λ × (T_now - t) / T)

- α_r：评分反馈强度（论文表 3-1）
- λ：时间衰减率（lambda_，默认 0.001）
- T_now：训练集最大时间戳（全局时钟）
- T：86400 秒/天

归一化传播：
    Â = D_w^{-1/2} A_w D_w^{-1/2}，A_w 为加权邻接，D_w = Σ w

方法
----
    TimeWeightedGraphMixin —— 混入 RecBole-GNN 的图模型，替换 get_norm_adj_mat()
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

ALPHA_MAX = 3.0          # 表 3-1 最高档（5 分 / 购买）
SECONDS_PER_DAY = 86400.0


def edge_weights(
    alpha: np.ndarray,
    timestamp: np.ndarray,
    t_now: int,
    lambda_: float = 0.001,
    alpha_override: float | None = None,
    alpha5_override: float | None = None,
    t_base: np.ndarray | None = None,
) -> np.ndarray:
    """计算边权 w = α_r × exp(-λ × (基准时刻 - t) / 86400)。

    参数
    ----
    alpha : 每条边的反馈强度
    timestamp : 每条边的交互时间戳（秒）
    t_now : 全局基准时刻（训练集最大时间戳）
    lambda_ : 时间衰减率
    alpha_override : 给定标量时所有边用同一个 α（消融 w/o 反馈强度）
    alpha5_override : 单独覆盖最高档 α_5（敏感性扫描）
    t_base : 若给定，用它替代全局 t_now 作为每条边的基准（用户相对时钟）。
             此时 t_now 参数被忽略。
    """
    if alpha_override is not None:
        alpha_eff = np.full_like(np.asarray(alpha, dtype=np.float64), alpha_override)
    elif alpha5_override is not None:
        alpha_eff = np.array(alpha, dtype=np.float64, copy=True)
        alpha_eff[np.isclose(alpha_eff, ALPHA_MAX)] = alpha5_override
    else:
        alpha_eff = np.asarray(alpha, dtype=np.float64)

    base = t_now if t_base is None else np.asarray(t_base, dtype=np.float64)
    delta_t = base - np.asarray(timestamp, dtype=np.float64)
    w = alpha_eff * np.exp(-lambda_ * delta_t / SECONDS_PER_DAY)
    return np.asarray(w, dtype=np.float32)


def normalized_weighted_adj(
    user_int: np.ndarray,
    item_int: np.ndarray,
    weights: np.ndarray,
    n_users: int,
    n_items: int,
) -> sp.coo_matrix:
    """构建 Â = D_w^{-1/2} A_w D_w^{-1/2}（对称加权二部图）。

    孤立节点（加权度为 0）的行置 0，满足论文命题 2 的谱范数 ≤ 1。
    """
    N = n_users + n_items
    A = sp.dok_matrix((N, N), dtype=np.float32)
    for u, i, w in zip(user_int, item_int, weights):
        A[u, n_users + i] = w
        A[n_users + i, u] = w
    A = A.tocsr()

    W = np.asarray(A.sum(axis=1)).flatten()
    d_inv_sqrt = np.zeros(N, dtype=np.float32)
    nonzero = W > 0
    d_inv_sqrt[nonzero] = W[nonzero] ** -0.5
    L = sp.diags(d_inv_sqrt) @ A @ sp.diags(d_inv_sqrt)
    return L.tocoo()


def user_relative_base(user_idx: np.ndarray, timestamp: np.ndarray) -> np.ndarray:
    """用户相对时钟：每条边的基准时刻取「该用户训练集内最晚的交互时刻」。

    诊断4（表 3-17）：把全局 T_now 换成逐用户 T_u^now，使 Δt 只反映用户在
    自己历史内部的新旧，而不受「用户最后活跃时间距数据集末尾多远」影响。

    用户只有一条训练交互时 Δt=0，权重退化为 α_r（与全局时钟下不同）。
    """
    import pandas as pd

    df = pd.DataFrame({"u": np.asarray(user_idx), "t": np.asarray(timestamp)})
    latest = df.groupby("u")["t"].transform("max").to_numpy()
    return latest.astype(np.float64)


class TimeWeightedGraphMixin:
    """给 RecBole-GNN 的图模型换上加权邻接矩阵。

    子类需在 __init__ 里：
      1. 先设 self.lambda_ / self.alpha_override / self.alpha5_override
      2. 调 _init_time_weights(config, dataset) 载入边数据与 ID 映射
      3. 再调 super().__init__(config, dataset)（父类会调 get_norm_adj_mat）
    """

    def _init_time_weights(self, config, dataset):
        self.lambda_ = float(config['lambda_'] if 'lambda_' in config else 0.001)
        self.alpha_override = (
            float(config['alpha_override']) if 'alpha_override' in config else None
        )
        self.alpha5_override = (
            float(config['alpha5']) if 'alpha5' in config else None
        )
        # 诊断4：用户相对时钟（表 3-17）
        self.relative_clock = bool(config['relative_clock']) if 'relative_clock' in config else False
        self._ti_data_path = self._resolve_ti_data_path(config)
        self._ti_edge_data = self._load_edge_data()
        self._uid_token2id = dict(dataset.field2token_id[dataset.uid_field])
        self._iid_token2id = dict(dataset.field2token_id[dataset.iid_field])

    @staticmethod
    def _resolve_ti_data_path(config) -> Path:
        if 'ti_data_path' in config:
            return Path(config['ti_data_path'])
        repo_root = Path(__file__).resolve().parent.parent
        return repo_root / 'data' / 'processed' / 'IS' / 'train.parquet'

    def _load_edge_data(self) -> dict:
        import pandas as pd

        df = pd.read_parquet(self._ti_data_path)
        return {
            'user_idx': df['user_idx'].to_numpy(dtype=np.int64),
            'item_idx': df['item_idx'].to_numpy(dtype=np.int64),
            'rating': df['rating'].to_numpy(dtype=np.float64),
            'alpha': df['alpha'].to_numpy(dtype=np.float32),
            'timestamp': df['timestamp'].to_numpy(dtype=np.int64),
            't_now': int(df['timestamp'].max()),
        }

    def _compute_edge_weights(self) -> np.ndarray:
        t_base = None
        if getattr(self, 'relative_clock', False):
            t_base = user_relative_base(
                self._ti_edge_data['user_idx'], self._ti_edge_data['timestamp'])
        return edge_weights(
            self._ti_edge_data['alpha'],
            self._ti_edge_data['timestamp'],
            self._ti_edge_data['t_now'],
            lambda_=self.lambda_,
            alpha_override=self.alpha_override,
            alpha5_override=self.alpha5_override,
            t_base=t_base,
        )

    def _map_to_internal(self) -> tuple[np.ndarray, np.ndarray]:
        from models.id_map import map_to_internal

        users = map_to_internal(self._ti_edge_data['user_idx'], self._uid_token2id, 'user_id')
        items = map_to_internal(self._ti_edge_data['item_idx'], self._iid_token2id, 'item_id')
        return users, items

    def get_norm_adj_mat(self):
        """返回加权归一化邻接（torch sparse），替换父类的二值版本。"""
        weights = self._compute_edge_weights()
        user_int, item_int = self._map_to_internal()
        L = normalized_weighted_adj(user_int, item_int, weights,
                                    self.n_users, self.n_items)
        indices = torch.LongTensor(np.array([L.row, L.col]))
        data = torch.FloatTensor(L.data)
        return torch.sparse.FloatTensor(indices, data, torch.Size(L.shape))

    def _edge_weight_by_pair(self) -> dict[tuple[int, int], float]:
        """(user_内部ID, item_内部ID) → 边权。用于给增强子图按边取权。"""
        weights = self._compute_edge_weights()
        user_int, item_int = self._map_to_internal()
        return {(int(u), int(i)): float(w)
                for u, i, w in zip(user_int, item_int, weights)}


def row_normalize_keep(edge_index: torch.Tensor,
                       edge_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按 (row, col) 的出度做 1/√d 归一（与 gcn_norm 同式，但支持自定义边权）。"""
    row = edge_index[0]
    deg = torch.zeros(int(row.max()) + 1, dtype=edge_weight.dtype,
                      device=edge_weight.device)
    deg.scatter_add_(0, row, edge_weight)
    d_inv_sqrt = torch.where(deg > 0, deg ** -0.5, torch.zeros_like(deg))
    return d_inv_sqrt[row] * edge_weight