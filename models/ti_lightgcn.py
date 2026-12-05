# -*- coding: utf-8 -*-
"""TI-LightGCN: 时间感知反馈加权图协同过滤模型

在 LightGCN 的邻域聚合中引入统一边权重函数：
    w(u,i) = α_r × exp(-λ × (T_now - t) / T)

其中：
- α_r：评分反馈强度（表 3-1: 5→3.0, 4→1.5, 3→1.0, 1-2→0.1）
- λ：时间衰减率（默认 0.001）
- T_now：数据集最大时间戳
- T：时间归一化常数（86400 秒/天）
- t：交互时间戳

归一化传播使用加权度：
    ê_u^(l) = Σ_{i∈N_u} w(u,i) / √W_u × √W_i × ê_i^(l-1)
其中 W_u = Σ_{i∈N_u} w(u,i) 为用户 u 的加权度。

论文：式 (3-1) ~ (3-5)，表 3-1。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

# RecBole 环境可能未安装时做条件导入
try:
    from recbole.model.general_recommender.lightgcn import LightGCN
    from recbole.model.loss import BPRLoss, EmbLoss
    from recbole.model.init import xavier_uniform_initialization
    from recbole.utils import InputType
    _RECBOLE_AVAILABLE = True
except ImportError:
    _RECBOLE_AVAILABLE = False
    LightGCN = object  # type: ignore


if _RECBOLE_AVAILABLE:

    class TILightGCN(LightGCN):
        """时间感知反馈加权 LightGCN。

        继承 RecBole LightGCN，重写 get_norm_adj_mat() 实现加权边。
        训练损失与标准 LightGCN 相同（BPR + L2），长尾正则不实现（gamma>0 报错）。
        """

        # 表 3-1 中反馈强度权重的最高档（buy 行为），alpha5 扫描时替换此档
        _ALPHA_MAX = 3.0

        def __init__(self, config, dataset):
            # 读取 TI-LightGCN 专有参数
            # RecBole Config 不支持 .get()，用 __getitem__ + 默认值
            self.lambda_ = float(config["lambda_"] if "lambda_" in config else 0.001)
            self.gamma = float(config["gamma"] if "gamma" in config else 0.0)
            self.theta = int(config["theta"] if "theta" in config else 10)
            # 消融开关：给定标量时所有边用同一个 α（表 3-8 的 w/o 反馈强度）
            self.alpha_override = (
                float(config["alpha_override"]) if "alpha_override" in config else None
            )
            # 敏感性：单独覆盖 5 分/购买档的 α_5（表 3-10 的 α_5 扫描）
            # 由命题1，只有相对比值起作用，故其他档位保持不变
            self.alpha5_override = (
                float(config["alpha5"]) if "alpha5" in config else None
            )
            # 诊断4（表 3-17）：用户相对时钟，每条边的基准取该用户最晚交互时刻
            self.relative_clock = (
                bool(config["relative_clock"]) if "relative_clock" in config else False
            )

            # 读取训练集边权数据（从 processed/IS/train.parquet）
            # 注意：必须在 super().__init__() 之前设置，因为 super 会调 get_norm_adj_mat()
            self._ti_data_path = self._resolve_ti_data_path(config)
            self._ti_edge_data = self._load_edge_data()
            # processed idx → 内部 ID 的映射表由 dataset 提供，同样要在 super 之前解析
            self._uid_token2id = dict(dataset.field2token_id[dataset.uid_field])
            self._iid_token2id = dict(dataset.field2token_id[dataset.iid_field])

            # 调用父类初始化（会调 get_norm_adj_mat）
            super().__init__(config, dataset)

        def _resolve_ti_data_path(self, config) -> Path:
            """定位 data/processed/IS/train.parquet"""
            # 优先从 config 读取，否则用仓库相对路径
            if "ti_data_path" in config:
                return Path(config["ti_data_path"])
            # 默认路径：仓库根/data/processed/IS/train.parquet
            repo_root = Path(__file__).resolve().parent.parent
            return repo_root / "data" / "processed" / "IS" / "train.parquet"

        def _load_edge_data(self) -> dict:
            """从 train.parquet 加载边权计算所需数据。

            Returns:
                dict with keys: user_id, item_id, alpha, timestamp, t_now
                user_idx / item_idx 与 RecBole inter 中的 token 数值相同（同源编号）。
            """
            import pandas as pd

            df = pd.read_parquet(self._ti_data_path)
            return {
                "user_idx": df["user_idx"].to_numpy(dtype=np.int64),
                "item_idx": df["item_idx"].to_numpy(dtype=np.int64),
                "rating": df["rating"].to_numpy(dtype=np.float64),
                "alpha": df["alpha"].to_numpy(dtype=np.float32),
                "timestamp": df["timestamp"].to_numpy(dtype=np.int64),
                "t_now": int(df["timestamp"].max()),
            }

        def _compute_edge_weights(self) -> np.ndarray:
            """计算所有边的权重：w = α_r × exp(-λ × (T_now - t) / T)

            诊断4：relative_clock=True 时把全局 T_now 换成逐用户最晚交互时刻。
            """
            from models.edge_weight import user_relative_base

            d = self._ti_edge_data
            if self.relative_clock:
                t_base = user_relative_base(d["user_idx"], d["timestamp"])
            else:
                t_base = d["t_now"]
            delta_t = t_base - d["timestamp"]
            if self.alpha_override is not None:
                alpha = self.alpha_override
            elif self.alpha5_override is not None:
                # 表中最高档（buy → 3.0）替换为 alpha5，其余档位不动
                alpha = np.array(d["alpha"], copy=True)
                alpha[np.isclose(alpha, self._ALPHA_MAX)] = self.alpha5_override
            else:
                alpha = d["alpha"]
            weights = alpha * np.exp(-self.lambda_ * delta_t / 86400)
            return np.asarray(weights, dtype=np.float32)

        def _map_to_internal(self) -> tuple[np.ndarray, np.ndarray]:
            """processed 数据的 user_id / item_id → RecBole 内部 ID。

            用 dataset.field2token_id 查表（token → 内部 ID）：用户内部 ID = token + 1、
            物品内部 ID 按首次出现重排，二者都不等于 processed 里的 user_idx / item_idx。
            修复前直接把 idx 当内部 ID 写矩阵，每条边都挂在了错误的节点上。
            任何 token 缺失都报错，不静默丢边。
            """
            from models.id_map import map_to_internal

            # train.parquet 的 user_idx / item_idx 与 data/recbole inter 里的 token
            # 数值相同（见 data/processed/IS/id_maps），字段2token_id 的键就是这两个数。
            users = map_to_internal(
                self._ti_edge_data["user_idx"], self._uid_token2id, "user_id"
            )
            items = map_to_internal(
                self._ti_edge_data["item_idx"], self._iid_token2id, "item_id"
            )
            return users, items

        def get_norm_adj_mat(self):
            """构建加权归一化邻接矩阵 D_w^{-0.5} × A_w × D_w^{-0.5}。

            重写 LightGCN.get_norm_adj_mat()，将二值边替换为加权边。
            """
            n_users = self.n_users
            n_items = self.n_items
            N = n_users + n_items

            # 计算边权
            weights = self._compute_edge_weights()
            user_int, item_int = self._map_to_internal()

            # 构建加权邻接矩阵 A_w（对称：user→item 和 item→user）
            A = sp.dok_matrix((N, N), dtype=np.float32)
            for u, i, w in zip(user_int, item_int, weights):
                A[u, n_users + i] = w
                A[n_users + i, u] = w
            A = A.tocsr()

            # 加权度 W = Σ w(u,i)
            W = np.array(A.sum(axis=1)).flatten()

            # D^{-0.5}
            d_inv_sqrt = np.zeros(N, dtype=np.float32)
            nonzero = W > 0
            d_inv_sqrt[nonzero] = W[nonzero] ** (-0.5)
            D_inv_sqrt = sp.diags(d_inv_sqrt)

            # 归一化：Â = D^{-0.5} × A_w × D^{-0.5}
            L = D_inv_sqrt @ A @ D_inv_sqrt
            L = L.tocoo()

            # 转为 PyTorch sparse tensor
            row = L.row
            col = L.col
            indices = torch.LongTensor(np.array([row, col]))
            data = torch.FloatTensor(L.data)
            sparse_L = torch.sparse.FloatTensor(indices, data, torch.Size(L.shape))

            return sparse_L

        def calculate_loss(self, interaction):
            """BPR 损失 + L2 正则 + 长尾正则（γ > 0 时生效）。

            MVP 阶段 gamma=0，长尾正则不生效。
            """
            # 清除缓存（训练时每 batch 需要重新计算）
            if self.restore_user_e is not None or self.restore_item_e is not None:
                self.restore_user_e, self.restore_item_e = None, None

            user = interaction[self.USER_ID]
            pos_item = interaction[self.ITEM_ID]
            neg_item = interaction[self.NEG_ITEM_ID]

            user_all_embeddings, item_all_embeddings = self.forward()
            u_embeddings = user_all_embeddings[user]
            pos_embeddings = item_all_embeddings[pos_item]
            neg_embeddings = item_all_embeddings[neg_item]

            # BPR 损失
            pos_scores = torch.mul(u_embeddings, pos_embeddings).sum(dim=1)
            neg_scores = torch.mul(u_embeddings, neg_embeddings).sum(dim=1)
            mf_loss = self.mf_loss(pos_scores, neg_scores)

            # L2 正则
            u_ego = self.user_embedding(user)
            pos_ego = self.item_embedding(pos_item)
            neg_ego = self.item_embedding(neg_item)
            reg_loss = self.reg_loss(u_ego, pos_ego, neg_ego, require_pow=self.require_pow)

            loss = mf_loss + self.reg_weight * reg_loss

            # 长尾正则（gamma > 0 时）
            if self.gamma > 0:
                loss = loss + self.gamma * self._long_tail_reg_loss(item_all_embeddings)

            return loss

        def _long_tail_reg_loss(self, item_embeddings: torch.Tensor) -> torch.Tensor:
            """长尾商品正则（未实现，保留接口）。

            2026-11-28 决策：不实现长尾正则（见 docs/decisions.md）。
            原论文 3.3.4 节已改写为"未采用的设计"，表 3-8 与表 3-10 的相关行已删除。
            保留此接口是为了让 gamma>0 的旧配置显式报错，而不是静默返回 0 ——
            静默返回 0 会让"消融 w/o 长尾正则"与"完整模型"跑出完全相同的结果，
            却看起来像做了实验。
            """
            if self.gamma > 0:
                raise NotImplementedError(
                    "长尾正则未实现（2026-11-28 决策）。请把 config 的 gamma 设为 0。"
                )
            return torch.tensor(0.0, device=item_embeddings.device)

else:
    # RecBole 未安装时的占位类（用于测试导入）
    class TILightGCN:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "RecBole 未安装。请在 recbole_env 环境中运行："
                "conda activate recbole_env"
            )
