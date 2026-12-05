"""方向 C：对比正则化的 DIN（CL-DIN）

核心洞察（前两个方向的教训）：
    - 增加前向参数 → 过拟合（BA-DIN −11.23%）
    - 参数化时间核 → 学出更差的核（AK-DIN −7.79%）
    结论：数据太稀疏（中位序列长 4），不能加模型复杂度。

设计（零新参数）：
    不改前向结构（与 DIN 完全一致），只在损失上加对比正则项，
   作用在**已有的 item 嵌入空间**上：

    对 batch 内每个正样本 (u, i)（label=1，即 buy/collect 目标）：
        正对: (target_i, user 序列中出现过的 item_j) —— 用户兴趣的组成
        负对: (target_i, batch 内其他用户的目标 item)
    InfoNCE:
        L_cl = -log( exp(cos(e_i, h_u)/τ) / Σ_{k∈batch} exp(cos(e_i, e_k)/τ) )

    其中 h_u 是该样本的池化用户表示（模型本来就会算）。

    通过让正样本目标与用户表示对齐、batch 内其他目标互斥，
    相当于给嵌入空间加结构约束 —— 与 RecDCL 在 ch3 起作用是同一原理
   （RecDCL 的 DCL 损失带来了 ch3 融合的主要增益）。

    L = L_bce + λ·L_cl，λ 固定 0.1，τ 固定 0.2，不调参。

退化等价：
    λ=0 时与 DIN 逐位相同（前向完全一致，只是多了一个损失项为 0）。
    用 4 组信号验证：梯度只在 λ>0 时流入嵌入。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rank.layers import AttentivePool, delta_days_from_times

TAU = 0.2       # InfoNCE 温度，固定
LAMBDA_CL = 0.1 # 对比损失权重，固定


class CLDIN(nn.Module):
    """对比正则化 DIN：前向与 DIN 完全一致，训练时附加 InfoNCE 正则。

    forward 返回 (p, h_u) 两个 tensor，训练循环用两者计算联合损失；
    评估时只用 p。
    """

    def __init__(self, n_users: int, n_items: int, emb_dim: int = 256):
        super().__init__()
        self.emb_dim = emb_dim
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        self.pool = AttentivePool(emb_dim)
        self.out = nn.Sequential(
            nn.Linear(2 * emb_dim, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    # ------------------------------------------------------------------
    # 与 RankModel(variant="din") 的前向完全一致，仅额外返回 h_u
    # ------------------------------------------------------------------
    def forward(
        self,
        seq_items: torch.Tensor,     # (B, L)
        seq_times: torch.Tensor,     # (B, L)
        seq_mask: torch.Tensor,      # (B, L)
        cand_item: torch.Tensor,     # (B,)
        cand_time: torch.Tensor,     # (B,)
        seq_behaviors: torch.Tensor | None = None,
        gap_days: torch.Tensor | None = None,
    ):
        hist_e = self.item_emb(seq_items)
        cand_e = self.item_emb(cand_item)
        delta = delta_days_from_times(cand_time, seq_times, seq_mask)
        gammas = torch.zeros(1, len(cand_item), device=cand_item.device)
        h, alpha = self.pool(hist_e, cand_e, delta, seq_mask, gammas)  # (1,B,D)
        h_u = h[0]                                                   # (B, D)

        logit = self.out(torch.cat([h_u, cand_e], dim=-1)).squeeze(-1)
        p = torch.sigmoid(logit)
        return p, h_u


def contrastive_loss(
    h_u: torch.Tensor,        # (B, D) 用户表示
    cand_e: torch.Tensor,     # (B, D) 候选物品嵌入
    labels: torch.Tensor,     # (B,) 1=正样本
    tau: float = TAU,
) -> torch.Tensor:
    """In-batch InfoNCE：正样本的 (h_u, e_i) 对齐，batch 内其他正样本互斥。

    只用 label=1 的样本构造（负样本的 h_u 无对齐意义）。
    batch 内正样本数 < 2 时返回 0。
    """
    pos = labels > 0.5
    if pos.sum() < 2:
        return torch.zeros((), device=h_u.device)

    h_pos = F.normalize(h_u[pos], dim=-1)      # (P, D)
    e_pos = F.normalize(cand_e[pos], dim=-1)   # (P, D)

    sim = h_pos @ e_pos.t() / tau              # (P, P) 对角线 = 正对
    target = torch.arange(len(h_pos), device=h_pos.device)
    return F.cross_entropy(sim, target)


def build_cl_din(n_users: int, n_items: int, emb_dim: int = 256) -> CLDIN:
    return CLDIN(1, n_items, emb_dim=emb_dim)
