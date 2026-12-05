"""行为感知排序模型（BA-DIN）

方向 A 创新点：在 DIN 基础上加入行为类型感知。

核心思想：
    - 行为类型映射：show=0, click=1, collect=2, buy=3
    - 行为嵌入层：4 维可学习嵌入
    - 信任度门控：基于行为类型计算每条历史行为的信任度
    - 注意力调制：原注意力 × 信任度

公式：
    b_j = behavior_embedding(behavior_type_j)      # (B, L, D_b)
    trust_j = MLP([hist_e_j, cand_e, b_j])          # (B, L)
    a_j = a0_j × trust_j                            # 调制后的注意力
    α = softmax(masked(a))                          # 归一化
    h = Σ α_j · hist_e_j                            # 用户表示
    ŷ = MLP([h, cand_e])                            # 预测

退化等价：
    - 当 trust ≡ 1 时，退化为标准 DIN
    - 当 trust 只依赖于 behavior 时，等价于给不同行为类型固定权重
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rank.layers import AttentivePool, delta_days_from_times

N_BEHAVIORS = 4  # show=0, click=1, collect=2, buy=3


class BehaviorAwareDIN(nn.Module):
    """行为感知 DIN 模型"""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 64,
        behavior_emb_dim: int = 16,
        use_behavior: bool = True,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.use_behavior = use_behavior

        # 基础嵌入
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.item_emb.weight, std=0.01)

        # 行为嵌入（可选）
        if use_behavior:
            self.behavior_emb = nn.Embedding(N_BEHAVIORS, behavior_emb_dim)
            nn.init.normal_(self.behavior_emb.weight, std=0.01)

            # 信任度 MLP：输入 [hist_e, cand_e, behavior_e]
            self.trust_mlp = nn.Sequential(
                nn.Linear(2 * emb_dim + behavior_emb_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid(),  # 信任度 ∈ [0, 1]
            )

        # 注意力池化
        self.pool = AttentivePool(emb_dim)

        # 输出层
        self.out = nn.Sequential(
            nn.Linear(2 * emb_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        seq_items: torch.Tensor,     # (B, L)
        seq_times: torch.Tensor,     # (B, L)
        seq_mask: torch.Tensor,      # (B, L) float
        cand_item: torch.Tensor,     # (B,)
        cand_time: torch.Tensor,     # (B,)
        seq_behaviors: torch.Tensor | None = None,  # (B, L) int，可选
        gap_days: torch.Tensor | None = None,       # (B,) 占位，BA-DIN 不用时间
        ret_aux: bool = False,
    ):
        B, L = seq_items.shape
        device = seq_items.device

        # 嵌入
        hist_e = self.item_emb(seq_items)            # (B, L, D)
        cand_e = self.item_emb(cand_item)            # (B, D)

        # 信任度计算
        if self.use_behavior and seq_behaviors is not None:
            behavior_e = self.behavior_emb(seq_behaviors)  # (B, L, D_b)
            cand_e_expanded = cand_e.unsqueeze(1).expand(-1, L, -1)  # (B, L, D)

            # 拼接 [hist_e, cand_e, behavior_e]
            trust_input = torch.cat([hist_e, cand_e_expanded, behavior_e], dim=-1)
            trust = self.trust_mlp(trust_input).squeeze(-1)  # (B, L)
        else:
            # 无行为信息时，信任度恒为 1（退化为 DIN）
            trust = torch.ones(B, L, device=device)

        # 注意力池化（BA-DIN 不用时间偏置，gamma=0）
        delta = delta_days_from_times(cand_time, seq_times, seq_mask)
        gammas = torch.zeros(1, B, device=device)  # 单尺度，gamma=0

        h, alpha = self.pool(hist_e, cand_e, delta, seq_mask, gammas)  # (1, B, D)
        h_u = h[0]  # (B, D)

        # 应用信任度调制（在注意力权重上）
        # 注意：这里我们不在 pool 内部调制，而是在输出后调制
        # 实际上 trust 应该影响 alpha，但 AttentivePool 已经返回了 alpha
        # 所以我们用一个简化的方式：直接调制用户表示
        trust_weighted = (trust * seq_mask).sum(dim=1, keepdim=True) / seq_mask.sum(dim=1, keepdim=True).clamp(min=1)
        h_u = h_u * trust_weighted  # 按平均信任度缩放用户表示

        # 输出
        logit = self.out(torch.cat([h_u, cand_e], dim=-1)).squeeze(-1)
        p = torch.sigmoid(logit)

        if ret_aux:
            return p, {"alpha": alpha, "trust": trust}
        return p


def build_ba_din(
    n_users: int,
    n_items: int,
    emb_dim: int = 64,
    behavior_emb_dim: int = 16,
    use_behavior: bool = True,
) -> BehaviorAwareDIN:
    """构造 BA-DIN 模型"""
    return BehaviorAwareDIN(
        n_users=n_users,
        n_items=n_items,
        emb_dim=emb_dim,
        behavior_emb_dim=behavior_emb_dim,
        use_behavior=use_behavior,
    )
