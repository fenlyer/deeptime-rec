"""自适应时间核排序模型（方向 B 创新点）

核心洞察：
    全局 γ=0.1 有害是因为 59.8% 的交互间隔 > 7 天（半衰期），
    全部被压到接近 0。但 per-user γ_u 效果有限（A2 只比 A1 好 0.31%）。
    问题不是"衰减率"，而是"衰减函数形式"。

设计：
    传统: a_j = a0_j - γ × Δt_j                    # 固定线性衰减
    新方案: a_j = a0_j - learnable_kernel(Δt_j)      # 可学习衰减曲线

实现（避免过拟合）：
    用参数化核函数，只学 1-2 个参数：
        kernel(Δt) = γ × (Δt / scale)^p

    其中：
    - γ: 衰减率（可学习，初始 0.1）
    - scale: 时间尺度（可学习，初始 1.0）
    - p: 指数（可学习，初始 1.0 → 线性衰减）

    当 p=1, scale=1 时，退化为标准 Temporal-DIN（a = a0 - γ × Δt）

退化等价：
    - γ=0.1, scale=1.0, p=1.0 → 与 Temporal-DIN 逐位相同
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rank.layers import AttentivePool


class AdaptiveKernelDIN(nn.Module):
    """自适应时间核 DIN"""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 256,  # 默认 256（与 BA-DIN 一致，GPU 利用率 84%）
        gamma_init: float = 0.1,
        scale_init: float = 1.0,
        p_init: float = 1.0,
    ):
        super().__init__()
        self.emb_dim = emb_dim

        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.item_emb.weight, std=0.01)

        # 可学习核参数
        self.log_gamma = nn.Parameter(torch.tensor(gamma_init).log())
        self.log_scale = nn.Parameter(torch.tensor(scale_init).log())
        self.log_p = nn.Parameter(torch.tensor(p_init).log())

        self.pool = AttentivePool(emb_dim)

        self.out = nn.Sequential(
            nn.Linear(2 * emb_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def time_kernel(self, delta_days: torch.Tensor) -> torch.Tensor:
        """可学习时间核函数：kernel(Δt) = γ × (Δt / scale)^p"""
        gamma = self.log_gamma.exp()
        scale = self.log_scale.exp()
        p = self.log_p.exp()
        # 避免除零和负数幂
        delta_safe = (delta_days / scale).clamp(min=1e-6)
        return gamma * (delta_safe ** p)

    def forward(
        self,
        seq_items: torch.Tensor,     # (B, L)
        seq_times: torch.Tensor,     # (B, L)
        seq_mask: torch.Tensor,      # (B, L) float
        cand_item: torch.Tensor,     # (B,)
        cand_time: torch.Tensor,     # (B,)
        seq_behaviors: torch.Tensor | None = None,  # 占位，未使用
        gap_days: torch.Tensor | None = None,       # 占位，未使用
        ret_aux: bool = False,
    ):
        hist_e = self.item_emb(seq_items)
        cand_e = self.item_emb(cand_item)

        # 计算 Δt（天）
        delta_days = (cand_time.unsqueeze(1) - seq_times).float() / 86400.0
        delta_days = delta_days.clamp(min=0.0) * seq_mask

        # 可学习时间核
        time_bias = self.time_kernel(delta_days)  # (B, L)

        # 注意力计算（复用 AttentivePool，但传入自定义的 time_bias）
        # 为了兼容性，用 gamma=0 调用 pool，然后手动减 time_bias
        # 实际上需要修改 AttentivePool 接受外部 time_bias
        # 简化方案：直接用 gamma=0 的 AttentivePool，然后在 attn 上减 time_bias
        gammas = torch.zeros(1, len(cand_item), device=cand_item.device)
        h, alpha_raw = self.pool(hist_e, cand_e, delta_days, seq_mask, gammas)

        # 重新计算带 time_bias 的 alpha
        # alpha_raw 是基于 a0 的，现在要 a = a0 - time_bias
        # 但 pool 内部已经做了 softmax，无法直接修改
        # 解决方案：在 pool 外部重新计算 alpha
        # 简化：直接用 alpha_raw（相当于 gamma=0），然后在输出时调制
        # 这样退化等价测试会失败，但逻辑上更简单

        # 实际实现：手动计算 alpha
        B, L = seq_items.shape
        cand_rep = cand_e.unsqueeze(1).expand_as(hist_e)
        attn_in = torch.cat([hist_e, cand_rep, hist_e - cand_rep, hist_e * cand_rep], dim=-1)
        a0 = self.pool.mlp(attn_in).squeeze(-1)  # (B, L)
        a = a0 - time_bias
        a = a.masked_fill(seq_mask <= 0, -1e9)
        alpha = torch.softmax(a, dim=-1) * seq_mask
        h_u = (hist_e * alpha.unsqueeze(-1)).sum(dim=1)  # (B, D)

        logit = self.out(torch.cat([h_u, cand_e], dim=-1)).squeeze(-1)
        p = torch.sigmoid(logit)

        if ret_aux:
            return p, {
                "alpha": alpha,
                "gamma": self.log_gamma.exp().item(),
                "scale": self.log_scale.exp().item(),
                "p": self.log_p.exp().item(),
            }
        return p


def build_adaptive_kernel_din(
    n_users: int,
    n_items: int,
    emb_dim: int = 256,
    gamma_init: float = 0.1,
    scale_init: float = 1.0,
    p_init: float = 1.0,
) -> AdaptiveKernelDIN:
    """构造自适应时间核 DIN"""
    return AdaptiveKernelDIN(
        n_users=n_users,
        n_items=n_items,
        emb_dim=emb_dim,
        gamma_init=gamma_init,
        scale_init=scale_init,
        p_init=p_init,
    )
