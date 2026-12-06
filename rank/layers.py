"""第四章排序模型的时间注意力层

设计（2026-12-05 决策）
----
    a0_j  = MLP([e_j, e_c, e_j - e_c, e_j ⊙ e_c])        候选感知注意力 logit（DIN 原式）
    a_k,j = a0_j - γ_k · Δt_j                             为每个时间尺度加一个偏置
    α_k   = masked_softmax_j(a_k)                         掩码按实际序列长度
    h_k   = Σ_j α_k,j · e_j
    h     = Σ_k g_k · h_k,  g = softmax(W [h_s; h_l; h_r; e_c])

退化性质（tests/test_rank_layers.py 逐位验证）
    - 单尺度 → 标准 Temporal-DIN
    - 三尺度取同一个 γ → 门控混合退化为恒等（与单尺度逐位相同）
    - 门控取 one-hot → 与对应单尺度逐位相同
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SECONDS_PER_DAY = 86400.0
MASK_FILL = -1e9


class AttentivePool(nn.Module):
    """候选感知注意力聚合（DIN 的 attentive pooling）。

    logits: (B, L, D) 历史嵌入, cand: (B, D), delta_days: (B, L), mask: (B, L)
    scales: (K,) 各尺度衰减率 γ；返回 (K, B, D) 各尺度下的用户表示。
    """

    def __init__(self, emb_dim: int, hidden: int = 128, mid: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * emb_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, mid), nn.ReLU(),
            nn.Linear(mid, 1),
        )

    def forward(
        self,
        hist_e: torch.Tensor,
        cand_e: torch.Tensor,
        delta_days: torch.Tensor,
        mask: torch.Tensor,
        scales: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, seq_len, dim = hist_e.shape
        cand_rep = cand_e.unsqueeze(1).expand_as(hist_e)
        attn_in = torch.cat([hist_e, cand_rep, hist_e - cand_rep, hist_e * cand_rep], dim=-1)
        a0 = self.mlp(attn_in).squeeze(-1)                       # (B, L)

        # (K, B, L) = a0 - γ_k · Δt；scales 是 (K, B)，需补最后一维再广播
        a = a0.unsqueeze(0) - scales.unsqueeze(-1) * delta_days.unsqueeze(0)

        mask_b = mask.unsqueeze(0).expand_as(a)
        a = a.masked_fill(mask_b <= 0, MASK_FILL)
        alpha = torch.softmax(a, dim=-1) * mask_b                 # (K, B, L)

        h = torch.einsum("kbl,bld->kbd", alpha, hist_e)           # (K, B, D)
        return h, alpha


class CandidateGatedFusion(nn.Module):
    """候选感知门控：g = softmax(W [h_1..h_K, e_c])。

    最后一层零初始化 → 初始 g 为均匀分布，训练起点不偏向任何尺度。
    """

    def __init__(self, n_scales: int, emb_dim: int):
        super().__init__()
        self.proj = nn.Linear(n_scales * emb_dim + emb_dim, n_scales)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, cand_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h: (K, B, D) → (B, D), (B, K)。"""
        k, b, dim = h.shape
        flat = h.permute(1, 0, 2).reshape(b, k * dim)
        g = torch.softmax(self.proj(torch.cat([flat, cand_e], dim=-1)), dim=-1)  # (B, K)
        fused = torch.einsum("bk,kbd->bd", g, h)
        return fused, g


def delta_days_from_times(
    cand_time: torch.Tensor, seq_times: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Δt（天），clamp 到 ≥ 0；被掩码的位置置 0（不会参与 softmax）。"""
    delta = (cand_time.unsqueeze(1) - seq_times).float() / SECONDS_PER_DAY
    delta = delta.clamp(min=0.0)
    return delta * mask


def gamma_relative(gap_days: torch.Tensor, half_life_scale: float = 1.0) -> torch.Tensor:
    """用户自适应衰减率 γ_r = ln2 / gap_u（gap 已 clip 在 [1, 5000] 天）。

    语义：在自己的典型交互间隔上，历史权重衰减到一半。
    half_life_scale=0.5 时半衰期为 gap/2（更贴近近因），1.0 为标准版。
    """
    return math.log(2.0) * half_life_scale / gap_days