"""
serving.core.rank — CoDe-DIN 排序（论文 4.3、5.4.3）。

推理结构与 DIN 完全一致（论文 4.3.2）：
- item_emb: (25848, 256) 物品嵌入
- pool: AttentivePool（4D 拼接 → MLP → softmax → 加权求和）
- out: Linear→ReLU→Linear（h_u ⊕ cand_e → logit → sigmoid）

在线推理：
- 输入：用户历史序列（≤50 条）+ 100 个候选物品
- 输出：100 个偏好概率，取前 20 作为推荐结果
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_FILL = -1e9


class AttentivePool(nn.Module):
    """候选感知注意力聚合（与 rank/layers.py:29 完全一致）。"""

    def __init__(self, emb_dim: int, hidden: int = 128, mid: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * emb_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, mid), nn.ReLU(),
            nn.Linear(mid, 1),
        )

    def forward(
        self,
        hist_e: torch.Tensor,      # (B, L, D) 历史嵌入
        cand_e: torch.Tensor,      # (B, D) 候选嵌入
        delta_days: torch.Tensor,  # (B, L) 时间差
        mask: torch.Tensor,        # (B, L) 有效位掩码
        scales: torch.Tensor,      # (K, B) 各尺度衰减率；DIN/CoDe-DIN 用 (0, B) 的空张量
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


class CoDeDINRanker(nn.Module):
    """CoDe-DIN 排序模型（推理路径，与 CLDIN 完全一致）。"""

    def __init__(self, n_items: int, emb_dim: int = 256):
        super().__init__()
        self.emb_dim = emb_dim
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.pool = AttentivePool(emb_dim)
        self.out = nn.Sequential(
            nn.Linear(2 * emb_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    @torch.no_grad()
    def forward(
        self,
        seq_items: torch.Tensor,     # (B, L) 历史物品索引
        seq_times: torch.Tensor,     # (B, L) 历史时间戳（秒）
        cand_items: torch.Tensor,    # (B,) 候选物品索引
        cand_times: torch.Tensor,    # (B,) 候选时间戳（秒）
        seq_mask: torch.Tensor,      # (B, L) 有效位掩码 float
    ) -> torch.Tensor:
        """
        Returns:
            p: (B,) 偏好概率
        """
        hist_e = self.item_emb(seq_items)  # (B, L, D)
        cand_e = self.item_emb(cand_items)  # (B, D)

        # 时间差（天）
        delta = (cand_times.unsqueeze(-1) - seq_times) / 86400.0  # (B, L)
        delta = delta.clamp(min=0)
        delta = delta * seq_mask  # 无效位归零

        # DIN 推理：scales 为空（K=0），等价于不考虑时间衰减
        gammas = torch.zeros(1, len(cand_items), device=cand_items.device)  # (K=1, B)
        # 实际上 K=0 更准确，但 einsum 不支持 K=0，用 K=1 + γ=0 等价
        h, alpha = self.pool(hist_e, cand_e, delta, seq_mask, gammas)  # (1, B, D)
        h_u = h[0]  # (B, D)

        logit = self.out(torch.cat([h_u, cand_e], dim=-1)).squeeze(-1)
        return torch.sigmoid(logit)


def load_ranker(state_dict: dict, n_items: int, emb_dim: int = 256) -> CoDeDINRanker:
    """从 state_dict 加载排序模型。"""
    model = CoDeDINRanker(n_items, emb_dim)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def rank_candidates(
    ranker: CoDeDINRanker,
    user_history: list[tuple[int, float]],  # [(item_idx, timestamp), ...]
    candidate_items: list[int],
    cand_time: float,  # 候选时间戳（秒），用最近交互时间
    max_seq: int = 50,
) -> list[tuple[int, float]]:
    """对候选物品排序（批量推理）。

    Args:
        ranker: 排序模型
        user_history: [(item_idx, timestamp), ...] 按时间升序
        candidate_items: 候选物品索引
        cand_time: 候选时间戳（用于计算 delta）
        max_seq: 最大序列长度（默认 50）

    Returns:
        [(item_idx, prob), ...] 按概率降序
    """
    # 截断历史（取最近 max_seq 条）
    hist = user_history[-max_seq:] if len(user_history) > max_seq else user_history
    L = len(hist)

    if L == 0:
        # 无历史，所有候选等概率
        return [(c, 0.5) for c in candidate_items]

    N = len(candidate_items)

    # 构造 tensor
    seq_items = torch.tensor([[h[0] for h in hist]], dtype=torch.long).expand(N, -1)  # (N, L)
    seq_times = torch.tensor([[h[1] for h in hist]], dtype=torch.float32).expand(N, -1)  # (N, L)
    cand_items = torch.tensor(candidate_items, dtype=torch.long)  # (N,)
    cand_times = torch.tensor([cand_time] * N, dtype=torch.float32)  # (N,)
    seq_mask = torch.ones(N, L, dtype=torch.float32)  # (N, L)

    # 批量推理
    probs = ranker(seq_items, seq_times, cand_items, cand_times, seq_mask)  # (N,)
    probs_np = probs.numpy()

    # 排序
    ranked = sorted(
        [(candidate_items[i], float(probs_np[i])) for i in range(N)],
        key=lambda x: x[1],
        reverse=True,
    )

    return ranked
