"""第四章排序模型：DIN → Temporal-DIN → 用户自适应 → MSTA → BA-DIN

变体（2026-12-05 决策，见 docs/decisions.md 与 docs/todo 创新决策文档）

    din              a = a0                        无时间偏置
    temporal_din     a = a0 - γ·Δt，γ = 0.1（全局）  第三章已验证的模型
    temporal_adaptive  a = a0 - γ_u·Δt，γ_u = ln2/gap_u   单尺度、逐用户
    msta             K 个尺度（近因 / 长周期 / 相对时钟）+ 候选感知门控
    ba_din           行为感知 DIN：加入行为类型嵌入和信任度门控

所有变体共用同一个 AttentivePool 与同一个输出 MLP，只有 logits 的偏置与融合方式不同，
因此 A0/A1/A2 的退化等价是结构性的（见 tests/test_rank_layers.py）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rank.layers import (
    AttentivePool,
    CandidateGatedFusion,
    delta_days_from_times,
    gamma_relative,
)

GAMMA_RECENCY = 0.1          # 验证集已验证（din_review: val +0.69%, test +0.76%）
GAMMA_LONG = 4.56e-4         # S0-b λ₀，半衰期 1520.5 天
SCALE_NAMES = ("recency", "long", "relative")


class RankModel(nn.Module):
    """统一实现；由 variant 决定尺度集合与融合方式。"""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 64,
        variant: str = "msta",
        scales: tuple[str, ...] = SCALE_NAMES,
        gamma_recency: float = GAMMA_RECENCY,
        gamma_long: float = GAMMA_LONG,
        use_gate: bool = True,
    ):
        super().__init__()
        if variant not in {"din", "temporal_din", "temporal_adaptive", "msta"}:
            raise ValueError(f"未知 variant: {variant}")
        self.variant = variant
        self.emb_dim = emb_dim
        self.use_gate = use_gate

        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.item_emb.weight, std=0.01)

        self.pool = AttentivePool(emb_dim)
        self.out = nn.Sequential(
            nn.Linear(2 * emb_dim, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

        # 尺度集合
        if variant == "din":
            self.scales: tuple[str, ...] = ()
        elif variant in {"temporal_din", "temporal_adaptive"}:
            self.scales = ("recency",) if variant == "temporal_din" else ("relative",)
        else:
            self.scales = tuple(scales)
            if not self.scales:
                raise ValueError("msta 至少需要一个尺度")
            unknown = set(self.scales) - set(SCALE_NAMES)
            if unknown:
                raise ValueError(f"未知尺度: {sorted(unknown)}")

        self.gamma_recency = gamma_recency
        self.gamma_long = gamma_long
        self.n_scales = len(self.scales)
        self.gate = CandidateGatedFusion(self.n_scales, emb_dim) if use_gate and self.n_scales > 1 else None

    # ------------------------------------------------------------------ 尺度偏置
    def scale_gammas(self, gap_days: torch.Tensor) -> torch.Tensor:
        """(B,) → (K, B) 每个样本在各尺度下的 γ。"""
        cols = []
        for name in self.scales:
            if name == "recency":
                cols.append(torch.full_like(gap_days, self.gamma_recency))
            elif name == "long":
                cols.append(torch.full_like(gap_days, self.gamma_long))
            elif name == "relative":
                cols.append(gamma_relative(gap_days))
            else:  # pragma: no cover - 构造时已校验
                raise ValueError(name)
        return torch.stack(cols, dim=0)

    def forward(
        self,
        seq_items: torch.Tensor,     # (B, L)
        seq_times: torch.Tensor,     # (B, L)
        seq_mask: torch.Tensor,      # (B, L) float
        cand_item: torch.Tensor,     # (B,)
        cand_time: torch.Tensor,     # (B,)
        gap_days: torch.Tensor,      # (B,)
        ret_aux: bool = False,
    ):
        hist_e = self.item_emb(seq_items)
        cand_e = self.item_emb(cand_item)
        delta = delta_days_from_times(cand_time, seq_times, seq_mask)

        if not self.scales:
            # DIN：γ≡0，与 AttentivePool 的 K=1 路径同式
            gammas = torch.zeros(1, len(cand_item), device=cand_item.device)
        else:
            gammas = self.scale_gammas(gap_days)

        h, alpha = self.pool(hist_e, cand_e, delta, seq_mask, gammas)   # (K,B,D)

        if self.gate is not None:
            h_u, gate_w = self.gate(h, cand_e)
        else:
            if not self.scales:
                h_u = h[0]                       # DIN：K=1
            elif self.n_scales == 1:
                h_u = h[0]                       # 单尺度：不做平均（mean 会引入额外舍入）
            else:
                h_u = h.mean(dim=0)              # MSTA 等权
            gate_w = torch.full((len(cand_item), max(self.n_scales, 1)),
                                1.0 / max(self.n_scales, 1),
                                device=cand_item.device)

        logit = self.out(torch.cat([h_u, cand_e], dim=-1)).squeeze(-1)
        p = torch.sigmoid(logit)

        if ret_aux:
            return p, {"alpha": alpha, "gate": gate_w, "gammas": gammas}
        return p


# --------------------------------------------------------------------------- 工厂
def build_model(variant: str, n_users: int, n_items: int, **kw) -> RankModel:
    """按代号构造变体。

    a0 din / a1 temporal_din / a2 temporal_adaptive / a3 msta(no gate)
    a4 msta / a5 msta - relative / a6 msta - long / a7 msta - recency
    """
    presets = {
        "a0": dict(variant="din"),
        "a1": dict(variant="temporal_din", use_gate=False),
        "a2": dict(variant="temporal_adaptive", use_gate=False),
        "a3": dict(variant="msta", use_gate=False),
        "a4": dict(variant="msta", use_gate=True),
        "a5": dict(variant="msta", use_gate=True, scales=("recency", "long")),
        "a6": dict(variant="msta", use_gate=True, scales=("recency", "relative")),
        "a7": dict(variant="msta", use_gate=True, scales=("long", "relative")),
    }
    if variant not in presets:
        raise ValueError(f"未知变体代号: {variant}（可选 {sorted(presets)}）")
    cfg = dict(presets[variant])
    variant_name = cfg.pop("variant")
    cfg = {**cfg, **kw}          # 调用方显式参数覆盖预设（测试要关掉门控等）
    return RankModel(n_users, n_items, variant=variant_name, **cfg)


VARIANT_LABELS = {
    "a0": "DIN",
    "a1": "Temporal-DIN（全局 γ=0.1）",
    "a2": "用户自适应单尺度（γ_u=ln2/gap_u）",
    "a3": "MSTA 等权（无门控）",
    "a4": "MSTA + 门控（完整模型）",
    "a5": "MSTA − 相对时钟尺度",
    "a6": "MSTA − 长周期尺度",
    "a7": "MSTA − 近因尺度",
}