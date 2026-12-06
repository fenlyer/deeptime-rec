"""第四章防守基线：DMR 与 AT4CTR 的同协议复现（S2，调研报告 6.1）

复现口径（与 CL-DIN 严格公平）
----
- 前向与 DIN/CLDIN 完全一致（复用 CLDIN 结构），全部辅助头只在训练期存在，
  推理零新增参数、零延迟——与 AT4CTR 原文的卖点一致。
- 同容量 emb_dim、同 λ=0.1（辅助损失权重）、同 τ=0.2，不单独调参。

方法差异（这是答辩"与 DMR/AT4CTR 有什么区别"的答案核心）
----
    a11  DMR（AAAI 2020，简化版）
         辅助匹配：m(u,i) = h_u · e_i（内积，无投影），
         点态 BCE 监督（正对→1、批内其他样本的目标物品→0）。
         与 InfoNCE 的区别：无 softmax 归一化、无温度、逐对独立。

    a12  AT4CTR-UIM（AAAI 2024 的第一个辅助任务）
         对称两向 InfoNCE + 投影头：
             z_u = proj_u(h_u),  z_i = proj_i(e_i)
             L_uim = 0.5·[InfoNCE(z_u → z_i) + InfoNCE(z_i → z_u)]
         与 CL-DIN 的区别：对称、有投影头。CL-DIN = 单向 UIM（无投影），
         这正是调研报告指出的撞车点，用数字说话。

    a13  AT4CTR-UIM+NIP（完整版）
         a12 + NIP：因果自注意力对序列编码，在每个位置预测下一物品，
         与真实下一物品的内积构成批内 InfoNCE。
         NIP 引入一层自注意力参数（训练期），按零参数原则预期掉点——
         这本身是边界分析的一部分。

推理零开销：UIM 投影头与 NIP 注意力层均在训练结束后丢弃（eval 时主路径
不经过它们）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rank.layers import AttentivePool, delta_days_from_times

TAU = 0.2


# --------------------------------------------------------------------------- 前向
class AuxDIN(nn.Module):
    """DIN 前向 + 可选训练期辅助头（UIM 投影头 / NIP 因果注意力）。

    forward 返回 (p, h_u, aux)：
        p     主路径打分（与 CLDIN 完全一致）
        h_u   用户池化表示
        aux   dict，含 NIP 的逐位置预测（仅 need_nip 时非空）
    """

    def __init__(self, n_users: int, n_items: int, emb_dim: int = 256,
                 use_uim: bool = False, use_nip: bool = False):
        super().__init__()
        self.emb_dim = emb_dim
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        self.pool = AttentivePool(emb_dim)
        self.out = nn.Sequential(
            nn.Linear(2 * emb_dim, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

        self.use_uim = use_uim
        self.use_nip = use_nip

        if use_uim:
            # AT4CTR 的投影头（训练期临时参数，推理丢弃）
            self.proj_u = nn.Sequential(
                nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
            self.proj_i = nn.Sequential(
                nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
        if use_nip:
            # AT4CTR-NIP：因果自注意力（训练期辅助，推理丢弃）
            self.nip_attn = nn.MultiheadAttention(emb_dim, num_heads=2, batch_first=True)
            self.nip_ln = nn.LayerNorm(emb_dim)

    def forward(self, seq_items, seq_times, seq_mask, cand_item, cand_time,
                seq_behaviors=None, gap_days=None, need_nip=False):
        hist_e = self.item_emb(seq_items)
        cand_e = self.item_emb(cand_item)
        delta = delta_days_from_times(cand_time, seq_times, seq_mask)
        gammas = torch.zeros(1, len(cand_item), device=cand_item.device)
        h, _ = self.pool(hist_e, cand_e, delta, seq_mask, gammas)
        h_u = h[0]

        logit = self.out(torch.cat([h_u, cand_e], dim=-1)).squeeze(-1)
        p = torch.sigmoid(logit)

        aux = {}
        if need_nip and self.use_nip:
            # 因果自注意力：位置 j 只能看到 <= j（含自身）
            L = seq_items.shape[1]
            causal = torch.triu(
                torch.ones(L, L, device=seq_items.device, dtype=torch.bool),
                diagonal=1)
            key_padding = seq_mask < 0.5                     # (B, L) True=pad
            nip_out, _ = self.nip_attn(hist_e, hist_e, hist_e,
                                       attn_mask=causal,
                                       key_padding_mask=key_padding,
                                       need_weights=False)
            aux["nip_repr"] = self.nip_ln(nip_out)           # (B, L, D)
        return p, h_u, aux

    # ---------------------------------------------------------------- UIM
    def uim_loss(self, h_u: torch.Tensor, cand_e: torch.Tensor,
                 labels: torch.Tensor, tau: float = TAU) -> torch.Tensor:
        """对称两向 InfoNCE（带投影头），只用正样本锚点。"""
        pos = labels > 0.5
        if int(pos.sum()) < 2:
            return torch.zeros((), device=h_u.device)
        z_u = F.normalize(self.proj_u(h_u[pos]), dim=-1)
        z_i = F.normalize(self.proj_i(cand_e[pos]), dim=-1)
        P = z_u.shape[0]
        target = torch.arange(P, device=z_u.device)

        sim_ui = z_u @ z_i.t() / tau                        # u → i
        sim_iu = z_i @ z_u.t() / tau                        # i → u
        return 0.5 * (F.cross_entropy(sim_ui, target)
                      + F.cross_entropy(sim_iu, target))

    # ---------------------------------------------------------------- NIP
    def nip_loss(self, nip_repr: torch.Tensor, seq_items: torch.Tensor,
                 seq_mask: torch.Tensor, tau: float = TAU) -> torch.Tensor:
        """下一物品预测：位置 j 的表示与 e_{item_{j+1}} 对齐，批内其他位置做负例。

        实现：对每个样本，用其**序列的真实下一物品**（seq 中 j+1 位）作为正例；
        负例取批内所有样本序列中出现的物品（in-batch negatives）。
        pad 位置不参与。
        """
        B, L, D = nip_repr.shape
        # 有效转移对：位置 j 与 j+1 都有效
        valid = (seq_mask[:, :-1] > 0.5) & (seq_mask[:, 1:] > 0.5)   # (B, L-1)
        if not bool(valid.any()):
            return torch.zeros((), device=nip_repr.device)
        pred = nip_repr[:, :-1][valid]                       # (N, D) 位置 j 的预测表示
        nxt = self.item_emb(seq_items[:, 1:][valid])         # (N, D) j+1 的物品嵌入
        # 批内负例：所有 next 物品的嵌入（去重不必，InfoNCE 天然处理）
        neg_pool = nxt.detach()                              # (N, D)
        sim = pred @ F.normalize(neg_pool, dim=-1).t() / tau
        # 正对是对角线
        pos_row = torch.arange(len(pred), device=pred.device)
        # 同一转移的下一物品可能重复出现（同批两个用户买同物）→ 逐行排除自身，
        # 重复物品构成假负例风险，此处与 CL-DIN 协议一致，不做额外处理
        return F.cross_entropy(sim, pos_row)


# --------------------------------------------------------------------------- DMR
def dmr_match_loss(h_u: torch.Tensor, cand_e: torch.Tensor,
                   labels: torch.Tensor) -> torch.Tensor:
    """DMR 辅助匹配（AAAI 2020 简化版）：内积 + 点态 BCE。

    m(u,i) = h_u · e_i；正样本对监督为 1，批内其他**正样本锚点**的目标物品为 0。
    与 InfoNCE 的区别：无 softmax、无温度、逐对独立监督。
    """
    pos = labels > 0.5
    P = int(pos.sum())
    if P < 2:
        return torch.zeros((), device=h_u.device)
    h_pos = h_u[pos]                     # (P, D)
    e_pos = cand_e[pos]                  # (P, D)
    m = h_pos @ e_pos.t()                # (P, P) 对角线为正对
    eye = torch.eye(P, device=m.device, dtype=torch.bool)
    y = eye.float()
    return F.binary_cross_entropy_with_logits(m, y)


# --------------------------------------------------------------------------- 工厂
def build_aux_din(variant: str, n_users: int, n_items: int, emb_dim: int = 256):
    """a11 = DMR；a12 = AT4CTR-UIM；a13 = AT4CTR-UIM+NIP。"""
    if variant == "a11":
        return AuxDIN(n_users, n_items, emb_dim)
    if variant == "a12":
        return AuxDIN(n_users, n_items, emb_dim, use_uim=True)
    if variant == "a13":
        return AuxDIN(n_users, n_items, emb_dim, use_uim=True, use_nip=True)
    raise ValueError(f"未知变体: {variant}")
