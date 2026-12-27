"""第四章 P0 创新模块：假负例感知 / 采样去偏 / 共现引导的对比目标

设计约束（CLAUDE.md 复核校验 + memory「改代码先做退化等价测试」）
----
- **前向零改动**：复用 rank/models/cl_din.CLDIN，参数与计算图完全不变；
  本模块只替换训练期的对比损失。
- **退化等价**：ContrastiveConfig() 全默认（所有开关关闭）时，
  debiased_contrastive_loss 与 cl_din.contrastive_loss 逐位相同（tests 固化）。
- **训练集 only**：用户历史、ItemKNN 共现表、物品频率一律只用 train.parquet 构建。

变体（docs/plan/ch4_p0_innovation_plan_20261206.md）
----
    a15  D1-a 硬屏蔽：分母剔除「同目标物品」与「锚点用户训练历史」中的负例
    a16  D1-b 多正例：物品→用户方向，同目标物品的其他用户表示作为额外正例（SupCon）
    a17  D1-c 软去偏：分母各项乘 w=1-sim_knn(i_b, i_k)
    a18  D2   logQ：s' = s - log q_i（k≠b）
    a19  D3   共现引导物品侧对比：e_b 与 ItemKNN 近邻 e_n(b) 对齐

记号：批内正样本锚点集 {1..P}，第 b 个锚点用户 u_b、目标物品 i_b，
DIN 池化用户表示 h_b，物品嵌入 e_b，s_bk = cos(h_b, e_k)/τ。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TAU = 0.2          # 与 cl_din.TAU 一致
NEG_INF = -1e9


# --------------------------------------------------------------------------- 配置
@dataclass(frozen=True)
class ContrastiveConfig:
    """对比损失的开关集合。全 False 时退化为标准批内 InfoNCE。"""

    mask_dup: bool = False        # D1-a：剔除同目标物品的批内负例
    mask_hist: bool = False       # D1-a：剔除锚点用户训练历史中的批内负例
    multi_pos: bool = False       # D1-b：物品→用户方向的多正例（SupCon）
    multi_pos_mode: str = "replace"   # replace（单方向）/ add（与 u→i 相加）
    soft_knn: bool = False        # D1-c：按 1-sim_knn 软降权
    logq: bool = False            # D2：流行度采样偏差校正
    cooc_item: bool = False       # D3：物品侧共现对比
    cooc_k: int = 10              # D3 近邻采样数
    cooc_weight: float = 0.0      # D3 的 μ（0 表示不启用，由训练循环传入）

    def any_enabled(self) -> bool:
        return any((self.mask_dup, self.mask_hist, self.multi_pos,
                    self.soft_knn, self.logq, self.cooc_item))


# --------------------------------------------------------------------------- 查表
class BatchTables:
    """训练期常量表的 GPU 副本（用户历史、ItemKNN 近邻、log q）。

    只在训练开始前构造一次；每个 batch 只用它们做张量运算，不产生 CPU 往返。
    """

    def __init__(self, hist_pad: torch.Tensor, hist_len: torch.Tensor,
                 knn_items: torch.Tensor, knn_sims: torch.Tensor,
                 log_q: torch.Tensor, n_items: int):
        self.hist_pad = hist_pad      # (n_users, L) int64，右侧对齐，pad=0
        self.hist_len = hist_len      # (n_users,) int64
        self.knn_items = knn_items    # (n_items, K) int64，-1 表示无近邻
        self.knn_sims = knn_sims      # (n_items, K) float32，值域 [0,1]
        self.log_q = log_q            # (n_items,) float32，log(训练集物品频率)
        self.n_items = n_items


def build_tables(train_df, n_users: int, n_items: int, max_seq: int = 50,
                 knn_k: int = 10, device="cuda") -> BatchTables:
    """从训练集构造 BatchTables。

    用户历史按 timestamp 升序取最近 max_seq 条（与 pad_sequences 口径一致）。
    ItemKNN 用物品×物品余弦（train-only），取每物品 top-knn_k 近邻与相似度。
    """
    import scipy.sparse as sp

    # ---- 用户历史（右侧对齐，pad=0；item 0 是合法物品，用 hist_len 判定有效位）
    hist_pad = np.zeros((n_users, max_seq), dtype=np.int64)
    hist_len = np.zeros(n_users, dtype=np.int64)
    df = train_df.sort_values(["user_idx", "timestamp"], kind="stable")
    for u, g in df.groupby("user_idx", sort=True):
        items = g["item_idx"].to_numpy(np.int64)[-max_seq:]
        hist_pad[int(u), -len(items):] = items
        hist_len[int(u)] = len(items)

    # ---- ItemKNN 余弦相似度
    X = sp.csr_matrix((np.ones(len(train_df), np.float32),
                       (train_df.user_idx.to_numpy(np.int64),
                        train_df.item_idx.to_numpy(np.int64))),
                      shape=(n_users, n_items))
    Xt = X.T.tocsr()
    norm = np.sqrt(np.asarray(Xt.multiply(Xt).sum(1)).ravel())
    norm[norm == 0] = 1.0
    Xn = sp.diags(1.0 / norm) @ Xt
    S = (Xn @ Xn.T).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()

    knn_items = np.full((n_items, knn_k), -1, dtype=np.int64)
    knn_sims = np.zeros((n_items, knn_k), dtype=np.float32)
    S = S.tocsr()
    for i in range(n_items):
        lo, hi = S.indptr[i], S.indptr[i + 1]
        if hi == lo:
            continue
        idx, val = S.indices[lo:hi], S.data[lo:hi]
        if len(idx) > knn_k:
            top = np.argpartition(-val, knn_k)[:knn_k]
            idx, val = idx[top], val[top]
        # 按相似度降序，便于复现与调试
        order = np.argsort(-val)
        idx, val = idx[order], val[order]
        knn_items[i, :len(idx)] = idx
        knn_sims[i, :len(idx)] = val

    # ---- 物品频率（训练集正样本口径 = 全部训练交互）
    counts = np.bincount(train_df.item_idx.to_numpy(np.int64), minlength=n_items).astype(np.float64)
    q = counts / counts.sum()
    q[q <= 0] = 1.0 / counts.sum()          # 未出现物品给最小频率，避免 log(0)
    log_q = np.log(q).astype(np.float32)

    to = lambda a: torch.as_tensor(a, device=device)
    return BatchTables(
        hist_pad=to(hist_pad), hist_len=to(hist_len),
        knn_items=to(knn_items), knn_sims=to(knn_sims),
        log_q=to(log_q), n_items=n_items,
    )


# --------------------------------------------------------------------------- 掩码
def same_item_mask(items: torch.Tensor) -> torch.Tensor:
    """(P,P) bool：mask[b,k] = (i_k == i_b) 且 k≠b。"""
    m = items[:, None] == items[None, :]
    m.fill_diagonal_(False)
    return m


def history_mask(users: torch.Tensor, items: torch.Tensor,
                 tables: BatchTables) -> torch.Tensor:
    """(P,P) bool：mask[b,k] = 物品 i_k 出现在用户 u_b 的训练历史中，且 k≠b。

    历史右侧对齐并 pad=0，用 hist_len 限定有效位；item 0 是合法物品，
    因此对 pad 位的比较结果必须丢弃。
    """
    P = len(items)
    hp = tables.hist_pad[users]                      # (P, L)
    hl = tables.hist_len[users]                      # (P,)
    # 有效位掩码 (P, L)
    L = hp.shape[1]
    pos = torch.arange(L, device=hp.device)[None, :]
    valid = pos >= (L - hl[:, None])                 # (P, L)
    hit = (hp[:, None, :] == items[None, :, None]) & valid[:, None, :]   # (P,P,L)
    m = hit.any(dim=-1)                              # (P,P)
    m.fill_diagonal_(False)
    del hit
    return m


def knn_soft_weights(items: torch.Tensor, tables: BatchTables) -> torch.Tensor:
    """(P,P) float：w[b,k] = 1 - sim_knn(i_b, i_k)，未命中的对为 1。"""
    P = len(items)
    nb = tables.knn_items[items]                     # (P, K)
    sv = tables.knn_sims[items]                      # (P, K)
    valid = nb >= 0
    w = torch.ones((P, P), device=items.device, dtype=torch.float32)
    for r in range(nb.shape[1]):
        match = (nb[:, r:r + 1] == items[None, :]) & valid[:, r:r + 1]   # (P,P)
        # 按列（批内负例）降权
        w = torch.where(match, 1.0 - sv[:, r:r + 1], w)
    w.fill_diagonal_(1.0)
    return w


# --------------------------------------------------------------------------- 损失
def _log_q_adjust(sim: torch.Tensor, items: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """D2：s'_bk = s_bk - log q_{i_k}（k≠b），对角线复原。"""
    adj = sim - log_q[items][None, :]
    d = torch.arange(sim.shape[0], device=sim.device)
    adj[d, d] = sim[d, d]          # 对角线（正对）不参与校正
    return adj


def _masked_softmax_loss(sim: torch.Tensor, mask: torch.Tensor | None,
                         weights: torch.Tensor | None) -> torch.Tensor:
    """按行做 InfoNCE：对角线为正例，mask 掉的位置置 -inf，weights 乘进负例指数项。"""
    P = sim.shape[0]
    sim = sim.clone()
    if mask is not None:
        sim = sim.masked_fill(mask, NEG_INF)
    if weights is not None:
        # 全 0 权重会导致 logsumexp 无定义：以极小值兜底（该行负例几乎全被降权）
        logw = torch.log(weights.clamp_min(1e-6))
        logw = logw.masked_fill(torch.eye(P, dtype=torch.bool, device=sim.device), 0.0)
        sim = sim + logw
    target = torch.arange(P, device=sim.device)
    return F.cross_entropy(sim, target)


def multi_positive_loss(sim_iu: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
    """D1-b：物品→用户方向的 SupCon（同目标物品的其他用户即为额外正例）。

    对锚点 b（物品 i_b 对用户 h_b）：正例集 P(b) = {j : i_j == i_b, j≠b}。
    无同组正例的锚点跳过（与 SupCon 的标准做法一致）。
    """
    P = sim_iu.shape[0]
    same = (items[:, None] == items[None, :])
    same.fill_diagonal_(False)
    pos_cnt = same.sum(1)                                # (P,)
    keep = pos_cnt > 0
    if not bool(keep.any()):
        return torch.zeros((), device=sim_iu.device)
    log_denom = torch.logsumexp(sim_iu, dim=1)           # (P,)
    # 每个锚点：-(1/|P(b)|) Σ_{j∈P(b)} [s_bj - log_denom_b]
    numer = (sim_iu * same).sum(1) / pos_cnt.clamp_min(1)
    loss_b = -(numer - log_denom)
    return loss_b[keep].mean()


def debiased_contrastive_loss(
    h_u: torch.Tensor,            # (B, D) 用户表示（仅正样本参与）
    cand_e: torch.Tensor,         # (B, D) 候选物品嵌入
    labels: torch.Tensor,         # (B,)
    users: torch.Tensor,          # (B,) 全局用户 id
    items: torch.Tensor,          # (B,) 全局物品 id
    cfg: ContrastiveConfig,
    tables: BatchTables,
    item_emb: torch.nn.Embedding | None = None,
    tau: float = TAU,
) -> torch.Tensor:
    """统一入口：返回对比损失（标量）。cfg 全默认时与 cl_din.contrastive_loss 逐位相同。"""
    pos = labels > 0.5
    if int(pos.sum()) < 2:
        return torch.zeros((), device=h_u.device)

    h_pos = F.normalize(h_u[pos], dim=-1)
    e_pos_un = cand_e[pos]                     # (P,D) 未归一化，供 D3 复用
    e_pos = F.normalize(e_pos_un, dim=-1)
    u_pos = users[pos]
    i_pos = items[pos]
    P = h_pos.shape[0]

    # ---- u→i 方向（CL-DIN 的原始方向）
    sim = h_pos @ e_pos.t() / tau                        # (P,P)

    if cfg.logq:
        sim = _log_q_adjust(sim, i_pos, tables.log_q)

    mask = None
    if cfg.mask_dup or cfg.mask_hist:
        mask = torch.zeros((P, P), dtype=torch.bool, device=sim.device)
        if cfg.mask_dup:
            mask |= same_item_mask(i_pos)
        if cfg.mask_hist:
            mask |= history_mask(u_pos, i_pos, tables)

    weights = knn_soft_weights(i_pos, tables) if cfg.soft_knn else None

    loss_ui = _masked_softmax_loss(sim, mask, weights)

    # ---- D1-b：物品→用户方向
    if cfg.multi_pos:
        sim_iu = e_pos @ h_pos.t() / tau
        loss_iu = multi_positive_loss(sim_iu, i_pos)
        if cfg.multi_pos_mode == "replace":
            loss_ui = loss_iu
        else:
            loss_ui = loss_ui + loss_iu

    # ---- D3：物品侧共现对比
    if cfg.cooc_item and cfg.cooc_weight > 0 and item_emb is not None:
        loss_ui = loss_ui + cfg.cooc_weight * _cooc_item_term(
            e_pos_un, i_pos, tables, cfg.cooc_k, tau, item_emb, h_pos.device)

    return loss_ui


def _cooc_item_term(cand_e: torch.Tensor, items: torch.Tensor, tables: BatchTables,
                    k: int, tau: float, item_emb: torch.nn.Embedding,
                    device) -> torch.Tensor:
    """D3 实体：e_b 与随机近邻 e_n(b) 的 InfoNCE。"""
    P = len(items)
    nb = tables.knn_items[items]                          # (P, K)
    valid = nb >= 0
    if not bool(valid.any()):
        return torch.zeros((), device=device)
    rand_col = torch.randint(0, nb.shape[1], (P,), device=nb.device)
    picked = nb[torch.arange(P, device=nb.device), rand_col]
    ok = picked >= 0
    if not bool(ok.any()):
        return torch.zeros((), device=device)
    picked = torch.where(ok, picked, items)
    e_b = F.normalize(cand_e, dim=-1)                     # (P,D)
    e_n = F.normalize(item_emb(picked), dim=-1)           # (P,D)
    sim = e_b @ e_n.t() / tau                             # (P,P)，对角线为正对
    target = torch.arange(P, device=device)
    per = F.cross_entropy(sim, target, reduction="none")
    return per[ok].mean()


# --------------------------------------------------------------------------- 变体
VARIANT_CFG = {
    "a15": ContrastiveConfig(mask_dup=True, mask_hist=True),                 # D1-a
    "a16": ContrastiveConfig(multi_pos=True, multi_pos_mode="replace"),      # D1-b
    "a17": ContrastiveConfig(soft_knn=True),                                 # D1-c
    "a18": ContrastiveConfig(logq=True),                                     # D2
    "a19": ContrastiveConfig(cooc_item=True, cooc_k=10),                     # D3（μ 由 CLI 传入）
    "a20": ContrastiveConfig(logq=True, cooc_item=True, cooc_k=10),          # D2 + D3 组合
    # a21 = a20 的损失配置 + 召回候选难负采样（差异只在样本构造，不在损失）
    "a21": ContrastiveConfig(logq=True, cooc_item=True, cooc_k=10),
}


def config_for(variant: str, cooc_weight: float = 0.0) -> ContrastiveConfig:
    cfg = VARIANT_CFG[variant]
    if cfg.cooc_item:
        cfg = ContrastiveConfig(**{**cfg.__dict__, "cooc_weight": cooc_weight})
    return cfg
