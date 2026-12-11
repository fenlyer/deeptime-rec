"""
serving.core.recall — HMRC 召回（论文 3.3、5.4.2）。

两路召回 + 排名级融合：
- 主路：RecDCL 嵌入内积（user_emb · item_emb.T）
- 辅路：ItemKNN 共现相似度累加（用户历史物品在 sim 矩阵中的行求和）
- 融合：RRF（Reciprocal Rank Fusion），k=60

在线优化：
- 屏蔽已交互物品后，两路各取 Top-M=1000（argpartition），只对并集算 RRF；
- 缺席按名次 M+1=1001 计（k=60 时贡献 < 1×10⁻³）；
- 记录每个候选在两路中的名次，标记来源（main/aux/both）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp


# source_codes 的 int8 编码 → 名称（0=none 1=main 2=aux 3=both）
_SOURCE_NAMES = ("none", "main", "aux", "both")


@dataclass
class RecallResult:
    """召回结果。"""
    candidate_items: np.ndarray      # (N,) int，前 N 个候选物品索引
    scores: np.ndarray                # (N,) float，融合得分
    ranks_main: np.ndarray            # (N,) int，主路名次
    ranks_aux: np.ndarray             # (N,) int，辅路名次
    sources: list[str]                # (N,) str，来源标记（main/aux/both）


def recall_main(user_emb: np.ndarray, item_emb: np.ndarray, shield: set[int]) -> np.ndarray:
    """主路召回：user_emb · item_emb.T，屏蔽已交互物品。

    Args:
        user_emb: (64,) float32
        item_emb: (25848, 64) float32
        shield: 已交互物品索引集合

    Returns:
        (25848,) float32，屏蔽位置的分数设为 -inf
    """
    scores = item_emb @ user_emb  # (25848,)
    for i in shield:
        scores[i] = -np.inf
    return scores


def recall_aux(
    user_history: np.ndarray,
    itemknn_sim: sp.csr_matrix,
    shield: set[int],
) -> np.ndarray:
    """辅路召回：用户历史物品在 sim 矩阵中的行求和。

    Args:
        user_history: (L,) int，用户历史物品索引
        itemknn_sim: (25848, 25848) CSR 稀疏矩阵
        shield: 已交互物品索引集合

    Returns:
        (25848,) float32
    """
    if len(user_history) == 0:
        scores = np.zeros(itemknn_sim.shape[0], dtype=np.float32)
    else:
        # 取历史物品对应的行，求和
        scores = np.asarray(itemknn_sim[user_history].sum(axis=0)).ravel()

    for i in shield:
        scores[i] = -np.inf
    return scores


def _top_m(scores: np.ndarray, M: int, only_positive: bool = False) -> np.ndarray:
    """取分数最高的至多 M 个物品索引，按分数降序返回。

    两个必须处理的点，否则同一请求在不同机器上会给出不同结果：
    1. argpartition 只保证集合正确、不保证顺序，直接按数组位置赋名次会让名次
       在 Top-M 内部变成任意的；
    2. 辅路存在结构性并列（历史短的用户只有几百个非零分，其余全是 0），
       argpartition 在并列项中挑哪些不确定，故用 only_positive 先滤掉 0 分。
    """
    if only_positive:
        cand = np.flatnonzero(scores > 0)
        if len(cand) == 0:
            return np.empty(0, dtype=np.int64)
    else:
        cand = np.arange(len(scores))

    if len(cand) <= M:
        return cand[np.argsort(-scores[cand], kind="stable")]

    part = np.argpartition(-scores[cand], M)[:M]
    picked = cand[part]
    return picked[np.argsort(-scores[picked], kind="stable")]


def rrf_fusion(
    scores_main: np.ndarray,
    scores_aux: np.ndarray,
    k: int = 60,
    M: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """排名级融合（RRF）。

    Args:
        scores_main: (25848,) float32，主路分数
        scores_aux: (25848,) float32，辅路分数
        k: RRF 平滑常数（默认 60，论文 3.4.3）
        M: 部分排序取 Top-M（默认 1000，论文 5.4.2）

    Returns:
        ranks_main: (25848,) int，主路名次（未进 Top-M 的按 M+1）
        ranks_aux: (25848,) int，辅路名次
        rrf_scores: (25848,) float，RRF 融合得分
        sources: list[str]，每个物品的来源标记
    """
    n_items = len(scores_main)

    top_main = _top_m(scores_main, M)
    top_aux = _top_m(scores_aux, M, only_positive=True)

    # 构造名次数组（未进 Top-M 的按 M+1），用花式索引一次写入
    ranks_main = np.full(n_items, M + 1, dtype=np.int32)
    ranks_main[top_main] = np.arange(1, len(top_main) + 1, dtype=np.int32)

    ranks_aux = np.full(n_items, M + 1, dtype=np.int32)
    ranks_aux[top_aux] = np.arange(1, len(top_aux) + 1, dtype=np.int32)

    # RRF 融合：只对出现在任一路 Top-M 中的物品计算，其余置 0
    in_main = ranks_main <= M
    in_aux = ranks_aux <= M
    in_candidates = in_main | in_aux

    # 全程 float32，避免 float64 中间数组翻倍占用
    rrf_all = (1.0 / (k + ranks_main) + 1.0 / (k + ranks_aux)).astype(np.float32)
    rrf_scores = np.where(in_candidates, rrf_all, np.float32(0.0))

    # 来源编码（int8）：0=none 1=main 2=aux 3=both。
    # 不在这里转成字符串：25848 个 Python str 每次请求约 1.5MB，
    # 高并发下会显著推高常驻内存。只在下游对选中的 N 个候选解码。
    source_codes = (in_main.astype(np.int8) | (in_aux.astype(np.int8) << 1))

    return ranks_main, ranks_aux, rrf_scores, source_codes


def hmrc_recall(
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    user_history: np.ndarray,
    itemknn_sim: sp.csr_matrix,
    shield: set[int],
    N: int = 100,
    M: int = 1000,
    k_rrf: int = 60,
    timings: dict | None = None,
) -> RecallResult:
    """HMRC 完整召回流程。

    Args:
        user_emb: (64,) 用户嵌入
        item_emb: (25848, 64) 物品嵌入
        user_history: (L,) 用户历史物品
        itemknn_sim: (25848, 25848) 共现相似度矩阵
        shield: 已交互物品集合
        N: 返回前 N 个候选（默认 100，论文 5.3.2）
        M: 部分排序取 Top-M（默认 1000）
        k_rrf: RRF 平滑常数（默认 60）
        timings: 可选 dict，用于写入各步耗时（毫秒）

    Returns:
        RecallResult
    """
    import time

    # ③-1 主路打分
    t0 = time.perf_counter()
    scores_main = recall_main(user_emb, item_emb, shield)
    t1 = time.perf_counter()

    # ③-2 辅路打分
    scores_aux = recall_aux(user_history, itemknn_sim, shield)
    t2 = time.perf_counter()

    if timings is not None:
        timings["recall_main_ms"] = (t1 - t0) * 1000
        timings["recall_aux_ms"] = (t2 - t1) * 1000

    # ④ RRF 融合
    t3 = time.perf_counter()
    ranks_main, ranks_aux, rrf_scores, source_codes = rrf_fusion(
        scores_main, scores_aux, k=k_rrf, M=M
    )
    t4 = time.perf_counter()

    if timings is not None:
        timings["rrf_fusion_ms"] = (t4 - t3) * 1000

    # 取前 N 个候选
    top_N = np.argpartition(-rrf_scores, N)[:N]
    top_N = top_N[np.argsort(-rrf_scores[top_N], kind="stable")]  # 按分数降序

    return RecallResult(
        candidate_items=top_N,
        scores=rrf_scores[top_N],
        ranks_main=ranks_main[top_N],
        ranks_aux=ranks_aux[top_N],
        sources=[_SOURCE_NAMES[int(c)] for c in source_codes[top_N]],
    )
