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

    # 部分排序取 Top-M
    if n_items <= M:
        top_main = np.argsort(-scores_main)
        top_aux = np.argsort(-scores_aux)
    else:
        top_main = np.argpartition(-scores_main, M)[:M]
        top_aux = np.argpartition(-scores_aux, M)[:M]

    # 构造名次数组（未进 Top-M 的按 M+1）
    ranks_main = np.full(n_items, M + 1, dtype=np.int32)
    ranks_aux = np.full(n_items, M + 1, dtype=np.int32)

    for rank, idx in enumerate(top_main, start=1):
        ranks_main[idx] = rank

    for rank, idx in enumerate(top_aux, start=1):
        ranks_aux[idx] = rank

    # RRF 融合：只对出现在任一路 Top-M 中的物品计算
    rrf_scores = np.zeros(n_items, dtype=np.float32)
    candidates = np.union1d(top_main, top_aux)

    for idx in candidates:
        rrf_scores[idx] = 1.0 / (k + ranks_main[idx]) + 1.0 / (k + ranks_aux[idx])

    # 来源标记（用 set 做 O(1) 查找）
    top_main_set = set(top_main.tolist())
    top_aux_set = set(top_aux.tolist())
    sources = []
    for idx in range(n_items):
        in_main = idx in top_main_set
        in_aux = idx in top_aux_set
        if in_main and in_aux:
            sources.append("both")
        elif in_main:
            sources.append("main")
        elif in_aux:
            sources.append("aux")
        else:
            sources.append("none")

    return ranks_main, ranks_aux, rrf_scores, sources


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
    ranks_main, ranks_aux, rrf_scores, sources = rrf_fusion(
        scores_main, scores_aux, k=k_rrf, M=M
    )
    t4 = time.perf_counter()

    if timings is not None:
        timings["rrf_fusion_ms"] = (t4 - t3) * 1000

    # 取前 N 个候选
    top_N = np.argpartition(-rrf_scores, N)[:N]
    top_N = top_N[np.argsort(-rrf_scores[top_N])]  # 按分数降序

    return RecallResult(
        candidate_items=top_N,
        scores=rrf_scores[top_N],
        ranks_main=ranks_main[top_N],
        ranks_aux=ranks_aux[top_N],
        sources=[sources[i] for i in top_N],
    )
