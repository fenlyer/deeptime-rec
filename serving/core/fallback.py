"""
serving.core.fallback — 降级策略（论文 5.4.5）。

三级降级路径：
1. 正常：两路融合（用户有 RecDCL 嵌入且有历史交互）；
2. ItemKNN 单路：用户在最近一次离线训练之后才产生交互、尚无嵌入，
   或 RecDCL 嵌入加载失败时，只用辅助通道召回；
3. 热度榜兜底：用户没有任何历史交互，或两路召回均不可用时，
   返回训练集热度榜。

排序模型加载失败时，跳过排序，直接按融合得分返回前 20 个候选。
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .recall import hmrc_recall, RecallResult


def fallback_itemknn_only(
    user_history: np.ndarray,
    itemknn_sim: sp.csr_matrix,
    shield: set[int],
    N: int = 100,
) -> RecallResult:
    """降级：仅 ItemKNN 单路召回。

    用于：用户有历史但无 RecDCL 嵌入，或主路嵌入加载失败。
    """
    n_items = itemknn_sim.shape[0]

    # 辅路打分
    if len(user_history) == 0:
        scores_aux = np.zeros(n_items, dtype=np.float32)
    else:
        scores_aux = np.asarray(itemknn_sim[user_history].sum(axis=0)).ravel()

    for i in shield:
        scores_aux[i] = -np.inf

    # 取前 N 个
    top_N = np.argpartition(-scores_aux, N)[:N]
    top_N = top_N[np.argsort(-scores_aux[top_N])]

    # 构造 RecallResult（主路名次全为 M+1，来源全为 aux）
    M = 1000
    ranks_main = np.full(N, M + 1, dtype=np.int32)
    ranks_aux = np.arange(1, N + 1, dtype=np.int32)
    sources = ["aux"] * N

    return RecallResult(
        candidate_items=top_N,
        scores=scores_aux[top_N],
        ranks_main=ranks_main,
        ranks_aux=ranks_aux,
        sources=sources,
    )


def fallback_popularity(
    item_pop: list[int],
    N: int = 100,
) -> RecallResult:
    """降级：热度榜兜底。

    用于：用户无历史交互，或两路召回均不可用。
    """
    top_N = item_pop[:N]
    candidate_items = np.array(top_N, dtype=np.int64)
    scores = np.arange(N, 0, -1, dtype=np.float32)  # 虚构分数，仅用于排序

    M = 1000
    ranks_main = np.full(N, M + 1, dtype=np.int32)
    ranks_aux = np.full(N, M + 1, dtype=np.int32)
    sources = ["hot"] * N

    return RecallResult(
        candidate_items=candidate_items,
        scores=scores,
        ranks_main=ranks_main,
        ranks_aux=ranks_aux,
        sources=sources,
    )
