"""
serving.core.reason — 推荐理由生成（论文 5.4.4）。

每条推荐的理由由两部分组成：
1. 召回来源（main/aux/both/hot）→ 文案映射；
2. 共现依据：对辅助通道命中的商品，找出用户历史中与它共现相似度最高的物品，
   返回该物品的标题与相似度。

不调用外部模型，不增加关键路径延迟。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp


SOURCE_TEXT = {
    "main": "与您偏好相似的用户也关注",
    "aux": "常与您交互过的商品一起被购买",
    "both": "综合协同信号与相似用户偏好",
    "hot": "热门商品推荐",
}


def build_reason(
    item_idx: int,
    source: str,
    user_history: list[int],
    itemknn_sim: sp.csr_matrix,
    products: list[dict],
) -> dict:
    """为一条推荐生成理由。

    Args:
        item_idx: 推荐物品索引
        source: 召回来源（main/aux/both/hot）
        user_history: 用户历史物品索引
        itemknn_sim: (25848, 25848) 共现相似度矩阵
        products: 商品列表（id → 元数据）

    Returns:
        {"source_text": str, "evidence": str | None}
    """
    reason = {"source_text": SOURCE_TEXT.get(source, source)}

    # 共现依据（仅辅助通道命中时）
    if source in ("aux", "both") and len(user_history) > 0:
        # 找出用户历史中与该物品共现相似度最高的物品
        sim_row = itemknn_sim[item_idx].toarray().ravel()  # (25848,)
        best_hist_item = -1
        best_sim = -1.0
        for h in user_history:
            s = float(sim_row[h])
            if s > best_sim:
                best_sim = s
                best_hist_item = h

        if best_hist_item >= 0 and best_sim > 0:
            # 找到依据商品的标题
            evidence_item = None
            for p in products:
                if p["id"] == f"item_{best_hist_item}":
                    evidence_item = p["name"]
                    break

            if evidence_item:
                reason["evidence"] = f"与您交互过的「{evidence_item}」经常被同一批用户购买（相似度 {best_sim:.2f}）"

    return reason
