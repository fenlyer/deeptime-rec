"""
serving.api.recommend — /api/recommend + /api/recommend/reason。

接口：
- GET /api/recommend?user_id=xxx&scene=home&size=20
  返回推荐列表，每条含召回来源与推荐理由。
- GET /api/recommend/reason?user_id=xxx&item_id=yyy
  返回单条推荐的召回来源与共现依据。
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel
from typing import Optional

from core.artifacts import ArtifactManager
from core.recall import hmrc_recall
from core.rank import rank_candidates, load_ranker
from core.reason import build_reason
from core.fallback import fallback_itemknn_only, fallback_popularity

import numpy as np
import json


router = APIRouter(prefix="/api", tags=["recommend"])


class RecommendItem(BaseModel):
    item_id: str
    name: str
    brand: str
    category: str
    price: float
    score: float
    recall_src: str  # main / aux / both / hot
    reason: str
    evidence: Optional[str] = None


class RecommendResponse(BaseModel):
    user_id: str
    scene: str
    items: list[RecommendItem]


class ReasonResponse(BaseModel):
    user_id: str
    item_id: str
    recall_src: str
    reason: str
    evidence: Optional[str] = None


# 全局引用（main.py 启动时注入）
_artifact_manager: Optional[ArtifactManager] = None
_products: list[dict] = []
_interactions: dict[str, list[tuple[int, float]]] = {}  # user_id → [(item_idx, timestamp)]
_ranker = None


def init(manifest_dir: str, data_dir: str, artifact_manager: ArtifactManager):
    """初始化 API 依赖。"""
    global _artifact_manager, _products, _interactions, _ranker

    _artifact_manager = artifact_manager

    # 加载业务数据
    with open(f"{data_dir}/products.json") as f:
        _products = json.load(f)

    with open(f"{data_dir}/interactions.json") as f:
        raw_interactions = json.load(f)

    # 构造 user_id → [(item_idx, timestamp)]
    for row in raw_interactions:
        uid = row["user_id"]
        item_idx = int(row["item_id"].replace("item_", ""))
        ts = float(row["timestamp"])
        _interactions.setdefault(uid, []).append((item_idx, ts))

    # 对每个用户的历史按时间排序
    for uid in _interactions:
        _interactions[uid].sort(key=lambda x: x[1])

    # 加载排序模型
    art = artifact_manager.get()
    _ranker = load_ranker(art.code_din_state, n_items=25848, emb_dim=256)


@router.get("/recommend", response_model=RecommendResponse)
def recommend(
    user_id: str = Query(..., description="用户 ID"),
    scene: str = Query("home", description="场景：home / detail_{item_id}"),
    size: int = Query(20, ge=1, le=50),
):
    art = _artifact_manager.get()

    # 获取用户历史
    user_history_tuples = _interactions.get(user_id, [])
    user_history_items = [h[0] for h in user_history_tuples]
    shield = set(user_history_items)

    # 检查用户是否有嵌入
    user_idx = int(user_id.replace("user_", ""))
    has_emb = 0 <= user_idx < art.user_emb.shape[0]

    # 召回
    if has_emb and len(user_history_items) > 0:
        # 正常路径：两路融合
        recall_result = hmrc_recall(
            user_emb=art.user_emb[user_idx],
            item_emb=art.item_emb,
            user_history=np.array(user_history_items, dtype=np.int64),
            itemknn_sim=art.itemknn_sim,
            shield=shield,
            N=100,
        )
    elif len(user_history_items) > 0:
        # 降级 1：仅 ItemKNN
        recall_result = fallback_itemknn_only(
            user_history=np.array(user_history_items, dtype=np.int64),
            itemknn_sim=art.itemknn_sim,
            shield=shield,
            N=100,
        )
    else:
        # 降级 2：热度榜
        recall_result = fallback_popularity(art.item_pop, N=100)

    # 排序
    if _ranker is not None and len(user_history_tuples) > 0:
        cand_time = user_history_tuples[-1][1] if user_history_tuples else 0.0
        ranked = rank_candidates(
            _ranker,
            user_history_tuples,
            recall_result.candidate_items.tolist(),
            cand_time,
        )
        # 取前 size 个
        final_items = ranked[:size]
    else:
        # 跳过排序，直接取前 size 个
        final_items = [(int(idx), float(score)) for idx, score in zip(
            recall_result.candidate_items[:size],
            recall_result.scores[:size],
        )]

    # 构造响应
    items = []
    for item_idx, score in final_items:
        # 找到对应的召回来源
        source = "hot"
        for i, c in enumerate(recall_result.candidate_items):
            if c == item_idx:
                source = recall_result.sources[i]
                break

        # 找到商品元数据
        product = None
        for p in _products:
            if p["id"] == f"item_{item_idx}":
                product = p
                break

        if product is None:
            continue

        # 生成理由
        reason_dict = build_reason(
            item_idx,
            source,
            user_history_items,
            art.itemknn_sim,
            _products,
        )

        items.append(RecommendItem(
            item_id=product["id"],
            name=product["name"],
            brand=product["brand"],
            category=product["category"],
            price=product["price"],
            score=score,
            recall_src=source,
            reason=reason_dict["source_text"],
            evidence=reason_dict.get("evidence"),
        ))

    return RecommendResponse(
        user_id=user_id,
        scene=scene,
        items=items,
    )


@router.get("/recommend/reason", response_model=ReasonResponse)
def recommend_reason(
    user_id: str = Query(...),
    item_id: str = Query(...),
):
    art = _artifact_manager.get()
    item_idx = int(item_id.replace("item_", ""))
    user_history_tuples = _interactions.get(user_id, [])
    user_history_items = [h[0] for h in user_history_tuples]

    # 简化：假设该物品是辅助通道命中（实际应从曝光日志读取）
    source = "aux" if len(user_history_items) > 0 else "hot"

    reason_dict = build_reason(
        item_idx,
        source,
        user_history_items,
        art.itemknn_sim,
        _products,
    )

    return ReasonResponse(
        user_id=user_id,
        item_id=item_id,
        recall_src=source,
        reason=reason_dict["source_text"],
        evidence=reason_dict.get("evidence"),
    )
