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
import time
import logging

from core.artifacts import ArtifactManager
from core.cache import result_cache
from core.recall import hmrc_recall
from core.rank import rank_candidates, load_ranker
from core.reason import build_reason
from core.fallback import fallback_itemknn_only, fallback_popularity

import numpy as np
import json


logger = logging.getLogger(__name__)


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
    img_url: Optional[str] = None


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
_product_map: dict[str, dict] = {}  # item_id → product，避免线性查找
_interactions: dict[str, list[tuple[int, float]]] = {}  # user_id → [(item_idx, timestamp)]
_ranker = None


def init(manifest_dir: str, data_dir: str, artifact_manager: ArtifactManager):
    """初始化 API 依赖。"""
    global _artifact_manager, _products, _product_map, _interactions, _ranker

    _artifact_manager = artifact_manager

    # 加载业务数据
    with open(f"{data_dir}/products.json") as f:
        _products = json.load(f)
    _product_map = {p["id"]: p for p in _products}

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
    timings = {}
    t_start = time.perf_counter()

    art = _artifact_manager.get()
    result_cache.on_version_change(art.version)

    # ① 缓存查询
    cache_key = (user_id, scene, size)
    cached = result_cache.get(cache_key)
    t1 = time.perf_counter()
    timings["cache_lookup_ms"] = (t1 - t_start) * 1000

    if cached is not None:
        timings["cache_hit"] = 1
        timings["read_history_ms"] = 0.0
        timings["recall_main_ms"] = 0.0
        timings["recall_aux_ms"] = 0.0
        timings["rrf_fusion_ms"] = 0.0
        timings["rank_ms"] = 0.0
        timings["reason_assembly_ms"] = 0.0
        timings["total_ms"] = (time.perf_counter() - t_start) * 1000
        print(
            f"[latency] user={user_id} total={timings['total_ms']:.1f}ms "
            f"cache={timings['cache_lookup_ms']:.1f}ms hit=1",
            flush=True,
        )
        return RecommendResponse(user_id=user_id, scene=scene, items=cached)

    timings["cache_hit"] = 0

    # ② 读用户历史
    user_history_tuples = _interactions.get(user_id, [])
    user_history_items = [h[0] for h in user_history_tuples]
    shield = set(user_history_items)

    # 检查用户是否有嵌入
    user_idx = int(user_id.replace("user_", ""))
    has_emb = 0 <= user_idx < art.user_emb.shape[0]

    t2 = time.perf_counter()
    timings["read_history_ms"] = (t2 - t1) * 1000

    # ③ 两路召回打分 + ④ RRF 融合（在 hmrc_recall 内部埋点）
    if has_emb and len(user_history_items) > 0:
        # 正常路径：两路融合
        recall_result = hmrc_recall(
            user_emb=art.user_emb[user_idx],
            item_emb=art.item_emb,
            user_history=np.array(user_history_items, dtype=np.int64),
            itemknn_sim=art.itemknn_sim,
            shield=shield,
            N=100,
            timings=timings,
        )
    elif len(user_history_items) > 0:
        # 降级 1：仅 ItemKNN
        recall_result = fallback_itemknn_only(
            user_history=np.array(user_history_items, dtype=np.int64),
            itemknn_sim=art.itemknn_sim,
            shield=shield,
            N=100,
        )
        timings["recall_main_ms"] = 0.0
        timings["recall_aux_ms"] = 0.0
        timings["rrf_fusion_ms"] = 0.0
    else:
        # 降级 2：热度榜
        recall_result = fallback_popularity(art.item_pop, N=100)
        timings["recall_main_ms"] = 0.0
        timings["recall_aux_ms"] = 0.0
        timings["rrf_fusion_ms"] = 0.0

    t3 = time.perf_counter()

    # ⑤ CoDe-DIN 排序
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

    t4 = time.perf_counter()
    timings["rank_ms"] = (t4 - t3) * 1000

    # ⑥ 理由组装 + 序列化
    # 建候选 → 来源的映射，避免每条推荐线性扫描候选列表
    source_map = {
        int(c): recall_result.sources[i]
        for i, c in enumerate(recall_result.candidate_items)
    }

    items = []
    for item_idx, score in final_items:
        source = source_map.get(int(item_idx), "hot")
        product = _product_map.get(f"item_{item_idx}")
        if product is None:
            continue

        # 生成理由
        reason_dict = build_reason(
            item_idx,
            source,
            user_history_items,
            art.itemknn_sim,
            _products,
            product_map=_product_map,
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
            img_url=product.get("img_url") or None,
        ))

    t5 = time.perf_counter()
    timings["reason_assembly_ms"] = (t5 - t4) * 1000

    result_cache.set(cache_key, items)

    t_end = time.perf_counter()
    timings["total_ms"] = (t_end - t_start) * 1000

    # 打日志（用 print 直接打到 stdout，绕过 uvicorn log 配置）
    print(
        f"[latency] user={user_id} total={timings['total_ms']:.1f}ms "
        f"cache={timings['cache_lookup_ms']:.1f}ms hit=0 "
        f"history={timings['read_history_ms']:.1f}ms "
        f"recall_main={timings['recall_main_ms']:.1f}ms "
        f"recall_aux={timings['recall_aux_ms']:.1f}ms "
        f"fusion={timings['rrf_fusion_ms']:.1f}ms "
        f"rank={timings['rank_ms']:.1f}ms "
        f"reason={timings['reason_assembly_ms']:.1f}ms",
        flush=True,
    )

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
        product_map=_product_map,
    )

    return ReasonResponse(
        user_id=user_id,
        item_id=item_id,
        recall_src=source,
        reason=reason_dict["source_text"],
        evidence=reason_dict.get("evidence"),
    )
