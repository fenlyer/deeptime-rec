"""
serving.api.products — /api/products + /api/products/{id}/similar + /api/search。

接口：
- GET /api/products?category=xxx&page=1&size=20
- GET /api/products/{id}
- GET /api/products/{id}/similar?size=10
- GET /api/search?q=xxx&size=20
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel
from typing import Optional

from core.artifacts import ArtifactManager

import numpy as np
import json


router = APIRouter(prefix="/api", tags=["products"])


class ProductItem(BaseModel):
    id: str
    name: str
    brand: str
    category: str
    price: float
    desc: Optional[str] = None
    img_url: Optional[str] = None


class ProductListResponse(BaseModel):
    total: int
    page: int
    size: int
    items: list[ProductItem]


class SearchItem(BaseModel):
    id: str
    name: str
    brand: str
    category: str
    price: float
    score: float
    img_url: Optional[str] = None


class SearchResponse(BaseModel):
    query: str
    total: int
    items: list[SearchItem]


# 全局引用（main.py 启动时注入）
_products: list[dict] = []
_products_by_id: dict[str, dict] = {}
_artifact_manager: Optional[ArtifactManager] = None


def init(artifact_manager: ArtifactManager, data_dir: str):
    """初始化 API 依赖。"""
    global _products, _products_by_id, _artifact_manager

    _artifact_manager = artifact_manager

    with open(f"{data_dir}/products.json") as f:
        _products = json.load(f)

    _products_by_id = {p["id"]: p for p in _products}


def _to_item(p: dict) -> ProductItem:
    """业务快照 dict → 响应模型（只挑展示字段，避免把 params 全量透传）。"""
    return ProductItem(
        id=p["id"],
        name=p["name"],
        brand=p["brand"],
        category=p["category"],
        price=p["price"],
        desc=p.get("desc"),
        img_url=p.get("img_url") or None,
    )


@router.get("/products", response_model=ProductListResponse)
def list_products(
    category: str = Query("", description="类目筛选"),
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
):
    filtered = _products
    if category:
        filtered = [p for p in filtered if p["category"] == category]

    total = len(filtered)
    start = (page - 1) * size
    items = filtered[start:start + size]

    return ProductListResponse(
        total=total,
        page=page,
        size=size,
        items=[_to_item(p) for p in items],
    )


@router.get("/products/{item_id}", response_model=ProductItem)
def get_product(item_id: str):
    product = _products_by_id.get(item_id)
    if product is None:
        return {"error": "not found"}
    return _to_item(product)


@router.get("/products/{item_id}/similar")
def get_similar(
    item_id: str,
    size: int = Query(10, ge=1, le=50),
):
    """返回共现相似商品（ItemKNN top-10 近邻）。"""
    art = _artifact_manager.get()

    # 解析 item_id
    try:
        item_idx = int(item_id.replace("item_", ""))
    except ValueError:
        return {"error": "invalid item_id"}

    if item_idx < 0 or item_idx >= art.itemknn_top10.shape[0]:
        return {"error": "item_id out of range"}

    # 取 top-10 近邻
    neighbors = art.itemknn_top10[item_idx]
    neighbors = neighbors[neighbors >= 0][:size]  # 过滤 -1（不足 10 个）

    # 构造响应
    items = []
    for n_idx in neighbors:
        n_id = f"item_{n_idx}"
        product = _products_by_id.get(n_id)
        if product:
            items.append(_to_item(product))

    return {"item_id": item_id, "similar_items": items}


@router.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., description="搜索关键词"),
    size: int = Query(20, ge=1, le=100),
):
    """简单关键词搜索（标题 + 品牌 + 类目）。"""
    kw = q.lower()
    results = []

    for p in _products:
        score = 0.0
        if kw in p["name"].lower():
            score = 0.9
        elif kw in p["brand"].lower():
            score = 0.7
        elif kw in p["category"].lower():
            score = 0.5

        if score > 0:
            results.append((p, score))

    results.sort(key=lambda x: x[1], reverse=True)
    results = results[:size]

    return SearchResponse(
        query=q,
        total=len(results),
        items=[
            SearchItem(
                id=p["id"],
                name=p["name"],
                brand=p["brand"],
                category=p["category"],
                price=p["price"],
                score=s,
                img_url=p.get("img_url") or None,
            )
            for p, s in results
        ],
    )
