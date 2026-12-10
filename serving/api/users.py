"""
serving.api.users — /api/users + /api/users/{user_id}（论文 5.6 用户画像）。

接口：
- GET /api/users?limit=50
  返回可供切换的用户列表（id / name / role / industry）。
- GET /api/users/{user_id}
  返回用户资料、行为时间线、长期/短期类目偏好。

数据来源：serving/data/{users,interactions,products}.json（离线快照）。
画像字段口径（整改计划 §6.1 第 3 条）：
- 长期兴趣标签 = 全历史交互物品的 category 频次前 5；
- 短期活跃品类 = 最近 10 条交互物品的 category 频次前 3；
- 不使用 LLM、不引入额外标签体系。
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel
from typing import Optional

from collections import Counter, defaultdict
import json
import time


router = APIRouter(prefix="/api", tags=["users"])

LONG_TOP_K = 5
SHORT_TOP_K = 3
SHORT_WINDOW = 10  # 最近 N 条行为


class UserBrief(BaseModel):
    id: str
    name: str
    role: str
    industry: str


class UserProfile(BaseModel):
    id: str
    name: str
    role: str
    industry: str
    company_scale: str
    avatar: Optional[str] = None


class InteractionItem(BaseModel):
    user_id: str
    product_id: str
    product_name: str
    category: str
    action: str
    timestamp: str  # ISO 8601


class CategoryPref(BaseModel):
    category: str
    count: int
    share: float


class UserDetailResponse(BaseModel):
    user: UserProfile
    history: list[InteractionItem]
    long_term_tags: list[str]
    short_term_tags: list[str]
    category_pref: list[CategoryPref]


# 全局引用（main.py 启动时注入）
_users: dict[str, dict] = {}
_user_order: list[str] = []
_products: dict[str, dict] = {}
_interactions: dict[str, list[dict]] = defaultdict(list)


def init(data_dir: str):
    """初始化 API 依赖。"""
    global _users, _user_order, _products, _interactions

    with open(f"{data_dir}/users.json") as f:
        raw_users = json.load(f)
    _users = {u["id"]: u for u in raw_users}
    _user_order = [u["id"] for u in raw_users]

    with open(f"{data_dir}/products.json") as f:
        _products = {p["id"]: p for p in json.load(f)}

    with open(f"{data_dir}/interactions.json") as f:
        raw_interactions = json.load(f)

    _interactions = defaultdict(list)
    for row in raw_interactions:
        _interactions[row["user_id"]].append(row)

    # 时间线按时间倒序（最新在前）
    for uid in _interactions:
        _interactions[uid].sort(key=lambda x: int(x["timestamp"]), reverse=True)


def _to_iso(ts: str) -> str:
    """秒级 Unix 时间戳（字符串）→ ISO 8601。"""
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(float(ts))))
    except (TypeError, ValueError):
        return str(ts)


def _to_api_action(action: str) -> str:
    """快照里的 action 名 → 前端时间线口径（view/inquiry/favorite/purchase）。"""
    return {"buy": "purchase", "view": "view", "inquiry": "inquiry", "favorite": "favorite"}.get(
        action, action
    )


def _build_view(uid: str) -> UserDetailResponse:
    user = _users[uid]
    rows = _interactions.get(uid, [])

    history = []
    for row in rows:
        product = _products.get(row["item_id"], {})
        history.append(InteractionItem(
            user_id=uid,
            product_id=row["item_id"],
            product_name=product.get("name", row["item_id"]),
            category=product.get("category", ""),
            action=_to_api_action(row.get("action", "")),
            timestamp=_to_iso(row.get("timestamp", "")),
        ))

    # 长期兴趣：全历史类目频次
    all_cats = Counter(h.category for h in history if h.category)
    long_tags = [c for c, _ in all_cats.most_common(LONG_TOP_K)]

    # 短期活跃：最近 N 条行为的类目频次
    recent_cats = Counter(h.category for h in history[:SHORT_WINDOW] if h.category)
    short_tags = [c for c, _ in recent_cats.most_common(SHORT_TOP_K)]

    total = sum(all_cats.values())
    category_pref = [
        CategoryPref(category=c, count=n, share=round(n / total, 4) if total else 0.0)
        for c, n in all_cats.most_common(LONG_TOP_K)
    ]

    return UserDetailResponse(
        user=UserProfile(**user),
        history=history,
        long_term_tags=long_tags,
        short_term_tags=short_tags,
        category_pref=category_pref,
    )


@router.get("/users", response_model=list[UserBrief])
def list_users(limit: int = Query(50, ge=1, le=1000)):
    """可供切换的用户列表（按快照顺序，前 limit 个）。"""
    return [
        UserBrief(
            id=_users[uid]["id"],
            name=_users[uid]["name"],
            role=_users[uid].get("role", ""),
            industry=_users[uid].get("industry", ""),
        )
        for uid in _user_order[:limit]
    ]


@router.get("/users/{user_id}", response_model=UserDetailResponse)
def get_user(user_id: str):
    if user_id not in _users:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"user {user_id} not found")
    return _build_view(user_id)
