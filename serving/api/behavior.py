"""
serving.api.behavior — /api/behavior/track。

接口：
- POST /api/behavior/track
  异步上报曝光、点击、收藏等行为，并使相关缓存失效。

限制：
- 同用户同商品 60 秒内去重；
- 单用户 1 分钟 >50 件视为异常，不写入；
- 行为写入内存队列（原型阶段）。
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import time
import threading

from core.cache import result_cache

router = APIRouter(prefix="/api", tags=["behavior"])


class BehaviorRequest(BaseModel):
    user_id: str
    item_id: str
    type: str  # click / favorite / exposure
    ts: Optional[float] = None  # 客户端时间戳（可选，服务端以接收时间为准）


class BehaviorResponse(BaseModel):
    status: str
    message: str


# 内存队列（原型阶段）
_behavior_queue: list[dict] = []
_queue_lock = threading.Lock()

# 去重缓存：(user_id, item_id) → last_ts
_dedup_cache: dict[tuple[str, str], float] = {}

# 频率限制：user_id → [timestamps]
_rate_limit: dict[str, list[float]] = {}


@router.post("/behavior/track", response_model=BehaviorResponse)
def track_behavior(req: BehaviorRequest):
    now = time.time()

    # 服务端时间戳（覆盖客户端时间）
    server_ts = now

    # 去重：同用户同商品 60 秒内
    dedup_key = (req.user_id, req.item_id)
    last_ts = _dedup_cache.get(dedup_key, 0.0)
    if server_ts - last_ts < 60.0:
        return BehaviorResponse(status="skipped", message="重复行为（60 秒内）")

    _dedup_cache[dedup_key] = server_ts

    # 频率限制：单用户 1 分钟 >50 件
    user_timestamps = _rate_limit.setdefault(req.user_id, [])
    user_timestamps.append(server_ts)
    # 清理 1 分钟前的记录
    user_timestamps[:] = [t for t in user_timestamps if server_ts - t < 60.0]
    if len(user_timestamps) > 50:
        return BehaviorResponse(status="skipped", message="行为频率异常（>50 件/分钟）")

    # 写入队列
    behavior = {
        "user_id": req.user_id,
        "item_id": req.item_id,
        "type": req.type,
        "timestamp": server_ts,
    }

    with _queue_lock:
        _behavior_queue.append(behavior)

    # 行为改变用户历史，该用户的推荐缓存全部失效
    evicted = result_cache.invalidate(req.user_id)

    return BehaviorResponse(
        status="ok",
        message=f"行为已记录，清理缓存 {evicted} 条",
    )
