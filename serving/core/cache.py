"""
serving.core.cache — 推荐结果进程内缓存（论文 5.4.3）。

设计要点：
1. 键为 (user_id, scene, size)，值缓存最终 items 与来源；
2. TTL 默认 300s，过期即失效；
3. 产物版本变化时整体清空，避免旧版本结果残留；
4. 行为上报调用 invalidate(user_id)，删除该用户全部键。
5. 用 threading.Lock 保护，uvicorn 单进程单 worker 下足够。
"""

import threading
import time
from typing import Any, Optional


class ResultCache:
    def __init__(self, ttl: float = 300.0, max_entries: int = 20000):
        self._ttl = ttl
        self._max_entries = max_entries
        self._store: dict[tuple, tuple[float, Any]] = {}
        self._lock = threading.Lock()
        self._version: Optional[str] = None
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            ts, value = entry
            if now - ts > self._ttl:
                del self._store[key]
                self.misses += 1
                return None
            self.hits += 1
            return value

    def set(self, key: tuple, value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._store) >= self._max_entries:
                self._evict_locked(now)
            self._store[key] = (now, value)

    def _evict_locked(self, now: float) -> None:
        expired = [k for k, (ts, _) in self._store.items() if now - ts > self._ttl]
        for k in expired:
            del self._store[k]
        if len(self._store) >= self._max_entries:
            # 仍超限，按插入顺序丢最早的 10%
            drop = max(1, self._max_entries // 10)
            for k in list(self._store.keys())[:drop]:
                del self._store[k]

    def invalidate(self, user_id: str) -> int:
        """删除某用户全部缓存键，返回删除条数。"""
        with self._lock:
            keys = [k for k in self._store if k[0] == user_id]
            for k in keys:
                del self._store[k]
            return len(keys)

    def on_version_change(self, version: str) -> int:
        """产物版本变化时整体清空。"""
        with self._lock:
            if self._version == version:
                return 0
            n = len(self._store)
            self._store.clear()
            self._version = version
            return n

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": (self.hits / total) if total else 0.0,
                "version": self._version,
            }


# 模块级单例
result_cache = ResultCache()
