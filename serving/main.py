"""
serving.main — FastAPI 入口（论文 5.4.1、5.4.5）。

职责：
1. 启动时加载 artifacts/v1/ 全部产物到内存；
2. 挂载 /api/* 路由；
3. APScheduler 每分钟检查新版本产物，后台线程加载并校验后原子切换；
4. CORS 白名单（仅允许前端域名）。

用法：
    cd serving
    uv run uvicorn main:app --host 127.0.0.1 --port 8000
"""

from pathlib import Path
import os
import sys

# 把 serving/ 加入 sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from apscheduler.schedulers.background import BackgroundScheduler

from core.artifacts import ArtifactManager
from core.cache import result_cache
from api import recommend, behavior, products, users


# ---- 配置
SERVING_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = SERVING_DIR.parent / "artifacts"
DATA_DIR = SERVING_DIR / "data"
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "dev-token")

# CORS 白名单
ALLOWED_ORIGINS = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")


# ---- FastAPI 实例
app = FastAPI(
    title="工业品商城推荐系统",
    description="HMRC 召回 + CoDe-DIN 排序（论文第五章）",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- 启动时加载产物
artifact_manager = ArtifactManager(ARTIFACTS_DIR)
print(f"✓ 产物加载完成：{artifact_manager.get().version}")

# 初始化 API
recommend.init(
    manifest_dir=str(ARTIFACTS_DIR / "v1"),
    data_dir=str(DATA_DIR),
    artifact_manager=artifact_manager,
)
products.init(
    artifact_manager=artifact_manager,
    data_dir=str(DATA_DIR),
)
users.init(data_dir=str(DATA_DIR))


# ---- 挂载路由
app.include_router(recommend.router)
app.include_router(behavior.router)
app.include_router(products.router)
app.include_router(users.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "version": artifact_manager.get().version}


@app.get("/api/admin/version")
def admin_version(token: str):
    if token != ADMIN_TOKEN:
        return {"error": "unauthorized"}
    art = artifact_manager.get()
    return {
        "version": art.version,
        "user_emb_shape": list(art.user_emb.shape),
        "item_emb_shape": list(art.item_emb.shape),
        "itemknn_nnz": art.itemknn_sim.nnz,
        "code_din_params": sum(p.numel() for p in art.code_din_state.values()),
    }


@app.get("/api/admin/cache")
def admin_cache(token: str):
    if token != ADMIN_TOKEN:
        return {"error": "unauthorized"}
    return result_cache.stats()


@app.post("/api/admin/cache/clear")
def admin_cache_clear(token: str, user_id: str = ""):
    if token != ADMIN_TOKEN:
        return {"error": "unauthorized"}
    if user_id:
        n = result_cache.invalidate(user_id)
        return {"status": "cleared", "user_id": user_id, "entries": n}
    result_cache.clear()
    return {"status": "cleared", "entries": "all"}


# ---- 热切换（APScheduler）
def check_new_version():
    """每分钟检查一次新版本。"""
    latest = artifact_manager._find_latest_version()
    if latest and latest.name != artifact_manager.get().version:
        print(f"检测到新版本：{latest.name}，尝试切换...")
        success = artifact_manager.switch_to(latest)
        if success:
            print(f"✓ 切换到 {latest.name}")
            # 重新初始化 API（加载新产物）
            recommend.init(
                manifest_dir=str(latest),
                data_dir=str(DATA_DIR),
                artifact_manager=artifact_manager,
            )
            products.init(
                artifact_manager=artifact_manager,
                data_dir=str(DATA_DIR),
            )
        else:
            print(f"✗ 切换失败，保留旧版本")


scheduler = BackgroundScheduler()
scheduler.add_job(check_new_version, "interval", minutes=1)
scheduler.start()


# ---- 关闭时清理
@app.on_event("shutdown")
def shutdown():
    scheduler.shutdown()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
