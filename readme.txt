### 启动方式

**后端**（注意：是 serving/，不是 backend/）

    cd serving
    /opt/anaconda3/bin/python3 -m uvicorn main:app --host 127.0.0.1 --port 8000

解释器要求 Python >= 3.12，且已装 fastapi / uvicorn / pydantic / numpy / scipy / torch(CPU) / apscheduler。
本机实测可用：/opt/anaconda3/bin/python3（3.12.2）。

⚠ serving/uv.lock 目前不存在，serving/README.md 里写的 `uv sync` 跑不起来，按上面的命令直接起即可。

**前端**

    cd frontend
    npm run dev

Vite 起在 5173，/api 反向代理到 http://localhost:8000（见 frontend/vite.config.ts）。

访问 http://localhost:5173 。右上角可切换用户（快照里有 502 个，默认 user_8306），首页推荐、详情页解释、用户画像都会随之变化。


### 首次运行前必须生成业务快照

serving/data/*.json 在 .gitignore 里（生成物，17.5MB），新克隆的仓库没有这三个文件，后端会启动失败。
需要先跑一次导出：

    /opt/anaconda3/bin/python3 serving/offline/export_business_data.py --out serving/data

依赖输入：
- data/processed/IS/{train,val,item_meta}.parquet 及 id_maps/item2idx.json（已冻结入库）
- data/raw_2023/raw/IS_meta.jsonl.gz（281MB，用于提取商品图；缺失时脚本会告警，img_url 全部留空）

产物：products.json（25848 商品，含 img_url）、users.json（502 用户）、interactions.json（8856 条行为）。

artifacts/v1/ 里的模型产物（user_emb / item_emb / itemknn / code_din.pt / manifest）已入库，无需重新生成。


### 核心特性

- 三阶段架构：两路召回（RecDCL 内积 + ItemKNN 共现）→ RRF 融合 → CoDe-DIN 排序 → 理由组装
- 召回来源可视化：每张推荐卡片标注四类之一 —— 相似用户偏好(main) / 共现购买(aux) / 综合协同(both) / 热门推荐(hot)
- 推荐解释：卡片与详情页展示"召回来源 + 共现依据"两段式理由，例如"与您交互过的《X》经常被同一批用户购买（相似度 0.02）"
- 商品图：取自 Amazon IS 原始元数据，25848 个商品全部有图；加载失败降级为占位块
- 用户画像：行为时间线 + 类目偏好分布 + 长期/短期兴趣（按历史类目频次聚合，不用 LLM）
- 降级链路：两路融合 → ItemKNN 单路 → 热度榜兜底
- Swagger 文档：http://localhost:8000/docs


### 接口清单

    GET  /api/recommend?user_id=&scene=&size=20    推荐（含 recall_src / reason / evidence / img_url）
    GET  /api/recommend/reason?user_id=&item_id=   单条推荐的召回来源与依据
    GET  /api/products?category=&page=&size=       商品分页
    GET  /api/products/{item_id}                   商品详情
    GET  /api/products/{item_id}/similar?size=10   共现相似商品（ItemKNN top10）
    GET  /api/search?q=&size=                      关键词搜索
    GET  /api/users?limit=50                       用户列表（顶栏切换用）
    GET  /api/users/{user_id}                      用户画像（时间线 + 标签 + 类目偏好）
    POST /api/behavior/track                       行为上报（60s 去重，>50 件/分钟丢弃）
    GET  /api/health                               健康检查（含产物版本）
    GET  /api/admin/version?token=                 产物版本详情（token 默认 dev-token）

CORS 白名单默认 http://localhost:5173,http://localhost:3000，可用 CORS_ORIGINS 环境变量覆盖。


### 论文 5.6 截图路径

    首页推荐    /
    商品详情    /product/item_16475
    搜索结果    /search?q=drill
    用户画像    /user/user_8306


### 关于 backend/

backend/ 是早期原型（mock 数据、40 条假商品、5 个虚构用户、5 类召回通道），已冻结不再演进。
论文第五章与上面的截图都以 serving/ 为准，backend/ 仅作对照保留。
