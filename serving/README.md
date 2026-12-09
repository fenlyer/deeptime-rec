# serving/ — 工业品商城推荐系统在线服务

第五章系统论文描述的在线服务实现（对应论文表 5-7）。

## 代码组织

```
serving/
├── core/
│   ├── recall.py         HMRC 召回（RecDCL 内积 + ItemKNN 累加 + RRF 融合）
│   ├── rank.py           CoDe-DIN 排序（100 候选批量前向）
│   ├── reason.py         推荐理由（召回来源 + 共现依据）
│   ├── artifacts.py      产物管理（加载、校验、原子切换）
│   └── fallback.py       降级策略（ItemKNN 单路 / 热度榜兜底）
├── api/
│   ├── recommend.py      /api/recommend + /api/recommend/reason
│   └── behavior.py       /api/behavior/track
├── offline/
│   ├── build_itemknn.py  共现相似度矩阵 + top10 近邻
│   ├── train_recdcl.py   RecDCL 训练 + 嵌入导出
│   ├── train_code_din.py CoDe-DIN 训练 + 推理路径导出
│   ├── publish.py        版本化产物发布
│   └── export_business_data.py  IS → 业务快照
├── data/                 业务数据 JSON 快照（gitignore）
├── main.py               FastAPI 入口（装配 + APScheduler）
├── pyproject.toml        uv 锁定
└── uv.lock
```

## 本地开发

```bash
cd serving
uv sync                          # 安装依赖（Python >=3.12）
uv run uvicorn main:app --host 127.0.0.1 --port 8000
```

## 离线产物

训练产物产出后放在 `artifacts/v1/`，包含：
- `user_emb.npy` / `item_emb.npy`（RecDCL 嵌入）
- `itemknn_sim.npz` / `itemknn_top10.npy`（共现 ItemKNN）
- `code_din.pt`（CoDe-DIN 推理路径，6,822,402 参数）
- `item_pop.json`（热度榜）
- `manifest.json`（版本清单）
