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
│   ├── products.py       /api/products + /api/products/{id}/similar + /api/search
│   ├── users.py          /api/users + /api/users/{id}（用户画像）
│   └── behavior.py       /api/behavior/track
├── offline/
│   ├── build_itemknn.py  共现相似度矩阵 + top10 近邻
│   ├── train_recdcl.py   RecDCL 训练 + 嵌入导出
│   ├── train_code_din.py CoDe-DIN 训练 + 推理路径导出
│   ├── publish.py        版本化产物发布
│   └── export_business_data.py  IS → 业务快照
├── data/                 业务数据 JSON 快照（gitignore，需先导出）
├── main.py               FastAPI 入口（装配 + APScheduler）
└── pyproject.toml        依赖声明（已锁定 torch 为 CPU 索引；uv.lock 不入库，见下）

## 本地开发

```bash
# 1. 生成业务快照（首次必须；serving/data/*.json 被 gitignore）
python serving/offline/export_business_data.py --out serving/data

# 2. 启动服务（Python >=3.12，依赖见 pyproject.toml）
cd serving
/opt/anaconda3/bin/python3 -m uvicorn main:app --host 127.0.0.1 --port 8000
```

⚠ `uv.lock` 与平台绑定，不入库。首次在某台机器上运行 `uv sync` 时会自动解析依赖并生成本地 lock。
torch 已在 `pyproject.toml` 中锁定到 CPU 索引，不会拉 `nvidia-*` 的 CUDA 包。
启动时会加载 `artifacts/v1/` 与 `serving/data/*.json`，缺任一项会启动失败。

前端见仓库根目录 `readme.txt`。

## 离线产物

训练产物产出后放在 `artifacts/v1/`，包含：
- `user_emb.npy` / `item_emb.npy`（RecDCL 嵌入）
- `itemknn_sim.npz` / `itemknn_top10.npy`（共现 ItemKNN）
- `code_din.pt`（CoDe-DIN 推理路径，6,822,402 参数）
- `item_pop.json`（热度榜）
- `manifest.json`（版本清单）
