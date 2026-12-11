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
│   ├── cache.py          推荐结果进程内缓存（TTL + 按用户失效 + 版本切换清空）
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
│   ├── export_business_data.py  IS → 业务快照
│   ├── check_parity.py       离线与在线一致性校验（论文表5-8）
│   └── check_functional.py   功能用例校验（论文表5-11、附录B）
├── data/                 业务数据 JSON 快照（gitignore，需先导出）
├── main.py               FastAPI 入口（装配 + APScheduler）
└── pyproject.toml        依赖声明（已锁定 torch 为 CPU 索引；uv.lock 不入库，见下）

## 本地开发

```bash
# 1. 生成业务快照（首次必须；serving/data/*.json 被 gitignore，
#    需要 data/processed/IS/ 的 parquet 与 data/raw_2023/ 的原始文件）
python serving/offline/export_business_data.py --out serving/data

# 2. 装依赖（首次会解析并生成本地 uv.lock）
cd serving && uv sync

# 3. 启动
uv run uvicorn main:app --host 127.0.0.1 --port 8000
```

⚠ `uv.lock` 与平台绑定，不入库。首次在某台机器上运行 `uv sync` 时会自动解析依赖并生成本地 lock。
torch 已在 `pyproject.toml` 中锁定到 CPU 索引，不会拉 `nvidia-*` 的 CUDA 包。

启动时会加载 `artifacts/` 下的产物与 `serving/data/*.json`。
产物按修改时间从新到旧尝试，校验不通过的版本会被跳过并打印原因，回退到上一个可用版本；
全部不可用才报错退出。`serving/data/*.json` 缺失则直接启动失败。

## 部署

ECS 上的完整步骤见 `docs/ECS重新部署serving.md`。要点：

- 入口是 `serving/` 的 `main:app`，工作目录必须是 `serving/`（`ARTIFACTS_DIR` 由 `__file__` 推导）
- `--workers 1`：多 worker 会各自复制一份产物到内存
- `serving/data/*.json` 被 gitignore，需从本地 scp，ECS 上无法重新生成
- 环境变量 `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MALLOC_ARENA_MAX` 影响高并发下的内存占用，见部署文档

前端构建与产物上传见 `frontend/README.md`。

## 离线产物

训练产物产出后放在 `artifacts/v1/`，包含：
- `user_emb.npy` / `item_emb.npy`（RecDCL 嵌入）
- `itemknn_sim.npz` / `itemknn_top10.npy`（共现 ItemKNN）
- `code_din.pt`（CoDe-DIN 推理路径，6,822,402 参数）
- `item_pop.json`（热度榜）
- `manifest.json`（版本清单）
