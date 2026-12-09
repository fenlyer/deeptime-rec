# 第五章系统（前后端）整改计划（V2·已决版）

- 编写日期：2026-12-09（V1）/ 2026-12-09 修订为已决版
- 基线文档：`docs/revision/整改V11_1208.docx` 第五章（5.1–5.7、表 5-1~5-11）
- 比对对象：`backend/`（FastAPI，5 个源文件）、`frontend/`（React 18 + AntD 5 + Vite，4 页）、`serving/`（空）、`artifacts*/`（空）
- 结论摘要：**技术栈不换；但要从零新建 `serving/` 并按表 5-7 落 12 个模块，补算 7 类离线产物，把 40 条假商品换成 IS 真实数据**。在线服务**不需要 GPU**，产物在 GPU 机上补算一次（约 2 小时）后同步到 2C2G 的 ECS 部署。

---

## 0. 已决事项（2026-12-09）

| # | 决定 | 对计划的影响 |
|---|---|---|
| Q1 | **新建 `serving/`**，按论文表 5-7 布局 | `backend/` 冻结为遗留 demo，不再演进；`frontend/vite.config.ts` 的 proxy 端口不变（8000），无需改动 |
| Q2 | **mock 数据换成 IS 真实数据** | 新增 `serving/offline/export_business_data.py`；`backend/mock/` 保留但不再被服务读取 |
| Q3 | **继续以 docx（整改V11）为论文载体，手工回填** | 不回填 `thesis/src/`；但数字仍先经 `numbers.json`（见 §7.3），手工填入时逐个标注 key，保住红线 2 的溯源链 |
| Q4 | **ECS 保持 2C2G**，接受性能数字不好看 | 前端必须本地构建后只传 `dist`；后端单 worker + 限制推理线程；压测如实报 50 并发（§4.4） |
| Q5 | **语义 kNN 改名，与共现 ItemKNN 显式区分** | `artifacts_static/IS/item_knn_k10.npz` → `item_semantic_knn_k10.npz`；`serving/core/artifacts.py` 只认 `itemknn_sim.npz` |

### 0.1 一张表看全貌

| 问题 | 结论 |
|---|---|
| 技术框架要不要换 | **不换**。React 18 + AntD 5 + Vite / FastAPI + uv / systemd + Nginx，与论文 5.3.1、5.4.1、5.5.1 一致 |
| 在线推理要不要 GPU | **不要**。召回是 25,848×64 矩阵向量乘（1.65 MFLOP），排序是 100 候选 DIN 前向（6.82M 参数、序列 ≤50） |
| 产物是否已算好 | **没有，一项都没有**。表 5-5 的 7 个文件全部缺失（§3.2） |
| 要不要上 AutoDL | **训练上 AutoDL（本机无 GPU），在线放阿里云 ECS**（论文 5.3.1 的分离式架构） |
| 真正阻塞论文的 | 表 5-8/5-9/5-10/5-11 共 **15 处**【待实测】/【待测】 |

**总工作量**：后端 4 天（含产物导出与数据导出脚本）+ 前端 1.5 天 + 产物补算 0.5 天 + 评测与回填 1 天 ≈ **7 人日**。

---

## 1. 比对基线：论文第五章的硬约束

### 1.1 技术栈（5.3.1、5.4.1、5.5.1）

| 层 | 论文要求 | 现状 |
|---|---|---|
| 展示端 | React 18 + TypeScript + AntD 5 + Vite，Nginx 托管 `frontend/dist`，`/api` 反向代理 | ✅ 吻合 |
| 后端 | FastAPI，Python 3.12，依赖 uv 锁定于 `serving/uv.lock`（论文 5.4.1 已同步改为 serving） | ⚠ 需新建 `serving/pyproject.toml`，Python 下限提到 3.12 |
| 存储 | 本地文件 + **进程内字典缓存**（非 Redis）；业务数据 JSON 快照启动加载至内存 | ❌ 缓存/快照均未实现 |
| 部署 | systemd + Nginx，后端 `127.0.0.1:8000`，外部只开 80 | ⚠ `docs/ECS运维部署方案.md` 已有，deploy.sh 缺 |
| 硬件 | 最低 2C/2GB/40GB；前端构建峰值 1.5GB | ✅ 当前 ECS 就是 2C2G，见 §4.4 |

### 1.2 代码组织（表 5-7，12 项）

`core/recall.py`、`core/rank.py`、`core/reason.py`、`core/artifacts.py`、`core/fallback.py`、`api/recommend.py`、`api/behavior.py`、`offline/build_itemknn.py`、`offline/train_recdcl.py`、`offline/train_code_din.py`、`offline/publish.py`、`main.py`

→ **现状：12 个文件存在 0 个。**

### 1.3 接口（表 5-6，8 条）

| 路径 | 方法 | 参数 | 现状 |
|---|---|---|---|
| `/api/recommend` | GET | `user_id, scene, size=20` | ✅ 有，读 mock |
| `/api/recommend/reason` | GET | `user_id, item_id` | ❌ |
| `/api/products/{item_id}/similar` | GET | `item_id, size=10` | ❌ |
| `/api/search` | GET | `q, size` | ✅ 有，读 mock |
| `/api/products` | GET | `category, page` | ✅ 有，读 mock |
| `/api/users/{user_id}` | GET | `user_id` | ✅ 有，无偏好分布与追溯 |
| `/api/behavior/track` | POST | `user_id, item_id, type, ts` | ❌ |
| `/api/admin/version` | GET | `token` | ❌ |

### 1.4 离线产物（表 5-5，7 个文件）

| 文件 | 格式 | 论文估计大小 | 内容 |
|---|---|---|---|
| `user_emb.npy` | float32 | 13MB | RecDCL 用户嵌入 50,985×64 |
| `item_emb.npy` | float32 | 6.6MB | RecDCL 物品嵌入 25,848×64 |
| `itemknn_sim.npz` | SciPy CSR | 随共现对数 | 物品余弦相似度（召回辅助通道） |
| `itemknn_top10.npy` | int32 | 1MB | 每物品前 10 近邻 25,848×10 |
| `code_din.pt` | PyTorch | 27MB | 推理路径参数 6,822,402 个 |
| `item_pop.json` | JSON | <1MB | 训练集物品热度榜 |
| `manifest.json` | JSON | <1KB | 版本、快照日期、校验和、依赖关系 |

→ **现状：7 个文件存在 0 个。**

### 1.5 在线链路与延迟预算（5.3.2、表 5-9）

| 步 | 内容 | 预算 |
|---|---|---|
| ① | 进程内缓存查询（键＝用户—场景） | ≤1ms |
| ② | 读历史：已交互集合（**train∪val**）+ 最近≤50 条序列 | ≤2ms |
| ③ | 两路召回：RecDCL 精确内积 + ItemKNN CSR 行累加 | ≤10ms |
| ④ | RRF（k=60）：屏蔽已交互 → 两路各取 Top-M=1000 → 并集算分，缺席按 M+1 | ≤10ms |
| ⑤ | CoDe-DIN：100 候选一次前向，`no_grad`，取前 20 | ≤40ms |
| ⑥ | 理由组装 + 写缓存 + 序列化 | ≤5ms |
| — | 端到端（缓存未命中） | **P99 < 80ms** |

### 1.6 降级与热切换（5.4.5）

- 三级降级：两路融合 → ItemKNN 单路 → 热度榜；排序加载失败则跳过排序，按融合分取前 20。
- 热切换：APScheduler 每分钟检查 → 后台线程完整加载 → 三项校验（校验和 / 同一快照 / 参数名与形状对齐 DIN）→ 一次引用赋值原子切换 → 清空结果缓存；失败保留旧版并告警。

---

## 2. 现状盘点

### 2.1 后端 `backend/`（冻结为遗留 demo）

| 文件 | 实际内容 | 与论文的关系 |
|---|---|---|
| `app.py`（27 行） | FastAPI + CORS `*` + 4 router + `/api/health` | 无产物加载、无调度器 |
| `routes/recommend.py`（52 行） | 读 `mock/recommendations.json` 预生成结果 | **不是模型推理**；channel 是 `temporal_cf/item_cf/user_cf/hot/content` 五分类 |
| `routes/products.py`（45 行） | 40 条假商品过滤分页 | 无 `/similar` |
| `routes/search.py`（55 行） | 关键词打分 + 硬编码 5 人行业话术 | 数据源为假 |
| `routes/user.py`（62 行） | 假用户 + 假行为 | 无偏好分布、无追溯 |
| `models/__init__.py`（66 行） | 7 个 Pydantic 模型 | 字段需按 §1.3 重排 |

**处置**：保留原地不动（CLAUDE.md 非必要不修改），在 `backend/README.md` 顶部加一行"V9 遗留 demo，论文第五章以 `serving/` 为准，本目录不再演进"。**不要删除**——5.6 截图若来不及重拍可作对照，且删除会牵连 `.gitignore` 与前端 proxy 的既有说明。

### 2.2 前端 `frontend/`（复用，局部改）

| 文件 | 现状 | 需改 |
|---|---|---|
| `App.tsx`（92 行） | 顶栏 + 搜索 + 用户切换（localStorage） | 无（proxy 端口不变） |
| `Home.tsx`（147 行） | 推荐卡片，显示 5 类 channel 图标 + `explanation` | channel 改四类；理由改两段式 |
| `ProductDetail.tsx`（150 行） | "为什么推荐"与"看了又看"**用同一份** `scene=detail_{id}` 数据 | 前者改 `/recommend/reason`，后者改 `/products/{id}/similar` |
| `SearchResult.tsx`（81 行） | 关键词结果 + 行业话术 | 无（话术数据源换真实类目） |
| `UserProfile.tsx`（102 行） | 时间线 + 长/短期标签 | 加类目偏好分布、推荐追溯 |
| 全局 | **无任何埋点** | 新增曝光/点击/收藏上报 |

### 2.3 数据

| 项 | 现状 | 论文口径 |
|---|---|---|
| 商品 | 40 条手写中文商品（西门子 S7-1200 等），封面 `picsum.photos` | 表 5-4 `metadata`；规模 25,848 |
| 用户 | 5 个虚构用户（U001–U005） | 表 5-4 `user`；规模 50,985 |
| 行为 | 假行为 | `data/processed/IS/{train,val}.parquet`（310,977 + 50,985 行，含 `user_idx/item_idx/behavior/timestamp`） |
| 推荐 | 预生成分数 + 文案 | 在线实时计算 |

真实元数据已就位：`data/processed/IS/item_meta.parquet`，字段 `item_id/title/brand/category/price/description/features/details`，25,848 行。

### 2.4 产物

```
artifacts/            → 仅 README.md
export/               → 仅 README.md（README 提到的 export_artifacts.py 不存在）
artifacts_llm/        → 仅 README.md
artifacts_static/IS/  → item_knn_k10.npz + knn_stats.json  ⚠ 语义 kNN，非共现 ItemKNN
serving/              → 仅 README.md（提到的 4 个模块不存在）
saved/                → 563MB，7×BPR / 1×LightGCN / 1×TILightGCN（11/27–11/28），.gitignore 已排除
results/**/model.pt   → 0 个
```

---

## 3. 逐项差距与整改动作

### 3.1 架构层

| # | 差距 | 动作 |
|---|---|---|
| A1 | `serving/` 空 | 按表 5-7 新建 12 个文件（P0-1） |
| A2 | 两套后端并存 | `backend/` 标注遗留；论文与截图只引 `serving/` |
| A3 | 无产物加载/校验/热切换/调度 | `core/artifacts.py` + `main.py` |
| A4 | CORS `*` 与论文 5.3.4"仅接受前端域名"冲突 | `allow_origins` 读环境变量，默认 `http://localhost:5173` |

### 3.2 产物层（关键：一项都没有）

| 产物 | 复现路径 | 成本 |
|---|---|---|
| `user_emb.npy` / `item_emb.npy` | 用 `results/ch3_recall/baselines/recdcl/seed0/config.yaml` 重训（表 3-6 口径，val NDCG@20 早停），导出嵌入。**ID 映射必须走 `dataset.field2token_id`**：RecBole 内部 ID = token+1、0 为 `[PAD]`，导出时切掉 PAD 行 | GPU ~1.7h（2080 Ti 实测 6054s） |
| `itemknn_sim.npz` | 训练集 one-hot 行归一化后 `R^T·R`，对角置 0、`eliminate_zeros()`，CSR float32。口径与 `experiments/fusion_offline2.py:40-46` 完全一致（只用 train） | CPU 秒级（表 3-16：0.15s） |
| `itemknn_top10.npy` | 同矩阵每行 top-10（`argpartition`），int32，25,848×10 | CPU 秒级 |
| `code_din.pt` | 用 `results/ch4_rank/cl_din/seed0/config.yaml` 重跑（表 4-4：130s），**只导出推理路径参数**，断言参数名/形状与 DIN 一致、数量 = 6,822,402 | GPU ~3min |
| `item_pop.json` | 训练集物品频次降序 | CPU 秒级 |
| `manifest.json` | 版本 + 快照日期 + 各文件 sha256 + 依赖关系 | 秒级 |

⚠ **`artifacts_static/IS/item_knn_k10.npz` 不是这个产物**。它由 `build_semantic_graph.py` 用 SBERT（`all-MiniLM-L6-v2`）编码 title+brand+category+features 后建语义 kNN，`knn_stats.json` 的 `mean_similarity=0.7096`、`avg_neighbors=14.95` 是语义近邻的典型值，与共现稀疏性不符。**接进召回辅助通道会让在线结果与第三章离线结论系统性不一致，表 5-8 的一致性必然失败。**

→ 按 Q5：改名为 `item_semantic_knn_k10.npz`，同步改 `models/semsgl.py:36` 与 `models/semantic_graph.py` 的读取路径（这两个是**训练期**使用，改名后需重跑相关测试确认无回归）；`serving/core/artifacts.py` 只接受 `itemknn_sim.npz`，并对尺寸做断言（25,848×25,848）。

### 3.3 接口层

补齐 4 条缺失接口；已有 4 条改返回结构：

- `/api/recommend`：每条加 `recall_src ∈ {main, aux, both, hot}` 与 `reason`（依据商品 title + 相似度）。
- `/api/users/{user_id}`：加 `category_pref`（类目偏好分布）与 `rec_trace`（当前推荐的召回来源）。
- `/api/behavior/track`：服务端时间戳；同用户同商品 60s 去重；单用户 1 分钟 >50 件异常丢弃；异步写；**主动删除对应缓存键**。
- `/api/admin/version`：FastAPI `Depends` 做 Token 校验。

### 3.4 前端层

| # | 动作 |
|---|---|
| F1 | channel 五分类 → 论文四类（主路／辅助／两路共同／热门），文案用 5.4.4 原句 |
| F2 | 理由拆两段：召回来源标签 + 共现依据（"与您交互过的《X》经常被同一批用户购买，相似度 0.83"） |
| F3 | 详情页"看了又看"改调 `/api/products/{id}/similar` |
| F4 | `UserProfile` 加类目偏好分布 + 推荐追溯 |
| F5 | 埋点：曝光（IntersectionObserver）、点击、收藏 → `navigator.sendBeacon('/api/behavior/track')` |
| F6 | 商品字段改 IS `item_meta` 映射；无图用统一占位图（避免 `picsum` 在离线环境失效） |

---

## 4. 四个关键判断

### 4.1 在线推理不需要 GPU

| 步骤 | 计算量 | 估算 |
|---|---|---|
| ③ 主路 | 25,848×64 矩阵向量乘 ≈ 1.65 MFLOP | 单核 <1ms，内存带宽受限约 0.3ms |
| ③ 辅路 | 用户历史（中位 4、上限 50）CSR 行取和 | <0.5ms |
| ④ 融合 | 两次 `argpartition`（25,848→1000）+ ≤2000 物品算 RRF | 离线全排序实测 2.18ms/用户（表 3-16），部分排序更低 |
| ⑤ 排序 | 100 候选 × DIN@256，序列 ≤50 | **唯一可能超 40ms 的一步**，见 §4.4 |

内存常驻：产物 58MB + PyTorch CPU 运行时 ~400MB + FastAPI/uvicorn ~150MB + 业务快照 ~50MB ≈ **0.66GB**。

### 4.2 产物补算不改变论文数字

- RecDCL 重训只为导出嵌入，**第三/四章的 NDCG、AUC 全部不动**；重训 metric 不必与 `results/.../metrics.json` 逐位相等，但应同 seed 同配置接近。
- 一致性校验必须基于**同一份冻结产物**：先定 `artifacts/v1/`，离线脚本与在线服务都读它，否则表 5-8 的"接近 100%""接近 0"没有意义。
- `code_din.pt` 要用**第四章最终定稿的变体**（D2+D3 组合，即 `results/ch4_rank/cl_din/`），不要导成单模块版本。
- 产物总大小约 50–60MB；`artifacts/v1/manifest.json` 入库（`.gitignore` 已放行 `artifacts/*/manifest.json`），大文件仍排除。

### 4.3 部署分工：训练 AutoDL，在线 ECS

| | 训练 | 在线 |
|---|---|---|
| AutoDL | ✅ 按 GPU 小时计费，跑完即释放 | ❌ 无固定公网入站（需 SSH 隧道）、实例可回收、磁盘非持久、按 GPU 小时计费长期挂着不划算 |
| 阿里云 ECS | ⚠ 纯 CPU 训 RecDCL 需数小时，不划算 | ✅ 已有实例 `i-2zebzk3crpikal1lik8k`、两份部署文档现成、固定公网 IP、systemd + Nginx |

这正是论文 5.3.1 的"离线训练在 GPU 训练机，与在线服务分离；服务主机只需要 CPU 资源"。产物 `scp`/OSS 同步即可。

**不建议把在线 demo 放 AutoDL**：做不出论文图 5-5 的 systemd + Nginx 形态，截图与压测都不可靠。

### 4.4 2C2G 的具体适配（Q4 已决）

2 核是主要约束：③④⑤ 串行执行没有并行余量，50 并发时请求会排队。措施：

| 项 | 做法 | 原因 |
|---|---|---|
| 前端 | **本地构建，只 rsync `dist` 上传**；ECS 不装 Node | 构建峰值 1.5GB，2C2G 上会 OOM（论文 5.5.1 已写"或先在本地构建再上传产物"，正好对上） |
| uvicorn | `--workers 1` | 多 worker 会把 torch 运行时复制多份，2GB 装不下 |
| 线程 | `OMP_NUM_THREADS=2`、`torch.set_num_threads(1)` 或 2 | 2 核全给 PyTorch 会饿死 uvicorn 的 IO 协程；单请求内推理本就串行，加线程收益低 |
| 内存 | 配 2GB swap 兜底 | 防止压测时 OOM killer 杀掉后端 |
| 商品快照 | 只导展示字段（`item_id/title/brand/category/price/params` 精简），不导 `description/features/details` 原文 | 控制 JSON 体积；`details` 长文本对演示无价值 |
| 行为快照 | 按用户组织，只含被展示的 N 个用户（§6 数据方案） | 全量 36 万行 JSON 会到 50MB+，且 2C2G 上解析后膨胀 3–5× |
| 压测 | JMeter 跑在**外部**（本机，经公网打 ECS），同时用服务端埋点单独给"服务端处理时间" | 避免压测客户端与后端抢 2 核；两个数字分开报告更有说服力 |

**预期数字（提前打底）**：

- 表 5-9（延迟分解，**单请求**）：③④⑤ 在 2 核上各自单线程执行，应能落在预算内（端到端 P99 80–120ms 量级，⑤ 是主要项）。
- 表 5-10（**50 并发**）：2 核理论上限约 20–40 QPS（按每请求 25–50ms CPU 计），50 并发会排队，P99 可能到秒级、吞吐 20–40 QPS。**这是"难看"的主要来源，如实报告，不调低并发、不改测试口径。**
- 若⑤步单请求就超 40ms，按论文 5.5.3 已给出的手段处理：TorchScript/ONNX Runtime 导出，或下调 N（需说明）。**不要回头改模型或评估代码。**

### 4.5 论文 docx 表述修改（已完成，2026-12-09）

因为 Q1 新建 `serving/`、Q4 本地构建，原文有 5 处与实现不吻合。**已在 `docs/revision/整改V11_1208.docx` 中改完**，备份为 `整改V11_1208.bak-20261209.docx`。

| # | 位置（docx 段落） | 原表述 | 现表述 |
|---|---|---|---|
| 1 | 5.5.1（p2281） | "deploy.sh 按 git pull、uv sync、重启后端、**构建前端**、重载 Nginx 的顺序串行执行" | "…、**同步前端构建产物**、重载 Nginx…" |
| 2 | 5.5.1（p2281） | "前端构建（tsc -b && vite build）的峰值内存约 1.5GB，在 2GB 内存实例上需配置 2GB swap，**或先在本地构建再上传产物**" | "当前部署规格为 2 核 2GB，不足以承担前端构建（…峰值内存约 1.5GB），因此**前端在本地完成构建，只将 dist 目录同步至服务主机；服务主机不安装 Node.js**，只运行 Nginx 与后端进程" |
| 3 | 5.5.3（p2319） | "在**单台 4 核 8GB** 的 Linux 压测实例（CPU 环境，无 GPU）上进行" | "**压测客户端运行于独立主机，经公网访问服务主机；服务主机为 2 核 2GB 的 CPU 实例**（无 GPU），与 5.5.1 节的部署规格一致" |
| 4 | 5.4.1（p2219） | "依赖版本由 uv 锁定于 **backend/uv.lock**" | "…锁定于 **serving/uv.lock**"（Q1 新建 serving 的连带改动） |
| 5 | 附录 C 表 C-1（p2863） | "uv sync（依据 **backend/uv.lock**）" | "uv sync（依据 **serving/uv.lock**）" |

校验：`zipfile.testzip()` 返回 None，四段改后文本已逐段读回确认。

**仍需在回填阶段一起处理的两项**（与本次改动无关，属原有缺口）：

| 位置 | 事项 |
|---|---|
| 5.3.1 表 5-3 | "部署：多副本 → 单机 systemd + Nginx"、"结构化业务数据：JSON 快照"——均已与实现一致，无需改 |
| 附录 C 表 C-1 | 表 C-1 的"结果文件（建议）"列写的是 `ch5_system/consistency/`、`ch5_system/latency/`、`ch5_system/loadtest/`（**目录**），而 §6 的产出是 `results/ch5_system/*.json`（**文件**）。回填时统一为文件路径，或按目录调整脚本输出位置 |

---

## 5. 平台与依赖

### 5.1 后端依赖（`serving/pyproject.toml` + `uv.lock`）

```
fastapi, uvicorn[standard], pydantic,
numpy, scipy, torch (CPU), apscheduler
```

- `requires-python = ">=3.12"`，与论文 5.4.1、ECS 文档的 `uv python install 3.12` 一致。
- **torch 必须 CPU 版**：`uv add torch --index-url https://download.pytorch.org/whl/cpu`。默认源会拉 CUDA wheel（2.5GB+），2C2G 上白占磁盘与启动时间。CPU 版约 200MB。
- 不引入 Redis、FAISS、ONNX（除非 §4.4 的 ⑤ 步实测超预算）。

### 5.2 前端依赖

`package.json` 无需改动，`tsc -b && vite build` 与论文一致。

### 5.3 部署脚本

新增 `/opt/scripts/deploy.sh`（现有两份 ECS 文档里没有），按 §4.5 的改法：

```bash
cd /opt/apps/deeptime-rec && git pull --ff-only
cd serving && uv sync --frozen
rsync -a --delete ../frontend/dist/ /opt/apps/deeptime-rec/frontend/dist/   # 本地构建产物已推送
sudo systemctl restart deeptime-backend
sudo nginx -t && sudo systemctl reload nginx
```

配套 systemd 单元加 `Environment=OMP_NUM_THREADS=2`、`ExecStart=... uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1`。

---

## 6. 整改方案（三阶段）

### P0：让服务真的跑起来（4 天）

| # | 任务 | 产出 | 依赖 |
|---|---|---|---|
| P0-1 | 新建 `serving/`，按表 5-7 建 12 个文件骨架 + `pyproject.toml` + `uv.lock` | 目录结构 | — |
| P0-2 | `offline/build_itemknn.py`：共现 CSR + top10 + 频次 | `itemknn_sim.npz`、`itemknn_top10.npy`、`item_pop.json` | — |
| P0-3 | `offline/train_recdcl.py`：RecBole 训练 + 嵌入导出（含 ID 映射断言） | `user_emb.npy`、`item_emb.npy` | GPU |
| P0-4 | `offline/train_code_din.py`：训练 + 推理路径导出（参数名/形状/数量断言） | `code_din.pt` | GPU |
| P0-5 | `offline/publish.py`：版本目录 + sha256 manifest | `artifacts/v1/manifest.json` | P0-2~4 |
| P0-6 | `offline/export_business_data.py`：IS → 业务快照（§6.1） | `serving/data/*.json` | — |
| P0-7 | `core/artifacts.py`：加载 + 三项校验 + 原子切换 | — | P0-5 |
| P0-8 | `core/recall.py`：精确内积 + CSR 行累加 + RRF | — | P0-7 |
| P0-9 | `core/rank.py`：DIN 前向，100 候选批量打分 | — | P0-7 |
| P0-10 | `core/reason.py` + `core/fallback.py` | — | P0-8 |
| P0-11 | `api/*`：8 条接口 + 进程内缓存（TTL 30min、抖动、空值占位、行为失效） | — | P0-8~10 |
| P0-12 | `main.py`：装配 + APScheduler 每分钟热切换 + CORS 白名单 | — | P0-11 |

**P0-8 的四个易错点**（论文 5.4.2 已写明，逐条对）：

1. 先屏蔽已交互物品**再**部分排序；
2. 两路各自 `argpartition` 取 Top-1000，**只对并集**算 RRF；
3. 某路缺席按名次 `M+1 = 1001` 计（k=60 时贡献 < 1×10⁻³）；
4. 名次与来源字段随候选传给排序与理由模块，并写曝光日志。

**测试**（`make test` 必须绿）：RRF 名次与补位、ItemKNN 行和与稀疏矩阵乘等价、DIN 与 CoDe-DIN 推理路径输出逐位相等（`torch.allclose`）、产物校验失败拒切、缓存失效。

### P1：数据与前端（1.5 天）

| # | 任务 |
|---|---|
| P1-1 | 商品/用户/行为快照替换 mock（P0-6 的产物接入 `serving/data/`） |
| P1-2 | channel 四分类 + 理由两段式（F1、F2） |
| P1-3 | 详情页"看了又看"改调 `/similar`（F3） |
| P1-4 | 用户画像加类目偏好分布 + 推荐追溯（F4） |
| P1-5 | 埋点上报（F5） |
| P1-6 | TC-01~08 功能用例执行 → `results/ch5_system/functional.json` |

### P2：评测与回填（1 天）

| # | 任务 | 产出 |
|---|---|---|
| P2-1 | `experiments/ch5_consistency.py`：5 项一致性 | 表 5-8 |
| P2-2 | 后端埋点 → 分步延迟（单请求，100 次） | 表 5-9 |
| P2-3 | JMeter 50 并发（外部客户端） | 表 5-10 + 图 5-6 |
| P2-4 | 手工回填 docx（每个数字标注 numbers.json key）+ §4.5 的表述修改 | 整改V12 |

### 6.1 数据方案（P0-6 的具体做法）

论文表 5-3 允许"业务数据用 JSON 快照"，**不上 MySQL**。但快照必须来自 IS 真实数据，否则 5.6 截图与表 5-8 一致性都站不住。

| 产物 | 抽样口径 | 预计体积 |
|---|---|---|
| `products.json` | `item_meta.parquet` 全量 25,848 条，只保留 `item_id/title/brand/category/price/params(取 details 前 6 项)`；`price` 空值用类目中位数填补；`img_url` 统一占位图 | 8–12MB |
| `users.json` | 从 `train.parquet` 分层抽样（0-4 / 5-9 / 10-29 / ≥30）各占比例，共 500 人，`seed=42`；另加 1 个"有历史无嵌入"用户（TC-07）与 1 个"零历史"用户（TC-08） | <100KB |
| `interactions.json` | 上述 500 用户的**全量**历史（train∪val，按用户分组），用于第②步屏蔽集合与行为时间线 | 2–4MB |

⚠ 三点：

1. **画像字段**：论文 5.6 只要求"行为时间线、类目偏好分布、推荐追溯"，未要求行业/公司规模。现 mock 的 `industry/company/company_scale` 是编造的，建议**删掉**，避免不存在的字段进入论文截图。
2. **一致性校验不读快照**：`experiments/ch5_consistency.py` 直接从 `data/processed/IS/` 读全量测试集（50,985 用户），只把"同一冻结产物"作为对齐条件。
3. **类目偏好**：由用户历史物品的 `category` 聚合（`item_meta` 的 `category` 字段），不用 LLM、不用标签体系。

---

## 7. 验收与溯源

### 7.1 对齐 `docs/plan/gates.md` G5 条件 4~7

- [ ] `serving/` 启动后 8 条接口与表 5-6 路径一致，`/api/recommend` 返回 200
- [ ] 表 5-8 五项有实测值：前 20 重合率 ≥ 99%、排序最大绝对误差 < 1×10⁻⁵、参数量 = 6,822,402、版本不一致请求数 = 0
- [ ] 表 5-9 端到端 P99 < 80ms（单请求口径）；若 ⑤ 超预算，先做 TorchScript 再报数
- [ ] 表 5-10 四场景有 P50/P95/P99/QPS（2C2G 下如实报告）
- [ ] TC-01~08 全绿（含 TC-05 热切换、TC-06 校验失败拒切）
- [ ] `make test` 全绿
- [ ] §4.5 的 5 处 docx 表述已修改

### 7.2 红线 2 的例外处理（Q3）

论文载体是 docx，但数字**仍走 numbers.json**：

1. `scripts/make_tables.py` 扩一段采集 `results/ch5_system/{consistency,latency_steps,jmeter,functional}.json`，产出 `ch5.*` key；
2. 手工填 docx 时，每个数字旁标注 key（如 `{{n:ch5.p99}}` 的注释形式，最终稿删除）；
3. 回填完成后跑一次 `make tables`，确认 docx 里的值与 numbers.json 一致。

这样"手工回填"只在载体层面，溯源链没断。

### 7.3 需要留档的记录

- `artifacts/v1/manifest.json`（产物版本与校验和）
- `results/ch5_system/*.json`（四项评测原始结果）
- `docs/decisions.md` 追加一条：Q1–Q5 五项决定 + docx 手工回填的例外理由

---

## 8. 风险与坑

1. **ID 空间错位（最高危）**：RecBole 内部 ID = token+1，0 是 `[PAD]`。导出必须走 `dataset.field2token_id` + `models/id_map.py` 同一套映射（2026-11-28 曾因此让 TI-LightGCN 5 个 seed 作废）。导出后断言 `item_emb.shape == (25848, 64)`、`user_emb.shape == (50985, 64)`。
2. **历史口径**：第②步"已交互集合"必须用 `train ∪ val`（与第四章 L3 修复一致）；只屏蔽 train 会让候选里混入用户已在 val 交互过的物品。
3. **语义 kNN 误接**：Q5 已定改名；除改名外，还要检查 `serving/core/artifacts.py` 里没有对 `item_knn_k10.npz` 的隐式引用（旧 README 或脚本可能仍指向它）。
4. **`saved/` 不是 RecDCL**：563MB 是 11/27–28 的 BPR/LightGCN/TILightGCN，`*.pth` 已在 `.gitignore`，不能当产物用；RecDCL 必须重训。
5. **队列纪律**：P0-3、P0-4 是训练任务（>10 分钟）→ 写脚本挂 `experiments/queue.txt`，挂前 `grep` 查重（CLAUDE.md 复核校验第 6 条）；训练期间不改任何 git 追踪文件，否则落进 `results/_dirty_*`。
6. **torch 拉成 CUDA 版**：必须显式 `--index-url .../cpu`。
7. **⑤ 步延迟**：2 核上若单请求就超 40ms，按论文 5.5.3 既定手段（TorchScript / ONNX / 下调 N），**不要改模型或评估口径**。
8. **2C2G 压测**：uvicorn 单 worker 下，压测可能把内存顶到 swap，延迟曲线尾部会陡然抬升；先跑 1/10/50 三档并发，确认不是 OOM 假象再报数。
9. **前端构建**：绝不在 ECS 上 `npm run build`；本地构建时确认 `tsc -b` 无类型错误（`dist` 进 `.gitignore`，只传不提交）。

---

## 9. 与现有任务卡的关系

本文件**替代**以下三张卡的实现细节（卡片保留，正文按本文件改写）：

| 卡 | 需改的地方 |
|---|---|
| `docs/plan/cards/E-serve.md` | 目录结构 → 表 5-7 的 12 个文件；删 FAISS（论文用精确内积）、删语义重排；路径 `/recommend/{user_id}` → `/api/recommend`；增 `offline/export_business_data.py`；GPU 结论保留（不需要） |
| `docs/plan/cards/S-system-test.md` | "抽样 10 个用户、单并发"与论文 5.5.2/5.5.3 的 5 项校验 + 50 并发不符，需上调；产出目录 `results/ch5_system/` 保留 |
| `docs/plan/cards/T-ch5.md` | 表格编号按 V11 重排（表 5-8 一致性 / 5-9 延迟分解 / 5-10 压测 / 5-11 功能用例）；产出目标从 `thesis/src/ch5_system.md` 改为"手工回填 docx + numbers.json 采集" |

---

## 10. 开工顺序（已按依赖关系修正）

V1 版本把 P0-6（业务数据导出）排在 P0-5 之后是错的——它和产物链路完全无依赖，应该 D1 就做；而 P0-3/P0-4 的**脚本本身要先写出来**才能挂 GPU，原图漏了这一步。修正后按"两条泳道"排：

```
             本机 CPU 泳道                           GPU 泳道（AutoDL，本机无 GPU）
             ─────────────────────────────          ───────────────────────────────────
D1 上午   P0-1 serving/ 骨架 + pyproject
          P0-3 写 train_recdcl.py（导出脚本）
          P0-4 写 train_code_din.py（导出脚本）
          ──────────────────────────────────►    挂队列：P0-3（1.7h）+ P0-4（3min）
                                                  ⚠ 挂前 grep queue.txt 查重
D1 下午   P0-2 build_itemknn.py → 3 个产物（秒级）
          P0-6 export_business_data.py → 3 份快照
          Q5 语义 kNN 改名 + 改 semsgl/semantic_graph 路径 + 跑测试
          P0-7 artifacts.py 骨架（等 GPU 产物落地才能实测）
                                    ◄──────────    GPU 产物回传至 artifacts/v1/
D2        P0-5 publish.py → manifest.json
          P0-7 artifacts 加载 + 三项校验（用真产物跑通）
          P0-8 recall.py（先单请求，量③④步延迟）
D3        P0-9 rank.py（量⑤步延迟）
          ⚠ ⑤ > 40ms → 当天上 TorchScript / ONNX，不拖到 P2
          P0-10 reason.py + fallback.py
D4        P0-11 api/*（8 条接口 + 缓存）
          P0-12 main.py（装配 + 调度器 + CORS 白名单）
          → 用降级链路（仅 ItemKNN + 热度榜）先验 TC-07、TC-08
D5        P1-1 数据接入 → P1-2~5 前端改动
          TC-01~08 冒烟（含 TC-05 热切换、TC-06 拒切）
D6        P1-6 功能用例正式执行 → functional.json
          P2-1 一致性校验（5 项，读全量测试集）
          P2-2 单请求延迟分解（100 次）
D7        P2-3 JMeter 50 并发（本机客户端 → 公网打 ECS）
          P2-4 回填 docx + §4.5 复核 → 提交整改V12
```

### 10.1 依赖关系（为什么这样排）

| 任务 | 硬依赖 | 说明 |
|---|---|---|
| P0-2 itemknn | 无 | 只用 `data/processed/IS/train.parquet`，CPU 秒级 |
| P0-6 业务数据 | 无 | 只用 `train/val/item_meta`，CPU 秒级 |
| P0-3 / P0-4 | **脚本先存在** | 所以 D1 上午必须先写完两个导出脚本才能挂 GPU；这是 V1 漏掉的环节 |
| P0-5 publish | P0-2、P0-3、P0-4 全部产物 | 缺一个就跑不了 manifest |
| P0-7 artifacts | P0-5 | 三项校验必须有真产物才能验 |
| P0-8 / P0-9 | P0-7 | — |
| P1-1 | P0-6 | 快照要先导出来 |
| P2-1 | P0-8~12 + 冻结产物 | 一致性必须对着同一个 `artifacts/v1/` |
| P2-3 | 服务已上 ECS | 本机起服务压测亦可，但数字不代表部署环境 |

### 10.2 降级穿插（GPU 排队时的兜底）

若 AutoDL 排不上队，D1–D4 照样能全部做完，只是产物链停在 P0-5：

1. D1 把 P0-2 的三个产物先放进 `artifacts/v1/`，**手工补一个只含 ItemKNN 的临时 manifest**；
2. D2–D4 用"ItemKNN 单路 → 热度榜"的降级链路把 `core/`、`api/`、`main.py` 全部写完并联调；
3. 这段正好把 **TC-07（新用户降级）** 和 **TC-08（无历史兜底）** 验掉；
4. GPU 产物到位后，补 `user_emb` / `item_emb` / `code_din.pt`，重跑 publish，主链路即通。
5. 前端 P1 全程不受影响，可与后端并行。

这样做的好处是把 GPU 从关键路径上摘下来——**GPU 只影响"能不能跑主链路"，不影响 90% 的编码工作**。

---

## 11. GPU 怎么办（具体操作）

### 11.1 先确认一件事：本机没有 GPU

```
$ uname -a
Darwin piaoapiaodeMacBook-Pro.local ... x86_64        # macOS
$ which nvidia-smi
not found
```

**当前开发机是 MacBook，没有 NVIDIA GPU。** 所以 P0-3（RecDCL 1.7h）和 P0-4（CoDe-DIN 3min）**只能在 AutoDL 上跑**，没有"本机 2080 Ti"这个选项（V1 文档里那句"或本机 2080 Ti"是照抄 CLAUDE.md 的环境描述，那台是指 2080 Ti 的 AutoDL 实例，不是这台 Mac）。

### 11.2 需要跑的东西只有两个，且都不大

| 任务 | 模型 | 输出 | GPU 时长 | 显存 |
|---|---|---|---|---|
| P0-3 | RecDCL（`model=recdcl`，`emb=64`，`n_layers=2`） | `user_emb.npy`、`item_emb.npy` | **1.7h**（2080 Ti 实测 6054s，见 manifest） | 262MB |
| P0-4 | CoDe-DIN a20（`variant=a20`，`emb=256`） | `code_din.pt`（仅推理路径） | **3–5min**（5 seed 共 130s，单 seed 约 26s，加导出余量） | 4.5GB |

**两个任务加起来不到 2 小时。** 结论：**租一个按小时计费的 GPU 实例，跑 2 小时就关机**，不要包月、不要长期挂着。

### 11.3 选哪个实例

| 项 | 建议 | 理由 |
|---|---|---|
| 平台 | AutoDL（已有账号与镜像"我的镜像"） | CLAUDE.md 记录：基础镜像 → Miniconda → py310 / Ubuntu 22.04 / CUDA 11.8；环境装好存过镜像，直接启动即可，省 30 分钟装环境 |
| 卡型 | **RTX 4090 / 4090 D**（优先）或 2080 Ti 22G | RecDCL 只占 262MB、CoDe-DIN 只占 4.5GB，任何卡都够；4090 比 2080 Ti 快 1.5–2×，1.7h 能压到 ~1h，差价远小于省下的时间 |
| 计费 | 按小时 | 2 小时约 4–8 元（4090 档） |
| 磁盘 | ≥ 50GB（`/root/autodl-tmp`） | 需要 clone 仓库 + 冻结数据 + `saved/` 临时空间 |

**不需要**：GPU 部署在线服务（§4.1 已论证 CPU 足够）、长期实例、多卡。

### 11.4 操作步骤（可直接照抄）

前置：D1 上午**先把两个导出脚本写完并推到仓库**，否则实例上无脚本可跑，白烧机时。

```bash
# 0) 本机：确认干净并推送（队列纪律：脏工作区会让产物落进 _dirty_）
git status --porcelain          # 应无输出
git add -A && git commit -m "E-serve: 产物导出脚本" && git push

# 1) AutoDL：开机（从"我的镜像"启动，4090，50G 数据盘）
ssh -p <port> root@<host>

# 2) 拉代码与环境
cd /root/autodl-tmp
git clone <repo> deeptime-rec && cd deeptime-rec   # 或 git pull
git status --porcelain          # 必须无输出
conda activate rec

# 3) 数据自检（不通过就别开跑）
ls data/processed/IS/{train,val,test}.parquet data/processed/IS/item_meta.parquet
ls data/recbole/IS/IS.{train,val,test}.inter

# 4) 冒烟（必须做，2 分钟）：先 2 epoch 验证导出脚本能跑通
python serving/offline/train_recdcl.py --smoke --out /root/autodl-tmp/_smoke_art
python serving/offline/train_code_din.py --smoke --out /root/autodl-tmp/_smoke_art
ls -lh /root/autodl-tmp/_smoke_art/
#   检查：user_emb (50985,64)、item_emb (25848,64)、code_din.pt 参数量 6,822,402

# 5) 正式跑（挂队列，避免 SSH 断线中断）
cat >> experiments/queue.txt <<'EOF'
python serving/offline/train_recdcl.py --out artifacts/v1
python serving/offline/train_code_din.py --variant a20 --emb_dim 256 --out artifacts/v1
EOF
grep -c "train_recdcl\|train_code_din" experiments/queue.txt   # 查重（应为 2）
bash experiments/queue.sh --foreground                          # 约 1–2 小时

# 6) 校验产物（脚本内置断言，但要亲眼看一遍）
python - <<'PY'
import numpy as np, torch
u = np.load('artifacts/v1/user_emb.npy'); i = np.load('artifacts/v1/item_emb.npy')
assert u.shape == (50985, 64) and u.dtype == np.float32, u.shape
assert i.shape == (25848, 64) and i.dtype == np.float32, i.shape
sd = torch.load('artifacts/v1/code_din.pt', map_location='cpu')
n = sum(v.numel() for v in sd.values())
print('params', n); assert n == 6822402, n
print('OK')
PY

# 7) 回传（产物共 ~50MB，直接 scp 比 OSS 简单）
#    本机执行：
scp -P <port> -r root@<host>:/root/autodl-tmp/deeptime-rec/artifacts/v1 ./artifacts/

# 8) 【重要】关机 / 释放实例
```

### 11.5 三个必须避开的坑

| 坑 | 症状 | 避法 |
|---|---|---|
| **ID 空间错位** | `item_emb` 变成 (25849, 64) 或首行全零 | 导出走 `dataset.field2token_id`，切掉 `[PAD]` 行（RecBole 内部 ID = token+1）。这是 2026-11-28 让 TI-LightGCN 5 个 seed 作废的同一个坑 |
| **`saved/` 里的旧 checkpoint 不是 RecDCL** | 想省事直接拿 `saved/*.pth` 用 | 那里只有 BPR / LightGCN / TILightGCN（11/27–28），**必须重训** |
| **变体选错** | 导出成 a10（CL-DIN）而非 a20（CoDe-DIN 定稿版） | 论文第四章主结果是 **D2+D3 组合 = `variant a20`**，测试 AUC 0.79411（seed 均值）；用 a10 的 0.78512 对不上表 4-x |
| **实例忘了关** | 按小时计费还在跑 | 第 8 步；AutoDL 控制台确认"关机"而非仅退出 SSH |

### 11.6 要不要考虑"不等 GPU 先开工"

要，而且推荐。按 §10.2：

- GPU 相关只占 **2 个 P0 任务、共 ~2 小时机时**；
- D1–D4 的其余 90% 编码工作（`core/`、`api/`、前端、数据导出）全在本机完成；
- 唯一代价是 D2–D4 期间主链路跑不起来，用降级链路（ItemKNN + 热度榜）联调即可。

**所以 GPU 的正确做法是：D1 上午写完脚本 → 立刻开机跑 2 小时 → 回传产物 → 关机。** 既不用提前规划排队，也不会卡住后续 4 天。