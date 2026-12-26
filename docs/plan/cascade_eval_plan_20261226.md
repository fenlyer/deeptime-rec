# 级联（召回→排序）评估方案 2026-12-26

> 目标：补上 STATUS 阻塞项 8——第三章 HMRC 召回与第四章 CoDe-DIN 排序从未连起来评测。
> 产出一组可写入论文（4.5.4 / 5.5 节，并消去"级联尚未评估"的表述）的数字。
> 前置复核见 `docs/级联重排评估可行性分析.md`（本文对其 3 处结论做了修正，见 §7）。

## 1. 评估对象与口径

链路：`IS 测试用户 → HMRC 召回（RecDCL 主路 + ItemKNN 辅路，RRF k=60）→ top-N 候选 → CoDe-DIN 重排 → top-20`。

| 项 | 取值 | 理由 |
|---|---|---|
| 数据集 | IS，冻结切分 `data/processed/IS/{train,val,test}.parquet` | 与三、四章同源 |
| 召回侧历史 / 屏蔽 | train ∪ val；已交互物品全部屏蔽 | 与第三章 test 口径一致（`ablation_channel_selection.py:408`） |
| 测试目标 | `test.parquet` 每用户 1 个测试物品，全部 50,985 用户 | 与第三章一致；另按 rating≥4（42,147）出子集口径 |
| 召回融合 | RRF，k=60，**全量排名**（不做 Top-M 截断） | 主口径 = 第三章口径；在线截断口径另列（§3-E） |
| 候选数 N | 主 N=100；敏感性 N∈{20,50,100,200,500}（只算覆盖率，重排只跑 N=20/100） | N=100 与第四章 1 正+99 负的候选规模一致 |
| 排序模型 | `artifacts/v1/code_din.pt`（a20 = CoDe-DIN，D2+D3，seed0），推理路径与 `rank/models/cl_din.py` 一致（γ=0，Δ_day 口径同） | 与第五章部署产物同一份权重，级联结果可直接代表线上链路 |
| 候选时间 | 该用户测试交互的 timestamp（与 `run_rank.py` 评估同） | 避免时间差口径漂移 |
| 序列 | 历史按时间升序，截断最近 50 条 | 与第四章一致 |
| 指标 | 级联 Recall@10/20、NDCG@10/20（全空间悲观并列排名）；候选覆盖率 hit@N；候选内 AUC、候选内 NDCG@20 | 前两组回答"端到端多好"，后两组回答"排序在候选内是否有效" |
| 随机性 | 纯推理，无训练；随机基线用固定 seed=0 | 结果可复现 |

**必须写进论文的三条限定**：
1. 级联的 AUC/NDCG **不能与表 4-x 直接比**——候选集是召回给出的 100 个高相关物品，不是 99 个随机负样本，难度分布不同（可行性分析 §2 坑 3，成立）。
2. 级联 NDCG 低于召回-only 是**结构性结果**：排序只在 N 个候选内换序，召回没召回的必然丢（覆盖率上限即级联上限）。因此论文要同时报覆盖率。
3. 召回嵌入来自 `artifacts/v1`，**单份产物、seed 未知**（见 §7-2），故为单点结果，不是 5 seed 均值；不能做跨 seed 配对检验。

## 2. 前置修复：`item_emb.npy` 行序错位（阻塞）

`artifacts/v1/item_emb.npy` 按 RecBole 内部 ID 顺序存放，而行号被当作 processed item_idx 使用。
RecBole 的 `pd.factorize`（`recbole/data/dataset/dataset.py:1205`）按 token 首次出现顺序编号，
物品 token 在 `IS.train.inter` 中并非升序（首行即 `user 0 → item 38`），故错位；用户 token 恰好升序，
`user_emb` 侥幸对齐。仓库里唯一的正确实现是 `models/id_map.py`，`serving/offline/train_recdcl.py` 没有用它。

**修复方式（不需要 GPU、不需要重训）**：现有嵌入矩阵第 n 行就是内部 ID n，因此只要按
「train→val→test 首次出现顺序」重建 token→行号映射，把旧矩阵重排即可。
- 脚本 `scripts/recalibrate_artifact_emb.py`，输出 `results/cascade/emb_recalibrated/{user_emb.npy,item_emb.npy,recalibration.json}`；
- **不动 `artifacts/v1/`**（是否发布为 v2、是否同步表 5-8 由用户决定，见 §6）；
- 自检门槛：重排后主路 NDCG@20 必须回到论文量级（≈0.022，抽样 1000 用户），HMRC ≈0.0245；重排前主路应为 0。

## 3. 对照组

| 组 | 说明 | 回答的问题 |
|---|---|---|
| A 召回-only | HMRC 全量 RRF 的名次直接当最终列表 | 端到端基线（= 第三章口径） |
| B 主路-only → 排序 | 去掉 ItemKNN 辅路，RecDCL top-N → CoDe-DIN | 辅路对级联是否有贡献 |
| C 候选内随机 | HMRC top-N → 固定 seed 随机排序 | 排序模型在候选内的增益下界 |
| **D 级联（主结果）** | HMRC top-N → CoDe-DIN | 端到端效果 |
| E 在线口径 | 同 D，但召回按 serving 的 Top-M=1000 部分排序 | 线上链路与论文口径的差。**全量跑已剔除**：300 用户冒烟显示 E 与 D 的 NDCG@20 差 0.00003（0.02482 vs 0.02479），截断不影响结论，保留脚本能力不占全量算力 |

N 敏感性：A/C/D 在 N∈{20,50,100,200,500} 报覆盖率；D 另在 N=20 报完整指标。

## 4. 实现

- `experiments/cascade_eval.py`：输入 `data/processed/IS`、`artifacts/v1`、重排后的嵌入；
  逐用户「召回 → 重排 → 全空间名次」，经 `common/run.py` 记录到
  `results/cascade/{hmrc_codedin}/seed0/{metrics.json,per_user.parquet,config.yaml,manifest.json}`。
- 复用现有实现，不复制：召回 `serving/core/recall.py`（`recall_main/recall_aux/rrf_fusion`），
  排序 `serving/core/rank.py`（`CoDeDINRanker` 结构）+ `rank/data.py`（`build_history/merge_histories`），
  指标口径沿用 `eval/full_rank.py` 的悲观并列（并列按物品流行度定序，与 `experiments/fusion_offline.py` 同）。
- 纯 CPU 推理；按 CLAUDE.md 预计 >10 分钟 → 追加 `experiments/queue.txt`，tmux 后台跑，日志落 `results/cascade/`。
- 先冒烟（`--limit 300`，输出 `results/_smoke/`），核对 per_user 列、覆盖率量级、AUC 量级后再挂全量。

## 5. 预计耗时

实测（12 核 MacBook Pro，torch CPU）：300 用户 × 3 组模型前向（B/D/E 各 100 候选）= 58 秒，
其中排序前向占绝大部分（每对 ≈ L×1024×128 次乘加）。全量 50,985 用户、A/B/C/D 四组
（即 2 组模型前向）外推约 **1.7 小时**，挂 `experiments/queue.txt` 由 queue.sh 在 tmux 后台跑。

## 6. 产出与回填

- `results/cascade/.../metrics.json` + `per_user.parquet`（含每用户召回名次、级联名次、覆盖率、候选内 AUC），
  两个目标口径（全量 / rating≥4）都从 per_user 直接算，不需要重跑。
- 论文回填位置：4.5.4（级联评估）、5.5.2（在线口径一致性）、5.7 与结论中"级联尚未评估"的表述。
- 按红线 2，正文数字须先由 `scripts/make_tables.py` 进 `thesis/generated/numbers.json` 再用 `{{n:key}}` 引用；
  本次只负责把 results/ 与数字清单准备好，回填由用户决定（当前 `thesis/src/` 为空，论文载体是 docx）。
- **待用户决定**：① 是否把重排后的嵌入发布为 `artifacts/v2` 并同步表 5-8；② 是否为 5 seed 均值重训
  RecDCL（需 GPU ≈9h，本机无 RecDCL checkpoint）。

## 7. 对可行性分析文档的复核修正

| 原文 | 复核结果 |
|---|---|
| 坑 1 `item_emb` 行序错位、main-only NDCG=0、重排后回到论文量级 | ✅ 成立，已本地复现（重排前 main NDCG@20=0，重排后 0.0252、HMRC 0.0256，1000 用户） |
| 修法「改用 `field2token_id` 重导嵌入」 | ⚠️ 需 GPU + RecDCL checkpoint，本机 `saved/` 无该 checkpoint；**改用手头矩阵重排即可**，效果等价（§2） |
| 坑 2「截断口径 NDCG@20≈0.0099 vs 全量≈0.0202，差约 2 倍」 | ❌ 复现不出。重排后同一批用户：全量 0.02560、Top-M=1000 截断 0.02569，差异 <0.5%。截断只影响 RRF 尾部名次，对 top-20 几乎无影响 → 论文里不必把截断当作口径差异的主因 |
| 坑 4「无 5 seed checkpoint」 | ✅ 成立（`saved/` 只有 BPR/LightGCN/TILightGCN） |
| §4「候选覆盖率 0.11、级联 NDCG@20 0.0129」 | 覆盖率 ✅（实测 hit@100=0.109）；级联数字待本次执行确认 |
| §6「嵌入 seed 未知」 | ✅ 且无法反查：重排后主路名次与 `ablation_v2` 五个 seed 的 `per_user__recdcl__main` 相关性 0.87–0.96（seed4 最高 0.9607），但没有一个逐用户名次一致（相同比例 ≤1.9%）→ 该产物来自另一次训练，只能标注「单份部署产物，seed 未记录」 |