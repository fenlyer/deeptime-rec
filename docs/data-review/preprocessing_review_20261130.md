# 数据集预处理流程复核报告

**复核日期**: 2026-11-30  
**复核范围**: IS (Industrial Supply) 数据集  
**复核结论**: ✅ 预处理流程合理且完善，未发现数据泄漏或口径不一致问题

---

## 一、预处理流程概述

整个数据预处理由 `data/prepare_data.py` 作为唯一入口，处理链路包含 8 个步骤。

### 步骤 1: 文件探测

对原始数据文件做字节数统计、gzip 完整性校验（一次二进制遍历同时完成 CRC 校验与行数统计）。

### 步骤 2: 数据加载

根据数据源类型走不同路径：
- **Amazon (IS/TH/OP)**: 加载 `{name}_5core.csv.gz`，字段包含 `user_id, parent_asin, rating, timestamp`，毫秒时间戳转秒
- **AJ (Alibaba IJCAI15)**: 分块加载 `user_log_format1.csv`（~1.9GB），将 MMDD 整数时间戳补齐为 2014 年秒级时间戳

### 步骤 3: 行为推导

根据评分或行为类型映射反馈强度 α_r：
- **Amazon**: rating 5→buy(3.0), 4→collect(1.5), 3→click(1.0), 1/2→show(0.1)
- **AJ**: action_type 0→click(1.0), 1→cart(1.2), 2→buy(3.0), 3→collect(1.5)

### 步骤 4: 聚合去重

将原始记录聚合为 `(user_id, item_id, behavior)` 唯一行，timestamp 取 max，并记录原始行为条数 `n_records`。

### 步骤 5: K-core 过滤

k=5，在 `(user, item)` 对层面迭代过滤。由于 Amazon 官方文件已预过滤，首轮无变化即退出（实际是校验性复核）。AJ 数据集经过 4 轮迭代从 31,901,140 对收敛到 30,875,771 对。

### 步骤 6: 统计计算

计算全量口径的数据集级统计（用户数、商品数、交互对数、稀疏度、长尾集中度、行为分布、时间跨度等），写入 `stats.json`。

### 步骤 7: 时序 LOO 划分

以 `(user_id, item_id)` 对为单位，按每对的最后交互时间排序：
- 每用户最后 1 对 → **test**
- 倒数第 2 对 → **val**
- 其余 → **train**

交互不足 3 对的用户仅拆 test（无 val）。时间戳并列时按 item_id 字典序 tie-break。

### 步骤 8: 建模产物生成

- **边权重**: 仅基于训练集计算式(4-1) `w(u,i) = sum(alpha_r * exp(-lambda * (T_now - t) / T))`
  - T = 86400 秒
  - lambda = 0.001
  - T_now = 训练集最大时间戳
- **BPR 三元组**: 仅基于训练集
  - 正样本: rating >= 4
  - 硬负样本: rating <= 2
  - 每个正样本配 4 个负样本
  - hard_ratio = 0.5（替换上限）
- **连续 ID 映射**: user_id/item_id 编码为从 0 开始的连续整数

### 后续导出

`scripts/export_recbole.py` 将 `processed/IS` 的 train/val/test 转为 RecBole atomic 格式（`.inter` 文件），以 `benchmark_filename` 方式加载冻结切分。

---

## 二、各步骤合理性评估

### 切分方式: ✅ 合理

采用 per-user LOO 时序划分，是推荐系统评估的标准做法。划分单位是 `(user, item)` 对而非行为记录，避免了同一对被切到 train 和 test 造成标签泄漏。与 Amazon 官方 `last_out` 测试集重合率达 99.998%+，验证了实现正确性。

### 图构建仅用训练集: ✅ 已修复

根据 `stats.json` 的实际数据，IS 的 `edges.csv` 行数为 310,977，恰好等于训练集对数。`triples.csv` 同样只基于训练集构建。这解决了 2026-11-13 复核报告中 A1 项提出的数据泄漏问题。

### 负样本采样: ✅ 合理但有说明缺口

实现为正样本 1:4 负样本，`hard_ratio=0.5` 作为替换上限。硬负池由 rating<=2 的物品构成，软负从未交互物品中均匀采样。实际硬负占比：
- IS: 14.3%
- TH: 21.3%
- OP: 14.1%
- AJ: 0%（AJ 无 rating 字段，无硬负池）

这是因为只有部分用户存在 rating<=2 的历史交互。`data/README.md` 第 186 行已明确说明，论文写 1:4 时不要顺带声称"约一半是硬负"。

### 边权重函数: ✅ 合理

lambda=0.001 对应半衰期 693 天（约 1.9 年），与工业品采购周期匹配。T_now 取训练集最大时间戳而非墙钟时间，保证可复现。

### 数据校验: ✅ 完善

- `CHECKSUMS.sha256` 包含全部 60 个文件的 SHA256 校验值，当前全部通过
- 三个 verify 脚本独立于 `prepare_data.py`，提供交叉验证

---

## 三、发现的问题

### 问题 1 (已修复，无风险): 数据泄漏 — A1 项

**2026-11-13 复核报告**指出 `edges.csv` / `triples.csv` 曾用全量数据构建，存在端到端标签泄漏。

**当前状态**: 已修复并验证
- IS: edges 310,977 = train 对数 310,977 (非全量 412,947)
- TH: edges 6,206,924 = train 对数
- OP: edges 1,354,262 = train 对数
- AJ: edges 30,035,717 = train 对数

`split_check` 字段全部通过 `test_no_leak: true`, `val_no_leak: true`。

### 问题 2 (低风险): 测试目标包含负向交互

LOO 保留每位用户的最后一条交互作为测试目标，不论其评分高低。根据 IS 评分分布，rating<=2 占 8.2%。这意味着约 8% 的测试目标是负向交互（show 行为），而训练侧将 rating<=2 视为硬负。

**方法论上没有问题**（test 对不参与训练），但评估指标（Recall@K）的含义需要理解：模型需要召回用户最后的交互，即使是低分交互。当前 `eval/eval.yaml` 提供了 `target: all` 和 `target: pos` 两种选项，允许分开评估。

### 问题 3 (无风险): T_now 全量 vs 训练集的微小差异

`data/README.md` 第 7 条已说明 `stats.json` 的 `timestamp_max` 是全量最大时间戳，而 `edge_weight.t_now` 是训练集最大时间戳。IS 两者差约 1 天（1692994801 vs 1692892488）。这是预期行为，不影响正确性。

### 问题 4 (已清理): AJ 时间戳整体晚 1 天

2026-11-13 复核报告 A7 项指出 AJ 时间戳换算公式 `days_before_month[month] + day` 应改为 `+ day - 1`。当前 `prepare_data.py` 第 213 行已修正为 `(days_before_month[month] + day - 1) * SECONDS_PER_DAY`。表 5-1 写 2014-05~2014-11（月粒度）不受影响。

---

## 四、与论文口径的一致性

### 完全一致的项目

| 口径项 | 文档声明 | 实际验证 |
|---|---|---|
| 统计单位 | (user_id, item_id) 唯一对 | `compute_stats` 内先 `drop_duplicates(["user_id","item_id"])` |
| 5-core 过滤 | k=5，官方文件已过滤 | Amazon 首轮无变化即退出；AJ 4 轮收敛 |
| LOO 时序划分 | 每用户最后 1 对→test，倒数第 2→val | `temporal_split` 实现一致，与官方 last_out 重合率 99.998%+ |
| 图构建仅用训练集 | edges/triples 不含 test/val | edges 行数 = train 对数，split_check 全绿 |
| 边权重函数 | w = alpha_r * exp(-0.001 * delta_t / 86400) | `compute_edge_weights` 实现完全一致 |
| 正负样本口径 | rating>=4 为正，rating<=2 为硬负，1:4 负采样 | `build_bpr_triples` 实现一致 |
| 反馈强度 alpha_r | 5→3.0, 4→1.5, 3→1.0, 1/2→0.1 | `BEHAVIOR_WEIGHTS` 与 `RATING_TO_BEHAVIOR` 一致 |
| 四数据集规模 | 表 5-1 / 表 3-3 数字 | `stats.json` 与 `verify_5_1_data.py` 完全一致 |
| 稀疏度 | 均不低于 99.96% | IS 99.9687%, TH 99.9966%, OP 99.9896%, AJ 99.9872% — 均成立 |
| 训练集人均交互 | IS 6.10 | 310,977 / 50,985 = 6.10 |
| 冷启动分层 | 53.7/33.5/11.9/0.9（训练集口径） | `verify_5_6_cold_start.py` 复现一致 |

### 需要注意的口径区分

项目明确区分了两种统计口径，并在 `data/README.md` 第 6 条中做了清晰声明：
- **全量口径** (train+val+test 合并去重): 用于表 3-3 数据集统计、3.5.1 数据集描述
- **训练图口径** (仅 train 对): 用于 3.1 数据画像、图 3-1~3-5、3.3.4 长尾分析、3.5.4 lambda 敏感性

这种区分是合理的，因为图只由训练集构建，画像应反映模型实际看到的边。

---

## 五、总结

### 预处理流程整体评价: ✅ 合理且完善

**关键优点**:
1. **单一入口**: `prepare_data.py` 是唯一写入口，避免了多脚本产出不一致
2. **防泄漏设计**: edges/triples 仅由训练集构建，LOO 以对为单位划分
3. **可复现性**: T_now 取数据集最大时间戳、tie-break 按 item_id 排序、随机种子固定
4. **完善校验**: SHA256 校验和、三个独立 verify 脚本、LOO 不变量检查、官方划分互校
5. **口径文档化**: `预处理口径冻结.md` 明确了六条核心口径，`data/README.md` 详细记录了两种统计口径的分工

**未发现数据泄漏、切分不合理或口径不一致的问题。** 之前 2026-11-13 复核报告中提出的 A1 项（数据泄漏）已修复并验证。文档与实际产物完全对齐。

---

**复核人**: Claude Sonnet 5.5  
**复核方法**: 静态代码审查 + 数据产物校验  
**复核范围**: data/prepare_data.py, data/processed/IS/, data/CHECKSUMS.sha256, scripts/export_recbole.py, eval/eval.yaml, data/stats.json, data/README.md, docs/预处理口径冻结.md
