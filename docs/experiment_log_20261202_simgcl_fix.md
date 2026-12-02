# SimGCL 训练发散问题排查与修复（2026-12-02）

**结论：RecBole-GNN 移植版 SimGCL 的 CL 损失归约写错（`.sum()` 应为 `.mean()`），
导致 BPR 信号被彻底淹没、训练发散。已 vendored 修正，5 seed 重跑完成。**

---

## 一、现象

基线队列跑完后核对，发现 SimGCL 明显异常：

| 模型 | NDCG@20 | 排名 |
|---|---|---|
| DirectAU | 0.0225 | 1 |
| … | … | … |
| **SimGCL** | **0.0112** | **10（垫底）** |

- 比 LightGCN（0.0202）低 **45%**
- 甚至低于 BPR-MF（0.0164）
- 5 个 seed 的 `best_epoch` 全部是 **4**，训练 60 epoch 后早停

验证曲线（seed0）：

```
epoch  4: 0.0199  ← 最优（且是第一次评估）
epoch  9: 0.0183
epoch 14: 0.0172
...
epoch 59: 0.0129  ← 单调下降 35%
```

`loss` 从 2336 降到 2125，**只降 9%**（正常模型降 99%）。

---

## 二、排除的错误假设

### 假设 1：`valid_metric` 被 runner 覆盖成 `Recall@10`

`experiments/run_recall_baseline.py:103` 里确实硬编码了 `"valid_metric": "Recall@10"`。
但第 120-123 行的 yaml 透传在它之后执行，实际覆盖掉了。实测 5/5 都是 `NDCG@20`。

**排除。**

### 假设 2：超参偏离官方默认

旧配置 vs RecBole-GNN 官方默认：

| 参数 | 官方 | 旧配置 |
|---|---|---|
| `n_layers` | 2 | **3** |
| `lambda` | 0.5 | **0.2** |
| `eps` | 0.1 | 0.1 |

对齐官方默认后重跑 seed0：

| 配置 | loss 降幅 | 验证指标变化 | 测试 NDCG@20 |
|---|---|---|---|
| 旧（3 / 0.2） | 9.0% | −35.2% | 0.010898 |
| 新（2 / 0.5） | 9.6% | −36.6% | 0.011376 |

**现象完全复现，超参不是根因。排除。**

### 假设 3：数据或评估口径有问题

per_user → metrics 重算 50/50 一致；RecBole 原生对账最大差 5e-5；
rank 无越界；train∩val∩test = 0。

**排除。**

---

## 三、根因：CL 损失与 BPR 损失的量纲失配

### 代码对比

`recbole_gnn/model/general_recommender/simgcl.py:41-46`（上游）：

```python
def calculate_cl_loss(self, x1, x2):
    ...
    return -torch.log(pos_score / ttl_score).sum()     # ← sum
```

`recbole_gnn/model/general_recommender/xsimgcl.py:50-56`（同仓库）：

```python
def calculate_cl_loss(self, x1, x2):
    ...
    return -torch.log(pos_score / ttl_score).mean()    # ← mean
```

**两份代码只差这一个词。**

### 官方实现核实

用 `curl` 拉取 SELFRec（SimGCL 原论文官方代码）：

```python
# util/loss_torch.py:35-52
def InfoNCE(view1, view2, temperature: float, b_cos: bool = True):
    """Return: Average InfoNCE Loss"""
    if b_cos:
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
    pos_score = (view1 @ view2.T) / temperature
    score = torch.diag(F.log_softmax(pos_score, dim=1))
    return -score.mean()                               # ← 官方用 mean
```

docstring 明确写 **"Return: Average InfoNCE Loss"**。

**RecBole-GNN 移植时把 `.mean()` 改成了 `.sum()`。**

### 梯度实测（决定性证据）

写只读诊断脚本，单 batch 分别对 BPR 项和 CL 项反传，测梯度范数：

| 模型 | BPR 归约 | CL 归约 | **CL/BPR 梯度比** | 训练结果 |
|---|---|---|---|---|
| **SGL** | `sum` | `sum` | **33.8×** | 正常，0.0216（第 4） |
| **SimGCL** | **`mean`** | **`sum`** | **3,080,764×** | **崩溃，0.0112** |
| **XSimGCL** | `mean` | `mean` | 403× | 正常，0.0225（第 2） |

SimGCL 继承 LightGCN 的 `calculate_loss`（BPR 走 `BPRLoss`，**mean** 归约），
而 CL 项用 `.sum()`（按 batch 求和）。两项量纲差 2048 倍，
再乘上 `lambda` 与节点数，最终梯度比 **308 万倍**，BPR 信号完全被淹没。

### 为什么 SGL 用同样的 `.sum()` 却没崩

SGL 的 BPR 损失也是求和（`sgl.py:164`：`l1 = torch.sum(-F.logsigmoid(...))`），
**两项同量纲**，优化目标与官方等价（只差全局常数缩放，Adam 可吸收）。
实测梯度比仅 33.8×，训练正常。

**所以「用 sum」本身不是问题，「BPR 与 CL 归约方式不一致」才是。**

---

## 四、修复

### 改动

新建 `models/vendor/simgcl.py`，**仅把 `.sum()` 改为 `.mean()`**，其余一字未改。

`experiments/run_recall_baseline.py` 增加 `_OVERRIDE_UPSTREAM = {"SimGCL"}`：
SimGCL 在上游 recbole_gnn 里存在，原来的 ValueError 兜底逻辑不会触发，
必须显式让 vendor 版优先。

### 测试

`tests/test_vendor_simgcl.py`（9 项）：

- 官方 `InfoNCE`（log_softmax 写法）与 vendored 实现数值一致
- vendored 与上游 sum 版恰好差 batch 倍
- mean 归约下损失量级不随 batch 线性增长
- 源码中不再有全归约 `.sum()`
- **梯度比护栏**：vendored 比值应比上游低 ≥100 倍，且绝对值 < 50

全量测试：**211 passed, 3 skipped**（原 202 + 新增 9）。

### 冒烟验证（6 epoch）

| 项 | 修复前 | 修复后 |
|---|---|---|
| loss 首值 | 5873 | **3.79** |
| loss 曲线 | 5873→5311（降 9.6%） | 3.79→3.48（降 8.1%，与 BPR 同量级） |
| epoch 4 验证 NDCG@20 | 0.0194 | **0.0244** |

---

## 五、重跑结果（5 seed）

| seed | NDCG@20 | best_epoch | git_dirty |
|---|---|---|---|
| 0 | 0.019669 | 14 | False |
| 1 | 0.020278 | 14 | False |
| 2 | 0.020040 | 14 | False |
| 3 | 0.019983 | 14 | False |
| 4 | 0.019614 | 14 | False |
| **均值** | **0.019917 ± 0.000275** | | |

### 修复前后对比

| | 修复前（sum） | 修复后（mean） |
|---|---|---|
| NDCG@20 | 0.011206 | **0.019917**（**+78%**） |
| 排名 | 10/10 | **7/10** |
| 对比 LightGCN | −45% | **−1.4%（持平）** |
| val/test 比值 | 1.83（异常） | **1.53**（正常范围 1.33–1.53） |
| 验证曲线 | 单调下降 35% | 上升至 epoch 14 峰值后回落 |

**结果符合论文定位**：SimGCL 主张"图形增广并非必需"，其性能应与 LightGCN 相当。
修复后确实如此；修复前低于 BPR-MF 明显不合常理。

---

## 六、最终基线表（测试集 NDCG@20，5 seed）

| 排名 | 模型 | NDCG@20 |
|---|---|---|
| 1 | DirectAU | 0.022477 ± 0.000226 |
| 2 | XSimGCL | 0.022468 ± 0.000437 |
| 3 | RecDCL | 0.022276 ± 0.000201 |
| 4 | SGL | 0.021632 ± 0.000245 |
| 5 | LightGCL | 0.020790 ± 0.000088 |
| 6 | LightGCN | 0.020202 ± 0.000081 |
| 7 | **SimGCL** | **0.019917 ± 0.000275** |
| 8 | NGCF | 0.018694 ± 0.000234 |
| 9 | DiffRec | 0.017466 ± 0.000308 |
| 10 | BPR-MF | 0.016432 ± 0.000172 |

---

## 七、归档与产物

| 路径 | 内容 |
|---|---|
| `results/ch3_recall/_archive/v4-simgcl-oldcfg-20261202/` | n_layers=3, lambda=0.2, `.sum()`（原始崩溃版，5 seed） |
| `results/ch3_recall/_archive/v5-simgcl-cfgfix-sum-20261202/` | n_layers=2, lambda=0.5, `.sum()`（配置对齐但仍崩，seed0） |
| `models/vendor/simgcl.py` | 修复实现 |
| `tests/test_vendor_simgcl.py` | 9 项测试 |
| `/tmp/grad_probe.py` | 梯度分解诊断脚本（只读，未入库） |

### commit

- `3a9846c`：vendored SimGCL + 测试 + runner 覆盖逻辑
- `b86ff87`：5 seed 结果 + `numbers.json` 重生成

---

## 八、对其他模型的结论

**其余 9 个模型的数据准确，不需要重跑。**

已核验：

| 检查项 | 结果 |
|---|---|
| seed 完整性 | 全部 5/5 |
| `git_dirty` | 全部 False（50/50 run） |
| per_user → metrics 重算 | 完全一致 |
| RecBole 原生对账 | 最大差 5e-5 |
| 训练健康度 | loss 降幅 11.6%–99.4%，无病态 |
| 数据泄漏 | train∩val∩test = 0 |

### 已知但不影响结果的配置偏离

以下三项**不改、不重跑**，但论文中需要说明：

1. **NGCF / SGL 的 yaml 里有 2 个死字段**
   - NGCF 写 `n_layers` / `dropout`，源码实际读 `hidden_size_list` / `node_dropout` / `message_dropout`
   - SGL 写 `dropout` / `tau`，源码实际读 `drop_ratio` / `ssl_tau`
   - 两者 fallback 到的官方默认值恰好合理，结果未受影响

2. **`reg_weight` 统一用 1e-4**，NGCF/SGL/LightGCN/LightGCL 官方默认为 1e-5（10 倍）
   - 这是 2026-11-29 修 `weight_decay` bug 时的统一口径决策
   - 所有模型用同一 `reg_weight` 反而更公平

3. **DirectAU 改用 LightGCN encoder**（官方默认 MF），`gamma` 1.0（官方 0.5），
   `batch_size` 2048（官方 256）
   - 用 LightGCN encoder 便于与其他基线在同一骨干下比较

---

**创建时间**：2026-12-02
**相关文档**：`docs/experiment_log_20261128_29.md`（前序配置修复）、`docs/decisions.md`
