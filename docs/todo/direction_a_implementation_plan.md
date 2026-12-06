# 方向 A 实施规划：行为感知排序模型（BA-DIN）

## 当前进展

### ✅ 已完成

1. **数据层修改**（`rank/data.py`）
   - ✅ 添加 `BEHAVIOR_MAP = {"show": 0, "click": 1, "collect": 2, "buy": 3}`
   - ✅ 修改 `build_history()` 支持 behavior 列（返回 4 元组）
   - ✅ 修改 `merge_histories()` 支持 behavior
   - ✅ 修改 `pad_sequences()` 和 `pad_fixed_sequences()` 返回 behavior 序列
   - ✅ 修改 `user_gap_days()` 兼容 4 元组
   - ✅ 所有现有测试通过（20/20）

2. **模型层**（`rank/models/ba_din.py`）
   - ✅ 实现 `BehaviorAwareDIN` 类
   - ✅ 行为嵌入层（4 维，可学习）
   - ✅ 信任度 MLP：`[hist_e, cand_e, behavior_e] → trust ∈ [0,1]`
   - ✅ 注意力调制：用户表示按平均信任度缩放
   - ✅ 退化等价测试（`tests/test_ba_din.py`）

3. **实验框架**（`experiments/run_rank.py`）
   - ✅ 添加 `"a8": "ba_din"` 到 `EXP_DIRS`
   - ✅ 修改 `score_candidates()` 支持 BA-DIN（传递 behavior 序列）

### ⏳ 待完成

1. **修改 `train_one()` 函数**
   - 根据 variant 选择 `build_model()` 或 `build_ba_din()`
   - 训练循环中传递 behavior 序列给模型
   - 更新 `VARIANT_LABELS` 添加 a8

2. **更新评估函数调用**
   - `score_candidates()` 调用时传递 `variant` 参数
   - 确保 val/test 评估都正确使用 behavior 信息

3. **更新 `scripts/table4_1.py`**
   - 添加 a8 (BA-DIN) 到汇总表

4. **运行实验**
   - 冒烟测试：`python experiments/run_rank.py --variant a8 --seeds 0 --epochs 2 --smoke`
   - 正式实验：5 seed × BA-DIN
   - 对比 A0 (DIN) vs A8 (BA-DIN)

## 代码修改清单

### `experiments/run_rank.py` 需要修改的位置

**位置 1：模型创建（第 153 行）**
```python
# 原代码
model = build_model(variant, 1, n_items, emb_dim=args.emb_dim).to(device)

# 改为
if variant == "a8":
    from rank.models.ba_din import build_ba_din
    model = build_ba_din(1, n_items, emb_dim=args.emb_dim).to(device)
else:
    model = build_model(variant, 1, n_items, emb_dim=args.emb_dim).to(device)
```

**位置 2：训练循环（第 197-209 行）**
```python
# 原代码
seq_i, seq_t, seq_m = pad_sequences(...)
p = model(si, st, sm, ci, ct, gp)

# 改为
pad_result = pad_sequences(...)
if variant == "a8" and len(pad_result) == 4:
    seq_i, seq_t, seq_m, seq_b = pad_result
    sb = torch.as_tensor(seq_b, device=device, dtype=torch.long)
    p = model(si, st, sm, ci, ct, sb, gp)
else:
    seq_i, seq_t, seq_m = pad_result[:3]
    p = model(si, st, sm, ci, ct, gp)
```

**位置 3：评估调用（第 216-218 行和第 251-252 行）**
```python
# 添加 variant 参数
es_scores = score_candidates(model, hist_train, ..., variant=variant)
scores = score_candidates(model, hist, ..., variant=variant)
```

**位置 4：添加 VARIANT_LABELS**
```python
# 在 rank/models/rank_model.py 或 run_rank.py 中添加
VARIANT_LABELS["a8"] = "BA-DIN（行为感知）"
```

### `scripts/table4_1.py` 需要修改

```python
# 在 ROWS 列表中添加
("a8", "BA-DIN（行为感知）", "ba_din", "main"),
```

## 预期效果

基于数据诊断：
- **buy/collect**（rating 4-5）：100% 正样本 → 高信任度
- **click/show**（rating 1-3）：0% 正样本 → 低信任度

BA-DIN 应该学会：
- 给 buy/collect 行为更高的注意力权重
- 降低 click/show 行为的影响
- 预期 test_auc 提升 2-5%（相比 A0 DIN）

## 实验计划

1. **冒烟测试**（30 分钟）
   ```bash
   python experiments/run_rank.py --variant a8 --seeds 0 --epochs 2 --smoke
   ```
   验证：模型能训练、behavior 信息正确传递、输出合理

2. **正式实验**（2-3 小时）
   ```bash
   python experiments/run_rank.py --variant a8 --seeds 0 1 2 3 4
   ```

3. **结果分析**
   - 对比 A0 vs A8 的 test_auc
   - 检查 trust 分布（是否真的区分了行为类型）
   - 统计显著性检验（配对 t-test）

## 创新点总结

**方向 A：行为感知注意力（Behavior-Aware Attention）**

- **核心洞察**：数据中 buy/collect 是正反馈（100% 正样本），click/show 是负反馈（0% 正样本）
- **算法设计**：引入行为类型嵌入 + 信任度门控，让模型学会区分"信任的行为"和"噪声行为"
- **创新价值**：
  - 不是简单加 γ，而是引入新的信号维度（行为类型）
  - 与时间衰减正交（可以同时有 trust × time_decay）
  - 对标论文中张啸的 LS-TGNN 也有行为建模，但我们是显式的信任度门控
- **预期贡献**：
  - 如果 test_auc 提升显著 → 第四章有真正的算法创新
  - 如果不显著 → 诚实说明行为类型信号在稀疏数据上的边界

## 时间估计

- 完成代码修改：30 分钟
- 冒烟测试：30 分钟
- 正式实验：2-3 小时
- 结果分析：30 分钟
- **总计：约 4 小时**

如果成功，论文第四章可以从"实验发现"升级为"算法创新 + 实验验证"。
