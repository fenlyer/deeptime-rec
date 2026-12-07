---
title: HMRC 各阶段效率基准测试
date: 2026-12-07
dataset: IS
hardware: RTX 4090 D 24GB（推理三项）/ RTX 2080 Ti 22GB（训练行）
status: done（两项缺失值已实测补齐）
---

# HMRC Pipeline Benchmark（表 3-16）

## 数据

全部为实测值，无模拟、无估算。

| 阶段 | 计算内容 | 耗时 | 内存/显存 |
|------|---------|------|----------|
| RecDCL 训练 | 单轮 17.53s（340 轮计时均值）/ 284 epoch 收敛 / 总 101min | 6054.3s | 262.2 MB 显存 |
| RecDCL 推理 | 全用户全量打分取 Top-M（50985 用户 / 25848 物品 / 200 批） | 3.47s | 184.9 MB 显存 |
| ItemKNN 构建 | 余弦相似度矩阵（train-only，25848×25848，3,133,732 非零元） | 0.15s | CPU |
| ItemKNN 推理 | 50985 用户打分取 Top-M（与推理共用同批） | 5.23s | CPU |
| 排名级融合 | RRF(k=60) 合并取 Top-20 | 111.14s | CPU |
| **推理管线合计** | 上表后三相之和 | **119.83s** | — |

## 口径说明

- **RecDCL 训练行**：读 `results/ch3_recall/baselines/recdcl/seed0/manifest.json`，**未为基准重跑**，故该行硬件为 RTX 2080 Ti 22GB。表中另四行在 RTX 4090 D 24GB 实测。
- **RecDCL 推理**：复用 `saved/RecDCL-Dec-01-2026_19-16-53.pth`（seed0, epoch 284, best_valid 0.0296），按 (best_valid_score, best_epoch) 双键匹配到 manifest，不重训。批大小 256 用户，与 `run_recall_baseline.py` 的 `eval_batch_size/item_num` 同口径。
- **ItemKNN 构建**：`build_itemknn(train)`，训练集建图。旧值 0.16s / 3,677,470 nnz 用的是 train+val，与管线口径不一致，已废弃。
- **排名级融合**：在真实 (50985, 25848) 打分矩阵上流式执行 `renorm → rrf_fuse(k=60) → top20 argpartition`，两路各一次 argsort 为主要成本。旧的 0.23s 是 51K 行 × 2 的 pandas merge 估算，与真实 RRF 不同量级，已废弃。
- 三段计时互不重叠，之和 119.83s 即管线推理总耗时。

## 数据来源

- 实测：`scripts/benchmark_hmrc_pipeline.py` → `results/benchmark/hmrc_pipeline.json`
- 训练行：`results/ch3_recall/baselines/recdcl/seed0/manifest.json`
- 已落 `thesis/generated/numbers.json` 的 `benchmark.hmrc_pipeline.*`（26 个键）

## 复现

```bash
conda run -n recbole_env python -u scripts/benchmark_hmrc_pipeline.py
# 冒烟（前 2 批，产物落 _smoke，不进 numbers.json）
conda run -n recbole_env python -u scripts/benchmark_hmrc_pipeline.py \
    --max-batches 2 --out results/_smoke/benchmark/hmrc_pipeline.json
```

脚本在缺 checkpoint 或缺真实数据时只写 `{"status": "SKIP"}` 并非零码退出，不产出任何数字。
