---
title: HMRC 各阶段效率基准测试
date: 2026-12-04
dataset: IS
hardware: RTX 2080 Ti 22GB / 16 vCPU / 60GB RAM
status: partial (RecDCL 推理缺失)
---

# HMRC Pipeline Benchmark（表 3-16）

## 数据

| 阶段 | 计算内容 | 耗时 | 内存/显存 |
|------|---------|------|----------|
| RecDCL 训练 | 单轮 17.5s / 284 epoch 收敛 / 总 101min | 6054s | 262 MB 显存 |
| RecDCL 推理 | 全用户全量打分取 Top-M | — | — |
| ItemKNN 构建 | 余弦相似度矩阵 (25848×25848, 3.68M 非零元) | 0.16s | CPU |
| ItemKNN 推理 | 50985 用户打分取 Top-M | 21.6s | CPU |
| 排名级融合 | RRF 合并取 Top-N | 0.23s | CPU |

## 数据来源

- **RecDCL 训练**: `results/ch3_recall/baselines/recdcl/seed0/manifest.json`
- **ItemKNN 构建/推理**: `scripts/benchmark_hmrc_pipeline.py` 实测
- **融合**: 模拟数据估算（parquet 版本不兼容无法读取真实 per-user 文件）

## 缺失项

1. **RecDCL 推理**: 无 checkpoint 保存，需重跑训练或修改 `run_recall_baseline.py` 加 `saved=True` 后重跑
2. **融合**: 需在 AutoDL（pyarrow 版本兼容）上重跑获取真实数据

## 脚本位置

- `scripts/benchmark_hmrc_pipeline.py` — 分阶段计时脚本
- 输出: `results/benchmark/hmrc_pipeline.json`

## 备注

- RecDCL 推理耗时预计 2–5 min（GPU batch forward，51K 用户 × 26K item）
- 融合 0.23s 是模拟数据估算，实际应在 AutoDL 上重测
