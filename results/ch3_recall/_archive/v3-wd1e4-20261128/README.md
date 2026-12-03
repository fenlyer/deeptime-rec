# 旧 25 run 归档（2026-12-01 归档）

这批 run 于 2026-11-28 02:10 完成（commit 2dec68d），使用 `weight_decay: 1e-4`。

## 为什么归档

`weight_decay=1e-4`（Adam L2）与 `reg_weight=1e-4` 叠加，把 64 维 embedding 压到接近 0：
- 旧 LightGCN 训练 loss 恒为 0.693147（= ln2），38 epoch 完全未学习
- 旧 LightGCN NDCG@20 = 0.0039，SGL = 0.0218

`docs/experiment_log_20261128_29.md` 第二节记录"修正前 30 个基线 run 全部作废，需要重跑"，
但该重跑未执行。2026-11-29 的 commit b9e46f5 修正了 yaml，结果本身仍是旧的。

## 处置

2026-12-01 重跑 5 模型 × 5 seed，产物写入 `results/ch3_recall/baselines/`。
本目录仅作证据保全，`scripts/make_tables.py` 会跳过 `_` 前缀目录，不会进 numbers.json。
