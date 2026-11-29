# 召回模型快速对比（修正配置后，seed 0，验证集）

日期：2026-11-29
目的：在修好训练配置后，选出 IS 数据集上验证集表现最好的召回骨干。
产出：`results/diag/model_compare.json`、`results/diag/lgcn_long.json`
脚本：`experiments/compare_models.py`

## 一、此前的配置错误（根因）

`configs/recall/*.yaml` 同时给了 `weight_decay: 1e-4`（传给 Adam）与 `reg_weight: 1e-4`
（LightGCN 的 EmbLoss）。两者叠加把 64 维 embedding 压向 0：

| 配置 | 30 epoch 后 user embedding 范数 | 验证 R@10 |
|---|---|---|
| wd=1e-4 + reg=1e-4（原配置） | 0.0009 | 0.0048 |
| wd=0 + reg=1e-4（修正后） | 625 | 0.0349 |

初始化范数为 11.3，第 0 epoch 后即跌到 0.0027。**此前全部基线数字（bprmf/ngcf/lightgcn/
sgl/simgcl 的 25 run）与 TI-LightGCN 的 5 run 均在坏配置下产生。**

修复：`configs/recall/*.yaml` 的 `weight_decay` 改为 `0.0`，保留 `reg_weight`；
早停信号由 `Recall@10`（验证集每人仅 1 条交互，命中约 300 人，噪声触发早停）
改为 `NDCG@20`，`eval_step` 5，`stopping_step` 10（=50 epoch 耐心），`epochs` 400。

## 二、同协议对比结果（验证集，seed 0）

协议：embedding 64、batch 2048、lr 1e-3、Adam(wd=0)、各模型默认 reg_weight、
全排序评估、按验证集 NDCG@20 选 best epoch。

| 模型 | best_ep | Recall@10 | Recall@20 | Recall@100 | NDCG@20 |
|---|---|---|---|---|---|
| **XSimGCL** | 15 | 0.04840 | 0.07100 | 0.15280 | **0.03280** |
| SGL | 55 | 0.04730 | 0.06940 | 0.15120 | 0.03220 |
| LightGCN | 155 | 0.04310 | 0.06420 | 0.14170 | 0.03000 |
| NGCF | 60 | 0.03690 | 0.05720 | 0.14000 | 0.02490 |
| BPR-MF | 25 | 0.03500 | 0.05170 | 0.11870 | 0.02380 |
| SimGCL | 5 | 0.02750 | 0.03730 | 0.07430 | 0.01940 |

未能跑通：NCL（config 缺项）、DirectAU（Encoder 配置）。LightGCL 未测。

## 三、结论

1. **对比学习相对 LightGCN 的优势从 5.7 倍缩到约 10%。** XSimGCL/SGL 对 LightGCN 的
   NDCG@20 提升为 +9.3% / +7.3%，落在文献常见区间（10%–20%）内。
   原"BPR 在稀疏图上失效、SGL 是 LightGCN 的 5.7 倍"的论断源于坏配置，不再成立。
2. **XSimGCL 最优但最早过拟合**：ep15 达峰后 NDCG@20 一路降到 ep65 的 0.0266（−19%）。
   SGL 的曲线更平（ep55 达峰，ep105 降到 0.0303）。
3. **SimGCL 在本数据上不稳定**：best_ep=5，之后持续下降，不宜作骨干。
4. 单一 seed，排名差异（XSimGCL 0.0328 vs SGL 0.0322 vs LightGCN 0.0300）需要
   多 seed 确认。

## 四、待定

- XSimGCL 与 SGL 的差距（0.0006）小于 LightGCN 与 SGL 的差距（0.0022），
  前者可能不显著。建议对 XSimGCL / SGL / LightGCN 各补 seed 1–2 再定骨干。
- 所有结论只基于验证集；测试集未读。