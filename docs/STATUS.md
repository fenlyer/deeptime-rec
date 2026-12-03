# STATUS

当前周：W3（12/4–12/10） 本周关口：G3
最后更新：2026-12-03

## 进行中

- 第四章多尺度时间注意力：待实现（基于已验证的 Temporal-DIN +0.76% AUC）

## 已完成（卡片 ID｜commit｜日期）

- W0-a｜仓库骨架与规则（CLAUDE.md、6 个命令、58 张卡片、目录与 README、Makefile 骨架）｜2026-11-16
- W0-b｜三样外部信息已确认（送审截止 2027-06、CNKI TMLC2 ≤10%/15%、AIGC ≤10%、模板已放入 thesis/template/）｜2026-11-17
- W0-c｜数据盘确认（RTX 4090 / 数据盘 50G）；experiments/queue.sh 已完成；backup 简化为 git 追踪（删除 backup.sh 与 Makefile backup 目标）｜2026-11-17
- L-a｜refs/verify.csv（43 行，三列已核查填完）+ refs/missing_mentions.md + refs/verify_summary.md；refs/thesis.bib 扩至 64 篇｜2026-11-17
- S0-a｜冻结数据校验通过，CHECKSUMS + tag data-v1（四数据集规模与 stats.json 一致）｜7e38f2a｜2026-11-17
- S0-b｜IS 数据画像完成：γ₀=0.0313/天（ln2/22.1天）、λ₀=0.000456/天（ln2/1520.5天）；5 张画像图（SVG+600dpi PNG）；规模与 stats.json 一致｜f83a40f｜2026-11-17
- S0-b 补｜TH、OP 画像 JSON 补跑完成（TH γ₀=0.026254/λ₀=0.000413；OP γ₀=0.030499/λ₀=0.000356）；规模断言均与 stats.json 一致｜914c491｜2026-11-18
- S1-a｜统一评估入口 eval/（metrics.py Recall/NDCG + full_rank.py 全排序/屏蔽/悲观并列 + eval.yaml + 10 个测试）｜b67994e｜2026-11-17
- S1-b｜RecBole 冒烟与冻结切分对接：environment/recbole.yml（Python 3.10 / torch 2.5.1+cu121 / recbole 1.2.1 / scipy 1.11.4 / numpy 1.26.4）、scripts/export_recbole.py、eval/crosscheck_recbole.py、configs/recbole_baselines.yaml、tests/test_verify_recbole_adapter.py（对账 1✅ 对账 2✅ 对账 3 skip 口径差异 对账 4 skip 已推迟）；LightGCN smoke 10 epochs 完成（checkpoint 已保存）；对账 4（PyG LightGCN 对比）推迟到后期（2026-11-19 决策）｜2026-11-19
- S1-c｜运行记录、配对检验、分层守恒：代码与测试已完成；eval/paired_test.py、eval/strata.py（四层口径：0-4/5-9/10-29/≥30，与论文表 3-11 对齐）｜23990e2 + 4c12842｜2026-11-18 / 2026-11-20
- S1-d｜数字管线：scripts/make_tables.py → thesis/generated/numbers.json（84 个 key，source 指向真实文件）｜4c12842｜2026-11-20
- G1 基础设施｜docs/plan/gates.md（V9 版 G1–G5 关口条件）、gates/w1.py（182 行，覆盖 G1 七条）｜4c12842｜2026-11-20
- E0-a / G1-7｜docs/prototype_inventory.md（G1 条件 7 产物；列出 backend/ 现状与论文第五章差距）｜4c12842｜2026-11-20
- V9 复核与论文待手动修改清单｜docs/revision/、decisions.md 末条：3.5.4/3.5.9/5.5.5 节须删、3.6 节改写、5.5 节总览改写、5.2.2 引用改写、1.3.3 创新点改写、5.6 截图图注标注「演示数据」｜4c12842｜2026-11-20
- S-recall-base（代码部分）｜runner 与配置完成、CPU 冒烟通过：experiments/run_recall_baseline.py、configs/recall/{bprmf,ngcf,lightgcn,sgl,simgcl}.yaml、experiments/make_baseline_summary.py、tests/test_recall_baseline_runner.py（29 个测试）；queue.txt 已挂 25 run + summary；autodl/S-recall-base.md 操作步骤；修复 common/run.py 的 manifest extra 覆盖 bug（+测试）。冒烟 BPR/seed0/2epoch 跑通，50985 用户全覆盖，604s→78s（按批算 + eval_batch_size 调整）｜2026-11-27
- S-recall-base（正式 25 run）｜25 个 run 全部完成（5 模型 × 5 seed），summary.csv 已生成；G1-6 解除｜c9026d6｜2026-11-27
- S-recall-base R1-R2（训练过程数据补全）｜runner 增加 per-epoch 计时/验证值/峰值显存/图构建耗时记录；旧结果归档至 `_archive/v1-20261127/`；25 run 重跑完成，D1-D4 数据齐全（train_log 四列、epoch_seconds、peak_memory_mb、build_seconds）。准确率与 archive 有微小差异（<10% 相对变化，论文结论不变），接受为新基线｜2dec68d｜2026-11-28
- S-recall-base 扩展（10 模型 × 5 seed）｜新增 XSimGCL / DirectAU / LightGCL / DiffRec / RecDCL 五个基线，全部 5 seed 完成。补跑 NGCF/seed1、LightGCL/seed2（曾因工作区脏落入 `_dirty_`）。修复 3 个基础设施 bug：train_log 列错位、`_dirty_` 误判、XSimGCL 三元组解包。numbers.json 重生成（2372 个数字），主要修正 BPR +926% / NGCF +275% / LightGCN +421%（旧值受 weight_decay bug 压制）｜9db245f, 9e87496｜2026-12-02
- S-recall-base SimGCL 修复｜定位到 RecBole-GNN 移植版 SimGCL 的 `calculate_cl_loss` 用了 `.sum()`（官方 SELFRec 用 `.mean()`），与其继承的 BPR(mean) 量纲失配，实测 CL/BPR 梯度比 308 万倍，训练发散（验证 NDCG@20 单调降 35%，最终 0.0112 垫底）。vendored 修正为 `.mean()`；5 seed 重跑 NDCG@20=0.019917（+78%），排名 10/10 → 7/10，与 LightGCN 持平。新增 9 项测试（含梯度比护栏），全量 211 passed。核实 SGL 虽同样用 `.sum()` 但 BPR 也是 sum，量纲一致、训练正常，不改不重跑。详见 `docs/experiment_log_20261202_simgcl_fix.md`｜3a9846c, b86ff87｜2026-12-02
- S-recall-cross 完成｜MI 跨域 22 run 全部完成（LightGCN 4 + SGL 5 + DirectAU 5 + XSimGCL 5 + RecDCL 2，按方案 A 减 seed）。MI 上所有模型 NDCG@20 比 IS 高 39–56%（SGL 0.0326 vs 0.0216），但需注意 MI 候选数仅少 5%，指标差异主要来自交互结构而非候选规模｜e4d8afb｜2026-12-03
- S-recall-ablation 完成｜通道选择矩阵（5 主模型 × 2 辅助通道 × 8 融合策略 + 三路 beta 扫描）× 验证集/测试集双评估 × 5 seed。**核心结论：RecDCL+ItemKNN 在验证集与测试集上均为最优（val 0.0384 / test 0.0245），优于原 SGL 方案（0.0232）**；配对检验 p=3.65e-79（w=0.8）/ 6.73e-20（RRF）。据此将融合主模型改为 RecDCL，记入 decisions.md。详见 `docs/experiment_log_20261203_ablation.md`｜见 decisions｜2026-12-03

## 阻塞与待决定

- （无）

## 接下来

- 第三章算法创新方案定稿（多路召回融合 vs 其他，见 `docs/todo/algorithm_innovation_decision_20261202.md`）
