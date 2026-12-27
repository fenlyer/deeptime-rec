# STATUS

当前周：W3（12/4–12/10） 本周关口：G3
最后更新：2026-12-07

## 进行中

- （无实验在跑；GPU 队列空）论文三四章已按 12-06 实验体系重写，进入数字核对与缺口收口阶段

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
- S-recall-base SimGCL 修复｜定位到 RecBole-GNN 移植版 SimGCL 的 `calculate_cl_loss` 用了 `.sum()`（官方 SELFRec 用 `.mean()`），与其继承的 BPR(mean) 量纲失配，实测 CL/BPR 梯度比 308 万倍，训练发散（验证 NDCG@20 单调降 35%，最终 0.0112 垫底）。vendored 修正为 `.mean()`；5 seed 重跑 NDCG@20=0.019917（+78%），排名 10/10 → 7/10，与 LightGCN 持平。新增 9 项测试（含梯度比护栏），全量 211 passed。核实 SGL 虽同样用 `.sum()` 但 BPR 也是 sum，量纲一致、训练正常，不改不重跑。详见 `docs/history/experiment_log_20261202_simgcl_fix.md`｜3a9846c, b86ff87｜2026-12-02
- S-recall-cross 完成｜MI 跨域 22 run 全部完成（LightGCN 4 + SGL 5 + DirectAU 5 + XSimGCL 5 + RecDCL 2，按方案 A 减 seed）。MI 上所有模型 NDCG@20 比 IS 高 39–56%（SGL 0.0326 vs 0.0216），但需注意 MI 候选数仅少 5%，指标差异主要来自交互结构而非候选规模｜e4d8afb｜2026-12-03
- S-recall-ablation 完成｜通道选择矩阵（5 主模型 × 2 辅助通道 × 8 融合策略 + 三路 beta 扫描）× 验证集/测试集双评估 × 5 seed。**核心结论：RecDCL+ItemKNN 在验证集与测试集上均为最优（val 0.0384 / test 0.0245），优于原 SGL 方案（0.0232）**；配对检验 p=3.65e-79（w=0.8）/ 6.73e-20（RRF）。据此将融合主模型改为 RecDCL，记入 decisions.md。详见 `docs/history/experiment_log_20261203_ablation.md`｜见 decisions｜2026-12-03

### 第三章（HMRC 异质多路召回融合）— 12/04 定稿并补齐

- 第三章创新点从 TI-LightGCN 改为 HMRC（RecDCL 主路 + ItemKNN 辅助，排名级融合）。计划文档 `docs/plan/ch3_rewrite_plan.md`（615 行，含新结构、表目录、旧版差异清单、2 路 vs 4 路叙事策略）｜23b7b8c｜2026-12-04
- 表 3-9 单通道基线同口径重算（ItemKNN 单独 NDCG@20 0.00960，时刻热度 0.01188，RecDCL 0.02214；＋ItemKNN w0.8 +9.81%、RRF +10.79%、＋时刻热度仅 +0.06%）。修正原表引用了验证集数值（0.01925）的串用错误｜937575b｜2026-12-04
- 表 3-12 RRF 平滑常数 k 敏感性（k∈{0,1,10,30,60,100}；test NDCG@20 0.02058→0.02461，k=60 与主口径一致）｜db70ef4｜2026-12-04
- 表 3-14 命中重叠：仅 RecDCL 命中 4.32%（2,201 用户）、仅 ItemKNN 1.22%（622）、两者都中 0.81%（412）、oracle 并集上限 6.34%｜db70ef4｜2026-12-04
- 表 3-13 分层融合（四层 0-4/5-9/10-29/≥30，占比 53.7/33.5/11.9/0.9）｜results/strata/fusion_recdcl_itemknn_rrf.json｜23b7b8c｜2026-12-04
- 图 3-7 RRF k 曲线、图 3-10 命中重叠图、图 3-9 分层图 生成｜c954b25, 23b7b8c｜2026-12-04/05
- 表 3-16 流水线效率基准（RecDCL 训练 6054s/262MB；ItemKNN 构建 0.16s、推理 21.6s；融合 0.23s）——**RecDCL 推理耗时与融合耗时两格仍为空/模拟估算，见"阻塞"**｜23b7b8c｜2026-12-04
- 表 3-17 诊断重跑 25 run（LightGCN 0.02020 / TI-LightGCN 0.01997 −1.17% / 诊断4 用户相对时钟 0.02068 +2.36%）。修复 TI runner 的 yaml 配置透传 bug（旧结果第 24 epoch 早停、loss 恒为 ln2 的根因）｜97a899b, c19ef17｜2026-12-05
- 第三章重写完成，整改V9_1205.docx 已含新第三章全文（3.1–3.6，表 3-1~3-17）｜a4e2a09｜2026-12-06

### 第四章（CoDe-DIN 共现引导去偏对比学习）— 12/05–12/06 完成

- 排序实验四项口径定稿：1 正 +99 负采样评估（seed=42 跨模型共享）、用户自适应时间尺度、3 处泄漏修复（L1/L2/L3）、G4-6 作废｜decisions.md 2026-12-05｜fd42f0c｜2026-12-05
- MSTA 七变体（a1–a7）× 5 seed 全部完成：最好为 a7（MSTA − 近因，0.74905）与 a4（MSTA+门控，0.74684），仍均低于 DIN@64 0.75373，多尺度时间注意力整体判负｜results/ch4_rank/msta｜2026-12-05
- 方向 A 行为感知 BA-DIN 判负（0.66908，−11.23%）；方向 B 自适应时间核 AK-DIN 判负（0.69526，−7.79%，4 seed）｜2026-12-06
- 方向 C 对比正则化 CL-DIN 胜出并定稿：DIN@64 0.75373 / DIN@256 0.74099（容量反降 −1.69%）/ CL-DIN@64 0.76762 / CL-DIN@256 0.78512（vs DIN@256 **+5.96%**，p=0.0003，5/5 同号）。2×2 公平性网格证明增益来自对比损失而非容量｜d0366b8, 6c23818｜2026-12-06
- D1 三变体全部不过闸（硬屏蔽 0.78564 / 多正例 0.76389 / 软去偏 0.78333，均 ≤ CL-DIN）｜4a035ca｜2026-12-06
- D2 logQ 5 seed（0.79126，+0.78%）、D3 共现引导 5 seed（0.79082，+0.73%）、D2+D3 组合 5 seed（0.79411，+1.14%）｜103a142, 39bca92, 2ab0edb｜2026-12-06
- λ 敏感性 5 seed：λ=0.05 → 0.78132、λ=0.2 → 0.79207、λ=0.1（主）0.78512｜7006cbc｜2026-12-06
- BA-DIN 泄漏修复重跑（L2 修复后 0.71941，−2.91% vs DIN@256；旧"立刻过拟合 best_epoch=0"结论证伪）｜a208a6e, a150aea｜2026-12-06
- MI 跨域复现 5 seed：DIN@64 0.77986 / CL-DIN 0.82630（+5.96%）/ CoDe-DIN 0.83432（+6.98%），方向与 IS 一致｜10d77ba｜2026-12-06
- 逐用户配对检验（n=42,147，5 seed 均值）：CL-DIN vs DIN@64 +0.0314（CI [0.0302,0.0327]）、CL-DIN vs DIN@256 +0.0441、D2 vs CL-DIN +0.0061（p=1.4e-66）、D3 vs CL-DIN +0.0057（p=2.8e-80）、组合 vs CL-DIN +0.0090（p=6.2e-126），全部 CI 不跨零｜results/ch4_rank/sig/｜2026-12-06
- 撞车防守基线 5 seed：DMR 复现 0.73339（−1.02% vs DIN@256）、AT4CTR-UIM 复现 0.76905（+3.79%），均弱于 CL-DIN｜f923257, 09ac3b7｜2026-12-06
- 机理证据：嵌入谱分析（DIN@64 信息丰度 5.71 / DIN@256 10.96 / CL@256 30.99；前 5 奇异值能量 87.5% / 82.8% / 46.3%）＋先测统计 R1–R5｜4a8c059｜2026-12-06
- 表 4-1 扩为 14 行汇总（主对照/时间消融/λ 敏感性/方向 AB 负结果）｜scripts/table4_1.py → results/ch4_rank/table4_1.json｜2026-12-06
- 第四章重写完成，整改V9_1206.docx 已含新第四章全文（4.1–4.6）｜2ba426c｜2026-12-06
- 实验体系总结文档 `docs/history/ch4_experiment_summary_20261206.md`（208 行）｜5b661fc｜2026-12-06

## 阻塞与待决定

**论文数字完整性（红线 2）**

1. ~~numbers.json 缺 1,095 个 key~~ **已解决**（10ab1f4）：重生成后 3,597 → 4,706，`benchmark.hmrc_pipeline.*` 26 键全部入库，已有 key 零漂移。
2. ~~表 3-16 三格无实测值~~ **已解决**（10ab1f4 + 12-07 docx 更新）：RecDCL 推理 3.47s/184.9MB、ItemKNN 构建 0.15s、ItemKNN 推理 5.23s、融合 111.14s、管线合计 119.83s，全部实测；docx 表 3-16 已同步，并新增表注区分 2080 Ti 训练行与 4090 D 推理行。表下分析段结论随之改写（融合占推理 92.7%，为当前主要成本）。
3. **第四章 CL-DIN 公式方向**：`docs/plan/ch4_p0_innovation_plan_20261206.md` §0.5 自查记录——论文与调研报告写作 `Σ cos(e_i, e_k)`（物品×物品），代码 `rank/models/cl_din.py:104` 实为 `h_pos @ e_pos.t()`（用户表示×物品）。docx 4.3.1 已按代码方向书写，但需回查全文是否还有其他处引用旧公式。
4. **整改V9_1206.docx 与 thesis/src/ 脱节**：`thesis/src/` 为空（仅 .gitkeep），`make thesis` 构建链没有输入。论文当前唯一载体是 Word 文件，与 CLAUDE.md 规定的 Markdown + `{{n:key}}` 管线不一致。

**环境与测试**

5. **`make test` 本机非全绿**：283 passed / 3 failed / 10 skipped。3 个失败均因本机 conda 缺 `torch_geometric`（`tests/test_edge_weight.py` 两项、`tests/test_semantic_graph.py` 一项），属环境缺失。另有 `experiments/test_fusion.py`、`experiments/test_w_by_layer.py` 硬编码 `/root/autodl-tmp/...` 路径，在 macOS 上收集阶段即报错，需加路径守卫或标记 skip。
6. **第三章小结 3.6 有残句**：docx 段落 321 出现 "（4）…（0.02455），；加权排名…更优；。" 与段落 274 "工作假设是：。"，疑似生成脚本替换占位符时留空，需人工补全。

**已记录但非阻塞**

7. AT4CTR-UIM+NIP 完整版 seed0 OOM（峰值 >24GB），UIM 版已足够回答撞车质疑。
8. ~~级联重排评估未做~~ **已做（2026-12-26）**：全量 50,985 测试用户的 HMRC→CoDe-DIN 级联评估完成，
   结果 `results/cascade/`，数字与机制拆解见 `docs/cascade_eval_结果_20261226.md`，
   后续计划（含 a21 难负采样）见 `docs/级联与难负采样_后续计划_20261227.md`。
   论文中 4 处「级联尚未评估」的表述待改写（待办 T5）。
9. 语义近邻对照（D3 变体）未做。
10. **`artifacts/v1/item_emb.npy` 行序错位（真实 bug，2026-12-26 发现）**：RecBole 按 token 首次出现顺序编号，
    导出脚本假设「内部 ID = processed idx + 1」对物品不成立，导致在线主路召回实际为随机水平。
    已发布修正版 `artifacts/v2/`（v1 保留），一致性校验重跑落 `results/serving/parity_v2.json`；
    **表 5-8 的 0.015638 仍是 v1 下的值，需在 ECS 重部署后更新**（待办 T2-a~e）。

## 接下来

1. 修 3.6 与 3.4.6 的残句（阻塞项 6），并全文回查 CL-DIN 公式（阻塞项 3）
2. 决定论文载体：继续以 docx 为准，还是回填 thesis/src/ 恢复 `make thesis` 管线（阻塞项 4）
3. 环境补齐后在 AutoDL 上跑一次 `make test` 确认全绿（阻塞项 5）
4. 第五章原型系统与系统评测（对应论文 5.1–5.7，尚未开始）
