# a21 难负采样：GPU 机执行手册（2026-12-27）

> 前置：代码已 commit 并 push（见 §0）。本手册按顺序执行，每一步都有验收点，
> **不达标不要往下走**。选型阶段的判定规则在 §4 之前就已写死，跑完不许改。
> 设计依据见 `docs/级联与难负采样_后续计划_20261227.md` §3。

---

## 0. 拉代码

```bash
cd /root/autodl-tmp/deeptime-rec     # 你的仓库路径
git pull
git log --oneline -1                 # 应看到 a21 相关的 commit
```

涉及的文件（确认都在）：

| 文件 | 作用 |
|---|---|
| `rank/data.py` | `build_train_examples(..., hard_neg, n_hard)`、`load_candidate_index`、`sanitize_hard_pool` |
| `experiments/run_rank.py` | 变体 `a21`、`--n_hard`、`--hard_neg_path`、`--emb_dim` |
| `experiments/build_recall_candidates.py` | 生成召回候选表（含泄漏自检） |
| `experiments/cascade_eval.py` | 级联评估，新增 `--split val`、`--ranker-pt`、`--emb-dim` |
| `tests/test_rank_data.py` | 7 个难负采样测试 |

## 1. 环境自检（必做）

```bash
/opt/anaconda3/envs/recbole_env/bin/python -m pytest tests/test_rank_data.py -q
# 期望：28 passed
```

`tests/test_rank_data.py` 不过就不要继续——它保证「`n_hard=0` 时与基线逐样本相同」，
这是 a21 与 a20 可比的前提。

再跑一次全量（AutoDL 上 `torch_geometric` 齐全，应当全绿）：

```bash
make test
```

## 2. 生成训练候选表（CPU，约 20–30 分钟）

```bash
/opt/anaconda3/bin/python3 -u experiments/build_recall_candidates.py \
    --out results/cascade_candidates/train_itemknn_top100.parquet \
    --history train --recall itemknn --n 100 \
    2>&1 | tee results/cascade_candidates/build.log
```

- 用 ItemKNN 共现相似度造候选：只用 train 内的边，**口径无争议、不可能泄漏 val**；
- 打分前已屏蔽用户全部历史，脚本末尾会断言"候选落在自己历史里的条数 = 0"，
  非 0 会直接报错退出。

**验收**：`results/cascade_candidates/train_itemknn_top100.manifest.json` 里
`leak_check.candidates_in_own_history == 0`，`users ≈ 50985`。

> 想用 HMRC（RecDCL+ItemKNN）造候选也可以（`--recall hmrc --user-emb … --item-emb …`），
> 但必须先确认所用 checkpoint 的训练口径**只见过 train**，否则验证集选型会被污染。
> 第一步先用 ItemKNN 跑通，HMRC 留作后续增强。

## 3. P3 验证集选型（GPU，约 80 分钟）

**判定规则（跑之前就定死，跑完不许改）**：

- 主指标 = **验证集级联 NDCG@20**（`cascade_eval.py --split val` 的 `D_cascade@N100`）；
- 对照 = a20 基线（`results/ch4_rank/decl/d2d3_combo/seed0/model.pt`）；
- a21 某配置比 a20 高 ≥ 0.0005 → 该配置胜出；差值在 ±0.0005 内视为持平，
  **持平取更保守的配置**（保留随机负、n_hard 更小的那个）；
- 所有配置都不如 a20 → **止损**，不再投 GPU，转"链路诊断"写法。

### 3.1 训练（4 个配置 × 2 seed）

逐条追加到 `experiments/queue.txt` 再挂队列，或直接在 tmux 里顺序跑：

```bash
CAND=results/cascade_candidates/train_itemknn_top100.parquet
PY=/root/autodl-tmp/conda/envs/recbole_env/bin/python

# h2：1 随机负 + 2 难负（主推）
$PY -u experiments/run_rank.py --variant a21 --seeds 0 1 --emb_dim 256 \
    --batch_size 8192 --cooc_weight 0.1 --neg_per_pos 1 --n_hard 2 \
    --hard_neg_path $CAND --variant_name_suffix _h2

# h1：1 随机负 + 1 难负
$PY -u experiments/run_rank.py --variant a21 --seeds 0 1 --emb_dim 256 \
    --batch_size 8192 --cooc_weight 0.1 --neg_per_pos 1 --n_hard 1 \
    --hard_neg_path $CAND --variant_name_suffix _h1

# h4：1 随机负 + 4 难负
$PY -u experiments/run_rank.py --variant a21 --seeds 0 1 --emb_dim 256 \
    --batch_size 8192 --cooc_weight 0.1 --neg_per_pos 1 --n_hard 4 \
    --hard_neg_path $CAND --variant_name_suffix _h4

# pure：纯难负（不含随机负）
$PY -u experiments/run_rank.py --variant a21 --seeds 0 1 --emb_dim 256 \
    --batch_size 8192 --cooc_weight 0.1 --neg_per_pos 0 --n_hard 4 \
    --hard_neg_path $CAND --variant_name_suffix _pure

# 对照组 rand4：a20 的损失 + 4 个【随机】负（同预算），用来排除"增益来自样本量"
$PY -u experiments/run_rank.py --variant a20 --seeds 0 1 --emb_dim 256 \
    --batch_size 8192 --cooc_weight 0.1 --neg_per_pos 4 \
    --variant_name_suffix _rand4ctrl
```

产物落在 `results/ch4_rank/decl/a21_hardneg_{h1,h2,h4,pure}/seed{0,1}/`
与 `results/ch4_rank/decl/d2d3_combo_rand4ctrl/seed{0,1}/`，每个目录含 `model.pt`、
`metrics.json`、`config.yaml`（`config.yaml` 里会记录 `n_hard` 与 `hard_neg_path`，事后核对用）。

**验收**：5 个配置 × 2 seed 齐全；抽查一份 `config.yaml` 的 `n_hard` 与命令一致。

### 3.2 验证集级联评估（CPU 即可，每个模型约 10–20 分钟）

对**每个**训好的 model.pt 跑一次 val 级联评估，`--model-tag` 必须带配置名与 seed，
否则会互相覆盖（CLAUDE.md 复核校验第 5 条）：

```bash
for cfg in d2d3_combo a21_hardneg_h1 a21_hardneg_h2 a21_hardneg_h4 a21_hardneg_pure d2d3_combo_rand4ctrl; do
  for s in 0 1; do
    pt=results/ch4_rank/decl/${cfg}/seed${s}/model.pt
    [ -f "$pt" ] || continue
    /opt/anaconda3/bin/python3 -u experiments/cascade_eval.py \
        --split val --groups A,C,D --emb-dim 256 --ranker-pt "$pt" \
        --model-tag ${cfg}_s${s} --seed ${s} --exp cascade_val \
        >> results/cascade_val/run.log 2>&1
  done
done
```

产物：`results/cascade_val/{配置}_s{seed}/seed{seed}/{metrics.json,per_user.parquet}`。

**验收**：目录数 = 配置数 × seed 数；每份 `metrics.json` 的 `meta.ranker_weights`
指向对应的 `model.pt`（这是防止"评错模型"的唯一凭据，务必抽查）。

> 注意：val 级联的召回侧用的是 `artifacts/v2` 的嵌入，其训练口径未完全核实，
> 可能见过 val，因此 val 级联的**绝对值偏乐观**；但所有配置共用同一份召回，
> **相对比较仍然有效**，选型只看相对差。这一点要写进最终记录。

### 3.3 汇总选型表

```bash
/opt/anaconda3/bin/python3 - <<'PY'
import json, glob, pandas as pd
rows=[]
for p in sorted(glob.glob('results/cascade_val/*/seed*/metrics.json')):
    m=json.load(open(p)); b=m['all_users']
    rows.append({'model': p.split('/')[2], 'n': b['n_users'],
                 'recall_only': round(b['A_recall_only']['NDCG@20'],6),
                 'cascade': round(b['D_cascade@N100']['NDCG@20'],6),
                 'random': round(b['C_cascade@N100']['NDCG@20'],6),
                 'cov@100': b['candidate_coverage']['@100'],
                 'auc_in_cand': b['D_auc_in_candidates@N100']})
df=pd.DataFrame(rows); print(df.to_string(index=False))
df.to_csv('results/cascade_val/selection.csv', index=False)
PY
```

把这张表贴进 `docs/decisions.md`，写明选了哪个配置、依据哪条规则。

## 4. P4 正式实验（GPU 约 50 分钟 + 评估约 1 小时）

**只有在 §3 判定"a21 优于 a20"之后才做这一步。**

```bash
CAND=results/cascade_candidates/train_itemknn_top100.parquet
PY=/root/autodl-tmp/conda/envs/recbole_env/bin/python
SUF=_h2      # 换成 §3 选定的后缀

# 定稿配置 5 seed
$PY -u experiments/run_rank.py --variant a21 --seeds 0 1 2 3 4 --emb_dim 256 \
    --batch_size 8192 --cooc_weight 0.1 --neg_per_pos 1 --n_hard 2 \
    --hard_neg_path $CAND --variant_name_suffix $SUF

# 测试集级联评估：测试集只跑这一轮
for s in 0 1 2 3 4; do
  /opt/anaconda3/bin/python3 -u experiments/cascade_eval.py \
      --split test --groups A,C,D --emb-dim 256 \
      --ranker-pt results/ch4_rank/decl/a21_hardneg${SUF}/seed${s}/model.pt \
      --model-tag a21${SUF}_s${s} --seed ${s} --exp cascade \
      >> results/cascade/run_a21.log 2>&1
done
```

第四章协议（1 正+99 负）的 AUC 由 `run_rank.py` 在训练时一并算出，落在各 seed 的
`metrics.json` 里，不用额外跑。

**验收**：
- `results/cascade/a21_h2_s{0..4}/` 五份齐全，`manifest.json` 的 `git_dirty == false`；
- 测试集级联评估**只跑过这一轮**（`results/cascade/run_a21.log` 里每个 tag 只出现一次）。

## 5. 配对检验与保存

```bash
# a21 vs a20 的逐用户配对检验（级联 NDCG@20）
/opt/anaconda3/bin/python3 - <<'PY'
import sys, numpy as np, pandas as pd
sys.path.insert(0,'.')
from eval.paired_test import paired_test_arrays
def ndcg(r,k=20):
    r=np.asarray(r,float); return np.where(r<=k,1/np.log2(r+1),0.0)
a=pd.read_parquet('results/cascade/a21_h2_s0/seed0/per_user.parquet')
b=pd.read_parquet('results/cascade/hmrc_codedin/seed0/per_user.parquet')  # a20 部署版权基线
print(paired_test_arrays(ndcg(a.rank_D), ndcg(b.rank_D)))
PY
```

结果保存：

```bash
git add results/cascade_val results/cascade results/cascade_candidates docs/decisions.md
git commit -m "S-a21: 验证集选型与正式实验结果"
git push
```

> `model.pt` 被 `.gitignore` 忽略，不会入库；只推 `metrics.json` / `per_user.parquet` /
> `config.yaml` / `manifest.json`。要复现训练需保留 GPU 机上的 `model.pt`。

## 6. 三种结局分别怎么记

| 结局 | 记法 |
|---|---|
| a21 明显优于 a20 且优于 rand4ctrl | 猜想成立：增益来自**候选分布**而非样本量。第四章新增一节 |
| a21 优于 a20 但不优于 rand4ctrl | 增益来自样本量。如实报告，猜想被部分证伪——同样是有用的结论 |
| a21 不如 a20 | 止损。第五章写链路诊断，并附"已尝试候选分布重训、未获改善" |

三种都要在 `docs/decisions.md` 留一条记录，写明选型规则、数据与结论。