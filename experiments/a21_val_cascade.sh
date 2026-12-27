#!/usr/bin/env bash
# a21 P3 选型：验证集级联评估（runbook §3.2）+ 汇总（§3.3）。CPU，约 2h。
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/root/autodl-tmp/conda/envs/recbole_env/bin/python
mkdir -p results/cascade_val
for cfg in d2d3_combo a21_hardneg_h1 a21_hardneg_h2 a21_hardneg_h4 a21_hardneg_pure d2d3_combo_rand4ctrl; do
  for s in 0 1; do
    pt=results/ch4_rank/decl/${cfg}/seed${s}/model.pt
    [ -f "$pt" ] || { echo "缺少 $pt，跳过"; continue; }
    echo "=== ${cfg}_s${s} start $(date +%T)"
    $PY -u experiments/cascade_eval.py --split val --groups A,C,D --emb-dim 256 \
        --ranker-pt "$pt" --model-tag ${cfg}_s${s} --seed ${s} --exp cascade_val \
        >> results/cascade_val/run.log 2>&1
    echo "=== ${cfg}_s${s} exit=$? $(date +%T)"
  done
done
$PY - <<'PY' | tee results/cascade_val/selection.csv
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
PY
echo "ALL DONE $(date +%T)"
