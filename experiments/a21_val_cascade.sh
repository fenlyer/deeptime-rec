#!/usr/bin/env bash
# a21 P3 选型：验证集级联评估（runbook §3.2）+ 汇总（§3.3）。纯 CPU。
#
# 输出落在 results/cascade_val/<配置>_s<seed>/seed<seed>/：
# cascade_eval.py 在 --split val 时会把 --exp 再加 "_val" 后缀，所以这里必须
# 传 --exp cascade（得到 cascade_val），而不是 runbook 里写的 --exp cascade_val
# （那会落到 results/cascade_val_val/，与 §3.3 的 glob 对不上）。
#
# 本实例 cgroup 限 16 核，且环境变量 OMP_NUM_THREADS=0（非法值）会让 torch 线程
# 过度订阅、大量浪费在 sys 时间上。实测（200 用户/进程）：单进程 16 线程 12s、
# 12 进程 × 1 线程 18s → 12 路并行 + OMP_NUM_THREADS=1 吞吐最高（约 1.3h 全部跑完）。
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-/root/autodl-tmp/conda/envs/recbole_env/bin/python}
JOBS=${JOBS:-12}
export OMP_NUM_THREADS=${A21_OMP_THREADS:-1} MKL_NUM_THREADS=${A21_OMP_THREADS:-1}
export OPENBLAS_NUM_THREADS=${A21_OMP_THREADS:-1}
mkdir -p results/cascade_val/logs

run_one() {
  local cfg=$1 s=$2
  local pt=results/ch4_rank/decl/${cfg}/seed${s}/model.pt
  [ -f "$pt" ] || { echo "缺少 $pt，跳过"; return; }
  $PY -u experiments/cascade_eval.py --split val --groups A,C,D --emb-dim 256 \
      --ranker-pt "$pt" --model-tag ${cfg}_s${s} --seed ${s} --exp cascade \
      > results/cascade_val/logs/${cfg}_s${s}.log 2>&1
  echo "${cfg}_s${s} exit=$? $(date +%T)"
}
export -f run_one
export PY

for cfg in d2d3_combo a21_hardneg_h1 a21_hardneg_h2 a21_hardneg_h4 a21_hardneg_pure d2d3_combo_rand4ctrl; do
  for s in 0 1; do echo "$cfg $s"; done
done | xargs -P "$JOBS" -n 2 bash -c 'run_one "$0" "$1"'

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
