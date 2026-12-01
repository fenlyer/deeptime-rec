#!/bin/bash
# 补跑基线表：DirectAU, NCL, EASE, SGL(重新调参), LightGCN 各 4 seed
# 用 compare_models.py 统一协议
set -e
PY=/root/autodl-tmp/conda/envs/recbole_env/bin/python
OUT=/root/autodl-tmp/deeptime-rec/results/ch3_recall/baselines_4seed
LOG=$OUT/run.log
mkdir -p $OUT

echo "=== 基线补跑 $(date) ===" > $LOG

# 需要跑的模型
MODELS="directau ncl lightgcn sgl simgcl"
SEEDS="0 1 2 3"

for MODEL in $MODELS; do
    for SEED in $SEEDS; do
        echo "--- $MODEL seed=$SEED ---" >> $LOG
        $PY experiments/compare_models.py \
            --models $MODEL \
            --seed $SEED --epochs 200 \
            --out $OUT/${MODEL}_seed${SEED}.json \
            >> $LOG 2>&1
        echo "  done" >> $LOG
    done
done

echo "=== 全部完成 $(date) ===" >> $LOG
