#!/bin/bash
# XSimGCL 5-seed runner for ch3_recall baseline
set -e
PY=/root/autodl-tmp/conda/envs/recbole_env/bin/python
OUT=/root/autodl-tmp/deeptime-rec/results/ch3_recall/baselines/xsimgcl_review
LOG=$OUT/run.log
mkdir -p $OUT

echo "=== XSimGCL 5-seed review $(date) ===" > $LOG

for SEED in 0 1 2 3 4; do
    echo "--- seed $SEED ---" >> $LOG
    $PY experiments/compare_models.py \
        --models xsimgcl \
        --seed $SEED --epochs 150 \
        --out $OUT/seed${SEED}.json \
        >> $LOG 2>&1
    echo "seed $SEED done" >> $LOG
done

echo "=== All done $(date) ===" >> $LOG
