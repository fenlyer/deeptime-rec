#!/usr/bin/env bash
# 训练充分性诊断的启动器（避免 pkill 匹配到调用方命令行）
set -u
cd /root/autodl-tmp/deeptime-rec
PY=/root/autodl-tmp/conda/envs/recbole_env/bin/python
EPOCHS="${1:-300}"
exec "$PY" -u experiments/diag_training_sufficiency.py "$EPOCHS" >> results/diag_training.log 2>&1