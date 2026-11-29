#!/usr/bin/env bash
set -u
cd /root/autodl-tmp/deeptime-rec
PY=/root/autodl-tmp/conda/envs/recbole_env/bin/python
for B in 0.0 0.1 0.5 1.0; do
  echo "=== beta=$B ==="
  SEMSGL_BETA=$B $PY -u experiments/compare_models.py --models semsgl --seed 0 \
      --epochs 100 --out results/diag/semsgl_beta_${B}.json
done
