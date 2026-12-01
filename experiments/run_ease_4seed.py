"""EASE 4-seed 运行（RecBole 原生接口，不走 RecBole-GNN）。

EASE 是闭式解模型（无训练），只需一个超参 γ（L2 正则）。
默认 γ=1e-3（RecBole 默认值）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.general_recommender.ease import EASE
from recbole.utils import init_seed


DATA_PATH = REPO / "data" / "recbole"
OUT_DIR = REPO / "results" / "ch3_recall" / "baselines_4seed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_ease(seed: int, gamma: float = 1e-3):
    print(f"\n=== EASE seed={seed} γ={gamma} ===", flush=True)
    cfgd = dict(
        model='EASE', dataset='IS', data_path=str(DATA_PATH),
        benchmark_filename=['train', 'val', 'test'],
        eval_args={'split': {'mode': 'custom'}, 'group_by': 'user',
                   'order': 'RO', 'repeat': 'none'},
        metrics=['Recall', 'NDCG'], topk=[10, 20, 50, 100],
        valid_metric='NDCG@20',
        eval_batch_size=25849 * 256,
        use_gpu=True, gpu_id=0, seed=seed,
        save_dataset=False, show_progress=False, log_wandb=False,
        load_col={'inter': ['user_id', 'item_id', 'rating', 'timestamp']},
        reg_weight=gamma,  # EASE 的 γ
    )
    cfg = Config(model='EASE', dataset='IS', config_dict=cfgd)
    init_seed(cfg['seed'], cfg['reproducibility'])
    ds = create_dataset(cfg)
    tr, va, te = data_preparation(cfg, ds)

    t0 = time.time()
    model = EASE(cfg, tr.dataset).to(cfg['device'])
    # EASE 是闭式解：__init__ 里已经算完整个 W 矩阵，不需要 train/forward
    elapsed = time.time() - t0

    # 用 Trainer 评估（EASE 没有 evaluate 方法）
    from recbole.trainer import Trainer
    trainer = Trainer(cfg, model)
    val_result = {str(k): float(v) for k, v in
                  trainer.evaluate(va, load_best_model=False, show_progress=False).items()}

    print(f"  EASE val: NDCG@20={val_result.get('ndcg@20', 0):.5f}  "
          f"Recall@10={val_result.get('recall@10', 0):.5f}  "
          f"Recall@20={val_result.get('recall@20', 0):.5f}  "
          f"({elapsed:.1f}s)", flush=True)

    return {
        'model': 'ease',
        'seed': seed,
        'gamma': gamma,
        'best': {**val_result, 'epoch': 1, 'sec': round(elapsed, 1)},
        'elapsed_s': round(elapsed, 1),
    }


def main():
    results = {}
    for seed in [0, 1, 2, 3]:
        r = run_ease(seed)
        results[f'ease_seed{seed}'] = r
        # 每个 seed 都存，防止中断丢失
        out_path = OUT_DIR / f"ease_seed{seed}.json"
        out_path.write_text(json.dumps({f'ease_seed{seed}': r}, indent=2),
                            encoding='utf8')
        print(f"  -> {out_path}", flush=True)

    # 汇总
    ndcg20s = [results[f'ease_seed{s}']['best']['ndcg@20'] for s in range(4)]
    print(f"\n=== EASE 4-seed 汇总 ===", flush=True)
    print(f"  NDCG@20: {np.mean(ndcg20s):.4f} ± {np.std(ndcg20s):.4f}", flush=True)
    print(f"  vs SGL 0.0218: {(np.mean(ndcg20s)/0.0218 - 1)*100:+.1f}%", flush=True)
    print(f"  vs XSimGCL 0.0329: {(np.mean(ndcg20s)/0.0329 - 1)*100:+.1f}%", flush=True)


if __name__ == '__main__':
    main()
