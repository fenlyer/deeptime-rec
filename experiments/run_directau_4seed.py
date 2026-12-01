"""DirectAU 4-seed 训练（修复 gamma 超参）。

修复了 run_baselines_v2.py 中 DirectAU 缺少 gamma 的问题。
gamma=1.0 是 DirectAU 论文原值。

超参：
  - encoder='LightGCN', gamma=1.0
  - embedding_size=64, n_layers=3
  - reg_weight=1e-4, lr=1e-3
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
sys.path.insert(0, '/root/autodl-tmp/RecBole-GNN')

import recbole.utils as _ru
import recbole.config.configurator as _cm
import recbole_gnn.utils as _gu

_orig_get_model = _ru.get_model
def _patched_get_model(name):
    try:
        return _orig_get_model(name)
    except ValueError:
        return _gu.get_model(name)
_ru.get_model = _patched_get_model
_cm.get_model = _patched_get_model

from recbole.config import Config
from recbole.trainer import Trainer
from recbole.utils import init_seed
from recbole_gnn.utils import create_dataset, data_preparation
from recbole_gnn.model.general_recommender.directau import DirectAU


OUT_DIR = REPO / "results" / "ch3_recall" / "baselines_4seed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_EPOCHS = 200
EVAL_EVERY = 5
PATIENCE = 10


def build_cfg(seed):
    return dict(
        model='DirectAU', dataset='IS', data_path=str(REPO / 'data' / 'recbole'),
        benchmark_filename=['train', 'val', 'test'],
        eval_args={'split': {'mode': 'custom'}, 'group_by': 'user',
                   'order': 'RO', 'repeat': 'none'},
        metrics=['Recall', 'NDCG'], topk=[10, 20, 50, 100],
        valid_metric='NDCG@20',
        embedding_size=64, n_layers=3, train_batch_size=2048,
        eval_batch_size=25849 * 256,
        require_pow=False, reg_weight=1e-4,
        weight_decay=0.0, learning_rate=1e-3, learner='adam',
        epochs=MAX_EPOCHS, stopping_step=10**9, eval_step=EVAL_EVERY,
        use_gpu=True, gpu_id=0, seed=seed,
        save_dataset=False, show_progress=False, log_wandb=False,
        enable_sparse=False,
        load_col={'inter': ['user_id', 'item_id', 'rating', 'timestamp']},
        checkpoint_dir=str(OUT_DIR / f"ckpt_directau_s{seed}"),
        # DirectAU-specific
        encoder='LightGCN', gamma=1.0,
    )


def train_one(seed):
    cfgd = build_cfg(seed)
    cfg = Config(model='DirectAU', dataset='IS', config_dict=cfgd)
    init_seed(cfg['seed'], cfg['reproducibility'])
    ds = create_dataset(cfg)
    tr, va, te = data_preparation(cfg, ds)

    model = DirectAU(cfg, tr.dataset).to(cfg['device'])
    trainer = Trainer(cfg, model)

    t0 = time.time()
    best = {'ndcg@20': -1.0}
    stale = 0
    for ep in range(MAX_EPOCHS):
        model.train()
        for b in tr:
            b = b.to(cfg['device'])
            trainer.optimizer.zero_grad()
            loss = model.calculate_loss(b)
            if isinstance(loss, tuple):
                loss = sum(loss)
            loss.backward()
            trainer.optimizer.step()

        if (ep + 1) % EVAL_EVERY:
            continue
        model.restore_user_e = None
        model.restore_item_e = None
        r = {str(k): float(v) for k, v in
             trainer.evaluate(va, load_best_model=False, show_progress=False).items()}
        if r['ndcg@20'] > best['ndcg@20'] + 1e-6:
            best = {**r, 'epoch': ep + 1}
            stale = 0
        else:
            stale += 1
        if (ep + 1) % 25 == 0 or stale == 0:
            print(f"  ep{ep+1:>3d} N@20={r['ndcg@20']:.5f} "
                  f"R@10={r.get('recall@10',0):.5f} {'*' if stale==0 else ''}", flush=True)
        if stale >= PATIENCE:
            print(f"  早停 ep{ep+1}", flush=True)
            break

    elapsed = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'model': 'directau',
        'seed': seed,
        'best': best,
        'elapsed_s': round(elapsed, 1),
        'n_params': int(n_params),
    }


def main():
    for seed in [0, 1, 2, 3]:
        out_path = OUT_DIR / f"directau_seed{seed}.json"
        if out_path.exists():
            d = json.loads(out_path.read_text())
            k = list(d.keys())[0]
            if 'error' not in d[k]:
                print(f"[skip] DirectAU seed={seed} (already done)", flush=True)
                continue

        print(f"\n=== DirectAU seed={seed} ===", flush=True)
        try:
            result = train_one(seed)
            out_path.write_text(json.dumps({f'directau_seed{seed}': result},
                                           indent=2, ensure_ascii=False))
            print(f"  -> NDCG@20={result['best'].get('ndcg@20', 'N/A')}  "
                  f"(ep {result['best'].get('epoch', '?')})  ({result['elapsed_s']:.0f}s)", flush=True)
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()
            out_path.write_text(json.dumps({f'directau_seed{seed}':
                {'model': 'directau', 'seed': seed, 'error': str(e)}}, indent=2))


if __name__ == '__main__':
    main()
