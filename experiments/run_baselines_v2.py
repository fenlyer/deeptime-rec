"""基线表补跑：5 模型 × 4 seed，统一协议

修复了 compare_models.py 中 DirectAU 缺少 gamma 的问题。
同时跳过已跑完的 XSimGCL（结果在 xsimgcl_review/）。

模型列表：
  - LightGCN (2020) — 图卷积基线
  - SGL (2021) — 对比学习，重新调参
  - SimGCL (2022) — 对比学习
  - DirectAU (2022) — 对齐均匀性
  - NCL (2022) — 邻域对比学习

每个模型 4 seed (0-3)，统一协议：
  - embedding 64 / batch 2048 / lr 1e-3
  - 最多 200 epoch，每 5 epoch 评估
  - 早停耐心 = 10 次评估无提升
  - 冻结切分（benchmark_filename）
  - 评估口径：全排序 + 屏蔽训练集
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

OUT_DIR = REPO / "results" / "ch3_recall" / "baselines_4seed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    'lightgcn': ('LightGCN', {}),
    'sgl':      ('SGL', {'type': 'ED', 'drop_ratio': 0.1, 'ssl_tau': 0.5,
                         'ssl_weight': 0.05, 'reg_weight': 1e-5}),
    'simgcl':   ('SimGCL', {'n_layers': 2, 'lambda': 0.5, 'eps': 0.1,
                            'temperature': 0.2, 'reg_weight': 1e-4}),
    'directau': ('DirectAU', {'encoder': 'LightGCN', 'gamma': 1.0,
                              'reg_weight': 1e-4}),
    'ncl':      ('NCL', {'n_layers': 3, 'reg_weight': 1e-4,
                         'ssl_temp': 0.2, 'ssl_reg': 1e-7,
                         'hyper_layers': [1, 2], 'alpha': 1.0,
                         'proto_reg': 1e-8, 'num_clusters': 1000}),
}

MAX_EPOCHS = 200
EVAL_EVERY = 5
PATIENCE = 10


def build_cfg(model_name, seed, extra):
    cfg = dict(
        model=model_name, dataset='IS', data_path=str(REPO / 'data' / 'recbole'),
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
    )
    cfg.update(extra or {})
    return cfg


def train_one(model_key, seed):
    model_name, extra = MODELS[model_key]
    cfgd = build_cfg(model_name, seed, dict(extra))
    cfg = Config(model=model_name, dataset='IS', config_dict=cfgd)
    init_seed(cfg['seed'], cfg['reproducibility'])
    ds = create_dataset(cfg)
    tr, va, te = data_preparation(cfg, ds)
    M = cfg.model_class if isinstance(cfg.model_class, type) else _gu.get_model(model_name)
    model = M(cfg, tr.dataset).to(cfg['device'])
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
        'model': model_key,
        'seed': seed,
        'best': best,
        'elapsed_s': round(elapsed, 1),
        'n_params': int(n_params),
    }


def main():
    seeds = [0, 1, 2, 3]
    models = list(MODELS.keys())

    for mk in models:
        for seed in seeds:
            out_path = OUT_DIR / f"{mk}_seed{seed}.json"
            if out_path.exists():
                print(f"[skip] {mk} seed={seed} (already done)", flush=True)
                continue
            print(f"\n=== {mk} seed={seed} ===", flush=True)
            try:
                result = train_one(mk, seed)
                out_path.write_text(json.dumps({f'{mk}_seed{seed}': result},
                                               indent=2, ensure_ascii=False))
                print(f"  -> NDCG@20={result['best']['ndcg@20']:.5f} "
                      f"(ep {result['best']['epoch']}) in {result['elapsed_s']:.0f}s", flush=True)
            except Exception as e:
                print(f"  FAILED: {e}", flush=True)
                out_path.write_text(json.dumps({f'{mk}_seed{seed}':
                    {'model': mk, 'seed': seed, 'error': str(e)}}, indent=2))

    # 汇总
    print(f"\n{'='*60}", flush=True)
    print("汇总", flush=True)
    print(f"{'='*60}", flush=True)
    for mk in models:
        vals = []
        for seed in seeds:
            p = OUT_DIR / f"{mk}_seed{seed}.json"
            if p.exists():
                d = json.loads(p.read_text())
                k = list(d.keys())[0]
                v = d[k]
                if 'error' in v:
                    vals.append(None)
                else:
                    vals.append(v['best'].get('ndcg@20', 0))
            else:
                vals.append(None)
        valid = [v for v in vals if v is not None]
        if valid:
            print(f"  {mk:12s}  NDCG@20 = {np.mean(valid):.4f} ± {np.std(valid):.4f}  "
                  f"({len(valid)}/4 seeds)", flush=True)
        else:
            print(f"  {mk:12s}  ALL FAILED", flush=True)


if __name__ == '__main__':
    main()
