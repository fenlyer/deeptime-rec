"""NCL 4-seed 训练（使用 NCLTrainer + faiss CPU 修复）。

修复了 run_baselines_v2.py 中 NCL 的三个问题：
1. 使用 NCLTrainer（包含 E-step K-means 聚类）
2. faiss.Kmeans 改为 gpu=False
3. hyper_layers 改为整数 1（论文默认值）

超参来自 NCL 论文 + RecBole-GNN 默认值：
  - n_layers=3, embedding_size=64
  - ssl_temp=0.2, ssl_reg=1e-7
  - hyper_layers=1 (int), alpha=1.0
  - proto_reg=1e-8, num_clusters=1000
  - m_step=1, warm_up_step=20
  - reg_weight=1e-4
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
from recbole.utils import init_seed
from recbole_gnn.utils import create_dataset, data_preparation
from recbole_gnn.model.general_recommender.ncl import NCL
from recbole_gnn.trainer import NCLTrainer


OUT_DIR = REPO / "results" / "ch3_recall" / "baselines_4seed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _patch_faiss_gpu():
    """Monkey-patch NCL.run_kmeans 把 gpu=True 改成 gpu=False。"""
    import faiss

    _orig_run_kmeans = NCL.run_kmeans

    def _cpu_kmeans(self, x):
        kmeans = faiss.Kmeans(d=self.latent_dim, k=self.k, gpu=False)
        kmeans.train(x)
        cluster_cents = kmeans.centroids
        _, I = kmeans.index.search(x, 1)

        import torch.nn.functional as F
        centroids = torch.Tensor(cluster_cents).to(self.device)
        centroids = F.normalize(centroids, p=2, dim=1)
        node2cluster = torch.LongTensor(I).squeeze().to(self.device)
        return centroids, node2cluster

    NCL.run_kmeans = _cpu_kmeans


def build_cfg(seed):
    return dict(
        model='NCL', dataset='IS', data_path=str(REPO / 'data' / 'recbole'),
        benchmark_filename=['train', 'val', 'test'],
        eval_args={'split': {'mode': 'custom'}, 'group_by': 'user',
                   'order': 'RO', 'repeat': 'none'},
        metrics=['Recall', 'NDCG'], topk=[10, 20, 50, 100],
        valid_metric='NDCG@20',
        embedding_size=64, n_layers=3, train_batch_size=2048,
        eval_batch_size=25849 * 256,
        require_pow=False, reg_weight=1e-4,
        weight_decay=0.0, learning_rate=1e-3, learner='adam',
        epochs=200, stopping_step=50, eval_step=5,
        use_gpu=True, gpu_id=0, seed=seed,
        save_dataset=False, show_progress=False, log_wandb=False,
        enable_sparse=False,
        load_col={'inter': ['user_id', 'item_id', 'rating', 'timestamp']},
        checkpoint_dir=str(OUT_DIR / f"ckpt_ncl_s{seed}"),
        # NCL-specific params
        ssl_temp=0.2, ssl_reg=1e-7,
        hyper_layers=1, alpha=1.0,
        proto_reg=1e-8, num_clusters=1000,
        m_step=1, warm_up_step=20,
    )


def train_one(seed):
    cfgd = build_cfg(seed)
    cfg = Config(model='NCL', dataset='IS', config_dict=cfgd)
    init_seed(cfg['seed'], cfg['reproducibility'])
    ds = create_dataset(cfg)
    tr, va, te = data_preparation(cfg, ds)

    model = NCL(cfg, tr.dataset).to(cfg['device'])
    trainer = NCLTrainer(cfg, model)

    t0 = time.time()
    best_valid_score, best_valid_result = trainer.fit(
        tr, va, show_progress=False
    )

    # Evaluate on validation set (same protocol as other models)
    model.restore_user_e = None
    model.restore_item_e = None
    val_result = {str(k): float(v) for k, v in
                  trainer.evaluate(va, load_best_model=True, show_progress=False).items()}

    elapsed = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'model': 'ncl',
        'seed': seed,
        'best': {**val_result, 'epoch': -1, 'sec': round(elapsed, 1)},
        'elapsed_s': round(elapsed, 1),
        'n_params': int(n_params),
        'best_valid_score': float(best_valid_score) if best_valid_score else None,
    }


def main():
    # Patch faiss to use CPU
    _patch_faiss_gpu()

    for seed in [0, 1, 2, 3]:
        out_path = OUT_DIR / f"ncl_seed{seed}.json"
        if out_path.exists():
            d = json.loads(out_path.read_text())
            k = list(d.keys())[0]
            if 'error' not in d[k]:
                print(f"[skip] NCL seed={seed} (already done)", flush=True)
                continue

        print(f"\n=== NCL seed={seed} ===", flush=True)
        try:
            result = train_one(seed)
            out_path.write_text(json.dumps({f'ncl_seed{seed}': result},
                                           indent=2, ensure_ascii=False))
            print(f"  -> NDCG@20={result['best'].get('ndcg@20', 'N/A')}  "
                  f"({result['elapsed_s']:.0f}s)", flush=True)
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()
            out_path.write_text(json.dumps({f'ncl_seed{seed}':
                {'model': 'ncl', 'seed': seed, 'error': str(e)}}, indent=2))


if __name__ == '__main__':
    main()
