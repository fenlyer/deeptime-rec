"""模型对比：同协议训练到收敛，按验证集选最优。

协议（所有模型一致）：
  - embedding 64 / batch 2048 / lr 1e-3 / weight_decay 0 / reg_weight 取各模型默认
  - 最多 400 epoch，每 5 epoch 评估一次验证集 NDCG@20
  - 连续 10 次评估无提升就停（= 50 epoch 耐心）
  - 只用验证集选模型，测试集不读

用法：
  python experiments/compare_models.py                 # 全部
  python experiments/compare_models.py --models lightgcn sgl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, '/root/autodl-tmp/RecBole-GNN')

from recbole.config import Config  # noqa: E402
from recbole.trainer import Trainer  # noqa: E402
from recbole.utils import init_seed  # noqa: E402

from recbole_gnn.utils import create_dataset, data_preparation, get_model  # noqa: E402


def _patch_model_registry():
    """让 RecBole 的 Config 能解析 RecBole-GNN 与仓库自定义模型。"""
    import recbole.utils as ru
    import recbole.config.configurator as rc

    orig = ru.get_model
    from models.ti_lightgcn import TILightGCN
    from models.ti_sgl import TISGL
    from models.semsgl import SemSGL

    custom = {'TILightGCN': TILightGCN, 'TISGL': TISGL, 'SemSGL': SemSGL}

    def patched(name):
        if name in custom:
            return custom[name]
        try:
            return orig(name)
        except ValueError:
            return get_model(name)   # recbole_gnn 的注册表

    ru.get_model = patched
    rc.get_model = patched
    # recbole_gnn.utils.get_model 内部会调 recbole.utils.get_model，也要打到同一个入口
    import recbole_gnn.utils as gu
    gu.get_model = patched


_patch_model_registry()

# model_key -> (RecBole 模型名, 额外超参)
MODELS = {
    'bprmf':    ('BPR', {}),
    'lightgcn': ('LightGCN', {}),
    'ngcf':     ('NGCF', {}),
    'ti':       ('TILightGCN', {'lambda_': 0.001, 'gamma': 0.0, 'theta': 10}),
    # TISGL 继承 SGL：用 SGL 装配 dataset/config（RecBole-GNN 按模型名找 Dataset），
    # 构造模型时再换成 TISGL 类（见 build_model_cls）。
    'tisgl':    ('TISGL', {'lambda_': 0.001, 'type': 'ED', 'drop_ratio': 0.1,
                           'ssl_tau': 0.5, 'ssl_weight': 0.05, 'reg_weight': 1e-5}),
    # SemSGL 继承 SGL，同样借 SGL 的 dataset 装配路径
    'semsgl':   ('SemSGL', {'beta': float(__import__('os').environ.get('SEMSGL_BETA', 0.2)),
                            'type': 'ED', 'drop_ratio': 0.1,
                            'ssl_tau': 0.5, 'ssl_weight': 0.05, 'reg_weight': 1e-5}),
    'sgl':      ('SGL', {'type': 'ED', 'drop_ratio': 0.1, 'ssl_tau': 0.5,
                         'ssl_weight': 0.05, 'reg_weight': 1e-5}),
    # SimGCL/XSimGCL/NCL 来自 recbole_gnn，RecBole 读不到它们的默认 properties，
    # 超参必须显式给，否则 config['eps'] 之类取到 None。
    'simgcl':   ('SimGCL', {'n_layers': 2, 'lambda': 0.5, 'eps': 0.1,
                            'temperature': 0.2, 'reg_weight': 1e-4}),
    'xsimgcl':  ('XSimGCL', {'n_layers': 2, 'lambda': 0.1, 'eps': 0.2,
                             'temperature': 0.2, 'layer_cl': 1,
                             'require_pow': True, 'reg_weight': 1e-4}),
    'directau': ('DirectAU', {'encoder': 'LightGCN', 'reg_weight': 1e-4}),
    'ncl':      ('NCL', {'reg_weight': 1e-4}),
}

MAX_EPOCHS = 400
EVAL_EVERY = 5
PATIENCE_EVALS = 10
RESULTS_DIR = 'results/diag/per_user'


def _dump_per_user(model, eval_data, cfg, dataset, model_key, seed, epoch, out_path):
    """导出该 epoch 的逐用户排名（验证集）。

    排名口径与 Trainer.evaluate 的 full-sort 一致：屏蔽训练集（history_index
    已在 DataLoader 里给出），并列按悲观处理。写 parquet 供配对检验复用。
    """
    import numpy as _np
    import pandas as _pd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_items = dataset.item_num
    rows = []
    model.eval()
    with torch.no_grad():
        for batch in eval_data:
            user_df, history_index, _pu, pos_i = batch
            scores = model.full_sort_predict(user_df.to(cfg['device']))
            scores = scores.view(-1, n_items)
            scores[:, 0] = -_np.inf
            if history_index is not None:
                scores[history_index] = -_np.inf
            sc = scores.cpu().numpy()
            users = user_df[dataset.uid_field].tolist()
            targets = pos_i.tolist() if isinstance(pos_i, torch.Tensor) else pos_i[dataset.iid_field].tolist()
            for r, (u, i) in enumerate(zip(users, targets)):
                s = sc[r]
                t = s[i]
                rank = 1 + int((s > t).sum()) + int((s == t).sum()) - 1
                rows.append({'user_id': int(u), 'test_item': int(i), 'rank': float(rank)})
    _pd.DataFrame(rows).to_parquet(out_path, index=False)
    model.train()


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
        epochs=MAX_EPOCHS, stopping_step=10 ** 9, eval_step=EVAL_EVERY,
        use_gpu=True, gpu_id=0, seed=seed,
        save_dataset=False, show_progress=False, log_wandb=False,
        enable_sparse=False,
        load_col={'inter': ['user_id', 'item_id', 'rating', 'timestamp']},
    )
    cfg.update(extra or {})
    return cfg


def train_one(model_key, seed=0, extra=None, max_epochs=MAX_EPOCHS):
    model_name = MODELS[model_key][0]
    over = dict(MODELS[model_key][1])
    over.update(extra or {})

    # RecBole-GNN 的 create_dataset 按模型名找 Dataset；自定义模型 TISGL 必须
    # 借 SGL 的装配路径（同一个 GeneralGraphDataset），否则会拿到没有
    # get_norm_adj_mat 的原生 Dataset。
    cfg_model = 'SGL' if model_name in ('TISGL', 'SemSGL') else model_name

    cfgd = build_cfg(cfg_model, seed, over)
    cfgd['epochs'] = max_epochs
    # 自定义模型专有参数（lambda_/alpha_override…）不在 SGL 的 properties 里，
    # Config 会丢掉未知字段；显式塞进 recbole_config，让 config[...] 能读到。
    if model_name in ('TISGL', 'SemSGL'):
        for k in ('lambda_', 'alpha_override', 'alpha5', 'ti_data_path',
                  'beta', 'semantic_graph_path'):
            if k in over:
                cfgd[k] = over[k]
    cfg = Config(model=cfg_model, dataset='IS', config_dict=cfgd)
    init_seed(cfg['seed'], cfg['reproducibility'])
    ds = create_dataset(cfg)
    tr, va, te = data_preparation(cfg, ds)

    if model_name == 'TISGL':
        from models.ti_sgl import TISGL
        M = TISGL
    elif model_name == 'SemSGL':
        from models.semsgl import SemSGL
        M = SemSGL
    else:
        M = cfg.model_class if isinstance(cfg.model_class, type) else get_model(model_name)
    model = M(cfg, tr.dataset).to(cfg['device'])
    trainer = Trainer(cfg, model)

    t0 = time.time()
    curve, best = [], {'ndcg@20': -1.0}
    stale = 0
    for ep in range(max_epochs):
        model.train()
        t_ep = time.time()
        for b in tr:
            b = b.to(cfg['device'])
            trainer.optimizer.zero_grad()
            loss = model.calculate_loss(b)
            if isinstance(loss, tuple):
                loss = sum(loss)
            loss.backward()
            trainer.optimizer.step()
        dt = time.time() - t_ep

        if (ep + 1) % EVAL_EVERY:
            continue
        model.restore_user_e = None
        model.restore_item_e = None
        r = {str(k): float(v) for k, v in
             trainer.evaluate(va, load_best_model=False, show_progress=False).items()}
        rec = {'epoch': ep + 1, 'sec': round(dt, 2), **r}
        curve.append(rec)
        if r['ndcg@20'] > best['ndcg@20'] + 1e-6:
            best = {**r, 'epoch': ep + 1, 'emb': _emb_norm(model)}
            # 存最佳 epoch 的逐用户排名，供事后配对检验；验证集只用于选模型，
            # 这里存的也是验证集，不碰测试集。
            _dump_per_user(model, va, cfg, ds, model_key, seed, ep + 1,
                           REPO / RESULTS_DIR / f'per_user_{model_key}_s{seed}.parquet')
            stale = 0
        else:
            stale += 1
        print(f'  {model_key} ep{ep + 1:>3d}  '
              f'R@10={r.get("recall@10", 0):.5f} R@20={r.get("recall@20", 0):.5f} '
              f'R@100={r.get("recall@100", 0):.5f} N@20={r["ndcg@20"]:.5f} '
              f'({dt:.1f}s){" *" if stale == 0 else ""}', flush=True)
        if stale >= PATIENCE_EVALS:
            print(f'  {model_key} 早停于 ep{ep + 1}', flush=True)
            break

    return {
        'model': model_key,
        'seed': seed,
        'best': best,
        'curve': curve,
        'elapsed_s': round(time.time() - t0, 1),
        'n_params': int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }


def _emb_norm(model):
    try:
        return round(float(model.user_embedding.weight.detach().norm()), 3)
    except AttributeError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=list(MODELS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=MAX_EPOCHS)
    ap.add_argument('--out', default='results/diag/model_compare.json')
    args = ap.parse_args()

    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding='utf8'))

    for mk in args.models:
        if mk not in MODELS:
            print(f'跳过未知模型 {mk}')
            continue
        print(f'\n=== {mk} (seed={args.seed}) ===', flush=True)
        try:
            results[f'{mk}_seed{args.seed}'] = train_one(mk, args.seed, max_epochs=args.epochs)
        except Exception as e:  # noqa: BLE001
            print(f'  !! {mk} 失败: {type(e).__name__}: {e}', flush=True)
            results[f'{mk}_seed{args.seed}'] = {'model': mk, 'error': f'{type(e).__name__}: {e}'}
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                            encoding='utf8')

    print('\n=== 验证集排名（按 NDCG@20） ===')
    ranked = sorted(
        [(k, v) for k, v in results.items() if 'best' in v and v.get('best')],
        key=lambda kv: -(kv[1]['best'].get('ndcg@20') or -1))
    print(f'{"model":14s} {"best_ep":>7s} {"R@10":>8s} {"R@20":>8s} {"R@100":>8s} {"N@20":>8s}')
    for k, v in ranked:
        b = v['best']
        print(f'{k:14s} {b.get("epoch", "-"):>7} {b.get("recall@10", 0):>8.5f} '
              f'{b.get("recall@20", 0):>8.5f} {b.get("recall@100", 0):>8.5f} '
              f'{b.get("ndcg@20", 0):>8.5f}')
    for k, v in results.items():
        if 'error' in v:
            print(f'{k:14s} FAILED: {v["error"][:70]}')


if __name__ == '__main__':
    main()