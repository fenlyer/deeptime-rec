"""诊断：LightGCN / TI-LightGCN 是否训练不足。

问题：已有 5 seed 结果的 LightGCN R@100=0.0174，远低于 Pop(0.0712) 与 NGCF(0.0536)。
反过来 NGCF 跑了 139 epoch，LightGCN 只跑了 39 epoch（验证 Recall@10 噪声触发早停）。

做法：同一协议下长训，每 10 epoch 打印验证集 Recall@10/20/100：
  A. RecBole 原生 LightGCN（baselines 实际用的实现）
  B. recbole_gnn 的 PyG LightGCN（TI 的诊断脚本用的实现）
  C. TI-LightGCN（λ=0.001，全局时钟）

输出只到 stdout / results/diag/，不改 results/ch3_recall/ 下任何正式结果。
"""
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, '/root/autodl-tmp/RecBole-GNN')

import torch  # noqa: E402
from recbole.config import Config  # noqa: E402
from recbole.data import create_dataset, data_preparation  # noqa: E402
from recbole.utils import init_seed  # noqa: E402

OUT = REPO_ROOT / 'results' / 'diag'
OUT.mkdir(parents=True, exist_ok=True)

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
EVAL_EVERY = 10
SEED = 0

BASE = dict(
    dataset='IS', data_path=str(REPO_ROOT / 'data' / 'recbole'),
    benchmark_filename=['train', 'val', 'test'],
    eval_args={'split': {'mode': 'custom'}, 'group_by': 'user',
               'order': 'RO', 'repeat': 'none'},
    metrics=['Recall', 'NDCG'], topk=[10, 20, 100],
    valid_metric='Recall@10',
    embedding_size=64, n_layers=3, train_batch_size=2048,
    eval_batch_size=25849 * 256,
    require_pow=False, reg_weight=1e-4, learning_rate=1e-3,
    epochs=EPOCHS, stopping_step=10 ** 9, eval_step=1,
    use_gpu=True, gpu_id=0, seed=SEED,
    save_dataset=False, show_progress=False, log_wandb=False,
    enable_sparse=False,
    load_col={'inter': ['user_id', 'item_id', 'rating', 'timestamp']},
)


def run(name, model_name, model_cls, extra=None):
    cfgd = dict(BASE)
    if extra:
        cfgd.update(extra)
    cfg = Config(model=model_name, dataset='IS', config_dict=cfgd)
    init_seed(cfg['seed'], cfg['reproducibility'])
    t0 = time.time()
    dataset = create_dataset(cfg)
    train_data, valid_data, _ = data_preparation(cfg, dataset)
    model = model_cls(cfg, train_data.dataset).to(cfg['device'])
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])

    # 用 RecBole 自己的评估器，与正式 runner 口径一致（全排序 + 其内部屏蔽）
    from recbole.trainer import Trainer
    trainer = Trainer(cfg, model)

    print(f'\n=== {name} ===  n_params={sum(p.numel() for p in model.parameters()):,} '
          f'build={time.time() - t0:.1f}s', flush=True)

    curve = []
    best = -1
    for ep in range(EPOCHS):
        model.train()
        t_ep = time.time()
        for batch in train_data:
            batch = batch.to(cfg['device'])
            opt.zero_grad()
            loss = model.calculate_loss(batch)
            if isinstance(loss, tuple):
                loss = sum(loss)
            loss.backward()
            opt.step()
        dt = time.time() - t_ep

        if (ep + 1) % EVAL_EVERY == 0:
            res = trainer.evaluate(valid_data, load_best_model=False, show_progress=False)
            res = {str(k): float(v) for k, v in res.items()}
            curve.append({'epoch': ep + 1, **res, 'sec': round(dt, 2)})
            r10 = res.get('recall@10', 0.0)
            best = max(best, r10)
            print(f'  ep{ep + 1:>4d}  R@10={r10:.5f}  R@20={res.get("recall@20", 0):.5f}  '
                  f'R@100={res.get("recall@100", 0):.5f}  '
                  f'N@100={res.get("ndcg@100", 0):.5f}  ({dt:.1f}s/ep)', flush=True)

    (OUT / f'anchor_{name}.json').write_text(
        json.dumps({'epochs': EPOCHS, 'seed': SEED, 'curve': curve},
                   indent=2, ensure_ascii=False))
    print(f'  -> {OUT / f"anchor_{name}.json"}  best R@10={best:.5f}', flush=True)
    return curve


@torch.no_grad()
def evaluate(model, data, cfg, dataset):
    """全排序评估，屏蔽训练集交互。

    注意 ID 空间：模型打分矩阵的列是 RecBole 内部 item_id（0 号为 PAD），
    而 dataset.inter_feat 里存的是 token 值。必须用 field2token_id 转一次，
    否则屏蔽会落到错误列上（上一版直接拿 token 当列号，把全部候选都屏蔽了，
    指标恒为 0）。
    """
    model.eval()
    n_items = dataset.item_num
    from collections import defaultdict

    iid2int = {int(t): int(i) for t, i in dataset.field2token_id[dataset.iid_field].items()
               if str(t).lstrip('-').isdigit()}
    uid2int = {int(t): int(i) for t, i in dataset.field2token_id[dataset.uid_field].items()
               if str(t).lstrip('-').isdigit()}

    seen = defaultdict(set)
    for u, i in zip(dataset.inter_feat[dataset.uid_field].tolist(),
                    dataset.inter_feat[dataset.iid_field].tolist()):
        ui = uid2int.get(int(u))
        ii = iid2int.get(int(i))
        if ui is not None and ii is not None:
            seen[ui].add(ii)

    ranks = []
    for batch in data:
        user_df, _history, _pos_u, pos_i = batch
        user_df = user_df.to(cfg['device'])
        scores = model.full_sort_predict(user_df)
        scores = scores.view(-1, n_items)
        items = pos_i if isinstance(pos_i, torch.Tensor) else pos_i[dataset.iid_field]
        users = user_df[dataset.uid_field]
        sc = scores.cpu().numpy()
        for r, (u, i) in enumerate(zip(users.tolist(), items.tolist())):
            u, i = int(u), int(i)
            s = sc[r].copy()
            sh = seen.get(u)
            if sh:
                s[np.fromiter(sh, dtype=np.int64)] = -1e9
            tgt = s[i]
            rank = 1 + int((s > tgt).sum()) + int((s == tgt).sum()) - 1
            ranks.append(rank)
    r = np.asarray(ranks, dtype=np.float64)
    out = {}
    for k in (10, 20, 100):
        hit = r <= k
        out[f'recall@{k}'] = float(hit.mean())
        out[f'ndcg@{k}'] = float(np.where(hit, 1.0 / np.log2(r + 1), 0.0).mean())
    model.train()
    return out


if __name__ == '__main__':
    from recbole.model.general_recommender.lightgcn import LightGCN as NativeLG
    from recbole_gnn.model.general_recommender.lightgcn import LightGCN as PyGLG
    from models.ti_lightgcn import TILightGCN

    run('native_lightgcn', 'LightGCN', NativeLG)
    run('pyg_lightgcn', 'LightGCN', PyGLG)
    run('ti_global', 'TILightGCN', TILightGCN, {'lambda_': 0.001, 'gamma': 0.0,
                                                'theta': 10})