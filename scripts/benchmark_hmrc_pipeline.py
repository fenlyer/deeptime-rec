'''HMRC 各阶段耗时/显存基准（表 3-16）。

五个阶段:
  1. RecDCL 训练   读 results/ch3_recall/baselines/recdcl/seed0/manifest.json
                   （训练不为基准重跑，该行硬件随之固定，表中单独注明）
  2. RecDCL 推理   全用户全量打分（GPU，批 = 真实评估批 256 用户）
  3. ItemKNN 构建  训练集共现 -> 余弦相似度（CPU，train-only，与管线同口径）
  4. ItemKNN 推理  全用户打分（CPU，与推理同批）
  5. 排名级融合    RRF(k=60) 排名合并 + Top-20（CPU）

口径:
  - 2/4/5 在同一次流式遍历中分段计时，互不重叠，三段时间之和即管线推理总耗时。
  - 建图、打分、排名融合、ID 映射全部复用 experiments/ablation_channel_selection.py，
    本脚本不复制任何实现（CLAUDE.md 代码规范）。
  - 缺 checkpoint 或缺真实 per-user 数据时只写 SKIP 状态，不写任何数字，
    并以非零码退出：宁可表里写「未测」，也不让模拟值经 make_tables 进 numbers.json。
  - 所有输出走 --out；冒烟用 results/_smoke/benchmark/（make_tables 跳过下划线目录）。

用法:
  python scripts/benchmark_hmrc_pipeline.py
  python scripts/benchmark_hmrc_pipeline.py --max-batches 2 --out results/_smoke/benchmark/hmrc_pipeline.json
'''
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / 'data' / 'processed' / 'IS'
MANIFEST = REPO / 'results' / 'ch3_recall' / 'baselines' / 'recdcl' / 'seed0' / 'manifest.json'
DEFAULT_OUT = REPO / 'results' / 'benchmark' / 'hmrc_pipeline.json'


def _now():
    return time.perf_counter()


def _sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def load_ablation():
    '''导入 ablation_channel_selection 的建图/融合实现（单一实现来源）。'''
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    path = REPO / 'experiments' / 'ablation_channel_selection.py'
    spec = importlib.util.spec_from_file_location('_abl', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hw_info():
    info = {'device': 'CPU', 'torch': torch.__version__}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info['device'] = p.name
        info['gpu_memory_gb'] = round(p.total_memory / 1024 ** 3, 1)
    return info


def stage_recdcl_training():
    '''训练阶段：读 seed0 manifest（训练轮数与耗时不为基准重跑）。'''
    if not MANIFEST.exists():
        return {'status': 'SKIP', 'reason': 'manifest 缺失: ' + str(MANIFEST.relative_to(REPO))}
    m = json.loads(MANIFEST.read_text())
    eps = [float(e) for e in (m.get('epoch_seconds') or []) if isinstance(e, (int, float))]
    out = {}
    if eps:
        out['epoch_seconds'] = round(sum(eps) / len(eps), 2)
        out['n_epochs_timed'] = len(eps)
    for src, key in (('epochs', 'total_epochs'), ('best_epoch', 'best_epoch'),
                     ('fit_seconds', 'fit_seconds'), ('peak_memory_mb', 'peak_memory_mb'),
                     ('n_params', 'n_params')):
        v = m.get(src)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = round(float(v), 1) if key in ('fit_seconds', 'peak_memory_mb') else v
    gpu = (m.get('gpu') or {}).get('name')
    if gpu:
        out['device'] = gpu
    out['note'] = 'from manifest.json seed0；训练未为基准重跑'
    return out


def run_stream(args, abl, S, X):
    '''阶段 2/4/5：一次流式遍历，分段计时（推理 / 辅助打分 / 融合）。'''
    from recbole.data import create_dataset, data_preparation
    from models.vendor.recdcl import RecDCL

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_items = int(X.shape[1])
    try:
        ckpt = abl.match_checkpoints(['recdcl'])['recdcl'][args.seed]
        st = torch.load(ckpt, map_location='cpu', weights_only=False)
        cfg = st['config']
        cfg.final_config_dict['device'] = torch.device(device)
        ds = create_dataset(cfg)
        cfg.final_config_dict['eval_batch_size'] = int(ds.item_num) * args.batch_users
        _, _, te = data_preparation(cfg, ds)

        model = RecDCL(cfg, ds).to(torch.device(device))
        model.load_state_dict(st['state_dict'])
        model.eval()

        item_to_col = abl._tok2int(ds, ds.iid_field)
        user_to_col = abl._tok2int(ds, ds.uid_field)
        inv = {v: k for k, v in user_to_col.items()}
        cols = torch.as_tensor(np.array([item_to_col[j] for j in range(n_items)]), device=device)

        t_inf = t_knn = t_fuse = 0.0
        n_users = n_batches = 0
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()

        for user_df, *_ in te:
            if args.max_batches and n_batches >= args.max_batches:
                break
            user_df = user_df.to(device)
            _sync(device)
            t0 = _now()
            with torch.no_grad():
                out = model.full_sort_predict(user_df).view(-1, int(ds.item_num))
            mb = out[:, cols].detach().cpu().numpy().astype(np.float32)
            _sync(device)
            t1 = _now()

            internal = user_df[ds.uid_field].detach().cpu().numpy().astype(int)
            pu = np.array([inv[int(u)] for u in internal], dtype=np.int64)
            ab = (X[pu] @ S).toarray().astype(np.float32)
            t2 = _now()

            rk_main = abl._ranks_from_scores(mb)
            rk_aux = abl._ranks_from_scores(ab)
            fused = abl.rrf_fuse([mb, ab], [rk_main, rk_aux])
            _top = np.argpartition(-fused, 19, axis=1)[:, :20]
            t3 = _now()

            t_inf += t1 - t0
            t_knn += t2 - t1
            t_fuse += t3 - t2
            n_users += len(pu)
            n_batches += 1
            del out, mb, ab, fused, _top

        peak_mb = None
        if device == 'cuda':
            peak_mb = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)

        inf = {'inference_seconds': round(t_inf, 2), 'n_users_scored': n_users,
               'n_items': n_items, 'batch_users': args.batch_users}
        if peak_mb is not None:
            inf['inference_peak_memory_mb'] = peak_mb
        return {
            'recdcl_inference': inf,
            'itemknn_inference': {'inference_seconds': round(t_knn, 2),
                                  'n_users_scored': n_users, 'batch_users': args.batch_users},
            'fusion': {'fusion_seconds': round(t_fuse, 2), 'n_users': n_users,
                       'rrf_k': 60, 'top_n': 20},
            'n_batches': n_batches, 'n_users': n_users,
            'total_seconds': t_inf + t_knn + t_fuse,
        }
    except Exception as e:
        reason = type(e).__name__ + ': ' + str(e)[:200]
        skip = {'status': 'SKIP', 'reason': reason}
        return {'recdcl_inference': skip, 'itemknn_inference': skip, 'fusion': skip,
                'n_batches': 0, 'n_users': 0, 'total_seconds': 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch-users', type=int, default=256,
                    help='每批用户数，与 runner 的 eval_batch_size/item_num 一致')
    ap.add_argument('--max-batches', type=int, default=0, help='冒烟：只跑前 N 批')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    results = {'dataset': 'IS', 'description': 'HMRC pipeline benchmark for Table 3-16',
               'hardware': hw_info(), 'measured_at': time.strftime('%Y-%m-%d')}
    missing = []

    tr = stage_recdcl_training()
    results['recdcl_training'] = tr
    if tr.get('status') == 'SKIP':
        missing.append('recdcl_training')

    abl = load_ablation()
    train = pd.read_parquet(DATA_DIR / 'train.parquet', columns=['user_idx', 'item_idx'])
    t0 = _now()
    S, X = abl.build_itemknn(train)
    results['itemknn_build'] = {'build_seconds': round(_now() - t0, 2),
                                'n_items': int(X.shape[1]), 'similarity_nnz': int(S.nnz),
                                'scope': 'train-only'}

    stream = run_stream(args, abl, S, X)
    for k in ('recdcl_inference', 'itemknn_inference', 'fusion'):
        results[k] = stream[k]
        if stream[k].get('status') == 'SKIP':
            missing.append(k)
    results['pipeline'] = {'batches': stream['n_batches'], 'users': stream['n_users'],
                           'total_seconds': round(stream['total_seconds'], 2)}
    if args.max_batches:
        results['partial'] = True
    if missing:
        results['status'] = 'SKIP'
        results['missing'] = missing

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print('-> ' + str(args.out))
    for k in ('recdcl_training', 'recdcl_inference', 'itemknn_build', 'itemknn_inference', 'fusion'):
        print(k + ': ' + json.dumps(results[k], ensure_ascii=False))
    if missing:
        print('[FAIL] 缺项: ' + ', '.join(missing))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
