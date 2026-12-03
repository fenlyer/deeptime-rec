"""第三章消融：通道选择矩阵 + 融合策略对比（只读评估，不训练）

要回答的问题
------------
1. **为什么是 ItemKNN？** —— 5 个主模型 × 2 个辅助通道（ItemKNN / 时刻热度）
   共 10 种组合，看哪些组合有效、哪些无效。
2. **只做主模型 vs 加辅助通道，差多少？** —— 每个组合都报「主模型单独」与「融合」。
3. **融合策略哪种好？** —— 静态加权（权重网格）、RRF、Borda。
4. **融合对哪类用户有效？** —— 按用户交互数分层（0-4 / 5-9 / 10-29 / ≥30）。

方法
----
- 复用 `saved/` 下各模型 best checkpoint（用 `best_valid_score` 精确匹配到
  `results/ch3_recall/baselines/{model}/seed{n}/manifest.json`，避免误用其他数据集的 ckpt）
- 全排序打分 → 与辅助通道逐行 min-max 归一化后加权融合
- 测试集只读一次；屏蔽口径与 eval/ 一致（屏蔽训练∩验证）
- 逐用户 rank 全部落盘，供事后 Wilcoxon 配对检验

产物
----
results/ch3_recall/ablation_v2/
    seed{n}/{model}__{channel}__{strategy}.json    聚合指标
    seed{n}/per_user__{model}__{aux}.parquet       逐用户 rank
    summary.csv

用法
----
    python experiments/ablation_channel_selection.py --seeds 0 1 2 3 4
    python experiments/ablation_channel_selection.py --seeds 0          # 只跑 seed0
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import recbole.utils as _ru  # noqa: E402
import recbole.config.configurator as _cm  # noqa: E402
from recbole.config import Config  # noqa: E402
from recbole.utils import init_seed  # noqa: E402
from recbole_gnn.utils import create_dataset, data_preparation  # noqa: E402

# ---- vendored 模型注册（RecDCL 不在 recbole / recbole_gnn 里）----
try:
    from recbole_gnn.utils import get_model as _gnn_get_model
except Exception:
    _gnn_get_model = None

def _vendor_model(name):
    if name == "RecDCL":
        from models.vendor.recdcl import RecDCL
        return RecDCL
    if name == "SimGCL":
        from models.vendor.simgcl import SimGCL
        return SimGCL
    return None

_orig_get_model = _ru.get_model
def _patched_get_model(model_name):
    vendored = _vendor_model(model_name)
    if vendored is not None:
        return vendored
    try:
        return _orig_get_model(model_name)
    except ValueError:
        if _gnn_get_model is None:
            raise
        return _gnn_get_model(model_name)

_ru.get_model = _patched_get_model
_cm.get_model = _patched_get_model

D = REPO / "data" / "processed" / "IS"
OUT_DIR = REPO / "results" / "ch3_recall" / "ablation_v2"
N_USERS, N_ITEMS = 50985, 25848

MAIN_MODELS = ["directau", "xsimgcl", "recdcl", "sgl", "lightgcn"]
AUX_CHANNELS = ["itemknn", "moment"]
# 静态加权网格（主模型权重 w，辅助通道 1-w）
WEIGHT_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

# ---- 三路融合配置 ----
# 三路 = 主模型 + ItemKNN + 时刻热度。
# fused = w_main·main + (1-w_main)·[beta·knn + (1-beta)·moment]
#
# 设计取舍：三维权重完整网格是 6³=216 组/模型/seed，太贵（实测每多一组 ≈ 0.8s/批，
# 13 批 × 5 模型 × 5 seed 会把总时长从 3.8h 推到 12h+）。
# 改为**固定两路实验的最优主模型权重，只扫 beta**：
#   - w_main 固定 0.8（两路实验中 5 个主模型里 4 个的最优或近优权重）
#   - beta 从 0 到 1 扫 7 点，画出「第三路贡献」曲线
#   - beta=1.0 精确退化为「主模型+ItemKNN」，beta=0.0 退化为「主模型+时刻热度」，
#     这两点与两路实验重合，可直接校验实现一致性
# 共 7 组；其中 w_main=0.8 与 beta=1.0 的组合已由两路实验算过，可逐位比对。
TRIPLE_W_MAIN = [0.8]
TRIPLE_BETA = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]

MODEL_CLASS_NAME = {
    "directau": "DirectAU", "xsimgcl": "XSimGCL", "recdcl": "RecDCL",
    "sgl": "SGL", "lightgcn": "LightGCN", "lightgcl": "LightGCL",
}


# ------------------------------------------------------------------ checkpoint 匹配
def match_checkpoints(models_to_check: list[str]) -> dict[str, dict[int, Path]]:
    """按 (best_valid_score, best_epoch) 把 saved/ 下的 ckpt 精确匹配到 IS 的 manifest。

    返回 {model: {seed: ckpt_path}}。匹配不上的直接报错——宁可不跑，
    也不能用错的 checkpoint（MI 的 run 也会往 saved/ 写 ckpt）。

    为什么用双键：不同 run 的 best_valid_score 可能恰好相同（如 DirectAU/seed2
    的 ep69 与 ep109 都是 0.0340），必须用 manifest 记录的 best_epoch 消歧。

    只扫描 models_to_check 对应的 checkpoint 前缀，避免加载 vendored 模型
    （RecDCL）的 ckpt 时触发 ModuleNotFoundError。
    """
    out: dict[str, dict[int, Path]] = {}
    for model in models_to_check:
        name = MODEL_CLASS_NAME[model]
        by_seed: dict[int, list] = defaultdict(list)
        for f in sorted(glob.glob(str(REPO / "saved" / f"{name}-*.pth"))):
            try:
                st = torch.load(f, map_location="cpu", weights_only=False)
            except (ModuleNotFoundError, ImportError):
                continue
            cfg = st.get("config")
            if cfg is None:
                continue
            by_seed[int(cfg["seed"])].append((f, st.get("best_valid_score"), st.get("epoch")))

        out[model] = {}
        for seed in range(5):
            man = REPO / "results" / "ch3_recall" / "baselines" / model / f"seed{seed}" / "manifest.json"
            if not man.exists():
                continue
            mj = json.loads(man.read_text())
            target_valid = mj["best_valid_score"]
            target_epoch = mj.get("best_epoch")
            cands = by_seed.get(seed, [])
            # 先按 valid 匹配，再按 epoch 消歧
            same_valid = [c for c in cands if c[1] is not None and abs(c[1] - target_valid) < 1e-6]
            if len(same_valid) > 1 and target_epoch is not None:
                same_valid = [c for c in same_valid if int(c[2] or -1) == int(target_epoch)]
            if len(same_valid) != 1:
                raise RuntimeError(
                    f"{model}/seed{seed} checkpoint 匹配失败：target=(valid={target_valid:.4f}, "
                    f"epoch={target_epoch})，匹配 {len(same_valid)} 个。"
                    f"候选 valid：{[round(c[1] or -1, 4) for c in cands]}，"
                    f"epoch：{[c[2] for c in cands]}"
                )
            out[model][seed] = Path(same_valid[0][0])
    return out


# ------------------------------------------------------------------ 辅助通道
def build_itemknn(train_df):
    X = sp.csr_matrix((np.ones(len(train_df), dtype=np.float32),
                       (train_df.user_idx.to_numpy(), train_df.item_idx.to_numpy())),
                      shape=(N_USERS, N_ITEMS))
    Xt = X.T.tocsr()
    norm = np.sqrt(np.asarray(Xt.multiply(Xt).sum(1)).ravel())
    norm[norm == 0] = 1.0
    Xn = sp.diags(1.0 / norm) @ Xt
    S = (Xn @ Xn.T).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    return S, X


def build_moment(train_df):
    ts = pd.to_datetime(train_df["timestamp"].to_numpy().astype(np.int64), unit="s")
    m = (ts.year.astype(int) * 12 + ts.month.astype(int) - 1).to_numpy()
    m0 = int(m.min())
    n_months = int(m.max()) - m0 + 1
    C = np.zeros((n_months + 1, N_ITEMS), dtype=np.float32)
    np.add.at(C, (m - m0 + 1, train_df["item_idx"].to_numpy().astype(np.int64)), 1.0)
    np.cumsum(C, axis=0, out=C)
    tau = train_df.groupby("user_idx")["timestamp"].max().reindex(range(N_USERS)).to_numpy()
    tp = pd.to_datetime(tau.astype(np.int64), unit="s")
    tau_k = np.clip(tp.year.astype(int) * 12 + tp.month.astype(int) - 1 - m0, 0, n_months)
    return C, tau_k.astype(np.int64)


def aux_scores(channel: str, bundle: dict, users: np.ndarray) -> np.ndarray:
    """返回 (len(users), N_ITEMS) 的辅助通道原始打分。"""
    if channel == "itemknn":
        S, X = bundle["itemknn"]
        sub = X[np.asarray(users, dtype=np.int64)]
        return (sub @ S).toarray().astype(np.float32)
    if channel == "moment":
        C, tau_k = bundle["moment"]
        W = 12
        out = np.zeros((len(users), N_ITEMS), dtype=np.float32)
        taus = tau_k[users]
        for hi in np.unique(taus):
            lo = max(0, int(hi) - W)
            v = np.log1p(C[int(hi)] - C[lo]).astype(np.float32)
            mx = v.max()
            if mx > 0:
                v = v / mx
            out[taus == hi] = v
        return out
    raise ValueError(channel)


def renorm(a: np.ndarray) -> np.ndarray:
    """逐行 min-max 归一化（与历史融合脚本同口径）。"""
    lo = a.min(axis=1, keepdims=True)
    hi = a.max(axis=1, keepdims=True)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    return (a - lo) / span


def _ranks_from_scores(sc: np.ndarray) -> np.ndarray:
    """每行降序排名（1 = 最高分）。

    用 quicksort 而非 stable：实测 (4096,25848) 下 stable 需 10.1s、
    quicksort 需 3.9s，而 RRF/Borda 只关心「排名倒数」，同分物品的
    相对次序对结果影响在浮点噪声以内（且打分本身几乎无严格并列）。
    """
    order = np.argsort(-sc, axis=1, kind="quicksort")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, sc.shape[1] + 1, dtype=ranks.dtype)[None, :], axis=1)
    return ranks


def rrf_fuse(score_list: list[np.ndarray], cached_ranks: list[np.ndarray] | None = None) -> np.ndarray:
    """Reciprocal Rank Fusion：score = Σ 1/(k + rank)，k=60。

    cached_ranks 可传入已算好的排名数组，避免重复 argsort（每个 argsort 约 4s）。
    """
    K = 60
    acc = np.zeros(score_list[0].shape, dtype=np.float64)
    for i, sc in enumerate(score_list):
        ranks = (cached_ranks[i] if cached_ranks is not None and cached_ranks[i] is not None
                 else _ranks_from_scores(sc))
        acc += 1.0 / (K + ranks)
    return acc.astype(np.float32)


def borda_fuse(score_list: list[np.ndarray], cached_ranks: list[np.ndarray] | None = None) -> np.ndarray:
    """Borda count：score = Σ (N - rank)。"""
    acc = np.zeros(score_list[0].shape, dtype=np.float64)
    N = score_list[0].shape[1]
    for i, sc in enumerate(score_list):
        ranks = (cached_ranks[i] if cached_ranks is not None and cached_ranks[i] is not None
                 else _ranks_from_scores(sc))
        acc += (N - ranks)
    return acc.astype(np.float32)


# ------------------------------------------------------------------ 排名与指标
def ranks_block(scores, users, shield_mask, targets):
    """逐用户算测试物品在屏蔽后的悲观排名。scores:(B,N_ITEMS) 已按 processed item_idx。

    全程 numpy（不转 torch）：torch 的 masked_fill / 比较会额外复制整块张量，
    13 批累积后触发 cgroup OOM（实测单批 torch 路线峰值 6.2GB）。
    返回三个等长 numpy 数组 (user, item, rank)，比 list[tuple] 省约 3 倍内存。
    """
    B = scores.shape[0]
    need_mask = shield_mask is not None and shield_mask.any()
    if need_mask:
        # 原地改副本，避免 float32 大数组再复制
        s = np.array(scores, dtype=np.float32, copy=True)
        s[shield_mask] = -np.inf
    else:
        s = np.asarray(scores, dtype=np.float32)
    valid = np.isfinite(s)
    n_cand = valid.sum(axis=1)

    out_u, out_i, out_r = [], [], []
    max_t = max((len(targets.get(int(u), [])) for u in users), default=0)
    rr = np.arange(B)
    for t_pos in range(max_t):
        tgt = np.full(B, -1, dtype=np.int64)
        for r, u in enumerate(users):
            items = targets.get(int(u))
            if items is not None and t_pos < len(items):
                tgt[r] = items[t_pos]
        has = tgt >= 0
        if not has.any():
            continue
        safe = np.where(has, tgt, 0)
        st = s[rr, safe].reshape(-1, 1)
        tv = valid[rr, safe]
        better = (s > st).sum(axis=1)
        eq = (s == st)
        better = better + eq.sum(axis=1) - 1
        rank = np.where(tv, 1.0 + better.astype(np.float32),
                        n_cand.astype(np.float32) + 1.0)
        idx = np.nonzero(has)[0]
        out_u.append(users[idx].astype(np.int64))
        out_i.append(tgt[idx].astype(np.int64))
        out_r.append(rank[idx].astype(np.float32))
        del eq, better, st, tv, rank
    if not out_u:
        return (np.array([], dtype=np.int64), np.array([], dtype=np.int64),
                np.array([], dtype=np.float32))
    return (np.concatenate(out_u), np.concatenate(out_i), np.concatenate(out_r))


def metrics_from_ranks(ranks, ks=(10, 20)):
    """ranks: 1-D numpy float 数组（每用户一个测试物品的排名）。"""
    ranks = np.asarray(ranks, dtype=np.float64)
    n = len(ranks)
    out = {}
    for k in ks:
        hit = ranks <= k
        out[f"Recall@{k}"] = float(hit.sum()) / n
        out[f"NDCG@{k}"] = float((1.0 / np.log2(ranks[hit] + 1)).sum()) / n
    return out


# ------------------------------------------------------------------ 主流程

def _concat_user_item_rank(rows_acc, tag, test_t, users_all_per_batch_list):
    """拼接多个批次的 (user, item, rank) 成 DataFrame。

    rows_acc[tag] = [rank_array_batch_0, rank_array_batch_1, ...]
    users_all_per_batch_list = [(pu_batch_0, pu_batch_1, ...)] 每个批次的用户列表
    """
    all_u = []; all_i = []; all_r = []
    for pu, rk in zip(users_all_per_batch_list, rows_acc[tag]):
        items = np.array([test_t[int(u)][0] for u in pu], dtype=np.int64)
        all_u.append(pu.astype(np.int64))
        all_i.append(items)
        all_r.append(rk)
    return pd.DataFrame({
        "user_id": np.concatenate(all_u),
        "test_item": np.concatenate(all_i),
        "rank": np.concatenate(all_r).astype(float),
    })

def load_splits():
    cols = ["user_idx", "item_idx", "timestamp"]
    return (pd.read_parquet(D / "train.parquet", columns=cols),
            pd.read_parquet(D / "val.parquet", columns=cols),
            pd.read_parquet(D / "test.parquet", columns=cols))


def shield_mask_for(shield, users):
    mask = np.zeros((len(users), N_ITEMS), dtype=bool)
    for r, u in enumerate(users):
        sh = shield.get(int(u))
        if sh is not None and len(sh):
            mask[r, sh] = True
    return mask


def build_shield(dfs):
    out = {}
    for df in dfs:
        for u, i in zip(df["user_idx"].to_numpy(), df["item_idx"].to_numpy()):
            out.setdefault(int(u), []).append(int(i))
    return {k: np.unique(v) for k, v in out.items()}


def targets_by_user(df):
    out = {}
    for u, i in zip(df["user_idx"].to_numpy(), df["item_idx"].to_numpy()):
        out.setdefault(int(u), []).append(int(i))
    return out


def _tok2int(dataset, field):
    out = {}
    for tok, internal in dataset.field2token_id[field].items():
        try:
            out[int(tok)] = int(internal)
        except ValueError:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=MAIN_MODELS)
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="评估集。test=最终评估（默认）；val=用于选主模型/选权重，"
                         "结果写到 ablation_v2_val/，不与测试集结果混用。")
    args = ap.parse_args()

    t0 = time.time()
    train, val, test = load_splits()

    # 评估集选择：val 用于「选主模型/选超参」，test 用于「最终报告」。
    # 两者产物分目录存放，避免混淆（CLAUDE.md 红线 4）。
    if args.split == "val":
        out_dir = OUT_DIR.parent / (OUT_DIR.name + "_val")
        shield_eval = build_shield([train])            # 验证集屏蔽：只用训练集
        eval_targets = targets_by_user(val)
    else:
        out_dir = OUT_DIR
        shield_eval = build_shield([train, val])       # 测试集屏蔽：训练∩验证
        eval_targets = targets_by_user(test)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"评估集 = {args.split}  →  {out_dir}", flush=True)

    users_all = np.arange(N_USERS, dtype=np.int64)

    print("构造辅助通道…", flush=True)
    bundle = {"itemknn": build_itemknn(train), "moment": build_moment(train)}
    print(f"  完成 {time.time()-t0:.1f}s", flush=True)

    # 辅助通道单独的指标（与 seed 无关；分块算，避免全量 (50985,25848) 占 5GB）
    for ch in AUX_CHANNELS:
        rr = []
        for lo in range(0, N_USERS, 4096):
            pu = users_all[lo:lo + 4096]
            sc = aux_scores(ch, bundle, pu)
            msk = shield_mask_for(shield_eval, pu)
            _u, _i, _rk = ranks_block(sc, pu, msk, eval_targets)
            rr.append(_rk)
            del sc, msk
        m = metrics_from_ranks(np.concatenate(rr))
        print(f"  [{ch} 单独] NDCG@20={m['NDCG@20']:.6f}", flush=True)
        del rr

    ckpt_map = match_checkpoints(args.models)
    print("checkpoint 匹配完成：", {m: len(v) for m, v in ckpt_map.items()}, flush=True)

    summary = []
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        sd = out_dir / f"seed{seed}"
        sd.mkdir(parents=True, exist_ok=True)

        for model in args.models:
            ckpt = ckpt_map.get(model, {}).get(seed)
            if ckpt is None:
                print(f"  {model}: 无 checkpoint，跳过", flush=True)
                continue

            st = torch.load(ckpt, map_location="cpu", weights_only=False)
            cfg = st["config"]
            # 加大评估批（默认 eval_batch_size=25849*256 → 每批仅 256 用户 → 200 批，
            # 每批都要重算 16 种策略的 rank，太慢）。这里强制每批约 4096 用户，
            # 把批数压到 13 批。config_dict 直接改。
            cfg.final_config_dict["eval_batch_size"] = 25849 * 4096
            ds = create_dataset(cfg)
            tr, va, te = data_preparation(cfg, ds)
            model_obj = _ru.get_model(cfg["model"])(cfg, tr.dataset).to(cfg["device"])
            model_obj.load_state_dict(st["state_dict"])
            model_obj.eval()

            item_to_col = _tok2int(ds, ds.iid_field)
            user_to_col = _tok2int(ds, ds.uid_field)
            inv_user = {v: k for k, v in user_to_col.items()}
            n_items_internal = int(ds.item_num)
            cols = np.array([item_to_col[j] for j in range(N_ITEMS)], dtype=np.int64)

            # ---- 流式：每批 GPU 打分 → CPU 上算全部 16 种策略的 rank，不落盘 ----
            rows_acc = defaultdict(list)   # tag -> [rank_array_per_batch...]
            batch_users = []               # 每批的 processed user 列表
            n_batches = 0
            with torch.no_grad():
                for user_df, *_ in te:
                    user_df = user_df.to(cfg["device"])
                    out = model_obj.full_sort_predict(user_df).view(-1, n_items_internal)
                    out = out[:, torch.as_tensor(cols, device=cfg["device"])]
                    internal = user_df[ds.uid_field].detach().cpu().numpy().astype(int)
                    pu = np.array([inv_user[int(u)] for u in internal], dtype=np.int64)
                    mb = out.detach().cpu().numpy().astype(np.float32)
                    batch_users.append(pu)
                    del out, user_df

                    msk = shield_mask_for(shield_eval, pu)
                    t0_rank = time.time()
                    _u, _i, _rk = ranks_block(mb, pu, msk, eval_targets)
                    rows_acc["main"].append(_rk)
                    mb_n = renorm(mb)
                    # 主模型的排名只算一次，两个辅助通道的 RRF/Borda 复用
                    main_rank = _ranks_from_scores(mb)

                    # 预先算好两个辅助通道的归一化打分（两路与三路共用）
                    aux_norm = {}
                    for aux in AUX_CHANNELS:
                        ab = aux_scores(aux, bundle, pu)
                        aux_norm[aux] = renorm(ab)
                        # 两路：主模型 + 该辅助通道
                        for w in WEIGHT_GRID:
                            fused = w * mb_n + (1 - w) * aux_norm[aux]
                            _u, _i, _rk = ranks_block(fused, pu, msk, eval_targets)
                            rows_acc[f"{aux}|static|{w}"].append(_rk)
                            del fused
                        aux_rank = _ranks_from_scores(ab)
                        cached = [main_rank, aux_rank]
                        _u, _i, _rk = ranks_block(rrf_fuse([mb, ab], cached), pu, msk, eval_targets)
                        rows_acc[f"{aux}|rrf|"].append(_rk)
                        _u, _i, _rk = ranks_block(borda_fuse([mb, ab], cached), pu, msk, eval_targets)
                        rows_acc[f"{aux}|borda|"].append(_rk)
                        del ab, aux_rank

                    # 三路：主模型 + ItemKNN + 时刻热度
                    # fused = w_main·main + (1-w_main)·(beta·knn + (1-beta)·moment)
                    knn_n = aux_norm["itemknn"]
                    mom_n = aux_norm["moment"]
                    for w_main in TRIPLE_W_MAIN:
                        for beta in TRIPLE_BETA:
                            aux_mix = beta * knn_n + (1.0 - beta) * mom_n
                            fused = w_main * mb_n + (1.0 - w_main) * aux_mix
                            _u, _i, _rk = ranks_block(fused, pu, msk, eval_targets)
                            rows_acc[f"triple|static|{w_main}|{beta}"].append(_rk)
                            del fused, aux_mix
                    del aux_norm, knn_n, mom_n

                    del main_rank
                    t1_rank = time.time()
                    del mb, mb_n, msk
                    n_batches += 1
                    print(f"    [{model}] 批 {n_batches}: {t1_rank-t0_rank:.1f}s (累计 {n_batches} 批)", flush=True)

            del model_obj, tr, va, te, ds
            torch.cuda.empty_cache()
            print(f"  {model}: 共 {n_batches} 批，开始汇总", flush=True)

            # 落盘：主模型单独
            m_main = metrics_from_ranks(np.concatenate(rows_acc["main"]))
            df_main = _concat_user_item_rank(rows_acc, "main", eval_targets, batch_users)
            df_main.to_parquet(sd / f"per_user__{model}__main.parquet", index=False)
            summary.append({"seed": seed, "model": model, "channel": "none",
                            "strategy": "main_only", "w": "", "beta": "", **m_main})
            print(f"  {model:9s} 单独       NDCG@20={m_main['NDCG@20']:.6f}", flush=True)
            del rows_acc["main"]

            # 落盘：融合
            for aux in AUX_CHANNELS:
                for w in WEIGHT_GRID:
                    tag = f"{aux}|static|{w}"
                    m = metrics_from_ranks(np.concatenate(rows_acc[tag]))
                    summary.append({"seed": seed, "model": model, "channel": aux,
                                    "strategy": "static", "w": w, "beta": "", **m})
                    if w == 0.8:
                        df = _concat_user_item_rank(rows_acc, tag, eval_targets, batch_users)
                        df.to_parquet(sd / f"per_user__{model}__{aux}_w08.parquet", index=False)
                    del rows_acc[tag]
                for strat in ("rrf", "borda"):
                    tag = f"{aux}|{strat}|"
                    m = metrics_from_ranks(np.concatenate(rows_acc[tag]))
                    summary.append({"seed": seed, "model": model, "channel": aux,
                                    "strategy": strat, "w": "", "beta": "", **m})
                    if strat == "rrf":
                        df = _concat_user_item_rank(rows_acc, tag, eval_targets, batch_users)
                        df.to_parquet(sd / f"per_user__{model}__{aux}_rrf.parquet", index=False)
                    del rows_acc[tag]

                st08 = [s for s in summary if s["seed"] == seed and s["model"] == model
                        and s["channel"] == aux and s["strategy"] == "static" and s["w"] == 0.8][0]
                rrfm = [s for s in summary if s["seed"] == seed and s["model"] == model
                        and s["channel"] == aux and s["strategy"] == "rrf"][0]
                print(f"  {model:9s} +{aux:8s}  static(w=0.8)={st08['NDCG@20']:.6f}"
                      f"  rrf={rrfm['NDCG@20']:.6f}", flush=True)

            # 落盘：三路融合
            for w_main in TRIPLE_W_MAIN:
                for beta in TRIPLE_BETA:
                    tag = f"triple|static|{w_main}|{beta}"
                    m = metrics_from_ranks(np.concatenate(rows_acc[tag]))
                    summary.append({"seed": seed, "model": model, "channel": "triple",
                                    "strategy": "static", "w": w_main, "beta": beta, **m})
                    # beta=0.5 是「两辅助通道等权」，落 per_user 供配对检验
                    if beta == 0.5 and w_main == 0.8:
                        df = _concat_user_item_rank(rows_acc, tag, eval_targets, batch_users)
                        df.to_parquet(sd / f"per_user__{model}__triple_w08_b05.parquet", index=False)
                    del rows_acc[tag]
            tri_best = max(
                (s for s in summary if s["seed"] == seed and s["model"] == model
                 and s["channel"] == "triple"),
                key=lambda s: s["NDCG@20"])
            print(f"  {model:9s} 三路最优  w_main={tri_best['w']} beta={tri_best['beta']}"
                  f"  NDCG@20={tri_best['NDCG@20']:.6f}", flush=True)

            del rows_acc
            torch.cuda.empty_cache()

        # 每个 seed 落一份中间汇总
        pd.DataFrame([s for s in summary if s["seed"] == seed]).to_csv(
            sd / "summary.csv", index=False)

    # 全量汇总（写到当前 split 的目录，而不是全局 OUT_DIR —— 否则 val 会覆盖 test）
    all_df = pd.DataFrame(summary)
    all_df.to_csv(out_dir / "summary.csv", index=False)

    print("\n" + "=" * 78)
    print("跨 seed 汇总（NDCG@20，均值）")
    print("=" * 78)
    agg = all_df.groupby(["model", "channel", "strategy", "w"], dropna=False)["NDCG@20"].agg(["mean", "std", "count"])
    print(agg.to_string())
    print(f"\n总耗时 {time.time()-t0:.0f}s → {OUT_DIR}")


if __name__ == "__main__":
    main()
