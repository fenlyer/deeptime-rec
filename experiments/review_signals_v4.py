"""复核融合(+13.4%)与时刻对齐热度(+16.7%)：多种子 + 测试集，复用基线 checkpoint

为什么复用 checkpoint
--------------------
原信号来自 val-only、seed0、非 canonical 配置（旧的 TARGET_EP=60 / 验证集 / 旧
早停口径）。本脚本不重训，直接加载 5 个 seed 的基线 SGL checkpoint
（saved/SGL-2026-11-28_*，best epoch 由验证集早停选出），在 eval/ 的 canonical
口径下重算：

    val  : 屏蔽 train
    test : 屏蔽 train ∪ val
    并列 : 悲观（rank = 1 + 比它大的数 + 与它同分的数-1），与 eval/full_rank.py 一致

同时报"按全局热度打破并列"的口径，因为两个原始数字都用了这个非悲观规则。

输出
----
results/ch3_recall/fusion_review/v4/{seed}/metrics.json
results/ch3_recall/fusion_review/v4/summary.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, "/root/autodl-tmp/RecBole-GNN")

import recbole.utils as _ru                      # noqa: E402
import recbole.config.configurator as _cm        # noqa: E402
import recbole_gnn.utils as _gu                  # noqa: E402

_orig_get_model = _ru.get_model


def _patched_get_model(name):
    try:
        return _orig_get_model(name)
    except ValueError:
        return _gu.get_model(name)


_ru.get_model = _patched_get_model
_cm.get_model = _patched_get_model

from recbole_gnn.utils import create_dataset, data_preparation  # noqa: E402
from eval.metrics import recall_at_k, ndcg_at_k  # noqa: E402

D = REPO / "data" / "processed" / "IS"
CKPT = {  # seed -> 基线 run 保存的 best-epoch checkpoint
    # RecBole 的 checkpoint 文件名用 trainer 初始化时刻打戳，所以文件名比该 run
    # 的结束时间早约一个 run；对应关系已在下面逐一对过 config['seed'] 与 epoch。
    0: REPO / "saved" / "SGL-Nov-27-2026_23-40-06.pth",   # seed0 ep82  best=0.0491
    1: REPO / "saved" / "SGL-Nov-28-2026_00-04-19.pth",   # seed1 ep85  best=0.0484
    2: REPO / "saved" / "SGL-Nov-28-2026_00-29-17.pth",   # seed2 ep65  best=0.0481
    3: REPO / "saved" / "SGL-Nov-28-2026_00-49-40.pth",   # seed3 ep104 best=0.0490
    4: REPO / "saved" / "SGL-Nov-28-2026_01-18-46.pth",   # seed4 ep76  best=0.0490
}
OUT_DIR = REPO / "results" / "ch3_recall" / "fusion_review" / "v5"
N_USERS, N_ITEMS = 50985, 25848
FUSION_W = 0.8
MOMENT_W = 12


# ------------------------------------------------------------------ 数据/索引
def load_splits():
    cols = ["user_idx", "item_idx", "timestamp"]
    return (pd.read_parquet(D / "train.parquet", columns=cols),
            pd.read_parquet(D / "val.parquet", columns=cols),
            pd.read_parquet(D / "test.parquet", columns=cols))


def shield_from(dfs):
    """{user_idx: np.ndarray[item_idx]}。一次 groupby，之后每批只查该批用户。"""
    pairs = pd.concat([d[["user_idx", "item_idx"]] for d in dfs], ignore_index=True)
    pairs = pairs.drop_duplicates()
    out = {}
    for u, grp in pairs.groupby("user_idx", sort=False):
        out[int(u)] = grp["item_idx"].to_numpy(dtype=np.int64)
    return out


def shield_mask(shield, users):
    """(B, N_ITEMS) bool 屏蔽掩码。只遍历本批用户（~256），不扫全量屏蔽表。"""
    mask = np.zeros((len(users), N_ITEMS), dtype=bool)
    for i, u in enumerate(users):
        sh = shield.get(int(u))
        if sh is not None and len(sh):
            mask[i, sh] = True
    return mask


def target_by_user(df):
    out = {}
    for u, i in zip(df["user_idx"].astype(int), df["item_idx"].astype(int)):
        out.setdefault(int(u), []).append(int(i))
    return out


# ------------------------------------------------------------------ 排名口径
def ranks_block(scores, users, shield, targets, g_rank=None, device=None):
    """scores:(B,N_ITEMS) 按 processed item_idx 列；返回 per-user 行。

    shield: 由 shield_mask 返回的 (B, N_ITEMS) bool 掩码。
    排名在 GPU 上做：整批比较而不是逐用户循环，10^10 量级比较交给显存带宽。
    g_rank=None → 悲观并列（canonical）
    g_rank=数组 → 同分时全局热度更靠前的算排前面（原融合/热度脚本口径）
    """
    B = scores.shape[0]
    if device is None:
        device = torch.device("cpu")
    s = (scores if isinstance(scores, torch.Tensor)
     else torch.as_tensor(np.asarray(scores)))
    s = s.to(dtype=torch.float32, device=device)
    if shield is not None:
        sh_t = torch.as_tensor(shield, device=device)
        s = s.masked_fill(sh_t, float("-inf"))
    valid = torch.isfinite(s)
    n_cand = valid.sum(dim=1)
    gr_t = None if g_rank is None else torch.as_tensor(g_rank, device=device)

    rows = []
    max_t = max((len(targets.get(int(u), [])) for u in users), default=0)
    for t_pos in range(max_t):
        tgt = np.full(B, -1, dtype=np.int64)
        for r, u in enumerate(users):
            items = targets.get(int(u))
            if items is not None and t_pos < len(items):
                tgt[r] = items[t_pos]
        has = tgt >= 0
        if not has.any():
            continue
        safe = torch.as_tensor(np.where(has, tgt, 0), device=device)
        rr = torch.arange(B, device=device)
        st = s[rr, safe].unsqueeze(1)             # (B,1)
        tv = valid[rr, safe]                      # (B,)
        better = (s > st).sum(dim=1)              # (B,)
        eq = s == st
        if gr_t is not None:
            better = better + (eq & (gr_t.unsqueeze(0) < gr_t[safe].unsqueeze(1))).sum(dim=1)
        else:
            better = better + eq.sum(dim=1) - 1
        rank = torch.where(tv, 1.0 + better.to(torch.float32),
                           n_cand.to(torch.float32) + 1.0)
        rank_np = rank.cpu().numpy()
        for r in np.nonzero(has)[0]:
            rows.append((int(users[r]), int(tgt[r]), float(rank_np[r])))
    return rows


def metrics(rows, ks=(10, 20, 100)):
    ranks = {str(u): float(rk) for u, _t, rk in rows}
    out = {}
    for k in ks:
        out[f"Recall@{k}"] = recall_at_k(ranks, k)
        out[f"NDCG@{k}"] = ndcg_at_k(ranks, k)
    return out


def renorm_rows(a):
    lo = a.min(axis=1, keepdims=True)
    hi = a.max(axis=1, keepdims=True)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    return (a - lo) / span


def renorm_torch(a):
    """torch 版逐行 min-max，与 renorm_rows 完全同口径（含 span≈0 → 1.0）。"""
    lo = a.min(dim=1, keepdim=True).values
    hi = a.max(dim=1, keepdim=True).values
    span = hi - lo
    span = torch.where(span > 1e-9, span, torch.ones_like(span))
    return (a - lo) / span


# ------------------------------------------------------------------ 打分通道
def _tok2int(dataset, field):
    out = {}
    for tok, internal in dataset.field2token_id[field].items():
        try:
            out[int(tok)] = int(internal)
        except ValueError:
            continue
    return out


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


def knn_block(S, X, users):
    """ItemKNN 打分 = 用户历史物品相似度之和 = X[users] @ S（稀疏×稀疏）。"""
    sub = X[np.asarray(users, dtype=np.int64)]
    out = (sub @ S).toarray().astype(np.float32)
    return out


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
    return C, tau_k.astype(np.int64), C[-1]


def moment_block(C, tau_k, W, users):
    """按 τ_k 分组做行相减，避免逐用户循环。"""
    users = np.asarray(users, dtype=np.int64)
    out = np.zeros((len(users), N_ITEMS), dtype=np.float32)
    taus = tau_k[users]
    for hi in np.unique(taus):
        lo = max(0, int(hi) - W)
        v = np.log1p(C[int(hi)] - C[lo]).astype(np.float32)
        mx = v.max()
        if mx > 0:
            v = v / mx
        sel = taus == hi
        out[sel] = v
    return out


# ------------------------------------------------------------------ 评估
def run_split(model, loader, dataset, item_to_col, user_to_col, shield, targets,
              g_rank, S, X):
    """一次遍历一个 split，产出 SGL / 融合 两种打分的 per-user 行。"""
    n_items_internal = int(dataset.item_num)
    cols = np.array([item_to_col[j] for j in range(N_ITEMS)], dtype=np.int64)
    inv = {v: k for k, v in user_to_col.items()}
    device = next(model.parameters()).device
    model.eval()

    out = {k: [] for k in ("sgl", "sgl_pop", "fus", "fus_pop")}
    cols_t = torch.as_tensor(cols, device=device)
    g_rank_t = g_rank  # numpy，ranks_block 内部搬 GPU
    with torch.no_grad():
        for user_df, *_ in loader:
            user_df = user_df.to(device)
            sc = model.full_sort_predict(user_df).view(-1, n_items_internal)
            sc = sc[:, cols_t]                       # 留在 GPU
            users = np.array([inv[int(u)] for u in user_df[dataset.uid_field].tolist()],
                             dtype=np.int64)
            kb = torch.as_tensor(knn_block(S, X, users), device=device)
            sc_n = renorm_torch(sc)
            kb_n = renorm_torch(kb)
            fus = FUSION_W * sc_n + (1.0 - FUSION_W) * kb_n
            msk = shield_mask(shield, users)
            out["sgl"].extend(ranks_block(sc, users, msk, targets, device=device))
            out["sgl_pop"].extend(ranks_block(sc, users, msk, targets, g_rank, device=device))
            out["fus"].extend(ranks_block(fus, users, msk, targets, device=device))
            out["fus_pop"].extend(ranks_block(fus, users, msk, targets, g_rank, device=device))
    # rows 也可用于逐用户配对检验：返回 (指标, 行数, 逐用户行)
    return ({k: metrics(v) for k, v in out.items()},
            {k: len(v) for k, v in out.items()},
            out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    train, val, test = load_splits()
    shield_val = shield_from([train])
    shield_test = shield_from([train, val])
    val_t = target_by_user(val)
    test_t = target_by_user(test)
    users_all = np.arange(N_USERS, dtype=np.int64)

    print("构造 ItemKNN / 时刻热度…", flush=True)
    S, X = build_itemknn(train)
    C, tau_k, global_heat = build_moment(train)
    g_rank = np.empty(N_ITEMS, dtype=np.int64)
    g_rank[np.argsort(-global_heat, kind="stable")] = np.arange(N_ITEMS)
    print(f"  完成 {time.time() - t_all:.1f}s", flush=True)

    # ---- 纯打分通道（与 seed 无关，只算一次）----
    knn_all = knn_block(S, X, users_all)
    mom_all = moment_block(C, tau_k, MOMENT_W, users_all)
    static = {}
    for split, sh_pairs, tg in [("val", shield_val, val_t), ("test", shield_test, test_t)]:
        msk = shield_mask(sh_pairs, users_all)
        for name, sc in [("knn", knn_all), ("moment", mom_all)]:
            static[f"{name}.{split}"] = metrics(ranks_block(sc, users_all, msk, tg))
            static[f"{name}_pop.{split}"] = metrics(
                ranks_block(sc, users_all, msk, tg, g_rank))
    del knn_all, mom_all
    print("  静态通道评估完成", flush=True)

    summary = []
    for seed in args.seeds:
        t0 = time.time()
        sd = OUT_DIR / f"seed{seed}"
        sd.mkdir(parents=True, exist_ok=True)
        print(f"\n=== seed {seed} ===", flush=True)

        st = torch.load(CKPT[seed], map_location="cpu", weights_only=False)
        cfg = st["config"]
        assert int(cfg["seed"]) == seed, (f"checkpoint 与 seed 不符：{CKPT[seed]} "
                                          f"config.seed={cfg['seed']} 期望 {seed}")
        ds = create_dataset(cfg)
        tr, va, te = data_preparation(cfg, ds)
        model = _patched_get_model(cfg["model"])(cfg, tr.dataset).to(cfg["device"])
        model.load_state_dict(st["state_dict"])
        item_to_col = _tok2int(ds, ds.iid_field)
        user_to_col = _tok2int(ds, ds.uid_field)
        print(f"  ckpt ep{st['epoch']} best_valid={st['best_valid_score']:.4f}", flush=True)

        v_m, v_n, v_rows = run_split(model, va, ds, item_to_col, user_to_col,
                                     shield_val, val_t, g_rank, S, X)
        print(f"  val 完成 ({time.time() - t0:.0f}s) rows={v_n}", flush=True)
        t_m, t_n, t_rows = run_split(model, te, ds, item_to_col, user_to_col,
                                     shield_test, test_t, g_rank, S, X)
        print(f"  test 完成 ({time.time() - t0:.0f}s) rows={t_n}", flush=True)

        # 逐用户 rank 落盘：供事后 Wilcoxon 配对检验（之前只存聚合指标，无法补 p 值）
        for split_name, rows_dict in [("val", v_rows), ("test", t_rows)]:
            for ch, triples in rows_dict.items():
                if not triples:
                    continue
                pd.DataFrame(triples, columns=["user_id", "test_item", "rank"]) \
                  .to_parquet(sd / f"per_user_{ch}_{split_name}.parquet", index=False)

        m = {"eval_epoch": int(st["epoch"]), "elapsed_s": time.time() - t0}
        for k, x in v_m.items():
            m[f"{k}.val"] = x
        for k, x in t_m.items():
            m[f"{k}.test"] = x
        for k, x in static.items():
            m[k] = x
        (sd / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))

        row = {"seed": seed, "eval_epoch": m["eval_epoch"]}
        for k, x in m.items():
            if isinstance(x, dict):
                for kk, v in x.items():
                    row[f"{k}.{kk}"] = v
        summary.append(row)
        print(f"  seed {seed} 全完成 ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(summary)
    df.to_csv(OUT_DIR / "summary.csv", index=False)

    # ---- 报告 ----
    print("\n" + "=" * 78, flush=True)
    pairs = [
        ("融合 vs SGL —— canonical 悲观并列", "sgl", "fus"),
        ("融合 vs SGL —— 热度并列（原融合脚本口径）", "sgl_pop", "fus_pop"),
    ]
    for label, a, b in pairs:
        print(f"\n--- {label} ---", flush=True)
        for split in ["val", "test"]:
            print(f"  [{split}]", flush=True)
            for k in ["Recall@10", "Recall@20", "Recall@100", "NDCG@20"]:
                x = df[f"{a}.{split}.{k}"].mean()
                y = df[f"{b}.{split}.{k}"].mean()
                xs = df[f"{a}.{split}.{k}"].std()
                ys = df[f"{b}.{split}.{k}"].std()
                print(f"    {k:11s} SGL={x:.5f}±{xs:.5f} 融合={y:.5f}±{ys:.5f} "
                      f"Δ={(y - x) / x * 100:+.2f}%", flush=True)

    print("\n--- 时刻对齐热度 W=12 vs 全局热度 / vs ItemKNN ---", flush=True)
    for split in ["val", "test"]:
        print(f"  [{split}]", flush=True)
        for k in ["Recall@20", "Recall@100", "NDCG@20"]:
            for base, tag in [("knn_pop", "ItemKNN(热度并列)"), ("knn", "ItemKNN(悲观)")]:
                x = df[f"{base}.{split}.{k}"].mean()
                y = df[f"moment_pop.{split}.{k}"].mean()
                print(f"    {k:11s} {tag}={x:.5f} moment(pop)={y:.5f} "
                      f"Δ={(y - x) / x * 100:+.2f}%", flush=True)

    print(f"\n总耗时 {time.time() - t_all:.0f}s", flush=True)
    print(f"完整：{OUT_DIR / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()