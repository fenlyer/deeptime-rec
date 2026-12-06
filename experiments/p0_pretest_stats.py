"""第四章 P0 先测统计（S1，纯 CPU，不训练）

依据 docs/plan/ch4_p0_innovation_plan_20261206.md §2。产出 5 份统计到
results/ch4_rank/p0_stats/：

    r1_false_negative.json   假负例三比例（D1 动机表）
    r2_cooc_alignment.json   ItemKNN 近邻对 vs 嵌入余弦（D3 空间）
    r3_pop_bucket_auc.json   流行度分桶 AUC（D2 动机表，复用已有 per_user）
    r4_activity_gain.json    CL-DIN 增益按活跃度四层（D5 预研究）
    r5_itemknn_1p99n.json    ItemKNN 在 1+99 协议下的 AUC/NDCG（D6 先测）

全部只用训练集构建统计量；评估侧统计复用 results/ch4_rank/ 已有 per_user.parquet。

用法：
    python -u experiments/p0_pretest_stats.py            # 全部
    python -u experiments/p0_pretest_stats.py --only r1  # 单项
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rank.data import build_eval_users, build_train_examples  # noqa: E402

DATA = REPO / "data" / "processed" / "IS"
OUT = REPO / "results" / "ch4_rank" / "p0_stats"

N_USERS, N_ITEMS = 50985, 25848
K_KNN = 10          # rknn / R2 的近邻数（调研报告 D1/D3 口径）
BATCH = 8192        # 与训练 bs 一致（bs 是 8192 主设定 + emb_dim 256）


def load_train():
    df = pd.read_parquet(DATA / "train.parquet",
                         columns=["user_idx", "item_idx", "rating", "timestamp"])
    return df


def build_itemknn_sim(train_df: pd.DataFrame, dtype=np.float32) -> sp.csr_matrix:
    """物品×物品余弦相似度（train-only）。

    与 experiments/ablation_channel_selection.py: build_itemknn 相同构造；
    抽成函数供 D1-c / D3 复用前，这里先按同口径实现（唯一来源标记 TODO 合并）。
    TODO: test — 与 ablation_channel_selection.build_itemknn 对账
    """
    X = sp.csr_matrix((np.ones(len(train_df), dtype=dtype),
                       (train_df.user_idx.to_numpy().astype(np.int64),
                        train_df.item_idx.to_numpy().astype(np.int64))),
                      shape=(N_USERS, N_ITEMS))
    Xt = X.T.tocsr()
    norm = np.sqrt(np.asarray(Xt.multiply(Xt).sum(1)).ravel())
    norm[norm == 0] = 1.0
    Xn = sp.diags(1.0 / norm) @ Xt
    S = (Xn @ Xn.T).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    return S, X


# --------------------------------------------------------------------------- R1
def r1_false_negative(train_df: pd.DataFrame, seed: int = 0) -> dict:
    """批内假负例三比例：rdup / rhist / rknn（按锚点统计，流行度五分位拆分）。

    复现训练批次的构造：build_train_examples(seed) + 每用户 k 前缀 + bs=8192 shuffle，
    只统计正样本锚点（label=1，与 contrastive_loss 只用正样本一致）。
    """
    from rank.data import build_history
    hist = build_history(train_df)
    ex = build_train_examples(hist, N_ITEMS, neg_per_pos=1, seed=seed, pos_threshold=4.0)

    # 用户历史物品 → 稀疏行（批内查找）
    hist_sets = {u: set(int(x) for x in h[0]) for u, h in hist.items()}

    # 物品流行度（训练集正样本口径 = 全部训练交互；对比损失里批内负例来自正样本的物品）
    pop = np.bincount(train_df.item_idx.to_numpy().astype(np.int64), minlength=N_ITEMS)
    quint = np.asarray(pd.qcut(pd.Series(pop), 5, labels=False, duplicates="drop"), dtype=float)

    # ItemKNN top-K 近邻集合（行截断取 top-K）
    S, _ = build_itemknn_sim(train_df)
    knn_sets = {}
    for i in range(N_ITEMS):
        row = S.getrow(i)
        if row.nnz == 0:
            knn_sets[i] = frozenset()
            continue
        idx, val = row.indices, row.data
        if len(idx) > K_KNN:
            top = np.argpartition(-val, K_KNN)[:K_KNN]
            idx = idx[top]
        knn_sets[i] = frozenset(int(x) for x in idx)

    rng = np.random.default_rng(seed)
    n_batches = (len(ex) + BATCH - 1) // BATCH
    perm = rng.permutation(len(ex))

    stats_total = {"dup": 0, "hist": 0, "knn": 0, "anchors": 0}
    stats_q = {q: {"dup": 0, "hist": 0, "knn": 0, "anchors": 0} for q in range(5)}
    # "至少含一个历史物品"的锚点比例
    hist_any = 0

    for b in range(n_batches):
        sl = perm[b * BATCH:(b + 1) * BATCH]
        labels = ex.label[sl]
        pos_mask = labels > 0.5
        if pos_mask.sum() < 2:
            continue
        pos_idx = sl[pos_mask]                    # 全局样本下标（正样本锚点）
        pos_items = ex.item[pos_idx]
        pos_users = ex.user[pos_idx]
        P = len(pos_items)
        stats_total["anchors"] += P
        stats_q_list = quint[pos_items]

        # rdup：批内存在另一锚点同目标物品
        uniq, counts = np.unique(pos_items, return_counts=True)
        dup_items = set(uniq[counts >= 2].tolist())
        dup_anchor = np.fromiter((int(i) in dup_items for i in pos_items), bool, P)
        stats_total["dup"] += int(dup_anchor.sum())
        for q in range(5):
            m = stats_q_list == q
            stats_q[q]["anchors"] += int(m.sum())
            stats_q[q]["dup"] += int((dup_anchor & m).sum())

        # rhist / rknn：向量化批内判定（P×P 集合关系转成 membership 矩阵）
        # hist_hit[a, j] = 批内锚点 a 的用户历史包含物品 j 的目标物品
        items_list = pos_items.tolist()
        hist_rows = []
        knn_rows = []
        for a in range(P):
            hset = hist_sets.get(int(pos_users[a]), frozenset())
            kset = knn_sets[int(items_list[a])]
            hist_rows.append(hset)
            knn_rows.append(kset)
        hist_hit = np.zeros((P, P), dtype=bool)
        knn_hit = np.zeros((P, P), dtype=bool)
        for a in range(P):
            hset, kset = hist_rows[a], knn_rows[a]
            if len(hset) > 0:
                hist_hit[a] = [int(x) in hset for x in items_list]
            if len(kset) > 0:
                knn_hit[a] = [int(x) in kset for x in items_list]
        # 排除对角（自身）后再统计"至少一个"
        np.fill_diagonal(hist_hit, False)
        np.fill_diagonal(knn_hit, False)
        hist_any_anchor = hist_hit.any(axis=1)
        knn_any_anchor = knn_hit.any(axis=1)
        stats_total["hist"] += int(hist_any_anchor.sum())
        stats_total["knn"] += int(knn_any_anchor.sum())
        hist_any += int(hist_any_anchor.sum())
        for q in range(5):
            m = stats_q_list == q
            stats_q[q]["hist"] += int((hist_any_anchor & m).sum())
            stats_q[q]["knn"] += int((knn_any_anchor & m).sum())

    def _rates(s):
        a = s["anchors"]
        return {k: (s[k] / a if a else None) for k in ("dup", "hist", "knn")} | {"anchors": a}

    return {
        "seed": seed, "batch_size": BATCH, "k_knn": K_KNN,
        "definition": {
            "rdup": "锚点所在批内存在至少另一正样本锚点同目标物品的锚点比例",
            "rhist": "批内其他锚点目标物品落入锚点用户训练历史的锚点比例",
            "rknn": "批内其他锚点目标物品落入锚点目标物品 ItemKNN Top-10 的锚点比例",
        },
        "total": _rates(stats_total),
        "hist_any_note": "rhist 定义即'至少含一个'的比例，另计 hist_any",
        "hist_any_rate": hist_any / stats_total["anchors"] if stats_total["anchors"] else None,
        "by_pop_quintile": {str(q): _rates(stats_q[q]) for q in range(5)},
    }


# --------------------------------------------------------------------------- R2
def r2_cooc_alignment(train_df: pd.DataFrame, from_results=("baselines/din", "cl_din"),
                      dims=(64, 256)) -> dict:
    """ItemKNN Top-K 近邻对的嵌入余弦 vs 随机对；Spearman(sim_knn, cos_emb)。

    嵌入取 results/ch4_rank/ 已有 run 的 model.pt（item_emb.weight）。
    近邻对采样：每个物品取 Top-K 里的 1 个（随机 seed 固定）＋等量随机对。
    """
    import torch
    from scipy.stats import spearmanr

    S, _ = build_itemknn_sim(train_df)
    rng = np.random.default_rng(7)

    # 每物品取一个 KNN 对 + 一个随机对
    pairs_knn = []
    pairs_rand = []
    knn_sims = []
    for i in range(N_ITEMS):
        row = S.getrow(i)
        if row.nnz == 0:
            continue
        j = int(rng.choice(row.indices))                 # 该物品的一个近邻
        s = float(row[0, j]) if row.nnz else 0.0
        pairs_knn.append((i, j, s))
        j2 = int(rng.integers(N_ITEMS))
        pairs_rand.append((i, j2, 0.0))
        knn_sims.append(s)

    ia = np.array([p[0] for p in pairs_knn])
    ja = np.array([p[1] for p in pairs_knn])
    ra_i = np.array([p[0] for p in pairs_rand])
    ra_j = np.array([p[1] for p in pairs_rand])
    knn_sims = np.array(knn_sims)

    out = {"n_pairs": int(len(ia))}
    for src in from_results:
        for d in dims:
            dirs = sorted((REPO / "results" / "ch4_rank").glob(f"{src}/seed*"))
            # fairness 目录的 DIN@256 在 baselines 外，单独补
            cand = [p for p in dirs if (p / "model.pt").exists()
                    and _cfg_dim(p) == d]
            if src == "baselines/din" and d == 256:
                cand += [p for p in sorted((REPO / "results" / "ch4_rank" / "fairness").glob("din_d256/seed*"))
                         if (p / "model.pt").exists()]
            if not cand:
                continue
            emb = torch.load(cand[0] / "model.pt", map_location="cpu")["item_emb.weight"].numpy()
            cos_knn = _cos_pairs(emb, ia, ja)
            cos_rand = _cos_pairs(emb, ra_i, ra_j)
            rho, pval = spearmanr(knn_sims, cos_knn)
            out[f"{src}@{d}"] = {
                "run": str(cand[0].relative_to(REPO)),
                "cos_knn_pairs": {"mean": float(cos_knn.mean()), "std": float(cos_knn.std())},
                "cos_random_pairs": {"mean": float(cos_rand.mean()), "std": float(cos_rand.std())},
                "spearman_simknn_vs_cosemb": {"rho": float(rho), "p": float(pval)},
            }
    return out


def _cfg_dim(run_dir: Path) -> int:
    import yaml
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    return int(cfg.get("emb_dim", 64))


def _cos_pairs(emb: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    a = emb[i] / (np.linalg.norm(emb[i], axis=1, keepdims=True) + 1e-12)
    b = emb[j] / (np.linalg.norm(emb[j], axis=1, keepdims=True) + 1e-12)
    return (a * b).sum(1)


# --------------------------------------------------------------------------- R3 / R4
def _load_per_user(src: str) -> pd.DataFrame:
    frames = []
    for p in sorted((REPO / "results" / "ch4_rank" / src).glob("seed*/per_user.parquet")):
        frames.append(pd.read_parquet(p))
    df = pd.concat(frames)
    return df[df["split"] == "test"][["user_id", "test_item", "auc"]]


def r3_pop_bucket_auc(train_df: pd.DataFrame) -> dict:
    """DIN 与 CL-DIN 的 test AUC 按目标物品流行度五分位分桶。

    CL-DIN@256：cl_din（主结果 5 seed）；DIN@256：fairness/din_d256；
    DIN@64：baselines/din（对照）。同容量对比优先。
    """
    pop = np.bincount(train_df.item_idx.to_numpy().astype(np.int64), minlength=N_ITEMS)
    quint = np.asarray(pd.qcut(pd.Series(pop), 5, labels=False, duplicates="drop"), dtype=float)

    out = {"pop_quintile_order": "0=最冷 … 4=最热"}
    for name, src in (("din@64", "baselines/din"),
                      ("din@256", "fairness/din_d256"),
                      ("cl@256", "cl_din")):
        df = _load_per_user(src)
        if df.empty:
            continue
        q = quint[df.test_item.to_numpy()]
        g = df.assign(q=q).groupby("q")["auc"]
        bucket_means = {str(k): {"mean": float(g.mean()[k]), "n_users": int(g.count()[k])}
                        for k in sorted(g.mean().index)}
        out[name] = {"buckets": bucket_means,
                     "overall": float(df.auc.mean()), "n": int(len(df))}
    # CL-DIN 相对 DIN@256 的逐桶增益
    if "din@256" in out and "cl@256" in out:
        gains = {}
        for q_ in out["cl@256"]["buckets"]:
            if out["cl@256"]["buckets"][q_] and out["din@256"]["buckets"].get(q_):
                a = out["cl@256"]["buckets"][q_]["mean"]
                b = out["din@256"]["buckets"][q_]["mean"]
                gains[q_] = (a - b) / b
        out["cl_gain_vs_din256_by_bucket"] = gains
    return out


def r4_activity_gain(train_df: pd.DataFrame) -> dict:
    """CL-DIN@256 − DIN@256 的 AUC 按用户活跃度四层（0-4/5-9/10-29/≥30，训练交互数）。"""
    act = np.bincount(train_df.user_idx.to_numpy().astype(np.int64), minlength=N_USERS)
    df_a = _load_per_user("fairness/din_d256")
    df_b = _load_per_user("cl_din")
    pa = df_a.groupby("user_id")["auc"].mean()
    pb = df_b.groupby("user_id")["auc"].mean()
    users = pa.index.intersection(pb.index)
    layers = np.select(
        [act[users] <= 4, act[users] <= 9, act[users] <= 29],
        ["0-4", "5-9", "10-29"], default=">=30")
    gain = (pb[users] - pa[users])
    base = pa[users]
    df = pd.DataFrame({"layer": layers, "gain": gain.to_numpy(),
                       "base": base.to_numpy()})
    g = df.groupby("layer")
    out = {}
    for k in ("0-4", "5-9", "10-29", ">=30"):
        if k in g["gain"].mean().index:
            out[k] = {"abs_gain": float(g["gain"].mean()[k]), "n": int(g["gain"].count()[k]),
                      "rel_gain": float(g["gain"].mean()[k] / g["base"].mean()[k])}
    return {"unit": "AUC 绝对差与相对增益（CL-DIN@256 − DIN@256，同 seed 均值后逐用户差）",
            "layers": out}


# --------------------------------------------------------------------------- R5
def r5_itemknn_1p99n() -> dict:
    """ItemKNN 在第四章 1+99 协议下的 AUC/NDCG@10（D6 先测，答辩防线）。

    打分：score(u, i) = Σ_{j∈H(u)} sim(i, j)（训练集历史，与第三章同口径）。
    负例来自 rank/data.build_eval_users（seed=42，与其他模型完全同一批候选）。
    """
    from rank.data import build_history, merge_histories, build_eval_users
    import yaml

    cfg = yaml.safe_load((REPO / "configs" / "rank" / "eval.yaml").read_text())
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    hist_train = build_history(train)
    hist_train_val = merge_histories(hist_train, build_history(val))

    S, X = build_itemknn_sim(train)   # 教师只用训练集（红线：只用训练集建图）

    def eval_split(users, hist):
        # 用户历史行 × 近邻矩阵 → 对候选打分
        aucs, ndcg10 = [], []
        batch_users = 512
        for s in range(0, len(users), batch_users):
            chunk = users[s:s + batch_users]
            # (B, N_ITEMS) 每用户历史聚合相似度，按批算避免整表物化
            rows = []
            for u in chunk:
                h = hist.get(u.user)
                if h is None or len(h[0]) == 0:
                    rows.append(np.zeros(N_ITEMS, np.float32))
                    continue
                # hist 物品逐行累加 S 的行
                acc = np.zeros(N_ITEMS, np.float32)
                for it in h[0]:
                    acc += S[int(it)].toarray().ravel()
                rows.append(acc)
            Sc = np.vstack(rows)
            for k, u in enumerate(chunk):
                sc = Sc[k, u.cand_items]
                pos = sc[0]
                neg = sc[1:]
                rank = (neg > pos).sum() + (neg == pos).sum() + 1
                aucs.append(((neg < pos).sum() + 0.5 * (neg == pos).sum()) / len(neg))
                ndcg10.append(1.0 / np.log2(rank + 1) if rank <= 10 else 0.0)
        return {"auc": float(np.mean(aucs)), "ndcg@10": float(np.mean(ndcg10)),
                "n_users": len(users)}

    val_users = build_eval_users(val, hist_train, N_ITEMS, cfg["NEG"],
                                 cfg["NEG_SEED"], cfg["POS_THRESHOLD"], only_positive=True)
    test_users = build_eval_users(test, hist_train_val, N_ITEMS, cfg["NEG"],
                                  cfg["NEG_SEED"], cfg["POS_THRESHOLD"], only_positive=True)
    return {
        "protocol": "1 pos + 99 neg（NEG_SEED=42，与 run_rank 同一批候选）",
        "scoring": "score(u,i) = sum_{j in H_train(u)} cos_sim(i,j)，train-only 图",
        "val": eval_split(val_users, hist_train),
        "test": eval_split(test_users, hist_train_val),
    }


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["r1", "r2", "r3", "r4", "r5"], default=None)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    train = load_train()

    tasks = {
        "r1": ("r1_false_negative.json", lambda: r1_false_negative(train)),
        "r2": ("r2_cooc_alignment.json", lambda: r2_cooc_alignment(train)),
        "r3": ("r3_pop_bucket_auc.json", lambda: r3_pop_bucket_auc(train)),
        "r4": ("r4_activity_gain.json", lambda: r4_activity_gain(train)),
        "r5": ("r5_itemknn_1p99n.json", r5_itemknn_1p99n),
    }
    for key, (fname, fn) in tasks.items():
        if args.only and key != args.only:
            continue
        print(f"[{key}] running ...", flush=True)
        res = fn()
        (OUT / fname).write_text(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"[{key}] -> {OUT / fname}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
