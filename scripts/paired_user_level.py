"""表 3-9 用户级配对检验重算（修正伪重复口径）。

问题
----
原口径把 5 seed × 50,985 用户 = 254,925 个样本当作相互独立，
同一用户的 5 次观测高度相关（伪重复），p 值被系统性压低。

本脚本口径（与论文 3.2 节一致）
----------------------------
1. 逐 seed 算每用户的 NDCG@20 / Recall@20 → 对 5 个 seed 取用户级均值
   → n = 50,985 个配对样本（每个用户 1 对）
2. Wilcoxon 符号秩检验（主检验）
3. 按用户重采样的 bootstrap 给出差值均值的 95% 置信区间（2000 次）
4. seed 级配对 t 检验（n = 5）作为补充

输入
----
results/ch3_recall/ablation_v2/seed{0-4}/per_user__recdcl__*.parquet
    __main            RecDCL 单独
    __itemknn_w08     + ItemKNN (w=0.8)
    __itemknn_rrf     + ItemKNN (RRF)
    __moment_w08      + 时刻热度 (w=0.8)
    __triple_w08_b05  + ItemKNN + 时刻热度

ItemKNN / 时刻热度「单独」两个通道不依赖模型 checkpoint，
本脚本按 experiments/ablation_channel_selection.py 的同一逻辑本地重算。

输出
----
results/ch3_recall/ablation_v2/paired_user_level.json

用法
----
    /opt/anaconda3/envs/recbole_env/bin/python3 scripts/paired_user_level.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import wilcoxon, ttest_rel

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "processed" / "IS"
ABL = REPO / "results" / "ch3_recall" / "ablation_v2"
OUT = ABL / "paired_user_level.json"

N_USERS, N_ITEMS = 50985, 25848
SEEDS = range(5)
N_BOOT = 2000

# 空交互表：传给 itemknn_ranks 的 val 参数即退化为「仅用训练集构建」的消融口径
EMPTY = pd.DataFrame({"user_idx": [], "item_idx": []})


# ------------------------------------------------------------------ 指标
def per_user_ndcg(ranks: np.ndarray, k: int = 20) -> np.ndarray:
    """逐用户 NDCG@K（每用户 1 个测试物品）。"""
    r = np.asarray(ranks, dtype=np.float64)
    return np.where(r <= k, 1.0 / np.log2(r + 1.0), 0.0)


def per_user_recall(ranks: np.ndarray, k: int = 20) -> np.ndarray:
    return (np.asarray(ranks, dtype=np.float64) <= k).astype(np.float64)


# ------------------------------------------------------------------ 读 per-user
def load_config_ranks(tag: str) -> np.ndarray:
    """返回 shape (n_users, n_seeds) 的 rank 矩阵，按 user_id 对齐。"""
    cols = []
    for seed in SEEDS:
        f = ABL / f"seed{seed}" / f"per_user__recdcl__{tag}.parquet"
        df = pd.read_parquet(f, columns=["user_id", "rank"])
        s = df.set_index("user_id")["rank"].reindex(range(N_USERS))
        if s.isna().any():
            raise RuntimeError(f"{f}: 缺 {int(s.isna().sum())} 个用户")
        cols.append(s.to_numpy(dtype=np.float64))
    return np.column_stack(cols)


# ------------------------------------------------------------------ 辅助通道单独
def build_shield(train: pd.DataFrame, val: pd.DataFrame) -> list[np.ndarray]:
    shield = {}
    for u, i in zip(np.concatenate([train.user_idx.values, val.user_idx.values]),
                    np.concatenate([train.item_idx.values, val.item_idx.values])):
        shield.setdefault(int(u), set()).add(int(i))
    return shield


def ranks_from_scores(score_fn, test_item: np.ndarray, shield, pop_rank_inv) -> np.ndarray:
    ranks = np.empty(N_USERS, dtype=np.float64)
    for lo in range(0, N_USERS, 4096):
        hi = min(lo + 4096, N_USERS)
        s = score_fn(lo, hi).copy()
        for r in range(lo, hi):
            sh = list(shield.get(r, ()))
            if sh:
                s[r - lo, np.asarray(sh, dtype=np.int64)] = -np.inf
        valid = np.isfinite(s)
        n_cand = valid.sum(axis=1)
        tgt = test_item[lo:hi]
        st = s[np.arange(hi - lo), tgt].reshape(-1, 1)
        tv = valid[np.arange(hi - lo), tgt]
        better = (s > st).sum(axis=1) + (s == st).sum(axis=1) - 1
        rk = np.where(tv, 1.0 + better, n_cand + 1.0)
        ranks[lo:hi] = rk
    return ranks


def itemknn_ranks(train, val, test_item, shield, pop_rank_inv) -> np.ndarray:
    """ItemKNN 单通道逐用户排名，并列一律按悲观处理。

    val 传空表即退化为「仅用训练集构建」的消融口径（表 3-9 用的是这一种）；
    传真实 val 则为 Rfull = train + val 的 anchors 口径（表 3-7 / 表 3-13 用的是这一种）。
    两者的差别只在相似度矩阵用哪部分数据构建，排名规则相同，故数值不可互换。
    """
    # 用户-物品矩阵一律 float32，与 ablation_channel_selection.build_itemknn 一致。
    # 打分若走 float64，与 float32 的累加顺序差异会改变近并列的名次；本通道的
    # 并列一律按悲观处理，名次一翻就直接反映到指标上（实测约 6/50,985 名用户）。
    R = sp.csr_matrix((np.ones(len(train), dtype=np.float32),
                       (train.user_idx.values, train.item_idx.values)),
                      shape=(N_USERS, N_ITEMS))
    if len(val):
        Rv = sp.csr_matrix((np.ones(len(val), dtype=np.float32),
                            (val.user_idx.values, val.item_idx.values)),
                           shape=(N_USERS, N_ITEMS))
        Rfull = (R + Rv).tocsr()
    else:
        Rfull = R.tocsr()
    X = Rfull.T.tocsr()
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    norm[norm == 0] = 1.0
    Xn = sp.diags(1.0 / norm) @ X
    S = (Xn @ Xn.T).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()

    def score_fn(lo, hi):
        return np.asarray((Rfull[lo:hi] @ S).todense(), dtype=np.float32)

    return ranks_from_scores(score_fn, test_item, shield, pop_rank_inv)


def moment_ranks(train, test_item, shield, pop_rank_inv) -> np.ndarray:
    """与 experiments/ablation_channel_selection.py::build_moment/aux_scores 同逻辑。

    W = 12 个月；分数 = log1p(近 12 个月类目-月累计计数)，逐用户内 max 归一化。
    """
    ts = pd.to_datetime(train["timestamp"].to_numpy().astype(np.int64), unit="s")
    m = (ts.year.astype(int) * 12 + ts.month.astype(int) - 1).to_numpy()
    m0 = int(m.min())
    n_months = int(m.max()) - m0 + 1
    C = np.zeros((n_months + 1, N_ITEMS), dtype=np.float32)
    np.add.at(C, (m - m0 + 1, train.item_idx.to_numpy().astype(np.int64)), 1.0)
    np.cumsum(C, axis=0, out=C)

    tau = train.groupby("user_idx")["timestamp"].max().reindex(range(N_USERS))
    tp = pd.to_datetime(tau.to_numpy().astype(np.int64), unit="s")
    tau_k = np.clip(tp.year.astype(int) * 12 + tp.month.astype(int) - 1 - m0,
                    0, n_months).astype(np.int64)

    W = 12

    def score_fn(lo, hi):
        taus = tau_k[lo:hi]
        out = np.zeros((hi - lo, N_ITEMS), dtype=np.float32)
        for hi_m in np.unique(taus):
            lo_m = max(0, int(hi_m) - W)
            v = np.log1p(C[int(hi_m)] - C[lo_m]).astype(np.float32)
            mx = v.max()
            if mx > 0:
                v = v / mx
            out[taus == hi_m] = v
        return out

    return ranks_from_scores(score_fn, test_item, shield, pop_rank_inv)


# ------------------------------------------------------------------ 检验
def paired_test(a: np.ndarray, b: np.ndarray, seed_a=None, seed_b=None) -> dict:
    """a, b 为逐用户值。返回用户级配对 t 检验 / bootstrap CI / Wilcoxon / seed 级 t。

    主检验是 **用户级配对 t 检验**（3.2 节：以配对 t 检验检验两种方法的均值差异）。
    Wilcoxon 只作分布形态的补充：NDCG@20 在本数据上极稀疏（逾 9 成用户两种配置
    同为 0），差值中位数为 0，Wilcoxon 检验的正是该中位数，因此对「均值是否提升」
    几乎没有判别力——RRF 行即为例：均值 +10.79%、t 检验 p＝4.1e-12，
    而 Wilcoxon p＝0.47。两者结论相反不是矛盾，是它们检验的对象不同。
    """
    d = a - b
    n = len(d)
    nz = int((np.abs(d) > 1e-12).sum())

    if nz == 0:
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)

    tt = ttest_rel(a, b)

    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot = d[idx].mean(axis=1)
    ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))

    out = {
        "n_users": n,
        "n_nonzero_diff": nz,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(d.mean()),
        "delta_pct": float(d.mean() / b.mean() * 100),
        # 主检验：用户级配对 t（每用户 1 对样本，n＝50,985）
        "p_ttest_user": float(tt.pvalue),
        "t_stat_user": float(tt.statistic),
        # 分布形态：提升/下降/不变的用户数
        "n_users_up": int((d > 0).sum()),
        "n_users_down": int((d < 0).sum()),
        "n_users_equal": int((d == 0).sum()),
        "p_wilcoxon": p,
        "ci95_mean_diff": ci,
        # 同一区间的两个端点另存为标量：scripts/make_tables.py 只采集标量，
        # 列表（ci95_mean_diff / seeds / per_seed_*）不会进 numbers.json，
        # 而论文要引用 CI，故必须有标量形式。
        "ci95_mean_diff_lo": ci[0],
        "ci95_mean_diff_hi": ci[1],
    }

    if seed_a is not None and seed_b is not None:
        # seed 级配对 t 检验（n = 5）
        sa = np.array([v.mean() for v in seed_a.T])
        sb = np.array([v.mean() for v in seed_b.T])
        t = ttest_rel(sa, sb)
        out["p_seed_ttest"] = float(t.pvalue)
        out["n_seeds"] = len(sa)
        out["per_seed_a"] = sa.tolist()
        out["per_seed_b"] = sb.tolist()
    return out


def main() -> None:
    print("加载切分…", flush=True)
    train = pd.read_parquet(DATA / "train.parquet",
                            columns=["user_idx", "item_idx", "timestamp"])
    val = pd.read_parquet(DATA / "val.parquet", columns=["user_idx", "item_idx"])
    test = pd.read_parquet(DATA / "test.parquet", columns=["user_idx", "item_idx"])

    test_item = (test.drop_duplicates("user_idx")
                 .set_index("user_idx")["item_idx"].astype(int)
                 .reindex(range(N_USERS)).to_numpy(dtype=np.int64))
    shield = build_shield(train, val)

    Rfull = (sp.csr_matrix((np.ones(len(train)), (train.user_idx.values, train.item_idx.values)),
                           shape=(N_USERS, N_ITEMS))
             + sp.csr_matrix((np.ones(len(val)), (val.user_idx.values, val.item_idx.values)),
                             shape=(N_USERS, N_ITEMS)))
    pop = np.asarray(Rfull.sum(0)).ravel()
    pop_rank_inv = np.empty(N_ITEMS, dtype=np.int64)
    pop_rank_inv[np.argsort(-pop, kind="stable")] = np.arange(N_ITEMS)

    print("读取 RecDCL 各配置 per-user rank…", flush=True)
    tags = {
        "recdcl": "main",
        "itemknn_w08": "itemknn_w08",
        "itemknn_rrf": "itemknn_rrf",
        "moment_w08": "moment_w08",
        "triple": "triple_w08_b05",
    }
    rank_mat = {name: load_config_ranks(t) for name, t in tags.items()}

    # 用户级均值
    ndcg = {k: per_user_ndcg(v).mean(axis=1) for k, v in rank_mat.items()}
    recall = {k: per_user_recall(v).mean(axis=1) for k, v in rank_mat.items()}
    ndcg_seed = {k: per_user_ndcg(v) for k, v in rank_mat.items()}
    recall_seed = {k: per_user_recall(v) for k, v in rank_mat.items()}

    print("本地计算辅助通道单独（ItemKNN / 时刻热度）…", flush=True)
    # 两种 ItemKNN 口径都算，避免与表 3-7 / 表 3-13 的数值混淆：
    #   itemknn        train+val 构建 —— anchors 口径，对应表 3-7、表 3-13
    #   itemknn_alone  仅 train 构建  —— 消融口径，对应表 3-9
    rk_knn = itemknn_ranks(train, val, test_item, shield, pop_rank_inv)
    rk_knn_tr = itemknn_ranks(train, EMPTY, test_item, shield, pop_rank_inv)
    rk_mom = moment_ranks(train, test_item, shield, pop_rank_inv)
    ndcg["itemknn"] = per_user_ndcg(rk_knn)
    recall["itemknn"] = per_user_recall(rk_knn)
    ndcg["itemknn_alone"] = per_user_ndcg(rk_knn_tr)
    recall["itemknn_alone"] = per_user_recall(rk_knn_tr)
    ndcg["moment"] = per_user_ndcg(rk_mom)
    recall["moment"] = per_user_recall(rk_mom)

    base = "recdcl"
    results = {}
    for name in ["itemknn_alone", "itemknn", "moment", "moment_w08",
                 "itemknn_w08", "itemknn_rrf", "triple"]:
        print(f"检验 {name} vs RecDCL…", flush=True)
        results[name] = {
            "NDCG@20": paired_test(
                ndcg[name], ndcg[base],
                ndcg_seed[name] if name in ndcg_seed else None,
                ndcg_seed[base],
            ),
            "Recall@20": paired_test(
                recall[name], recall[base],
                recall_seed[name] if name in recall_seed else None,
                recall_seed[base],
            ),
        }

    payload = {
        "protocol": {
            "unit": "user",
            "n_users": N_USERS,
            "aggregation": "每用户在 5 个 seed 上取指标均值 → 1 对样本",
            "test": "用户级配对 t 检验（主检验，对应 3.2 节「检验两种方法的均值差异」）",
            "ci": f"按用户重采样 bootstrap {N_BOOT} 次，差值均值的 95% 分位区间",
            "supplement": ("Wilcoxon 符号秩（分布形态，非均值判别力，见 paired_test 文档）；"
                           "seed 级配对 t 检验（n=5）"),
            "rejected": ("5 seed × 50,985 = 254,925 视为独立样本的 Wilcoxon 口径"
                         "（同一用户 5 次观测重复计数，伪重复）——3.2 节已声明不采用"),
        },
        "baseline": "recdcl 单独（ablation_v2 管线）",
        "results": results,
        "notes": {
            "itemknn": ("Rfull = train+val 构建（与 run_anchors.py 同口径），"
                        "对应表 3-7、表 3-13；确定性，无 seed 维度"),
            "itemknn_alone": ("仅 train 构建（与 ablation_channel_selection.py 同口径），"
                              "对应表 3-9 的 ItemKNN单独 行"),
            "moment": "train 构建（与 ablation_channel_selection.py 同口径），确定性",
            "score_level_fusion": "需要模型 checkpoint，本地不可复算",
            "tie_break": "本脚本一律悲观并列；run_anchors.py 对 ItemKNN 另用流行度定序，故三值互不相等",
        },
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\n-> {OUT}")

    # 控制台摘要
    for metric in ("NDCG@20", "Recall@20"):
        print(f"\n=== {metric} ===")
        print(f"{'配置':<16}{'均值':>9}{'Δ%':>8}{'t(用户级)':>11}{'p(用户级)':>12}"
              f"{'p(Wilcoxon)':>13}{'升/降/平':>18}  95% CI")
        for name, r in results.items():
            n = r[metric]
            print(f"{name:<16}{n['mean_a']:>9.5f}{n['delta_pct']:>+8.2f}%"
                  f"{n['t_stat_user']:>11.3f}{n['p_ttest_user']:>12.2e}"
                  f"{n['p_wilcoxon']:>13.2e}"
                  f"{str(n['n_users_up'])+'/'+str(n['n_users_down'])+'/'+str(n['n_users_equal']):>18}"
                  f"  [{n['ci95_mean_diff'][0]:+.5f}, {n['ci95_mean_diff'][1]:+.5f}]")


if __name__ == "__main__":
    main()
