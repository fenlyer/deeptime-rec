"""复核信号 2：时刻对齐热度 W=12 Recall@100 +16.7%（原：验证集、单种子、纯热度排序）

原信号的问题
------------
1. 只在验证集上测过，测试集未读取
2. 基线是"全局热度"，不是任何可比的模型
3. 并列用全局热度打破，不是 eval/ 的悲观并列
4. 只测了 W=12 一个窗口（在验证集上选出来的 W）

本脚本补三件事
--------------
a. 测试集也测（屏蔽 train ∪ val，与 canonical 一致）
b. 两种并列规则都报（悲观 / 全局热度）
c. W=3/6/12/24/48 全扫，看 W=12 是不是"验证集挑出来的运气"；
   并在测试集上独立检查 W=12 是否仍是最优

输出
----
results/ch3_recall/fusion_review/v4/static_popularity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from eval.metrics import ndcg_at_k, recall_at_k  # noqa: E402

D = REPO / "data" / "processed" / "IS"
OUT = REPO / "results" / "ch3_recall" / "fusion_review" / "v4"
N_USERS, N_ITEMS = 50985, 25848
WS = [None, 3, 6, 12, 24, 48]


def load(split, cols=("user_idx", "item_idx", "timestamp")):
    return pd.read_parquet(D / f"{split}.parquet", columns=list(cols))


def shield_from(dfs):
    pairs = pd.concat([d[["user_idx", "item_idx"]] for d in dfs], ignore_index=True)
    out = {}
    for u, g in pairs.groupby("user_idx", sort=False):
        out[int(u)] = np.unique(g["item_idx"].to_numpy(dtype=np.int64))
    return out


def target_by_user(df):
    out = {}
    for u, i in zip(df["user_idx"].astype(int), df["item_idx"].astype(int)):
        out.setdefault(int(u), []).append(int(i))
    return out


def build(train):
    ts = pd.to_datetime(train["timestamp"].to_numpy().astype(np.int64), unit="s")
    m = (ts.year.astype(int) * 12 + ts.month.astype(int) - 1).to_numpy()
    m0 = int(m.min())
    n_months = int(m.max()) - m0 + 1
    C = np.zeros((n_months + 1, N_ITEMS), dtype=np.float32)
    np.add.at(C, (m - m0 + 1, train["item_idx"].to_numpy().astype(np.int64)), 1.0)
    np.cumsum(C, axis=0, out=C)
    tau = train.groupby("user_idx")["timestamp"].max().reindex(range(N_USERS)).to_numpy()
    tp = pd.to_datetime(tau.astype(np.int64), unit="s")
    tau_k = np.clip(tp.year.astype(int) * 12 + tp.month.astype(int) - 1 - m0, 0, n_months)
    g = np.empty(N_ITEMS, dtype=np.int64)
    g[np.argsort(-C[-1], kind="stable")] = np.arange(N_ITEMS)
    return C, tau_k.astype(np.int64), g


def heat(u, W, C, tau_k, global_heat):
    if W is None:
        v = global_heat.copy()
    else:
        hi, lo = int(tau_k[u]), max(0, int(tau_k[u]) - W)
        v = C[hi] - C[lo]
    v = np.log1p(v).astype(np.float32)
    mx = v.max()
    return v / mx if mx > 0 else v


def ranks_for(W, shield, targets, C, tau_k, global_heat, g_rank):
    out, out_pop = [], []
    for u in range(N_USERS):
        s = heat(u, W, C, tau_k, global_heat)
        sh = shield.get(u)
        if sh is not None and len(sh):
            s = s.copy()
            s[sh] = -np.inf
        valid = np.isfinite(s)
        cand = s[valid]
        n_cand = int(valid.sum())
        for t in targets.get(u, []):
            if not valid[t]:
                out.append((u, t, float(n_cand) + 1.0))
                out_pop.append((u, t, float(n_cand) + 1.0))
                continue
            st = s[t]
            better = int((cand > st).sum())
            out.append((u, t, float(1 + better + int((cand == st).sum()) - 1)))
            eq_idx = np.nonzero(valid)[0][cand == st]
            keep = eq_idx[eq_idx != t]
            bp = better + (int((g_rank[keep] < g_rank[t]).sum()) if keep.size else 0)
            out_pop.append((u, t, float(1 + bp)))
    return out, out_pop


def metrics(rows, ks=(10, 20, 100)):
    r = {str(u): float(rk) for u, _t, rk in rows}
    m = {}
    for k in ks:
        m[f"Recall@{k}"] = recall_at_k(r, k)
        m[f"NDCG@{k}"] = ndcg_at_k(r, k)
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = load("train"), load("val"), load("test")
    sh_val = shield_from([train])
    sh_test = shield_from([train, val])
    val_t = target_by_user(val)
    test_t = target_by_user(test)

    C, tau_k, g_rank = build(train)
    global_heat = C[-1]

    res = {"val": {}, "test": {}}
    for split, sh, tg in [("val", sh_val, val_t), ("test", sh_test, test_t)]:
        for W in WS:
            rg, rp = ranks_for(W, sh, tg, C, tau_k, global_heat, g_rank)
            tag = "global" if W is None else f"W{W}"
            res[split][tag] = {
                "pessimistic": metrics(rg),
                "pop_tie": metrics(rp),
            }
            print(f"[{split}] {tag:7s} pess R@100={metrics(rg)['Recall@100']:.5f} "
                  f"N@20={metrics(rg)['NDCG@20']:.5f} | "
                  f"pop R@100={metrics(rp)['Recall@100']:.5f} "
                  f"N@20={metrics(rp)['NDCG@20']:.5f}", flush=True)

    # ---- 相对提升 ----
    def rel(metric, tie, split, base, cur):
        b = res[split][base][tie][metric]
        c = res[split][cur][tie][metric]
        return (c - b) / b * 100 if b else float("nan")

    print("\n--- W=12 vs 全局热度 ---")
    for split in ["val", "test"]:
        for tie in ["pessimistic", "pop_tie"]:
            for metric in ["Recall@20", "Recall@100", "NDCG@20"]:
                print(f"  [{split}/{tie:11s}] {metric:11s} "
                      f"全局={res[split]['global'][tie][metric]:.5f} "
                      f"W12={res[split]['W12'][tie][metric]:.5f} "
                      f"Δ={rel(metric, tie, split, 'global', 'W12'):+.2f}%")

    print("\n--- 各 W 在测试集上的最优（检查 W=12 是否过拟合验证集）---")
    for tie in ["pessimistic", "pop_tie"]:
        for metric in ["Recall@20", "Recall@100"]:
            best_val = max(WS, key=lambda w: res["val"]["global" if w is None else f"W{w}"][tie][metric])
            best_test = max(WS, key=lambda w: res["test"]["global" if w is None else f"W{w}"][tie][metric])
            print(f"  [{tie:11s}] {metric:11s} 验证集最优={best_val}  测试集最优={best_test}")

    (OUT / "static_popularity.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\n-> {OUT / 'static_popularity.json'}")


if __name__ == "__main__":
    main()