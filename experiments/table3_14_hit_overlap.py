"""表3-14  RecDCL 与 ItemKNN 的命中重叠（IS 测试集，Recall@20）

统计四种命中情形与 Oracle 上界，并给出"仅 ItemKNN 命中"用户的活跃度分布。

为什么不需要跑 GPU：
    RecDCL 与 HMRC(RRF) 的逐用户 rank 已由 ablation_channel_selection.py
    落盘（per_user__recdcl__main / _itemknn_rrf.parquet，5 seed 齐全）。
    只差 ItemKNN 单独这一路——它只用训练集建图、与 seed 无关，
    是纯 CPU 稀疏矩阵乘（全量 50,985 用户约 20s）。

口径：
    - 测试集评估，屏蔽 train∩val（与 ablation_v2 一致）
    - ItemKNN 单独 = aux_scores("itemknn")，与其它通道同一实现
    - 命中 = rank ≤ 20（每个用户恰好 1 个测试目标，无重复计入）
    - 5 seed 分别统计 RecDCL 侧命中，取均值±标准差；
      ItemKNN 与 seed 无关，各 seed 下数值相同
    - Oracle 上界 = (RecDCL 命中) ∪ (ItemKNN 命中)
    - HMRC(RRF) = 已落盘的 k=60 RRF 融合

活跃度分层：按**训练集**每用户交互数分 [0,4] / [5,9] / [10,29] / [30,∞)，
与消融脚本 docstring 的分层口径一致；只用训练集，不窥探测试集。

产物：
    results/ch3_recall/ablation_v2/table3_14_hit_overlap.json

用法：
    python experiments/table3_14_hit_overlap.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

import ablation_channel_selection as ab  # noqa: E402

OUT_DIR = REPO / "results" / "ch3_recall" / "ablation_v2"
SEEDS = [0, 1, 2, 3, 4]
K = 20
BINS = [(0, 4), (5, 9), (10, 29), (30, 10**9)]
BIN_LABELS = ["0-4", "5-9", "10-29", "≥30"]


def itemknn_alone_ranks(train, val, test) -> pd.DataFrame:
    """ItemKNN 单独通道的逐用户 rank（纯 CPU，与 seed 无关）。"""
    knn = {"itemknn": ab.build_itemknn(train)}
    shield = ab.build_shield([train, val])      # 测试集屏蔽 train∩val
    targets = ab.targets_by_user(test)

    us, its, rks = [], [], []
    for lo in range(0, ab.N_USERS, 4096):
        pu = np.arange(lo, min(lo + 4096, ab.N_USERS), dtype=np.int64)
        sc = ab.aux_scores("itemknn", knn, pu)
        msk = ab.shield_mask_for(shield, pu)
        _u, _i, _rk = ab.ranks_block(sc, pu, msk, targets)
        us.append(_u); its.append(_i); rks.append(_rk)
        del sc, msk
    return pd.DataFrame({
        "user_id": np.concatenate(us),
        "test_item": np.concatenate(its),
        "rank": np.concatenate(rks).astype(float),
    })


def hit_counts(recdcl_ranks: np.ndarray, knn_ranks: np.ndarray) -> dict:
    """给定两路的逐用户 rank（已按 user_id 对齐），返回命中四格与 Oracle。"""
    r_hit = recdcl_ranks <= K
    k_hit = knn_ranks <= K
    n = len(r_hit)
    return {
        "only_recdcl": int((r_hit & ~k_hit).sum()),
        "only_itemknn": int((~r_hit & k_hit).sum()),
        "both": int((r_hit & k_hit).sum()),
        "neither": int((~r_hit & ~k_hit).sum()),
        "oracle_union": int((r_hit | k_hit).sum()),
        "n": n,
    }


def activity_bins(train) -> np.ndarray:
    """按训练集交互数给每个用户一个分层标签（0..3）。"""
    cnt = train.groupby("user_idx").size().reindex(
        range(ab.N_USERS), fill_value=0).to_numpy()
    labels = np.digitize(cnt, [b[1] + 1 for b in BINS[:-1]])
    return labels


def main() -> None:
    t0 = time.time()
    train, val, test = ab.load_splits()
    print(f"加载切分 {time.time()-t0:.1f}s", flush=True)

    print("计算 ItemKNN 单独通道…", flush=True)
    knn_df = itemknn_alone_ranks(train, val, test)
    print(f"  完成 {time.time()-t0:.1f}s，n={len(knn_df)}", flush=True)

    knn_ref = knn_df.sort_values("user_id")
    knn_rank = knn_ref["rank"].to_numpy()
    users = knn_ref["user_id"].to_numpy()
    bins = activity_bins(train)

    knn_metrics = ab.metrics_from_ranks(knn_rank)
    print(f"  ItemKNN 单独: NDCG@20={knn_metrics['NDCG@20']:.6f} "
          f"Recall@20={knn_metrics['Recall@20']:.6f}", flush=True)

    per_seed = []
    for seed in SEEDS:
        p = OUT_DIR / f"seed{seed}" / "per_user__recdcl__main.parquet"
        d = pd.read_parquet(p)[["user_id", "rank"]].sort_values("user_id")
        assert np.array_equal(d["user_id"].to_numpy(), users), f"seed{seed} 用户未对齐"
        rec_rank = d["rank"].to_numpy()

        rrf_p = OUT_DIR / f"seed{seed}" / "per_user__recdcl__itemknn_rrf.parquet"
        rrf_d = pd.read_parquet(rrf_p)[["user_id", "rank"]].sort_values("user_id")
        assert np.array_equal(rrf_d["user_id"].to_numpy(), users), f"seed{seed} RRF 用户未对齐"
        rrf_rank = rrf_d["rank"].to_numpy()

        c = hit_counts(rec_rank, knn_rank)
        c["rrf_hit"] = int((rrf_rank <= K).sum())
        c["recdcl_hit"] = int((rec_rank <= K).sum())
        c["knn_hit"] = int((knn_rank <= K).sum())
        c["seed"] = seed

        # 仅 ItemKNN 命中的用户在四个活跃度层次上的分布
        only_k = (~(rec_rank <= K)) & (knn_rank <= K)
        c["only_itemknn_by_activity"] = {
            BIN_LABELS[b]: int((only_k & (bins == b)).sum()) for b in range(len(BINS))
        }
        c["activity_user_counts"] = {
            BIN_LABELS[b]: int((bins == b).sum()) for b in range(len(BINS))
        }
        per_seed.append(c)
        print(f"  seed{seed}: only_rec={c['only_recdcl']} only_knn={c['only_itemknn']} "
              f"both={c['both']} neither={c['neither']} "
              f"oracle={c['oracle_union']} rrf={c['rrf_hit']}", flush=True)

    # ---- 聚合 ----
    def agg(key):
        v = np.array([c[key] for c in per_seed], dtype=float)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)),
                "per_seed": [int(x) for x in v]}

    n = per_seed[0]["n"]
    summary = {key: agg(key) for key in
               ["only_recdcl", "only_itemknn", "both", "neither",
                "oracle_union", "rrf_hit"]}
    for key in summary:
        summary[key]["pct_of_users"] = summary[key]["mean"] / n * 100
    summary["itemknn_hit"] = {
        "value": per_seed[0]["knn_hit"], "pct_of_users": per_seed[0]["knn_hit"] / n * 100}

    act_dist = {BIN_LABELS[b]: {
        "mean": float(np.mean([c["only_itemknn_by_activity"][BIN_LABELS[b]] for c in per_seed])),
        "std": float(np.std([c["only_itemknn_by_activity"][BIN_LABELS[b]] for c in per_seed], ddof=1)),
        "users_in_bin": per_seed[0]["activity_user_counts"][BIN_LABELS[b]],
        "pct_of_bin": float(np.mean(
            [c["only_itemknn_by_activity"][BIN_LABELS[b]]
             / max(c["activity_user_counts"][BIN_LABELS[b]], 1) for c in per_seed]) * 100),
    } for b in range(len(BINS))}

    out = {
        "meta": {
            "dataset": "IS", "split": "test", "k": K,
            "seeds": SEEDS, "n_users": n,
            "shield": "train∩val",
            "activity_bins": "按训练集交互数：0-4 / 5-9 / 10-29 / ≥30",
            "itemknn_seed_note": "ItemKNN 只用训练集建图，与 seed 无关",
        },
        "summary": summary,
        "only_itemknn_activity": act_dist,
        "per_seed": per_seed,
        "itemknn_alone_metrics": knn_metrics,
    }
    p = OUT_DIR / "table3_14_hit_overlap.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # ---- 打印论文表格 ----
    print("\n" + "=" * 70)
    print("表3-14  RecDCL与ItemKNN的命中重叠（IS测试集，Recall@20）")
    print("=" * 70)
    print(f"{'命中情况':<26}{'用户数':>14}{'占比':>10}")
    print("-" * 50)
    rows = [("仅RecDCL命中", "only_recdcl"), ("仅ItemKNN命中", "only_itemknn"),
            ("两者均命中", "both"), ("两者均未命中", "neither"),
            ("至少一路命中（Oracle上界）", "oracle_union"),
            ("HMRC（RRF）命中", "rrf_hit")]
    for label, key in rows:
        s = summary[key]
        print(f"{label:<26}{s['mean']:>9.0f}±{s['std']:<4.0f}{s['pct_of_users']:>9.2f}%")
    print(f"{'（分母：用户数）':<26}{n:>14}")
    print("\n仅 ItemKNN 命中的用户，按训练集活跃度分布：")
    print(f"{'交互数':<10}{'人数':>12}{'占该层':>10}")
    for b in BIN_LABELS:
        a = act_dist[b]
        print(f"{b:<10}{a['mean']:>7.1f}±{a['std']:<4.1f}{a['pct_of_bin']:>9.2f}%"
              f"   (该层共 {a['users_in_bin']} 人)")
    print(f"\n→ 结果已写入 {p}")
    print(f"总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()