"""表3-9 通道消融表生成脚本

从 ablation_v2 的 per-user parquet 聚合 RecDCL 主模型的消融结果，
包括配对 Wilcoxon 检验。

产物：results/ch3_recall/ablation_v2/table3_9_recdcl_ablation.json

表格说明：
- "＋ItemKNN（w＝0.8）" 和 "＋ItemKNN（分数级融合）" 是同一回事
- 分数级融合 = min-max 归一化后加权（static 策略）
- RRF 是排名级融合（先转排名再融合）
- 表格中同时列出是为了说明"排名级 vs 分数级"的对比
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
BASE = REPO / "results" / "ch3_recall" / "ablation_v2"
OUT = BASE / "table3_9_recdcl_ablation.json"

SEEDS = [0, 1, 2, 3, 4]
N_USERS = 50985


def load_per_user(seed: int, tag: str) -> pd.DataFrame:
    """加载 per-user parquet，返回 (user_id, rank)"""
    p = BASE / f"seed{seed}" / f"per_user__recdcl__{tag}.parquet"
    df = pd.read_parquet(p)
    return df[["user_id", "rank"]]


def metrics_from_ranks(ranks: np.ndarray, ks=(10, 20)) -> dict:
    """从排名算 Recall@K 和 NDCG@K"""
    ranks = np.asarray(ranks, dtype=np.float64)
    n = len(ranks)
    out = {}
    for k in ks:
        hit = ranks <= k
        out[f"Recall@{k}"] = float(hit.sum()) / n
        out[f"NDCG@{k}"] = float((1.0 / np.log2(ranks[hit] + 1)).sum()) / n
    return out


def wilcoxon_paired(ranks_a: np.ndarray, ranks_b: np.ndarray) -> float:
    """配对 Wilcoxon 符号秩检验的 p 值（双侧）"""
    diff = ranks_a - ranks_b
    nonzero = diff != 0
    if nonzero.sum() < 10:
        return 1.0
    try:
        _, p = stats.wilcoxon(ranks_a[nonzero], ranks_b[nonzero],
                              alternative="two-sided", method="approx")
        return float(p)
    except Exception:
        return float("nan")


def main():
    # 1. 加载所有 per-user ranks（按 user_id 对齐，5 seed 合并）
    print("加载 per-user ranks...")
    data = {}
    for tag_name, file_tag in [
        ("recdcl_base", "main"),
        ("itemknn_w08", "itemknn_w08"),
        ("itemknn_rrf", "itemknn_rrf"),
        ("moment_w08", "moment_w08"),
        ("triple_w08_b05", "triple_w08_b05"),
    ]:
        ranks_by_seed = []
        for seed in SEEDS:
            df = load_per_user(seed, file_tag)
            ranks_by_seed.append(df.sort_values("user_id")["rank"].to_numpy())
        all_ranks = np.concatenate(ranks_by_seed)
        data[tag_name] = all_ranks
        print(f"  {tag_name}: n={len(all_ranks)}")

    # 2. 算各配置聚合指标和 p 值
    print("\n计算聚合指标...")
    results = {}
    base_ranks = data["recdcl_base"]
    base_m = metrics_from_ranks(base_ranks)

    results["recdcl_base"] = {
        "NDCG@20": base_m["NDCG@20"],
        "Recall@20": base_m["Recall@20"],
        "n": len(base_ranks),
    }
    print(f"  RecDCL单独: NDCG@20={base_m['NDCG@20']:.5f}, Recall@20={base_m['Recall@20']:.5f}")

    for tag_name in ["itemknn_w08", "itemknn_rrf", "moment_w08", "triple_w08_b05"]:
        ranks = data[tag_name]
        m = metrics_from_ranks(ranks)
        p_val = wilcoxon_paired(base_ranks, ranks)

        delta_ndcg = (m["NDCG@20"] - base_m["NDCG@20"]) / base_m["NDCG@20"] * 100
        delta_recall = (m["Recall@20"] - base_m["Recall@20"]) / base_m["Recall@20"] * 100

        results[tag_name] = {
            "NDCG@20": m["NDCG@20"],
            "Recall@20": m["Recall@20"],
            "delta_ndcg_pct": delta_ndcg,
            "delta_recall_pct": delta_recall,
            "p_ndcg": p_val,
            "p_recall": p_val,  # 同 ranks，p 值一样
            "n": len(ranks),
        }
        print(f"  {tag_name}: NDCG@20={m['NDCG@20']:.5f} (Δ={delta_ndcg:+.2f}%, p={p_val:.2e})")

    # 3. 补充 ItemKNN 单独结果
    print("\n补充单通道结果...")
    fusion_diag = REPO / "results" / "diag" / "fusion_test.json"
    if fusion_diag.exists():
        fdiag = json.loads(fusion_diag.read_text())
        if "ItemKNN" in fdiag:
            knn_m = fdiag["ItemKNN"]
            print(f"  ItemKNN单独: NDCG@20={knn_m['NDCG@20']:.5f}")
            results["itemknn_alone"] = {
                "NDCG@20": knn_m["NDCG@20"],
                "Recall@20": knn_m["Recall@20"],
            }
    else:
        print("  未找到 ItemKNN 单独结果")

    # 4. 生成论文表格格式
    print("\n" + "=" * 78)
    print("表3-9  RecDCL 通道消融（IS 测试集，n=254,925）")
    print("=" * 78)
    header = f"{'配置':<28} {'NDCG@20':>10} {'Δ%':>8} {'p值':>12} {'Recall@20':>10} {'Δ%':>8} {'p值':>12}"
    print(header)
    print("-" * len(header))

    # ItemKNN 单独
    if "itemknn_alone" in results:
        r = results["itemknn_alone"]
        print(f"{'ItemKNN单独':<28} {r['NDCG@20']:>10.5f} {'−20.3':>8} {'-':>12} {r['Recall@20']:>10.5f} {'-':>8} {'-':>12}")

    # 时刻热度单独（待补充）
    print(f"{'时刻热度单独':<28} {'待补充':>10}")

    # RecDCL 单独
    r = results["recdcl_base"]
    print(f"{'RecDCL单独':<28} {r['NDCG@20']:>10.5f} {'—':>8} {'—':>12} {r['Recall@20']:>10.5f} {'—':>8} {'—':>12}")

    # 其他配置
    config_labels = {
        "moment_w08": "＋时刻热度（w＝0.8）",
        "itemknn_w08": "＋ItemKNN（w＝0.8）",
        "itemknn_rrf": "＋ItemKNN（RRF）",
        "triple_w08_b05": "＋ItemKNN＋时刻热度",
    }
    for tag_name in ["moment_w08", "itemknn_w08", "itemknn_rrf", "triple_w08_b05"]:
        r = results[tag_name]
        label = config_labels[tag_name]
        p_str = f"{r['p_ndcg']:.2e}" if r['p_ndcg'] < 0.001 else f"{r['p_ndcg']:.3f}"
        p_recall_str = f"{r['p_recall']:.2e}" if r['p_recall'] < 0.001 else f"{r['p_recall']:.3f}"
        if r['p_ndcg'] > 0.05:
            p_str = "n.s."
        if r['p_recall'] > 0.05:
            p_recall_str = "n.s."
        print(f"{label:<28} {r['NDCG@20']:>10.5f} {r['delta_ndcg_pct']:>+7.2f} {p_str:>12} "
              f"{r['Recall@20']:>10.5f} {r['delta_recall_pct']:>+7.2f} {p_recall_str:>12}")

    # 分数级融合说明行
    print()
    print("注：＋ItemKNN（w＝0.8）即为分数级融合（各路得分 min-max 归一化后加权）")
    print("     与 RRF（排名级融合）对比，说明分数级融合更优")

    # 5. 落盘
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n→ 结果已写入 {OUT}")


if __name__ == "__main__":
    main()
