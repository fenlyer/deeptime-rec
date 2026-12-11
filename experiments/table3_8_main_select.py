"""表3-8 融合主模型选择（验证集）——从已落盘的验证集汇总生成论文用数字。

为什么需要这个脚本
------------------
表3-8 的数字此前不来自任何结果文件：`thesis/generated/numbers.json` 里引用
`ablation_v2_val` 的键数为 0，因为 `scripts/make_tables.py` 只采集 `*.json`，
而 `results/ch3_recall/ablation_v2_val/` 下只有 `summary.csv` 与逐用户 parquet。
本脚本补上这一环，使表3-8 满足 CLAUDE.md 红线 2。

口径
----
- **不重算任何指标**。指标已由 `ablation_channel_selection.py` 在跑 600 组配置时
  算好并写入 `ablation_v2_val/summary.csv`；本脚本只做「跨 seed 求均值」与
  「按验证集挑最优策略」两件事，与 `table3_9_ablation.py` 的做法一致。
- 选择只使用验证集，符合 3.3.4 节约束（3）。测试集完全不读。
- 不取整、不美化，原精度写入 JSON；显示用的四舍五入在论文侧完成。

主模型候选与选择规则
--------------------
候选主模型 5 个（directau / lightgcn / recdcl / sgl / xsimgcl），与表3-8、表3-10 一致。

对每个主模型输出两种「最优」，因为 3.4.3 节的表述有歧义，需要留痕：
- `itemknn`：固定辅助通道为 ItemKNN，在其全部融合策略（6 个静态权重 + RRF + Borda）
  中选验证集 NDCG@20 最高者。这是表3-8 现有列头「＋ItemKNN（验证集最优策略）」的字面含义。
- `all_channel`：在 ItemKNN、时刻热度与三路融合的全部策略中选最高者。
  这是 3.4.3 节「5 主模型 × 2 辅助通道 × 8 种融合策略，所有选择均在验证集上完成」的严格读法。
两者若给出不同的主模型排序，以 `itemknn` 为准并在论文中说明。

产物：results/ch3_recall/ablation_v2_val/table3_8_main_select.json

用法：
    python experiments/table3_8_main_select.py
    python experiments/table3_8_main_select.py --out /tmp/x.json   # 冒烟
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
VAL_DIR = REPO / "results" / "ch3_recall" / "ablation_v2_val"
SUMMARY = VAL_DIR / "summary.csv"
OUT = VAL_DIR / "table3_8_main_select.json"

METRIC = "NDCG@20"
MAIN_MODELS = ["recdcl", "xsimgcl", "sgl", "directau", "lightgcn"]
# 论文中主模型的显示名，仅用于 label 字段，方便回填表格时对照
DISPLAY = {
    "recdcl": "RecDCL",
    "xsimgcl": "XSimGCL",
    "sgl": "SGL",
    "directau": "DirectAU",
    "lightgcn": "LightGCN",
}


def _strategy_label(strategy: str, w, beta) -> str:
    """把 (strategy, w, beta) 转成论文里用的策略名。w/beta 为 None 表示不适用。"""
    if strategy == "rrf":
        return "RRF（k＝60）"
    if strategy == "borda":
        return "Borda"
    if strategy == "static":
        if beta is None:
            return f"静态加权 w＝{w:g}"
        return f"三路静态加权 w＝{w:g}、β＝{beta:g}"
    if strategy == "main_only":
        return "单路（不融合）"
    return strategy


def _key_of(row: pd.Series) -> tuple:
    """同一 (strategy, w, beta) 视为同一策略。w/beta 为空时用 None 参与分组。"""
    w = None if pd.isna(row["w"]) else float(row["w"])
    b = None if pd.isna(row["beta"]) else float(row["beta"])
    return (str(row["strategy"]), w, b)


def _ranked_groups(sub: pd.DataFrame, with_channel: bool) -> list[tuple[tuple, dict]]:
    """按策略分组、跨 seed 求均值，按均值降序返回 [(key, mean_block)]。

    key = (strategy, w, beta)，with_channel 时前面再加一层 channel。
    with_channel 必须区分通道：('static', 0.8, None) 在 itemknn 与 moment 下
    是两条不同的配置，合并会把两种辅助通道的结果平均到一起。
    """
    acc: dict[tuple, list[float]] = {}
    for _, r in sub.iterrows():
        k = ((str(r["channel"]),) if with_channel else ()) + _key_of(r)
        acc.setdefault(k, []).append(float(r[METRIC]))
    blocks = [(k, {"mean": statistics.fmean(v),
                   "std": statistics.stdev(v) if len(v) > 1 else None,
                   "seeds": v, "n_seeds": len(v)})
              for k, v in acc.items()]
    return sorted(blocks, key=lambda t: t[1]["mean"], reverse=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=SUMMARY)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if not args.summary.exists():
        raise SystemExit(f"找不到验证集汇总：{args.summary}")

    df = pd.read_csv(args.summary)
    need = {"seed", "model", "channel", "strategy", "w", "beta", METRIC}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"summary.csv 缺少列：{sorted(missing)}")

    seeds = sorted(df["seed"].unique().tolist())

    models_out: dict[str, dict] = {}
    for m in MAIN_MODELS:
        sub_m = df[df["model"] == m]
        if sub_m.empty:
            raise SystemExit(f"summary.csv 中没有主模型 {m}")

        # ---- 单路（不融合）：channel == "none" / strategy == "main_only"
        alone = sub_m[(sub_m["channel"] == "none") & (sub_m["strategy"] == "main_only")]
        if alone.empty:
            raise SystemExit(f"{m} 缺少单路（main_only）行")
        alone_vals = [float(v) for v in alone[METRIC].tolist()]
        alone_block = {
            "mean": statistics.fmean(alone_vals),
            "std": statistics.stdev(alone_vals) if len(alone_vals) > 1 else None,
            "seeds": alone_vals,
            "n_seeds": len(alone_vals),
        }

        def _entry(key: tuple, block: dict, channel: str | None = None) -> dict:
            strat, w, beta = key
            row: dict = {"strategy": strat, "w": w, "beta": beta}
            if channel is not None:
                row["channel"] = channel
            row["label"] = _strategy_label(strat, w, beta)
            row.update(block)
            return row

        # ---- ＋ItemKNN：在该通道全部融合策略中选验证集最优
        ik = sub_m[(sub_m["channel"] == "itemknn") & (sub_m["strategy"] != "main_only")]
        ik_ranked = _ranked_groups(ik, with_channel=False)
        if not ik_ranked:
            raise SystemExit(f"{m} 没有 ＋ItemKNN 的融合行")

        # ---- 全部通道中的最优（3.4.3 节「所有选择均在验证集上完成」的严格读法）
        allg = sub_m[(sub_m["channel"] != "none") & (sub_m["strategy"] != "main_only")]
        all_ranked = _ranked_groups(allg, with_channel=True)

        best_ik_key, best_ik = ik_ranked[0]              # (strategy, w, beta)
        # with_channel=True 时 key 前面多一层通道名，是 (channel, strategy, w, beta)
        (best_all_ch, *best_all_key), best_all = all_ranked[0]

        base = alone_block["mean"]
        models_out[m] = {
            "label": DISPLAY[m],
            "alone": alone_block,
            "itemknn_best": _entry(best_ik_key, best_ik),
            "itemknn_gain_pct": (best_ik["mean"] / base - 1.0) * 100.0,
            "itemknn_grid": [
                {"rank": i + 1, **_entry(k, b)} for i, (k, b) in enumerate(ik_ranked)
            ],
            "all_channel_best": _entry(best_all_key, best_all, best_all_ch),
            "all_channel_gain_pct": (best_all["mean"] / base - 1.0) * 100.0,
        }

    # 主模型排序（两种口径各排一次，用于核对结论是否受影响）
    order_ik = sorted(MAIN_MODELS,
                      key=lambda m: models_out[m]["itemknn_best"]["mean"], reverse=True)
    order_all = sorted(MAIN_MODELS,
                       key=lambda m: models_out[m]["all_channel_best"]["mean"], reverse=True)

    out = {
        "meta": {
            "dataset": "IS",
            "split": "val",
            "metric": METRIC,
            "source_summary": str(args.summary.relative_to(REPO).as_posix()),
            "seeds": seeds,
            "n_rows": int(len(df)),
            "selection": "只使用验证集 NDCG@20；测试集不参与（CLAUDE.md 红线 4 / 3.3.4 节约束(3)）",
            "note": "指标未重算，取自 ablation_channel_selection 跑出的 summary.csv；本脚本只做跨 seed 求均值与选优。",
            "rrf_k": 60,
            "rrf_k_note": "k 固定为文献常用值 60，未按验证集回调（3.3.4 节约束(3)）",
        },
        "order_by_itemknn": order_ik,
        "order_by_all_channel": order_all,
        "order_agree": order_ik == order_all,
        "models": models_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf8")

    # ---- 控制台摘要
    print(f"验证集 {METRIC}（{len(seeds)} seed 均值）  源：{args.summary.relative_to(REPO)}")
    print(f"{'主模型':<10}{'单路':>9}{'＋ItemKNN':>11}  {'最优策略':<16}{'增益':>9}")
    for m in order_ik:
        e = models_out[m]
        print(f"{e['label']:<10}{e['alone']['mean']:>9.5f}"
              f"{e['itemknn_best']['mean']:>11.5f}  {e['itemknn_best']['label']:<16}"
              f"{e['itemknn_gain_pct']:>+8.1f}%")
    print()
    print("两种选优口径的主模型排序：")
    print(f"  固定＋ItemKNN ： {'＞'.join(DISPLAY[m] for m in order_ik)}")
    print(f"  全部通道      ： {'＞'.join(DISPLAY[m] for m in order_all)}")
    print(f"  是否一致：{out['order_agree']}")
    print()
    try:
        shown = args.out.relative_to(REPO)
    except ValueError:
        shown = args.out          # --out 指到仓库外（冒烟）时原样打印
    print("->", shown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())