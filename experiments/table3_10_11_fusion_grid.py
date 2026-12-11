"""表3-10、表3-11 —— 融合网格的论文用数字（从已落盘的测试集汇总生成）。

为什么需要这个脚本
------------------
与表3-8 同因：`scripts/make_tables.py` 只采集 `*.json`，而
`results/ch3_recall/ablation_v2/summary.csv` 是 CSV，因此 600 组配置的
测试集结果一个字都没进 `numbers.json`。但表C-1 已把表3-8～表3-11 的来源
登记为 `results/ch3_recall/ablation_v2/`、命令为
`experiments/ablation_channel_selection.py --seeds <0-4>`，故该文件即权威来源。

本脚本不重算任何指标，只做三件事：取五 seed 均值、排网格、算增益。

产出两张表所需的全部数字
------------------------
    table3_10  不同主模型的融合增益（＋ItemKNN，w＝0.8）
    table3_11  融合策略与主路权重对比（5 主模型 × 8 策略）

产物：results/ch3_recall/ablation_v2/table3_10_11_fusion_grid.json

用法：
    python experiments/table3_10_11_fusion_grid.py
    python experiments/table3_10_11_fusion_grid.py --out /tmp/x.json   # 冒烟
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ABL = REPO / "results" / "ch3_recall" / "ablation_v2"
SUMMARY = ABL / "summary.csv"
OUT = ABL / "table3_10_11_fusion_grid.json"

METRIC = "NDCG@20"
MAIN_MODELS = ["recdcl", "xsimgcl", "sgl", "directau", "lightgcn"]
DISPLAY = {"recdcl": "RecDCL", "xsimgcl": "XSimGCL", "sgl": "SGL",
           "directau": "DirectAU", "lightgcn": "LightGCN"}
# 表3-11 的列序：6 个静态权重 → RRF → Borda
STRATEGY_ORDER = [("static", 0.5), ("static", 0.6), ("static", 0.7),
                  ("static", 0.8), ("static", 0.9), ("static", 0.95),
                  ("rrf", None), ("borda", None)]
W_MAIN = 0.8          # 表3-10 固定使用的主路权重


def _block(vals: list[float]) -> dict:
    return {"mean": statistics.fmean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else None,
            "seeds": vals, "n_seeds": len(vals)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=SUMMARY)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if not args.summary.exists():
        raise SystemExit(f"找不到测试集汇总：{args.summary}")

    df = pd.read_csv(args.summary)
    need = {"seed", "model", "channel", "strategy", "w", METRIC}
    if need - set(df.columns):
        raise SystemExit(f"summary.csv 缺少列：{sorted(need - set(df.columns))}")

    seeds = sorted(int(s) for s in df["seed"].unique())
    models: dict[str, dict] = {}

    for m in MAIN_MODELS:
        sub = df[df["model"] == m]
        alone = sub[(sub["channel"] == "none") & (sub["strategy"] == "main_only")]
        if alone.empty:
            raise SystemExit(f"{m} 缺少单路行")
        alone_block = _block([float(v) for v in alone[METRIC]])

        grid: dict[str, dict] = {}
        for strat, w in STRATEGY_ORDER:
            s = sub[(sub["channel"] == "itemknn") & (sub["strategy"] == strat)]
            s = s if w is None else s[s["w"] == w]
            if s.empty:
                raise SystemExit(f"{m} 缺少策略 {strat} w={w}")
            label = (f"静态加权 w＝{w:g}" if strat == "static"
                     else ("RRF（k＝60）" if strat == "rrf" else "Borda"))
            grid[f"{strat}_{w if w is not None else 'na'}"] = {
                "strategy": strat, "w": w, "label": label,
                **_block([float(v) for v in s[METRIC]]),
            }

        base = alone_block["mean"]
        w08 = grid[f"static_{W_MAIN}"]["mean"]
        best_key = max(grid, key=lambda k: grid[k]["mean"])
        models[m] = {
            "label": DISPLAY[m],
            "alone": alone_block,
            "grid": grid,
            "w08": grid[f"static_{W_MAIN}"],
            "w08_gain_pct": (w08 / base - 1.0) * 100.0,
            "best": {"key": best_key, **grid[best_key]},
            "best_gain_pct": (grid[best_key]["mean"] / base - 1.0) * 100.0,
        }

    gains = [models[m]["w08_gain_pct"] for m in MAIN_MODELS]
    out = {
        "meta": {
            "dataset": "IS", "split": "test", "metric": METRIC,
            "source_summary": args.summary.relative_to(REPO).as_posix(),
            "seeds": seeds, "n_rows": int(len(df)),
            "note": ("指标未重算，取自 ablation_channel_selection 跑出的 summary.csv；"
                     "本脚本只做跨 seed 求均值与组网格。"),
            "table3_10_config": f"＋ItemKNN，w＝{W_MAIN}",
        },
        "models": models,
        # 表3-10 的排序（按 ＋ItemKNN w=0.8 的 NDCG@20 降序）
        "order_by_w08": sorted(MAIN_MODELS,
                               key=lambda m: models[m]["w08"]["mean"], reverse=True),
        # 表3-10 增益区间（正文与摘要引用）
        "w08_gain_min_pct": min(gains),
        "w08_gain_max_pct": max(gains),
        # 表3-11 各模型最优策略的位置（正文据此论述「RRF 的优势不普遍」）
        "best_strategy_by_model": {m: models[m]["best"]["label"] for m in MAIN_MODELS},
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf8")

    print(f"IS 测试集 {METRIC}（{len(seeds)} seed 均值）  源：{args.summary.relative_to(REPO)}")
    print(f"\n表3-10  ＋ItemKNN，w＝{W_MAIN}")
    print(f"{'主模型':<10}{'基线':>10}{'＋ItemKNN':>11}{'增益':>9}")
    for m in out["order_by_w08"]:
        e = models[m]
        print(f"{e['label']:<10}{e['alone']['mean']:>10.5f}"
              f"{e['w08']['mean']:>11.5f}{e['w08_gain_pct']:>+8.1f}%")
    print(f"增益区间：＋{out['w08_gain_min_pct']:.1f}% ～ ＋{out['w08_gain_max_pct']:.1f}%")
    print(f"\n表3-11  各模型最优策略：")
    for m in MAIN_MODELS:
        e = models[m]
        print(f"  {e['label']:<10}{e['best']['label']:<18}"
              f"{e['best']['mean']:.5f}  （w＝{W_MAIN} 时 {e['w08']['mean']:.5f}）")
    try:
        shown = args.out.relative_to(REPO)
    except ValueError:
        shown = args.out
    print("\n->", shown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())