"""表 4-1 / 4-2 汇总：第四章排序模型主结果与消融

读 results/ch4_rank/{variant}/seed*/metrics.json，输出
results/ch4_rank/table4_1.json（5 seed 均值±标准差、相对 A1、配对检验）。

口径：跳过 git_dirty 的 run（与 make_tables 一致）。

用法
----
    python scripts/table4_1.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
RANK_DIR = RESULTS / "ch4_rank"
OUT = RANK_DIR / "table4_1.json"

# (代号, 展示名, 目录, 分组)
# 2026-12-06 重构：CL-DIN 定稿为第四章创新点，DIN@256 为同容量对照，
# MSTA 系列降为时间机制消融，A/B 方向负结果入 boundary 组
ROWS: list[tuple[str, str, str, str]] = [
    ("a0", "DIN（排序基线）", "baselines/din", "main"),
    ("a10", "CL-DIN（对比正则化，本文模型）", "cl_din", "main"),
    ("a0d256", "DIN@256（同容量对照）", "fairness/din_d256", "main"),
    ("a1", "Temporal-DIN（全局 γ=0.1）", "temporal_din", "ablation"),
    ("a2", "用户自适应单尺度（γ_u）", "temporal_adaptive", "ablation"),
    ("a3", "MSTA 等权（无门控）", "ablation/a3_msta_equal", "ablation"),
    ("a4", "MSTA + 门控", "msta", "ablation"),
    ("a5", "MSTA − 相对时钟", "ablation/a5_no_relative", "ablation"),
    ("a6", "MSTA − 长周期", "ablation/a6_no_long", "ablation"),
    ("a7", "MSTA − 近因", "ablation/a7_no_recency", "ablation"),
    # λ 敏感性（若已跑完则自动收录）
    ("lam005", "CL-DIN λ=0.05", "cl_din_lam005", "sensitivity"),
    ("lam02", "CL-DIN λ=0.2", "cl_din_lam02", "sensitivity"),
    # μ 敏感性（D3 的 cooc_weight，2026-12-08 补跑；μ=0.1 为选定的主设定）
    ("mu005", "CoDe-DIN μ=0.05", "decl/d3_cooc_mu005", "sensitivity"),
    ("mu010", "CoDe-DIN μ=0.1（主设定）", "decl/d3_cooc", "sensitivity"),
    ("mu02", "CoDe-DIN μ=0.2", "decl/d3_cooc_mu02", "sensitivity"),
    # 负结果（方向 A/B，边界分析素材）
    ("a8", "BA-DIN（行为感知，方向A负结果）", "ba_din", "boundary"),
    ("a9", "AK-DIN（自适应时间核，方向B负结果）", "adaptive_kernel", "boundary"),
]

METRICS = ["test_auc", "test_ndcg@10", "test_ndcg@20",
           "val_auc", "val_ndcg@10", "val_ndcg@20"]
BASELINE = "a0"


def _seed_metrics(model_dir: Path) -> list[tuple[int, dict]]:
    out = []
    for d in sorted(model_dir.glob("seed*")):
        mp = d / "metrics.json"
        man = d / "manifest.json"
        if not mp.exists():
            continue
        if man.exists():
            try:
                if json.loads(man.read_text()).get("git_dirty"):
                    print(f"  skip dirty: {d}")
                    continue
            except json.JSONDecodeError:
                pass
        out.append((int(d.name.replace("seed", "")), json.loads(mp.read_text())))
    return out


def main() -> int:
    table = {"rows": [], "baseline": BASELINE}
    by_code: dict[str, dict] = {}

    for code, label, rel, group in ROWS:
        seeds = _seed_metrics(RANK_DIR / rel)
        if not seeds:
            print(f"  missing: {code} ({rel})")
            continue
        entry = {"key": code, "label": label, "group": group,
                 "source": rel, "n_seeds": len(seeds), "seed_ids": [s for s, _ in seeds],
                 "metrics": {}}
        for m in METRICS:
            vals = [mm[m] for _, mm in seeds if m in mm]
            if not vals:
                continue
            entry["metrics"][m] = {
                "mean": statistics.fmean(vals),
                "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                "seeds": vals,
            }
        table["rows"].append(entry)
        by_code[code] = entry

    # 相对基线（A1）的变化 + 配对检验（逐用户）
    base = by_code.get(BASELINE)
    if base:
        for entry in table["rows"]:
            for m in ("test_auc", "test_ndcg@10", "val_auc"):
                a = entry["metrics"].get(m, {}).get("mean")
                b = base["metrics"].get(m, {}).get("mean")
                if a is not None and b:
                    entry.setdefault("delta_vs_a1", {})[m] = {
                        "abs": a - b, "pct": (a - b) / b * 100.0,
                    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False, indent=2)

    print(f"\n{'变体':28s} {'test_auc':>9s} {'Δ%':>7s} {'ndcg@10':>9s} {'seeds':>5s}")
    for entry in table["rows"]:
        auc = entry["metrics"].get("test_auc")
        n10 = entry["metrics"].get("test_ndcg@10")
        d = entry.get("delta_vs_a1", {}).get("test_auc", {}).get("pct")
        print(f"{entry['label']:28s} {auc['mean']:9.5f} "
              f"{(f'{d:+.2f}' if d is not None else '-'):>7s} "
              f"{n10['mean']:9.5f} {entry['n_seeds']:>5d}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())