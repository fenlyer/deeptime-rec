"""表 3-17 汇总：TI-LightGCN 与 LightGCN 的对比及诊断实验

读 results/ch3_recall/diag/{main,d1,d2,d3,d4}/*/seed*/metrics.json 与
results/ch3_recall/baselines/lightgcn/seed*/metrics.json，
输出 results/ch3_recall/diag/table3_17.json（5 seed 均值±标准差 + 相对 LightGCN 变化）。

数字口径：与 make_tables 一致，跳过 git_dirty 的 run。

用法
----
    python scripts/table3_17.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
DIAG_DIR = RESULTS / "ch3_recall" / "diag"
LIGHTGCN_DIR = RESULTS / "ch3_recall" / "baselines" / "lightgcn"
OUT = DIAG_DIR / "table3_17.json"

ROWS: list[tuple[str, str, str]] = [
    ("lightgcn", "LightGCN（基线）", LIGHTGCN_DIR),
    ("main", "TI-LightGCN（λ=0.001）", DIAG_DIR / "main" / "ti_lightgcn"),
    ("d1", "诊断1：λ=0 且 α_r≡1", DIAG_DIR / "d1" / "ti_lightgcn"),
    ("d2", "诊断2：仅评分权重（λ=0）", DIAG_DIR / "d2" / "ti_lightgcn"),
    ("d3", "诊断3：仅时间衰减（α_r≡1）", DIAG_DIR / "d3" / "ti_lightgcn"),
    ("d4", "诊断4：用户相对时钟", DIAG_DIR / "d4" / "ti_lightgcn"),
]

METRICS = ["NDCG@20", "NDCG@10", "Recall@10", "Recall@20"]


def _is_dirty(seed_dir: Path) -> bool:
    mf = seed_dir / "manifest.json"
    if not mf.exists():
        return False
    try:
        return bool(json.loads(mf.read_text(encoding="utf8")).get("git_dirty"))
    except (json.JSONDecodeError, OSError):
        return False


def collect(model_dir: Path) -> dict:
    """返回 {'seeds': {metric: [...]}, 'mean': {...}, 'std': {...}}。"""
    per: dict[str, list[float]] = {m: [] for m in METRICS}
    seeds_used: list[int] = []
    if not model_dir.is_dir():
        return {"n_seeds": 0, "seeds": per, "mean": {}, "std": {},
                "source": str(model_dir.relative_to(RESULTS))}
    for seed_dir in sorted(model_dir.glob("seed*")):
        try:
            seed = int(seed_dir.name[4:])
        except ValueError:
            continue
        if _is_dirty(seed_dir):
            continue
        mp = seed_dir / "metrics.json"
        if not mp.exists():
            continue
        data = json.loads(mp.read_text(encoding="utf8"))
        ok = False
        for m in METRICS:
            v = data.get(m)
            if isinstance(v, (int, float)):
                per[m].append(float(v))
                ok = True
        if ok:
            seeds_used.append(seed)

    mean = {m: statistics.fmean(v) for m, v in per.items() if v}
    std = {m: (statistics.stdev(v) if len(v) > 1 else None)
           for m, v in per.items() if v}
    return {"n_seeds": len(seeds_used), "seed_ids": seeds_used,
            "seeds": per, "mean": mean, "std": std,
            "source": str(model_dir.relative_to(RESULTS))}


def main() -> int:
    base = collect(LIGHTGCN_DIR)
    base_ndcg = base["mean"].get("NDCG@20")
    base_r10 = base["mean"].get("Recall@10")

    table = {"rows": [], "reference": "lightgcn"}
    for key, label, d in ROWS:
        got = base if key == "lightgcn" else collect(d)
        ndcg = got["mean"].get("NDCG@20")
        r10 = got["mean"].get("Recall@10")
        table["rows"].append({
            "key": key,
            "label": label,
            "n_seeds": got["n_seeds"],
            "seed_ids": got.get("seed_ids", []),
            "source": got["source"],
            "NDCG@20": {"mean": ndcg, "std": got["std"].get("NDCG@20"),
                        "seeds": got["seeds"].get("NDCG@20", [])},
            "Recall@10": {"mean": r10, "std": got["std"].get("Recall@10"),
                          "seeds": got["seeds"].get("Recall@10", [])},
            "delta_ndcg_vs_lightgcn": (
                None if (ndcg is None or base_ndcg in (None, 0))
                else (ndcg - base_ndcg) / base_ndcg),
            "delta_r10_vs_lightgcn": (
                None if (r10 is None or base_r10 in (None, 0))
                else (r10 - base_r10) / base_r10),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf8")

    print(f"{'模型':<34}{'n':>3}{'NDCG@20':>16}{'Recall@10':>14}{'ΔNDCG':>10}")
    for r in table["rows"]:
        n = r["NDCG@20"]["mean"]
        s = r["NDCG@20"]["std"]
        cell = "—" if n is None else (
            f"{n:.5f}±{s:.5f}" if s is not None else f"{n:.5f}")
        d = r["delta_ndcg_vs_lightgcn"]
        dcell = "—" if d is None else f"{d * 100:+.1f}%"
        print(f"{r['label']:<34}{r['n_seeds']:>3}{cell:>16}"
              f"{r['Recall@10']['mean'] if r['Recall@10']['mean'] is not None else float('nan'):>14.5f}{dcell:>10}")
    print(f"\n→ {OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
