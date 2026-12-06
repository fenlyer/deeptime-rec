"""第四章逐用户配对检验落盘（补调研报告 6.4 缺口）

口径（与第三章 eval/paired_test.py 一致）
----
1. 每个用户先按 seed 算指标（此处为逐用户 AUC），再跨 seed 平均；
2. 在用户交集上做配对 t 检验 + Wilcoxon 符号秩检验；
3. 补 bootstrap 置信区间（BCa 的简化版：百分位法，10000 次重采样）；
4. 结果落盘为独立 JSON，供 numbers.json / 论文引用。

比较的组合（可扩展）
----
    cl_din      vs din@64        对比损失相对基线
    cl_din      vs din@256       同容量控制
    d2_logq     vs cl_din        D2 增量
    d3_cooc     vs cl_din        D3 增量
    d2d3_combo  vs cl_din        完整框架增量
    d2d3_combo  vs din@64        最终对基线

用法：
    python -u experiments/ch4_paired_tests.py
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

from eval.paired_test import paired_test_arrays  # noqa: E402

RES = REPO / "results" / "ch4_rank"
OUT = RES / "sig"
N_BOOT = 10_000
BOOT_SEED = 20261206

PAIRS = [
    ("cl_din", "baselines/din", "cl_din_vs_din64"),
    ("cl_din", "fairness/din_d256", "cl_din_vs_din256"),
    ("decl/d2_logq", "cl_din", "d2_vs_cl_din"),
    ("decl/d3_cooc", "cl_din", "d3_vs_cl_din"),
    ("decl/d2d3_combo", "cl_din", "combo_vs_cl_din"),
    ("decl/d2d3_combo", "baselines/din", "combo_vs_din64"),
]


def per_user_auc(model_dir: Path) -> pd.Series:
    """读 seed*/per_user.parquet 的 test split，逐 seed 取 AUC 再跨 seed 平均。"""
    frames = []
    for p in sorted(model_dir.glob("seed*/per_user.parquet")):
        d = pd.read_parquet(p, columns=["split", "user_id", "auc"])
        d = d[d["split"] == "test"]
        frames.append(pd.Series(d["auc"].to_numpy(float),
                                index=d["user_id"].astype(str), name="auc"))
    if not frames:
        raise FileNotFoundError(f"{model_dir} 下没有 seed*/per_user.parquet")
    return pd.concat(frames, axis=1).mean(axis=1)


def bootstrap_ci(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                 alpha: float = 0.05) -> dict:
    """配对差值的百分位 bootstrap 置信区间。"""
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        means[i] = diff[idx].mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"ci95_low": float(lo), "ci95_high": float(hi),
            "boot_mean": float(means.mean()), "n_boot": n_boot}


def compare(dir_a: str, dir_b: str, name: str) -> dict:
    a = per_user_auc(RES / dir_a)
    b = per_user_auc(RES / dir_b)
    common = sorted(set(a.index) & set(b.index))
    va = a.loc[common].to_numpy()
    vb = b.loc[common].to_numpy()

    res = paired_test_arrays(va, vb)
    res.update(bootstrap_ci(va - vb))
    res.update({
        "model_a": dir_a,
        "model_b": dir_b,
        "metric": "per-user AUC（1 正 + 99 负）",
        "seeds_a": len(list((RES / dir_a).glob("seed*/per_user.parquet"))),
        "seeds_b": len(list((RES / dir_b).glob("seed*/per_user.parquet"))),
        "n_dropped": len(set(a.index) ^ set(b.index)),
        "rel_delta": float(res["delta"] / res["mean_b"]) if res["mean_b"] else None,
        "sign_test_wins": int((va > vb).sum()),
        "sign_test_losses": int((va < vb).sum()),
    })
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for dir_a, dir_b, name in PAIRS:
        try:
            res = compare(dir_a, dir_b, name)
        except FileNotFoundError as e:
            print(f"[skip] {name}: {e}", flush=True)
            continue
        (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
        summary[name] = res
        print(f"[{name}] n={res['n']} Δ={res['delta']:+.6f} "
              f"({res['rel_delta'] * 100:+.2f}%) p={res['p_t']:.3g} "
              f"CI95=[{res['ci95_low']:+.5f}, {res['ci95_high']:+.5f}] "
              f"wins={res['sign_test_wins']}/{res['n']}", flush=True)

    (OUT / "ch4_paired_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n-> {OUT / 'ch4_paired_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
