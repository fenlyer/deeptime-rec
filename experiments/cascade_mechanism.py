"""级联结果的机制拆解：头部位移、可用空间、逐用户配对检验。

输入 experiments/cascade_eval.py 的 per_user.parquet，输出 results/cascade/mechanism.json。
对应 docs/cascade_eval_结果_20261226.md §6b。

用法：python3 experiments/cascade_mechanism.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from eval.paired_test import paired_test_arrays  # noqa: E402

PER_USER = REPO / "results" / "cascade" / "hmrc_codedin" / "seed0" / "per_user.parquet"
OUT = REPO / "results" / "cascade" / "mechanism.json"


def ndcg(ranks, k: int = 20) -> np.ndarray:
    r = np.asarray(ranks, dtype=float)
    return np.where(r <= k, 1.0 / np.log2(r + 1.0), 0.0)


def churn(df: pd.DataFrame, k: int) -> dict:
    recall_top = set(np.flatnonzero(df[f"cover{k}"].to_numpy(bool)))
    casc_top = set(np.flatnonzero(df["rank_D"].to_numpy() <= k))
    return {
        "recall_top": len(recall_top),
        "cascade_top": len(casc_top),
        "kept": len(recall_top & casc_top),
        "demoted_out": len(recall_top - casc_top),
        "promoted_in": len(casc_top - recall_top),
    }


def main() -> int:
    df = pd.read_parquet(PER_USER)
    cov = np.isfinite(df["auc_D"].to_numpy(float))
    rq = df["recall_rank"].to_numpy()[cov]

    out = {
        "source": str(PER_USER),
        "n_users": int(len(df)),
        "head_churn": {"@10": churn(df, 10), "@20": churn(df, 20)},
        "headroom_ndcg20": {
            "ceiling_eq_coverage100": round(float(df["cover100"].mean()), 6),
            "recall_only": round(float(ndcg(df["recall_rank"]).mean()), 6),
            "cascade": round(float(ndcg(df["rank_D"]).mean()), 6),
            "random": round(float(ndcg(df["rank_C"]).mean()), 6),
            "share_of_headroom_above_random": round(
                float((ndcg(df["rank_D"]).mean() - ndcg(df["rank_C"]).mean())
                      / (df["cover100"].mean() - ndcg(df["rank_C"]).mean())), 4),
        },
        "covered_users": {
            "n": int(cov.sum()),
            "recall_only": round(float(ndcg(df["recall_rank"].to_numpy()[cov]).mean()), 6),
            "cascade": round(float(ndcg(df["rank_D"].to_numpy()[cov]).mean()), 6),
            "random": round(float(ndcg(df["rank_C"].to_numpy()[cov]).mean()), 6),
            "recall_rank_percentiles": {f"p{q}": float(np.percentile(rq, q))
                                        for q in (10, 25, 50, 75, 90)},
        },
        "paired_ndcg20": {},
    }
    pairs = {
        "cascade_vs_recall_all": (ndcg(df["rank_D"]), ndcg(df["recall_rank"])),
        "cascade_vs_recall_covered": (ndcg(df["rank_D"].to_numpy()[cov]),
                                      ndcg(df["recall_rank"].to_numpy()[cov])),
        "cascade_vs_random_covered": (ndcg(df["rank_D"].to_numpy()[cov]),
                                      ndcg(df["rank_C"].to_numpy()[cov])),
        "cascade_n20_vs_recall_all": (ndcg(df["rank_D_n20"]), ndcg(df["recall_rank"])),
    }
    for name, (a, b) in pairs.items():
        r = paired_test_arrays(a, b)
        out["paired_ndcg20"][name] = {k: (round(v, 6) if isinstance(v, float) else v)
                                      for k, v in r.items()}

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n✓ 已写入 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())