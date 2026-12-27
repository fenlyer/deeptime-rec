"""表 3-17 诊断实验：TI-LightGCN 增益来源分解

诊断1：λ=0 且 α_r≡1        → 应与 LightGCN 完全一致（退化等价检验）
诊断2：仅评分权重（λ=0）    → 只保留反馈强度 α_r
诊断3：仅时间衰减（α_r≡1）  → 只保留时间衰减
诊断4：用户相对时钟          → 时间衰减的基准改为各用户最后交互时刻

每个诊断跑 5 seed（0-4），产物落 results/ch3_recall/diag/，由
scripts/table3_17.py 汇总成表。

为什么要重跑：results/ch3_recall/ti_lightgcn/ 与 ablation/ 下的既有结果
跑在 weight_decay=1e-4 的作废配置上（train_log 的 loss 恒为 ln2，
embedding 被双正则压到 0），见 docs/history/experiment_log_20261128_29.md。

用法
----
    # 全部诊断，5 seed
    /root/autodl-tmp/conda/envs/recbole_env/bin/python -u \
        experiments/table3_17_diagnostics.py

    # 单个诊断 + 冒烟
    ... --diag d1 --seeds 0 --epochs 2 --no-gpu

    # 只重跑主实验（不做诊断）
    ... --diag main
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from common.run import start_run  # noqa: E402
from run_ti_lightgcn import build_config, load_config, train_and_eval  # noqa: E402

DATA_PATH = REPO_ROOT / "data" / "recbole"
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "IS"
EXP = "ch3_recall/diag"

# 诊断定义：(配置覆盖, 说明)。lambda_/alpha_override 为 None 表示用 yaml 默认值。
DIAGNOSTICS: dict[str, tuple[dict, str]] = {
    "main": ({}, "TI-LightGCN 主实验（λ=0.001，完整边权）"),
    "d1": ({"lambda_": 0.0, "alpha_override": 1.0},
           "诊断1：λ=0 且 α_r≡1（应与 LightGCN 一致）"),
    "d2": ({"lambda_": 0.0, "alpha_override": None},
           "诊断2：仅评分权重（λ=0）"),
    "d3": ({"lambda_": 0.001, "alpha_override": 1.0},
           "诊断3：仅时间衰减（α_r≡1）"),
    "d4": ({"lambda_": 0.001, "alpha_override": None, "relative_clock": True},
           "诊断4：用户相对时钟"),
}


def build_cfg(base: dict, overrides: dict) -> dict:
    """在 yaml 基础上叠加诊断覆盖；值为 None 的键表示不覆盖。"""
    cfg = dict(base)
    for k, v in overrides.items():
        if v is None:
            cfg.pop(k, None)
        else:
            cfg[k] = v
    return cfg


def run_one(diag_key: str, seed: int, base_cfg: dict, epochs: int | None,
            use_gpu: bool) -> dict:
    overrides, desc = DIAGNOSTICS[diag_key]
    cfg = build_cfg(base_cfg, overrides)
    exp = f"{EXP}/{diag_key}"

    model_name = "ti_lightgcn"
    with start_run(exp, model_name, seed,
                   config={**cfg, "recbole_config": build_config(cfg, seed, DATA_PATH, use_gpu)},
                   results_dir=RESULTS_DIR_OVERRIDE) as h:
        t0 = time.time()
        metrics, per_user, info = train_and_eval(
            cfg, seed, DATA_PATH, use_gpu, epochs=epochs)
        elapsed = time.time() - t0

        h.write_metrics(metrics)
        per_user.to_parquet(h.dir / "per_user.parquet", index=False)
        for st in info["epoch_stats"]:
            n_batches = st.get("n_batches") or 0
            h.log_epoch(epoch=st.get("epoch", -1),
                        loss=(st["loss_sum"] / n_batches) if n_batches else None,
                        seconds=st.get("seconds"),
                        n_eval=st.get("valid_score"))
        if info["best_epoch"] is not None:
            h.set_best_epoch(info["best_epoch"])
        if info["peak_mem_mb"] is not None:
            h.set_peak_memory(info["peak_mem_mb"])
        h.set_stop_reason("patience")
        h.write_manifest(extra={
            "diagnosis": diag_key,
            "diagnosis_desc": desc,
            "elapsed_s": round(elapsed, 1),
            "epochs": epochs or cfg.get("epochs"),
            "recbole_metrics": info["recbole_metrics"],
            "best_epoch": info["best_epoch"],
            "best_valid_score": info["best_valid_score"],
            "build_seconds": round(info["build_seconds"], 2),
            "fit_seconds": round(info["fit_seconds"], 2),
            "peak_memory_mb": info["peak_mem_mb"],
            "n_params": info["n_params"],
            "n_epochs_logged": len(info["epoch_stats"]),
            "dataset": "IS",
            "data_scope": "train",
            "lambda_": cfg.get("lambda_"),
            "alpha_override": cfg.get("alpha_override"),
            "relative_clock": bool(cfg.get("relative_clock", False)),
        })

    shown = "  ".join(f"{k}={v:.5f}" for k, v in metrics.items()
                      if not k.startswith("recbole_"))
    print(f"[{diag_key}/seed{seed}] {shown}  (best_epoch={info['best_epoch']})",
          flush=True)
    return metrics


RESULTS_DIR_OVERRIDE = None


def main() -> int:
    global RESULTS_DIR_OVERRIDE

    ap = argparse.ArgumentParser(description="表 3-17 诊断实验")
    ap.add_argument("--diag", nargs="+", default=list(DIAGNOSTICS),
                    choices=list(DIAGNOSTICS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="覆盖根目录（冒烟时指 results/_smoke）")
    args = ap.parse_args()

    RESULTS_DIR_OVERRIDE = args.results_dir
    base_cfg = load_config()
    use_gpu = not args.no_gpu

    print(f"配置：epochs={args.epochs or base_cfg.get('epochs')} "
          f"valid_metric={base_cfg.get('valid_metric')} "
          f"wd={base_cfg.get('weight_decay')} gpu={use_gpu}", flush=True)

    for diag_key in args.diag:
        _, desc = DIAGNOSTICS[diag_key]
        print(f"\n=== {diag_key}: {desc} ===", flush=True)
        for seed in args.seeds:
            run_one(diag_key, seed, base_cfg, args.epochs, use_gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
