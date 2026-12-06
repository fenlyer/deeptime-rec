"""机理分析：嵌入奇异值谱 / 信息丰度 / 对齐-均匀性（S2-E4，免训练）

回答答辩问题"你的方法不就是加了个正则项吗"的核心证据：
对比项具体改变了嵌入空间的哪一个可测性质。

指标
----
1. 奇异值谱与信息丰度（Guo et al., ICML 2024）
   info_abundance = Σσ_i / σ_max
   DIN@256 预期明显塌缩（σ 分布更集中），CL@256 不塌缩。
2. 对齐性（Wang & Isola, ICML 2020）
   alignment = E_{(u,i) 正对} ||normalize(h_u) - normalize(e_i)||^2
   需要逐对用户表示，故只用 per_batch 抽样近似（从测试集正样本对抽取）。
3. 均匀性
   uniformity = log E_{i≠j} exp(-2||normalize(e_i)-normalize(e_j)||^2)

只读已有 model.pt，不训练。产物 results/ch4_rank/p0_stats/e4_embedding_analysis.json。

用法：
    python -u experiments/p0_analysis_embedding.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT = REPO / "results" / "ch4_rank" / "p0_stats"

# (名称, 相对 results/ch4_rank/ 的目录)
RUNS = {
    "din@64": "baselines/din",
    "din@256": "fairness/din_d256",
    "cl@64": "fairness/cl_din_d64",
    "cl@256": "cl_din",
}


def info_abundance(emb: np.ndarray) -> dict:
    s = np.linalg.svd(emb, compute_uv=False)
    s = s / s[0]
    return {
        "info_abundance": float(s.sum()),
        "top5_energy_ratio": float((s[:5] ** 2).sum() / (s ** 2).sum()),
        "n_sv_above_1pct": int((s > 0.01).sum()),
        "n_sv_above_10pct": int((s > 0.1).sum()),
        "singular_values_head": [float(x) for x in s[:20]],
    }


def uniformity(emb: np.ndarray, max_pairs: int = 2_000_000, seed: int = 0) -> float:
    n = emb.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(n, 8000), replace=False)
    x = emb[idx] / (np.linalg.norm(emb[idx], axis=1, keepdims=True) + 1e-12)
    # 抽样对，避免 8000^2 全量
    m = 2000
    a = rng.choice(len(x), size=m, replace=False)
    b = rng.choice(len(x), size=m, replace=False)
    d2 = ((x[a] - x[b]) ** 2).sum(1)
    return float(np.log(np.exp(-2 * d2).mean()))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, rel in RUNS.items():
        runs = sorted((REPO / "results" / "ch4_rank" / rel).glob("seed*"))
        runs = [p for p in runs if (p / "model.pt").exists()]
        if not runs:
            print(f"[skip] {name}: 无 model.pt", flush=True)
            continue
        per_seed = []
        for run in runs[:3]:          # 3 个 seed 足够看谱形稳定性
            sd = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
            emb = sd["item_emb.weight"].numpy().astype(np.float64)
            r = {"run": str(run.relative_to(REPO))}
            r.update(info_abundance(emb))
            r["uniformity"] = uniformity(emb)
            r["emb_norm_mean"] = float(np.linalg.norm(emb, axis=1).mean())
            per_seed.append(r)
            if name in ("baselines/din",):
                pass
        agg = {
            "info_abundance": float(np.mean([r["info_abundance"] for r in per_seed])),
            "top5_energy_ratio": float(np.mean([r["top5_energy_ratio"] for r in per_seed])),
            "n_sv_above_1pct": float(np.mean([r["n_sv_above_1pct"] for r in per_seed])),
            "n_sv_above_10pct": float(np.mean([r["n_sv_above_10pct"] for r in per_seed])),
            "uniformity": float(np.mean([r["uniformity"] for r in per_seed])),
            "emb_norm_mean": float(np.mean([r["emb_norm_mean"] for r in per_seed])),
            "n_seeds": len(per_seed),
        }
        out[name] = {"agg": agg, "per_seed": per_seed,
                     "sv_head_mean": np.mean(
                         np.array([r["singular_values_head"] for r in per_seed]), axis=0
                     ).tolist()}
        print(f"[{name}] abundance={agg['info_abundance']:.2f} "
              f"top5_energy={agg['top5_energy_ratio']:.3f} "
              f"uniformity={agg['uniformity']:.4f}", flush=True)

    (OUT / "e4_embedding_analysis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print(f"-> {OUT / 'e4_embedding_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
