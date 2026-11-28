"""S-recall-ablation / sens 汇总：生成对比表供人工核对（不写论文数字）

用法：
    python scripts/summarize_ablation_sens.py
输出：results/verify/ablation_sens_summary.json
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"


def load(model_dir: Path, seeds=None):
    vals = {}
    for d in sorted(model_dir.glob("seed*")):
        if not (d / "metrics.json").exists():
            continue
        s = int(d.name[4:])
        if seeds is not None and s not in seeds:
            continue
        m = json.loads((d / "metrics.json").read_text(encoding="utf8"))
        vals[s] = m
    return vals


def stat(vals, key="Recall@10"):
    arr = [v[key] for v in vals.values() if key in v]
    if not arr:
        return None
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "n": len(arr), "seeds": arr}


def build():
    out = {}
    # 消融：与完整 TI 对齐到同样的 seed 集合
    abl = {}
    for v in ["no_alpha", "no_time"]:
        d = RESULTS / "ch3_recall" / "ablation" / v / "ti_lightgcn"
        abl[v] = load(d)
    full = load(RESULTS / "ch3_recall" / "ti_lightgcn", seeds=set(range(5)))
    common = sorted(set.intersection(*[set(v) for v in abl.values()], set(full)))
    out["ablation"] = {"common_seeds": common}
    for name, vals in [("full", full), *abl.items()]:
        sub = {s: vals[s] for s in common if s in vals}
        out["ablation"][name] = stat(sub)
    # 两个组件都去掉 = LightGCN
    lg = load(RESULTS / "ch3_recall" / "baselines" / "lightgcn", seeds=set(common))
    out["ablation"]["lightgcn"] = stat(lg)

    # λ 扫描
    sens = RESULTS / "ch3_recall" / "sens"
    out["lambda"] = {}
    for d in sorted(sens.glob("lambda_*")):
        out["lambda"][d.name.replace("lambda_", "")] = stat(load(d / "ti_lightgcn"))
    out["alpha5"] = {}
    for d in sorted(sens.glob("alpha5_*")):
        out["alpha5"][d.name.replace("alpha5_", "")] = stat(load(d / "ti_lightgcn"))

    dst = RESULTS / "verify" / "ablation_sens_summary.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    return out, dst


if __name__ == "__main__":
    out, dst = build()
    print(json.dumps(out, ensure_ascii=False, indent=2)[:4000])
    print(f"-> {dst}")
