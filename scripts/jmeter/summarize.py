"""
scripts/jmeter/summarize.py — 把 JMeter .jtl 汇总成表5-10 的四行。

用法：
    python scripts/jmeter/summarize.py /tmp/jm_full.jtl --out results/serving/bench.json

口径：
- 只统计 "推荐-未命中" / "推荐-命中" / "行为上报" 三类采样
- 混合流量的数字取 S3 线程组内两类采样的合并分布
- QPS = 有效采样数 / 该线程组实际持续时间
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def group_of(thread_name: str) -> str:
    # 线程组名形如 "S1-完整链路-未命中 1-1"
    return thread_name.split(" ")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jtl")
    ap.add_argument("--out", default="results/serving/bench.json")
    ap.add_argument("--concurrency", type=int, default=50)
    args = ap.parse_args()

    # 按 (线程组, 采样名) 分组，同时记录时间戳用于算 QPS
    by_group: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    label_ts: dict[tuple[str, str], list[float]] = defaultdict(list)

    with open(args.jtl, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["success"] != "true":
                continue
            g = group_of(row["threadName"])
            label = row["label"]
            elapsed = float(row["elapsed"])
            ts = float(row["timeStamp"])
            by_group[g][label].append(elapsed)
            label_ts[(g, label)].append(ts)

    def summ(vals):
        if not vals:
            return None
        return {
            "n": len(vals),
            "p50": round(pct(vals, 50), 2),
            "p95": round(pct(vals, 95), 2),
            "p99": round(pct(vals, 99), 2),
            "mean": round(sum(vals) / len(vals), 2),
        }

    def qps(g, labels):
        """QPS = 被统计采样数 / 该采样自身的首末时间跨度。

        不能用整组的时间跨度：S2 的「预热」采样也算在组内，会把分母拉长。
        """
        n = 0
        ts: list[float] = []
        for lb in labels:
            vals = by_group[g].get(lb, [])
            n += len(vals)
            ts.extend(label_ts[(g, lb)])
        if not ts or n == 0:
            return None
        dur = (max(ts) - min(ts)) / 1000.0
        return round(n / dur, 1) if dur > 0 else None

    result = {}
    # 场景1：完整链路未命中
    if "S1-完整链路-未命中" in by_group:
        d = by_group["S1-完整链路-未命中"]
        s = summ(d.get("推荐-未命中", []))
        if s:
            s["qps"] = qps("S1-完整链路-未命中", ["推荐-未命中"])
            result["full_miss"] = s

    # 场景2：缓存命中
    if "S2-缓存命中" in by_group:
        d = by_group["S2-缓存命中"]
        s = summ(d.get("推荐-命中", []))
        if s:
            s["qps"] = qps("S2-缓存命中", ["推荐-命中"])
            result["cache_hit"] = s

    # 场景3：混合 70% 命中
    if "S3-混合流量-70%命中" in by_group:
        d = by_group["S3-混合流量-70%命中"]
        vals = d.get("推荐-命中", []) + d.get("推荐-未命中", [])
        s = summ(vals)
        if s:
            s["qps"] = qps("S3-混合流量-70%命中", ["推荐-命中", "推荐-未命中"])
            hit_n = len(d.get("推荐-命中", []))
            s["hit_ratio"] = round(hit_n / len(vals), 3) if vals else None
            result["mixed_70"] = s

    # 场景4：行为上报
    if "S4-行为上报" in by_group:
        d = by_group["S4-行为上报"]
        s = summ(d.get("行为上报", []))
        if s:
            s["qps"] = qps("S4-行为上报", ["行为上报"])
            result["behavior"] = s

    out = {
        "concurrency": args.concurrency,
        "scenarios": result,
    }

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n已写入 {outp}")


if __name__ == "__main__":
    main()
