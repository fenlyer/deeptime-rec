"""
scripts/collect_latency.py — 采集在线链路延迟分解（论文表5-9）。

做法：
1. 对 N 个用户逐个打 /api/recommend（可先清缓存保证未命中）；
2. 从服务端 stdout 的 [latency] 行解析各步骤耗时；
3. 聚合 P50/P95/P99，输出 JSON。

用法：
    # 本地/ECS 均可用，--api 指向服务地址，--log 指向服务端日志文件
    python scripts/collect_latency.py \
        --api http://127.0.0.1:8000 \
        --log /opt/logs/backend/access.log \
        --n-users 200 \
        --out results/serving/latency.json

注意：
- 服务端每条 [latency] 一行；脚本按请求顺序对应日志新增行。
- 只在单并发下采集，用于延迟分解；并发压测见 JMeter（表5-10）。
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import urlencode, urlparse

LATENCY_RE = re.compile(
    r"\[latency\] user=(?P<user>\S+) total=(?P<total>[\d.]+)ms "
    r"cache=(?P<cache>[\d.]+)ms(?: hit=(?P<hit>[01]))?"
)

# 分步骤字段（未命中时才有）
STEP_FIELDS = {
    "cache_lookup_ms": "cache",
    "read_history_ms": "history",
    "recall_main_ms": "recall_main",
    "recall_aux_ms": "recall_aux",
    "rrf_fusion_ms": "fusion",
    "rank_ms": "rank",
    "reason_assembly_ms": "reason",
}


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p50": round(pct(values, 50), 3),
        "p95": round(pct(values, 95), 3),
        "p99": round(pct(values, 99), 3),
        "mean": round(statistics.fmean(values), 3),
        "max": round(max(values), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--log", required=True, help="服务端 stdout 日志文件路径")
    ap.add_argument("--n-users", type=int, default=200)
    ap.add_argument("--size", type=int, default=20)
    ap.add_argument("--clear-cache", action="store_true", default=True,
                    help="每次请求前清缓存，保证未命中")
    ap.add_argument("--token", default="dev-token")
    ap.add_argument("--log", default="/opt/logs/backend/access.log",
                    help="服务端 stdout 日志路径；配 --log-remote 可从远端拉取")
    ap.add_argument("--log-remote", default="",
                    help="远端日志，格式 host:/path；设置后采集完用 scp 拉回本地")
    ap.add_argument("--ssh-user", default="root")
    ap.add_argument("--out", default="results/serving/latency.json")
    args = ap.parse_args()

    parsed = urlparse(args.api)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # 远端日志：先截断以只采集本次新增
    if args.log_remote:
        remote, remote_path = args.log_remote.split(":", 1)
        ssh_host = f"{args.ssh_user}@{remote}"
        import subprocess
        subprocess.run(["ssh", ssh_host, f"truncate -s 0 {remote_path}"],
                       check=True, capture_output=True)
        log_path.write_text("")   # 本地占位，采集后拉回
        start_offset = 0
    else:
        start_offset = log_path.stat().st_size if log_path.exists() else 0

    def request(method: str, path: str):
        conn = http.client.HTTPConnection(host, port, timeout=30)
        try:
            conn.request(method, path)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def get(path: str):
        return request("GET", path)

    # 取用户列表
    status, body = get("/api/users")
    if status != 200:
        print(f"取用户列表失败：HTTP {status}", file=sys.stderr)
        sys.exit(1)
    users = [u["id"] for u in json.loads(body)]
    users = users[: args.n_users]
    print(f"待采集用户：{len(users)}")

    t_wall = []
    for i, uid in enumerate(users):
        if args.clear_cache:
            request("POST", f"/api/admin/cache/clear?token={args.token}")
        path = "/api/recommend?" + urlencode({"user_id": uid, "size": args.size})
        t0 = time.perf_counter()
        status, body = get(path)
        dt = (time.perf_counter() - t0) * 1000
        if status != 200:
            print(f"[warn] {uid} HTTP {status}", file=sys.stderr)
            continue
        t_wall.append(dt)
        if (i + 1) % 50 == 0:
            print(f"  已采集 {i + 1}/{len(users)}")

    # 从远端拉日志（本地服务时此步无操作）
    if args.log_remote:
        import subprocess
        remote, remote_path = args.log_remote.split(":", 1)
        ssh_host = f"{args.ssh_user}@{remote}"
        subprocess.run(["scp", f"{ssh_host}:{remote_path}", str(log_path)],
                       check=True, capture_output=True)
        print(f"已从 {args.log_remote} 拉取日志，{log_path.stat().st_size} 字节")

    # 解析日志新增部分
    with open(log_path, "rb") as f:
        f.seek(start_offset)
        new_text = f.read().decode("utf-8", errors="replace")

    rows = []
    for line in new_text.splitlines():
        m = LATENCY_RE.search(line)
        if m and (m.group("hit") in (None, "0")):
            rows.append({
                "user": m.group("user"),
                "total": float(m.group("total")),
                "cache": float(m.group("cache")),
            })

    # 分步骤值需要单独解析（同一行后半段）
    step_values: dict[str, list[float]] = {k: [] for k in STEP_FIELDS}
    totals = []
    for line in new_text.splitlines():
        if "[latency]" not in line or "hit=1" in line:
            continue
        mt = re.search(r"total=([\d.]+)ms", line)
        if mt:
            totals.append(float(mt.group(1)))
        for field, tag in STEP_FIELDS.items():
            mf = re.search(rf"\b{tag}=([\d.]+)ms", line)
            if mf:
                step_values[field].append(float(mf.group(1)))

    out = {
        "n_requests": len(totals),
        "wall_clock_ms": summarize(t_wall),
        "total_ms": summarize(totals),
        "steps": {k: summarize(v) for k, v in step_values.items()},
    }

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2))

    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n已写入 {outp}")


if __name__ == "__main__":
    main()
