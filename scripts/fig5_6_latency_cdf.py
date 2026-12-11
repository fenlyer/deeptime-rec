"""
scripts/fig5_6_latency_cdf.py — 图5-6 在线链路端到端延迟分布。

输入：服务端 stdout 日志中的 [latency] 行（缓存未命中请求）。
输出：figures/thesis/fig5_6_latency_cdf.{svg,png}
      results/serving/latency_samples.json（原始样本，供表C-1 对照）

用法：
    # 从本地已拉取的日志取样本
    python scripts/fig5_6_latency_cdf.py --log /tmp/ecs_access.log

    # 直接从 ECS 拉日志并采集
    python scripts/fig5_6_latency_cdf.py --api http://39.97.189.26 \
        --log-remote 39.97.189.26:/opt/logs/backend/access.log --n-users 500
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from plot_style import apply_style, save_fig  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# 论文其余插图多为横向、插入宽度约 12cm，这里按同一比例出图，
# 保证插入后字号不变形。
FIG_W_CM = 12.0
FIG_H_CM = 7.2

LATENCY_RE = re.compile(r"\[latency\] user=(?P<user>\S+) total=(?P<total>[\d.]+)ms")
TARGET_MS = 80.0


def parse_samples(log_path: Path) -> list[float]:
    out = []
    for line in log_path.read_text(errors="replace").splitlines():
        if "[latency]" not in line or "hit=1" in line:
            continue
        m = LATENCY_RE.search(line)
        if m:
            out.append(float(m.group("total")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/tmp/ecs_access.log")
    ap.add_argument("--log-remote", default="")
    ap.add_argument("--ssh-user", default="root")
    ap.add_argument("--n-users", type=int, default=500)
    ap.add_argument("--out-json", default=str(REPO / "results" / "serving" / "latency_samples.json"))
    args = ap.parse_args()

    log_path = Path(args.log)

    if args.log_remote:
        remote, remote_path = args.log_remote.split(":", 1)
        ssh = f"{args.ssh_user}@{remote}"
        subprocess.run(["ssh", ssh, f"truncate -s 0 {remote_path}"], check=True, capture_output=True)
        sys.path.insert(0, str(REPO / "scripts"))
        # 采集：清缓存后逐用户请求
        import http.client
        from urllib.parse import urlencode, urlparse
        p = urlparse(args.api)
        host, port = p.hostname or "127.0.0.1", p.port or 80

        def req(method, path):
            c = http.client.HTTPConnection(host, port, timeout=30)
            try:
                c.request(method, path)
                r = c.getresponse()
                return r.status, r.read()
            finally:
                c.close()

        st, body = req("GET", "/api/users?limit=1000")
        users = [u["id"] for u in json.loads(body)][: args.n_users]
        for i, uid in enumerate(users):
            req("POST", f"/api/admin/cache/clear?token=dev-token")
            req("GET", "/api/recommend?" + urlencode({"user_id": uid, "size": 20}))
            if (i + 1) % 100 == 0:
                print(f"  已采集 {i + 1}/{len(users)}")
        subprocess.run(["scp", f"{ssh}:{remote_path}", str(log_path)], check=True, capture_output=True)

    samples = parse_samples(log_path)
    if not samples:
        print(f"未从 {log_path} 解析到样本", file=sys.stderr)
        sys.exit(1)
    samples.sort()
    n = len(samples)

    def pct(q):
        """线性插值分位数，与 collect_latency.py 的口径一致，保证图与表数字相同。"""
        k = (n - 1) * q
        lo = int(k)
        hi = min(lo + 1, n - 1)
        return samples[lo] + (samples[hi] - samples[lo]) * (k - lo)

    p50, p95, p99 = pct(0.50), pct(0.95), pct(0.99)
    print(f"样本 {n} 个：P50={p50:.2f}ms  P95={p95:.2f}ms  P99={p99:.2f}ms")

    # 落盘原始样本
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "n": n,
        "source": args.log_remote or str(log_path),
        "p50_ms": p50, "p95_ms": p95, "p99_ms": p99,
        "max_ms": samples[-1],
        "target_ms": TARGET_MS,
        "samples_ms": samples,
    }, ensure_ascii=False, indent=2))
    print(f"原始样本已写入 {out_json}")

    # ---- 绘图
    apply_style()
    fig, ax = plt.subplots(figsize=(FIG_W_CM / 2.54, FIG_H_CM / 2.54))

    ys = [(i + 1) / n * 100 for i in range(n)]
    ax.plot(samples, ys, color="#4C6EF5", label="经验累积分布")

    # 目标线与分位线；数值统一放进图例，避免标注互相压字
    ax.axvline(TARGET_MS, color="#C92A2A", linestyle="--", linewidth=1.0,
               label=f"设计目标 P99={TARGET_MS:.0f}ms")
    ax.axvline(p50, color="#2F9E44", linestyle=":", linewidth=0.9,
               label=f"实测 P50={p50:.1f}ms")
    ax.axvline(p95, color="#F08C00", linestyle=":", linewidth=0.9,
               label=f"实测 P95={p95:.1f}ms")
    ax.axvline(p99, color="#C92A2A", linestyle=":", linewidth=0.9,
               label=f"实测 P99={p99:.1f}ms")

    ax.set_xlabel("端到端延迟（ms）")
    ax.set_ylabel("累积占比（%）")
    ax.set_ylim(0, 102)
    ax.set_xlim(0, max(samples[-1] * 1.05, TARGET_MS * 1.25))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
              fontsize=7.5, handlelength=1.6, columnspacing=1.2)

    written = save_fig(fig, REPO / "figures" / "thesis" / "fig5_6_latency_cdf")
    print("已写出:", ", ".join(str(w.relative_to(REPO)) for w in written))


if __name__ == "__main__":
    main()
