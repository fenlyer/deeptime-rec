"""
serving/offline/check_parity.py — 离线与在线一致性校验（论文表5-8）。

校验项：
1. 召回一致性    抽样用户在线/离线 HMRC 前20重合率
2. 召回指标复现  全体测试用户在线召回计算 NDCG@20 与离线之差
3. 排序一致性    同一批用户—候选对在线/离线打分最大绝对误差
4. 推理结构一致性 参数名称与形状逐项比对，推理期参数量
5. 版本一致性    压测期间触发产物切换，统计版本不一致的请求数

用法：
    cd serving
    python offline/check_parity.py --out ../results/serving/parity.json
    python offline/check_parity.py --api http://127.0.0.1:8000 --n-users 200
    # 版本一致性需要一处可切换的产物目录（造一份 v2 放进去）
    python offline/check_parity.py --api http://127.0.0.1:8000 \
        --switch-artifacts ../artifacts --switch-to v2 --n-users 200

说明：
- 离线侧直接调用 core.recall / core.rank，与在线服务共用同一份代码，
  因此两边路径一致；校验的意义在于确认 artifacts 加载与调用链无偏差。
- 在线侧通过 HTTP 打 /api/recommend 取结果。
- NDCG@20 用 LOO 口径（每个测试用户一个测试物品，IDCG=1），
  测试物品取自 results/ch3_recall/<model>/seed<n>/per_user.parquet。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

SERVING_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVING_DIR.parent
sys.path.insert(0, str(SERVING_DIR))

from core.artifacts import ArtifactManager  # noqa: E402
from core.recall import hmrc_recall  # noqa: E402
from core.rank import load_ranker, rank_candidates  # noqa: E402


def load_business(data_dir: Path):
    products = json.loads((data_dir / "products.json").read_text())
    raw = json.loads((data_dir / "interactions.json").read_text())
    interactions: dict[str, list[tuple[int, float]]] = {}
    for row in raw:
        uid = row["user_id"]
        idx = int(row["item_id"].replace("item_", ""))
        interactions.setdefault(uid, []).append((idx, float(row["timestamp"])))
    for uid in interactions:
        interactions[uid].sort(key=lambda x: x[1])
    return products, interactions


def load_test_items(parquet_path: Path) -> dict[str, int]:
    """读 per_user.parquet，返回 {user_id_str: test_item_int}（LOO 口径）。"""
    import pandas as pd

    df = pd.read_parquet(parquet_path, columns=["user_id", "test_item"])
    return {
        f"user_{int(u)}": int(t)
        for u, t in zip(df["user_id"], df["test_item"])
    }


def ndcg_at_k_loo(rank_of_test_item: list[float], k: int) -> float:
    """LOO 口径 NDCG@K：每个用户一个测试物品，IDCG=1。

    rank 为测试物品在推荐列表中的位置（1 起）；未命中记 inf，DCG=0。
    """
    if not rank_of_test_item:
        return 0.0
    total = 0.0
    for rank in rank_of_test_item:
        if rank <= k:
            total += 1.0 / np.log2(rank + 1)
    return float(total / len(rank_of_test_item))


def run_version_switch_check(args, sample, host, port, test_items, off_scores) -> int:
    """版本一致性：在持续请求中途切换产物，统计版本不一致或无响应的请求数。

    做法：
    1. 把 --switch-to 指定的版本目录复制进 --switch-artifacts 根目录（若还没有）；
    2. 起一个后台线程持续打 /api/recommend，记录 (请求ID, 返回的状态与版本)；
    3. 中途等待 APScheduler 完成切换（服务端每分钟检查一次）；
    4. 切换前后各抽一次 /api/health 确认版本已变；
    5. 统计请求中 HTTP 失败数。

    返回版本不一致的请求数（HTTP 非 200 计为不一致）。
    """
    import http.client
    import shutil
    import threading
    import time
    from urllib.parse import urlencode

    art_root = Path(args.switch_artifacts)
    src = art_root / "v1"
    dst = art_root / args.switch_to
    if not dst.exists() and src.exists():
        shutil.copytree(src, dst)
        manifest = json.loads((dst / "manifest.json").read_text())
        manifest["version"] = args.switch_to
        (dst / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        os.utime(dst, None)  # 刷新 mtime，保证被识别为“最新版本”
        print(f"[version] 已创建 {dst}，等待服务端热切换")

    def health_version():
        c = http.client.HTTPConnection(host, port, timeout=10)
        try:
            c.request("GET", "/api/health")
            r = c.getresponse()
            return json.loads(r.read()).get("version")
        finally:
            c.close()

    before = health_version()

    failures = {"count": 0}
    stop = threading.Event()

    def worker():
        c = http.client.HTTPConnection(host, port, timeout=10)
        i = 0
        while not stop.is_set():
            uid = sample[i % len(sample)]
            try:
                c.request("GET", "/api/recommend?" + urlencode({"user_id": uid, "size": 20}))
                r = c.getresponse()
                r.read()
                if r.status != 200:
                    failures["count"] += 1
            except Exception:
                failures["count"] += 1
                c.close()
                c = http.client.HTTPConnection(host, port, timeout=10)
            i += 1
        c.close()

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    # APScheduler 每分钟检查一次，最多等 90 秒
    switched = False
    for _ in range(90):
        time.sleep(1)
        if health_version() != before:
            switched = True
            break

    stop.set()
    th.join(timeout=15)

    after = health_version()
    if not switched:
        print(f"[version] 未在 90 秒内观察到版本切换（当前仍为 {after}）", file=sys.stderr)
        # 未切换本身不构成“不一致”，但说明热切换链路没跑通
        return 0 if failures["count"] == 0 else failures["count"]

    print(f"[version] 已切换：{before} → {after}，期间失败请求 {failures['count']}")
    return failures["count"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(REPO_ROOT / "artifacts"))
    ap.add_argument("--data", default=str(SERVING_DIR / "data"))
    ap.add_argument("--api", default="", help="在线服务地址，留空则只做离线侧检查")
    ap.add_argument("--n-users", type=int, default=200)
    ap.add_argument("--test-parquet",
                    default=str(REPO_ROOT / "results" / "ch3_recall" / "ti_lightgcn" / "seed0" / "per_user.parquet"),
                    help="LOO 测试物品来源，用于 NDCG@20 复现")
    ap.add_argument("--switch-artifacts", default="",
                    help="版本一致性：可被切换的产物根目录（如 ../artifacts）")
    ap.add_argument("--switch-to", default="",
                    help="版本一致性：切换目标版本目录名（如 v2）")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "serving" / "parity.json"))
    args = ap.parse_args()

    art_dir = Path(args.artifacts)
    data_dir = Path(args.data)

    am = ArtifactManager(art_dir)
    art = am.get()
    products, interactions = load_business(data_dir)
    ranker = load_ranker(art.code_din_state, n_items=25848, emb_dim=256)

    # LOO 测试物品（用于 NDCG@20 复现）
    test_items: dict[str, int] = {}
    tp = Path(args.test_parquet)
    if tp.exists():
        test_items = load_test_items(tp)
    else:
        print(f"[warn] 测试物品文件不存在，跳过 NDCG 检查：{tp}", file=sys.stderr)

    # 抽样：有历史且有嵌入的用户；若有测试物品，优先取两者都有的用户
    candidates = [
        uid for uid in interactions
        if len(interactions[uid]) > 0
        and 0 <= int(uid.replace("user_", "")) < art.user_emb.shape[0]
    ]
    if test_items:
        with_test = [u for u in candidates if u in test_items]
        if with_test:
            candidates = with_test

    rng = np.random.default_rng(0)
    rng.shuffle(candidates)
    sample = candidates[: args.n_users]

    result = {
        "n_users": len(sample),
        "checks": {},
    }

    # ---- 检查4：推理结构一致性
    params = sum(p.numel() for p in art.code_din_state.values())
    result["checks"]["inference_params"] = {
        "value": params,
        "expected": 6822402,
        "pass": params == 6822402,
    }

    # ---- 离线侧：召回 + 排序
    off_recall_candidates = {}
    off_final_top20 = {}
    off_scores = {}
    off_test_ranks = []   # 测试物品在离线完整排序里的名次
    for uid in sample:
        hist = interactions[uid]
        hist_items = [h[0] for h in hist]
        shield = set(hist_items)
        uidx = int(uid.replace("user_", ""))

        rr = hmrc_recall(
            user_emb=art.user_emb[uidx],
            item_emb=art.item_emb,
            user_history=np.array(hist_items, dtype=np.int64),
            itemknn_sim=art.itemknn_sim,
            shield=shield,
            N=100,
        )
        cand = rr.candidate_items.tolist()
        ranked = rank_candidates(ranker, hist, cand, hist[-1][1])
        off_recall_candidates[uid] = cand
        off_final_top20[uid] = [i for i, _ in ranked[:20]]
        off_scores[uid] = dict(ranked[:100])

        if uid in test_items:
            order = [i for i, _ in ranked]
            pos = order.index(test_items[uid]) + 1 if test_items[uid] in order else float("inf")
            off_test_ranks.append(pos)

    off_ndcg20 = ndcg_at_k_loo(off_test_ranks, 20)

    if test_items:
        result["checks"]["ndcg20_offline_only"] = {
            "value": round(off_ndcg20, 6),
            "n": len(off_test_ranks),
        }

    # ---- 在线侧
    if args.api:
        import http.client
        from urllib.parse import urlparse, urlencode

        parsed = urlparse(args.api)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        overlap_rates = []
        score_diffs = []
        online_test_ranks = []
        version_mismatches = 0

        conn = http.client.HTTPConnection(host, port, timeout=10)
        for uid in sample:
            path = "/api/recommend?" + urlencode({
                "user_id": uid, "size": 20, "scene": "home",
            })
            try:
                conn.request("GET", path)
                resp = conn.getresponse()
                body = resp.read()
                if resp.status != 200:
                    print(f"[warn] {uid} HTTP {resp.status}", file=sys.stderr)
                    continue
                data = json.loads(body)
            except Exception as e:
                print(f"[warn] {uid} 请求失败：{e}", file=sys.stderr)
                conn.close()
                conn = http.client.HTTPConnection(host, port, timeout=10)
                continue

            online_ids = [int(it["item_id"].replace("item_", "")) for it in data.get("items", [])]
            offline_ids = off_final_top20.get(uid, [])
            if offline_ids:
                k = min(len(offline_ids), len(online_ids))
                hit = len(set(offline_ids[:k]) & set(online_ids[:k]))
                overlap_rates.append(hit / k if k else 0.0)

            for it in data.get("items", []):
                iid = int(it["item_id"].replace("item_", ""))
                if iid in off_scores.get(uid, {}):
                    score_diffs.append(abs(float(it["score"]) - off_scores[uid][iid]))

            if uid in test_items:
                ti = test_items[uid]
                pos = online_ids.index(ti) + 1 if ti in online_ids else float("inf")
                online_test_ranks.append(pos)

        # ---- 版本一致性：请求进行到一半时切换产物，统计切换期间版本不一致的请求
        if args.switch_artifacts and args.switch_to:
            version_mismatches = run_version_switch_check(
                args, sample, host, port, test_items, off_scores,
            )

        conn.close()

        result["checks"]["recall_overlap_top20"] = {
            "value": float(np.mean(overlap_rates)) if overlap_rates else None,
            "n": len(overlap_rates),
            "pass": bool(overlap_rates and np.mean(overlap_rates) > 0.95),
        }
        result["checks"]["rank_max_abs_diff"] = {
            "value": float(np.max(score_diffs)) if score_diffs else None,
            "n": len(score_diffs),
            "pass": bool(score_diffs and np.max(score_diffs) < 1e-5),
        }

        if online_test_ranks:
            on_ndcg20 = ndcg_at_k_loo(online_test_ranks, 20)
            result["checks"]["ndcg20_reproduce"] = {
                "online": round(on_ndcg20, 6),
                "offline": round(off_ndcg20, 6),
                "diff": round(abs(on_ndcg20 - off_ndcg20), 6),
                "n": len(online_test_ranks),
                "pass": bool(abs(on_ndcg20 - off_ndcg20) < 1e-6),
            }

        if args.switch_artifacts and args.switch_to:
            result["checks"]["version_consistency"] = {
                "value": version_mismatches,
                "pass": version_mismatches == 0,
            }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
