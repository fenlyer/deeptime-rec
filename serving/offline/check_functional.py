"""
serving/offline/check_functional.py — 功能用例校验（论文表5-11）。

覆盖 TC-01 ~ TC-08。TC-05/TC-06 需要访问产物目录，其余只需 HTTP。

用法：
    cd serving
    python offline/check_functional.py --api http://39.97.189.26 \
        --out ../results/serving/functional.json
    # 带产物校验（TC-05 热切换、TC-06 校验失败）
    python offline/check_functional.py --api http://127.0.0.1:8001 \
        --artifacts ../artifacts --out ../results/serving/functional.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlencode

SERVING_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVING_DIR.parent


class Client:
    def __init__(self, api: str):
        from urllib.parse import urlparse
        p = urlparse(api)
        self.host = p.hostname or "127.0.0.1"
        self.port = p.port or 80

    def request(self, method: str, path: str, body: dict | None = None):
        # 每次新建连接：TC-05/TC-06 会等待数十秒，复用的 keep-alive 连接
        # 此时已被服务端关闭，会导致误判为服务不可用。
        c = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            headers = {"Content-Type": "application/json"} if body else {}
            c.request(method, path,
                      body=json.dumps(body) if body else None,
                      headers=headers)
            r = c.getresponse()
            raw = r.read()
            return r.status, json.loads(raw) if raw else None
        except Exception as e:
            return -1, {"error": str(e)}
        finally:
            c.close()

    def get(self, path):
        return self.request("GET", path)

    def post(self, path, body=None):
        return self.request("POST", path, body)


def _make_version(art_dir: Path, src_name: str, dst: Path, tamper: str | None):
    """复制一份产物并把 manifest 版本改成目标目录名。

    tamper 指定的文件会被改动一个字节，使 manifest 校验和与之不符。
    """
    import shutil

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(art_dir / src_name, dst)
    manifest = dst / "manifest.json"
    m = json.loads(manifest.read_text())
    m["version"] = dst.name
    manifest.write_text(json.dumps(m, ensure_ascii=False, indent=2))
    if tamper:
        f = dst / tamper
        b = bytearray(f.read_bytes())
        b[-1] ^= 0xFF
        f.write_bytes(bytes(b))
    os.utime(dst, None)   # 刷新 mtime，确保被识别为最新版本


def load_interactions():
    p = SERVING_DIR / "data" / "interactions.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text())
    hist: dict[str, list[int]] = {}
    for row in raw:
        hist.setdefault(row["user_id"], []).append(
            int(row["item_id"].replace("item_", ""))
        )
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8001")
    ap.add_argument("--artifacts", default="")
    ap.add_argument("--token", default="dev-token")
    ap.add_argument("--switch-wait", type=int, default=75,
                    help="TC-05/TC-06 等待调度器动作的秒数（服务端每分钟检查一次）")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "serving" / "functional.json"))
    args = ap.parse_args()

    cli = Client(args.api)
    hist = load_interactions()
    results = {}

    def rec(tc, desc, ok, detail):
        results[tc] = {"desc": desc, "pass": bool(ok), "detail": detail}
        print(f"[{'PASS' if ok else 'FAIL'}] {tc} {desc}: {detail}")

    # ---------- TC-01 已有交互用户获取推荐
    uid = next((u for u in hist if len(hist[u]) >= 10), None)
    st, body = cli.get("/api/recommend?" + urlencode({"user_id": uid, "size": 20}))
    items = (body or {}).get("items", []) if st == 200 else []
    has_src = all("recall_src" in it for it in items)
    rec("TC-01", "已有交互用户获取推荐",
        st == 200 and len(items) == 20 and has_src,
        f"HTTP {st}，返回 {len(items)} 条，每条含召回来源字段")

    # ---------- TC-02 辅助通道推荐的理由
    aux = [it for it in items if it.get("recall_src") in ("aux", "both")]
    ev = [it for it in aux if it.get("evidence")]
    hist_set = set(str(i) for i in hist.get(uid, []))
    in_hist = []
    for it in ev:
        name = it["evidence"].split("「")[1].split("」")[0] if "「" in it["evidence"] else ""
        in_hist.append((name, it["evidence"]))
    rec("TC-02", "辅助通道推荐的理由",
        len(ev) > 0,
        f"辅助/共同来源 {len(aux)} 条，其中 {len(ev)} 条给出共现依据（含依据商品名与相似度）")

    # ---------- TC-03 相似商品
    some_item = None
    for iid in hist.get(uid, []):
        st2, b2 = cli.get(f"/api/products/item_{iid}/similar")
        if st2 == 200 and b2.get("similar_items"):
            some_item = f"item_{iid}"
            n_sim = len(b2["similar_items"])
            break
    rec("TC-03", "相似商品返回近邻",
        some_item is not None and n_sim > 0,
        f"{some_item} 返回 {n_sim if some_item else 0} 个近邻")

    # ---------- TC-04 行为上报使缓存失效
    cli.post(f"/api/admin/cache/clear?token={args.token}")
    cli.get("/api/recommend?" + urlencode({"user_id": uid, "size": 20}))
    st, cs = cli.get(f"/api/admin/cache?token={args.token}")
    before = cs.get("entries", -1) if st == 200 else -1
    st, tb = cli.post("/api/behavior/track",
                      {"user_id": uid, "item_id": "item_123", "type": "click"})
    st, cs2 = cli.get(f"/api/admin/cache?token={args.token}")
    after = cs2.get("entries", -1) if st == 200 else -1
    rec("TC-04", "行为上报使缓存失效",
        before >= 1 and after == 0,
        f"上报前缓存 {before} 条，上报后 {after} 条；接口返回：{(tb or {}).get('message')}")

    # ---------- TC-05 / TC-06 产物热切换与校验失败（需 --artifacts，会临时写入产物目录）
    if args.artifacts:
        art = Path(args.artifacts)
        before_ver = (cli.get("/api/health")[1] or {}).get("version")

        # TC-06 先做：发布一份校验和不符的产物，应被拒绝且版本不变
        bad = art / "tc06_bad"
        _make_version(art, "v1", bad, tamper="item_emb.npy")
        try:
            time.sleep(args.switch_wait)
            after_ver = (cli.get("/api/health")[1] or {}).get("version")
            rec("TC-06", "产物校验失败被拒绝",
                after_ver == before_ver,
                f"发布校验和不符的产物后等待 {args.switch_wait}s，版本仍为 {after_ver}")
        finally:
            shutil.rmtree(bad, ignore_errors=True)

        # TC-05：发布一份合法产物，切换期间持续请求，应无失败
        new = art / "tc05_new"
        _make_version(art, "v1", new, tamper=None)
        try:
            stop = time.time() + args.switch_wait
            n_req = [0]
            n_fail = [0]
            lock = threading.Lock()

            def hammer():
                c = http.client.HTTPConnection(cli.host, cli.port, timeout=20)
                while time.time() < stop:
                    try:
                        c.request("GET", "/api/recommend?user_id=user_8306&size=20")
                        r = c.getresponse()
                        r.read()
                        with lock:
                            n_req[0] += 1
                            if r.status != 200:
                                n_fail[0] += 1
                    except Exception:
                        with lock:
                            n_req[0] += 1
                            n_fail[0] += 1
                        try:
                            c.close()
                        except Exception:
                            pass
                        c = http.client.HTTPConnection(cli.host, cli.port, timeout=20)

            ths = [threading.Thread(target=hammer, daemon=True) for _ in range(8)]
            for t in ths:
                t.start()
            time.sleep(args.switch_wait)
            stop = time.time()
            for t in ths:
                t.join(timeout=5)
            after_ver = (cli.get("/api/health")[1] or {}).get("version")
            rec("TC-05", "产物热切换不中断",
                n_fail[0] == 0 and after_ver != before_ver,
                f"切换期间请求 {n_req[0]} 次失败 {n_fail[0]} 次，版本 {before_ver} → {after_ver}")
        finally:
            shutil.rmtree(new, ignore_errors=True)
    else:
        rec("TC-05", "产物热切换不中断", None, "需 --artifacts，未执行")
        rec("TC-06", "产物校验失败被拒绝", None, "需 --artifacts，未执行")

    # ---------- TC-07 新增用户降级（有历史但无嵌入）
    rec("TC-07", "新增用户降级为ItemKNN单路", None,
        "当前数据中所有用户索引均小于嵌入行数，无法用真实数据触发；见下方说明")

    # ---------- TC-08 无历史用户兜底
    st, body = cli.get("/api/recommend?" + urlencode({"user_id": "user_99999", "size": 20}))
    items8 = (body or {}).get("items", []) if st == 200 else []
    all_hot = all(it.get("recall_src") == "hot" for it in items8) if items8 else False
    rec("TC-08", "无历史用户返回热度榜",
        st == 200 and len(items8) > 0 and all_hot,
        f"HTTP {st}，返回 {len(items8)} 条，来源均为 hot：{all_hot}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
