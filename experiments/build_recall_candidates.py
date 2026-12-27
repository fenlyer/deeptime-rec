"""生成召回候选表（a21 难负采样的输入）。

候选来源必须与线上排序阶段面对的分布一致，且**不能泄漏**：

- ``--history`` 决定用哪几段交互算用户历史（train 或 train+val）；
- ``--recall itemknn`` 用 ItemKNN 共现相似度（只用历史内的边构造，口径天然无争议）；
- ``--recall hmrc`` 用 RecDCL 主路 + ItemKNN 辅路的 RRF 融合（k=60），需要显式给
  ``--user-emb/--item-emb``（**必须是 processed idx 顺序**，由
  ``serving/offline/train_recdcl.py`` 导出；且该 checkpoint 的训练口径要能看到
  对应 split，否则选型阶段会被污染）。

输出 parquet 列：user_idx / item_idx / rank（1 起，按召回名次降序），
外加同名 ``.manifest.json`` 记录来源、输入 sha256 与泄漏自检结果。

用法
    # 训练用：历史=train，候选表给 run_rank.py --hard_neg_path
    python3 experiments/build_recall_candidates.py \
        --out results/cascade_candidates/train_itemknn_top500.parquet \
        --history train --recall itemknn --n 500

    # 验证集选型用（评估 val 目标时的候选）
    python3 experiments/build_recall_candidates.py \
        --out results/cascade_candidates/val_itemknn_top500.parquet \
        --history train --recall itemknn --n 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO), str(REPO / "serving")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rank.data import build_history, merge_histories  # noqa: E402
from serving.core.recall import recall_aux, recall_main, rrf_fusion  # noqa: E402

K_RRF = 60


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_knn(path: Path) -> sp.csr_matrix:
    return sp.load_npz(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--history", default="train", choices=("train", "train+val"),
                    help="算用户历史所用的 split")
    ap.add_argument("--recall", default="itemknn", choices=("itemknn", "hmrc"))
    ap.add_argument("--n", type=int, default=500, help="每用户保留的候选数")
    ap.add_argument("--knn", type=Path, default=REPO / "artifacts" / "v2" / "itemknn_sim.npz")
    ap.add_argument("--user-emb", type=Path, default=None, help="hmrc 需要：processed idx 顺序")
    ap.add_argument("--item-emb", type=Path, default=None)
    ap.add_argument("--limit-users", type=int, default=0, help="只处理前 N 个用户（调试用）")
    ap.add_argument("--chunk", type=int, default=2000)
    args = ap.parse_args()

    if args.recall == "hmrc" and not (args.user_emb and args.item_emb):
        raise SystemExit("--recall hmrc 需要同时给 --user-emb 与 --item-emb")

    d = REPO / "data" / "processed" / "IS"
    cols = ["user_idx", "item_idx", "rating", "timestamp"]
    train = pd.read_parquet(d / "train.parquet", columns=cols)
    val = pd.read_parquet(d / "val.parquet", columns=cols)
    hist_train = build_history(train)
    hist = hist_train if args.history == "train" else merge_histories(hist_train,
                                                                     build_history(val))

    knn = load_knn(args.knn)
    n_items = knn.shape[0]
    user_emb = item_emb = None
    if args.recall == "hmrc":
        user_emb = np.load(args.user_emb)
        item_emb = np.load(args.item_emb)
        if item_emb.shape[0] != n_items:
            raise SystemExit(f"item_emb 行数 {item_emb.shape[0]} != ItemKNN 矩阵 {n_items}")

    users = sorted(hist.keys())
    if args.limit_users:
        users = users[: args.limit_users]
    print(f"[start] history={args.history} recall={args.recall} n={args.n} "
          f"users={len(users)}", flush=True)

    rows_u, rows_i, rows_r = [], [], []
    overlap_hist = 0          # 泄漏自检：候选落在用户历史里的条数，应为 0
    t0 = time.time()
    for c0 in range(0, len(users), args.chunk):
        batch = users[c0:c0 + args.chunk]
        for u in batch:
            h = np.asarray(hist[u][0], dtype=np.int64)
            shield = set(int(x) for x in h.tolist())
            if args.recall == "hmrc":
                s_main = recall_main(user_emb[u], item_emb, shield)
                s_aux = recall_aux(h, knn, shield)
                _, _, scores, _ = rrf_fusion(s_main, s_aux, k=K_RRF, M=n_items)
            else:
                scores = recall_aux(h, knn, shield)
            top = np.argsort(-scores, kind="stable")[: args.n]
            top = top[scores[top] > 0]              # 去掉零分（无信息的尾部）
            rows_u.append(np.full(len(top), u, dtype=np.int32))
            rows_i.append(top.astype(np.int32))
            rows_r.append(np.arange(1, len(top) + 1, dtype=np.int32))
            overlap_hist += int(np.isin(top, h).sum())
        if (c0 // args.chunk) % 5 == 0:
            print(f"  {c0 + len(batch)}/{len(users)}，{time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame({"user_idx": np.concatenate(rows_u),
                       "item_idx": np.concatenate(rows_i),
                       "rank": np.concatenate(rows_r)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    manifest = {
        "out": str(args.out),
        "history": args.history,
        "recall": args.recall,
        "k_rrf": K_RRF if args.recall == "hmrc" else None,
        "n_candidates_per_user": args.n,
        "knn_source": {"path": str(args.knn), "sha256": sha256(args.knn)},
        "inputs": {},
        "rows": int(len(df)),
        "users": int(df.user_idx.nunique()),
        "median_candidates_per_user": float(df.groupby("user_idx").size().median()),
        "leak_check": {
            "candidates_in_own_history": overlap_hist,
            "note": "屏蔽了历史物品后才打分，该值应为 0；非 0 说明候选表不能用",
        },
        "seconds": round(time.time() - t0, 1),
    }
    for p in (args.user_emb, args.item_emb):
        if p:
            manifest["inputs"][p.name] = {"path": str(p), "sha256": sha256(p)}
    mf = args.out.with_suffix(".manifest.json")
    mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    if overlap_hist:
        raise SystemExit(f"泄漏自检未通过：{overlap_hist} 条候选落在用户自己的历史里")
    print(f"\n✓ 已写入 {args.out}（{len(df)} 行）与 {mf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())