"""重排 artifacts 里的 RecDCL 嵌入行序（修 item_emb 错位，不需 GPU / 重训）。

问题
----
``serving/offline/train_recdcl.py`` 直接把嵌入矩阵切掉第 0 行（[PAD]）当作
processed 顺序，隐含假设「内部 ID = processed idx + 1」。RecBole 的 ``pd.factorize``
（recbole/data/dataset/dataset.py::_remap）按 token **首次出现顺序**编号，物品 token
在 inter 文件里并非升序，因此 item_emb 的行号与 processed item_idx 不对应；
用户 token 恰好升序，user_emb 才侥幸对齐。

做法
----
嵌入矩阵第 n 行 = 内部 ID n = factorize 序号 + 1。按 train→val→test 的首次出现
顺序重建 token → 行号，再把旧矩阵重排成 processed 顺序。不需要 checkpoint。

输出
----
``--out`` 目录下 user_emb.npy / item_emb.npy / recalibration.json（含输入 sha256、
排列统计、抽样自检指标）。不修改 artifacts/v1/ 本身。

用法
    python3 scripts/recalibrate_artifact_emb.py --art artifacts/v1 \
        --out results/cascade/emb_recalibrated --limit 1000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

N_USERS, N_ITEMS = 50985, 25848
BENCH_ORDER = ("train", "val", "test")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def token_row_map(rb_dir: Path, field: str, n_expected: int) -> np.ndarray:
    """processed idx → 嵌入矩阵行号（= factorize 序号 + 1）。"""
    seen: set[int] = set()
    order: list[int] = []
    for split in BENCH_ORDER:
        path = rb_dir / f"IS.{split}.inter"
        df = pd.read_csv(path, sep="\t", dtype=str)
        col = next(c for c in df.columns if c.startswith(field))
        for tok in df[col].to_numpy():
            v = int(tok)
            if v not in seen:
                seen.add(v)
                order.append(v)
    if len(order) != n_expected:
        raise ValueError(f"{field}: inter 文件里出现 {len(order)} 个 token，期望 {n_expected}")
    row = np.empty(n_expected, dtype=np.int64)
    row[np.asarray(order, dtype=np.int64)] = np.arange(1, len(order) + 1, dtype=np.int64)
    if row.min() != 1 or len(set(row.tolist())) != n_expected:
        raise ValueError(f"{field}: 行号映射不自洽")
    return row


def load_splits(processed: Path):
    cols = ["user_idx", "item_idx", "rating", "timestamp"]
    train = pd.read_parquet(processed / "train.parquet", columns=cols)
    val = pd.read_parquet(processed / "val.parquet", columns=cols)
    test = pd.read_parquet(processed / "test.parquet", columns=cols)
    return train, val, test


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--art", type=Path, default=REPO / "artifacts" / "v1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", default="IS")
    ap.add_argument("--limit", type=int, default=1000, help="自检抽样用户数，0 表示跳过自检")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    processed = REPO / "data" / "processed" / args.dataset
    rb_dir = REPO / "data" / "recbole" / args.dataset

    item_row = token_row_map(rb_dir, "item_id", N_ITEMS)
    user_row = token_row_map(rb_dir, "user_id", N_USERS)

    item_raw = np.load(args.art / "item_emb.npy")
    user_raw = np.load(args.art / "user_emb.npy")
    if item_raw.shape != (N_ITEMS, 64) or user_raw.shape != (N_USERS, 64):
        raise ValueError(f"嵌入形状异常：item {item_raw.shape}, user {user_raw.shape}")

    item_fixed = item_raw[item_row - 1].astype(np.float32)
    user_fixed = user_raw[user_row - 1].astype(np.float32)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "item_emb.npy", item_fixed)
    np.save(args.out / "user_emb.npy", user_fixed)

    info = {
        "source_artifacts": str(args.art),
        "source_sha256": {
            "item_emb.npy": sha256(args.art / "item_emb.npy"),
            "user_emb.npy": sha256(args.art / "user_emb.npy"),
        },
        "item_permutation": {
            "identity": bool(np.array_equal(item_row, np.arange(1, N_ITEMS + 1))),
            "first_8_rows_for_processed_0_7": item_row[:8].tolist(),
            "n_fixed_positions": int((item_row != np.arange(1, N_ITEMS + 1)).sum()),
        },
        "user_permutation": {
            "identity": bool(np.array_equal(user_row, np.arange(1, N_USERS + 1))),
        },
        "note": "行号 = RecBole 内部 ID = train→val→test 首次出现序号 + 1；见 docs/plan/cascade_eval_plan_20261226.md §2",
    }

    # ---- 自检：重排前 / 后的主路与 HMRC 指标（抽样，全量 RRF 口径）
    if args.limit > 0:
        import scipy.sparse as sp

        sys.path.insert(0, str(REPO / "serving"))
        from core.recall import recall_aux, recall_main, rrf_fusion

        train, val, test = load_splits(processed)
        shield: dict[int, np.ndarray] = {}
        for df in (train, val):
            for u, i in zip(df.user_idx.to_numpy(), df.item_idx.to_numpy()):
                shield.setdefault(int(u), []).append(int(i))
        shield = {u: np.asarray(v, dtype=np.int64) for u, v in shield.items()}

        pop = np.zeros(N_ITEMS)
        for df in (train, val):
            np.add.at(pop, df.item_idx.to_numpy(), 1.0)
        pop_order = np.empty(N_ITEMS, dtype=np.int64)
        pop_order[np.argsort(-pop, kind="stable")] = np.arange(N_ITEMS)

        knn = sp.load_npz(args.art / "itemknn_sim.npz")
        target = test.drop_duplicates("user_idx").set_index("user_idx")["item_idx"].astype(int)
        pool = [u for u in target.index if u in shield]
        rng = np.random.default_rng(args.seed)
        sample = np.array(sorted(rng.choice(pool, size=min(args.limit, len(pool)), replace=False)))

        def rank_of(scores: np.ndarray, t: int, u: int) -> int:
            s = scores.copy()
            s[shield[u]] = -np.inf
            st = s[t]
            better = int((s > st).sum())
            eq = s == st
            eq[t] = False
            if eq.any():
                better += int((pop_order[np.flatnonzero(eq)] < pop_order[t]).sum())
            return 1 + better

        def metrics(ranks):
            r = np.asarray(ranks, dtype=float)
            out = {}
            for k in (10, 20):
                hit = r <= k
                out[f"NDCG@{k}"] = round(float(np.where(hit, 1.0 / np.log2(r + 1), 0.0).mean()), 6)
                out[f"Recall@{k}"] = round(float(hit.mean()), 6)
            return out

        res: dict[str, dict] = {}
        for tag, ie, ue in (("raw", item_raw, user_raw), ("fixed", item_fixed, user_fixed)):
            r_main, r_hmrc = [], []
            for u in sample:
                u = int(u)
                h = shield[u]
                t = int(target.loc[u])
                sm = recall_main(ue[u], ie, set(h.tolist()))
                sa = recall_aux(h, knn, set(h.tolist()))
                _, _, rrf, _ = rrf_fusion(sm, sa, k=60, M=N_ITEMS)
                r_main.append(rank_of(sm, t, u))
                r_hmrc.append(rank_of(rrf, t, u))
            res[tag] = {"n_users": int(len(sample)), "main_only": metrics(r_main),
                        "hmrc_rrf": metrics(r_hmrc)}
        info["self_check"] = res
        print(json.dumps(res, ensure_ascii=False, indent=2))

        chk = res["fixed"]["main_only"]["NDCG@20"]
        if res["raw"]["main_only"]["NDCG@20"] != 0.0 or chk < 0.01:
            raise SystemExit(
                f"自检未通过：raw main NDCG@20={res['raw']['main_only']['NDCG@20']}, "
                f"fixed={chk}（期望 raw=0、fixed≈0.02）")

    (args.out / "recalibration.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ 已写入 {args.out}（item 错位位置 {info['item_permutation']['n_fixed_positions']} 个）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())