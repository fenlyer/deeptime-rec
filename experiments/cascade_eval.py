"""级联（召回 → 排序）评估：HMRC top-N 候选 → CoDe-DIN 重排。

口径（见 docs/plan/cascade_eval_plan_20261226.md）
--------------------------------------------------
- 召回：RecDCL 主路 + ItemKNN 辅路，RRF k=60，**全量排名**，屏蔽 train ∪ val 已交互物品；
  另出一份 serving 在线口径（Top-M=1000 部分排序）作对照 E。
- 候选：召回排序的 top-N；主 N=100（与第四章 1 正+99 负的候选规模一致），另报 N=20。
- 排序：artifacts/v1/code_din.pt（CoDe-DIN，a20），推理路径与 rank/models/cl_din.py 一致；
  序列取历史最近 50 条（rank/data.pad_fixed_sequences），候选时间 = 测试交互 timestamp。
- 指标：级联 Recall@10/20、NDCG@10/20（全空间悲观并列名次，并列按物品流行度定序）；
  候选覆盖率 hit@N（级联上限）；候选内 AUC。目标口径分全量与 rating≥4 两档。

对照组：A 召回-only；B 主路-only 候选 → 排序；C 候选内随机；D 级联（主结果）；E 在线截断口径。

注意：级联指标不能与第四章（1 正+99 随机负）直接比较，候选集分布不同；
召回产物是 artifacts/v1 单份部署嵌入，训练 seed 未记录，故为单点结果而非 5 seed 均值。

用法
    python3 experiments/cascade_eval.py --limit 300 --smoke   # 冒烟
    python3 experiments/cascade_eval.py                       # 全量
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO), str(REPO / "serving")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rank.data import (  # noqa: E402
    DEFAULT_MAX_SEQ,
    build_history,
    merge_histories,
    pad_fixed_sequences,
)
from serving.core.recall import recall_aux, recall_main, rrf_fusion  # noqa: E402
from serving.core.rank import CoDeDINRanker  # noqa: E402

N_ITEMS = 25848
K_RRF = 60
COVER_NS = (10, 20, 50, 100, 200, 500)
N_MAIN = 100                       # 主候选数（跑重排）
N_ALT = 20                         # 次候选数（复用同一批分数的前缀，不额外前向）
POS_THRESHOLD = 4.0
RANDOM_SEED = 0
GROUPS = ("A", "B", "C", "D", "E")
ALL_ITEMS = np.arange(N_ITEMS, dtype=np.int64)


# --------------------------------------------------------------------------- 指标
def rank_pessimistic(score: np.ndarray, pos: int, pop_rank_of: np.ndarray) -> int:
    """悲观并列名次：与 pos 同分的元素按流行度名次定序（与 fusion_offline.py 同口径）。"""
    st = score[pos]
    better = int((score > st).sum())
    eq = score == st
    eq[pos] = False
    if eq.any():
        better += int((pop_rank_of[np.flatnonzero(eq)] < pop_rank_of[pos]).sum())
    return 1 + better


def metrics_from_ranks(ranks) -> dict:
    r = np.asarray(ranks, dtype=np.float64)
    out = {}
    for k in (10, 20):
        hit = r <= k
        out[f"Recall@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float(np.where(hit, 1.0 / np.log2(r + 1.0), 0.0).mean())
    return out


def within_auc(score: np.ndarray, pos: int) -> float:
    """候选集内 AUC（正样本在候选表内时才有定义，否则 NaN）。"""
    pos_score = score[pos]
    neg = np.delete(score, pos)
    return float(((neg < pos_score).sum() + 0.5 * (neg == pos_score).sum()) / len(neg))


def cascade_full_rank(order_head: np.ndarray, head_scores: np.ndarray, recall_scores: np.ndarray,
                      test_item: int, pop_rank_of: np.ndarray) -> int:
    """级联最终名次：候选按排序分降序在前，其余按召回分降序在后（两段各自悲观并列）。"""
    idx = np.flatnonzero(order_head == test_item)
    if len(idx):
        return rank_pessimistic(head_scores, int(idx[0]), pop_rank_of)
    keep = np.ones(N_ITEMS, dtype=bool)
    keep[order_head] = False
    rest = np.flatnonzero(keep)
    pos = int(np.searchsorted(rest, test_item))
    return len(order_head) + rank_pessimistic(recall_scores[rest], pos, pop_rank_of)


# --------------------------------------------------------------------------- 排序打分
@torch.no_grad()
def score_all_pairs(ranker: CoDeDINRanker, uids: list[int], cand_orders: list[np.ndarray],
                    hist: dict, cand_times: np.ndarray, batch_pairs: int = 1024) -> list[np.ndarray]:
    """对 (用户 × 候选) 对批量打分；同一用户的全部候选共享其序列。"""
    counts = np.array([len(c) for c in cand_orders], dtype=np.int64)
    seq_items = np.zeros((len(uids), DEFAULT_MAX_SEQ), dtype=np.int64)
    seq_times = np.zeros((len(uids), DEFAULT_MAX_SEQ), dtype=np.int64)
    seq_mask = np.zeros((len(uids), DEFAULT_MAX_SEQ), dtype=np.float32)
    for r, u in enumerate(uids):
        items, times, mask = pad_fixed_sequences(hist[u][0][None, :], hist[u][2][None, :],
                                                 max_seq=DEFAULT_MAX_SEQ)
        seq_items[r], seq_times[r], seq_mask[r] = items[0], times[0], mask[0]

    rep = np.repeat(np.arange(len(uids), dtype=np.int64), counts)
    si = torch.as_tensor(seq_items[rep], dtype=torch.long)
    st = torch.as_tensor(seq_times[rep], dtype=torch.long)
    sm = torch.as_tensor(seq_mask[rep], dtype=torch.float32)
    ci = torch.as_tensor(np.concatenate([c.astype(np.int64) for c in cand_orders]), dtype=torch.long)
    ct = torch.as_tensor(np.repeat(cand_times.astype(np.int64), counts), dtype=torch.long)

    out = np.empty(int(counts.sum()), dtype=np.float32)
    for s in range(0, len(out), batch_pairs):
        e = min(s + batch_pairs, len(out))
        # CoDeDINRanker.forward 的签名是 (seq_items, seq_times, cand_items, cand_times, seq_mask)
        p = ranker(si[s:e], st[s:e], ci[s:e], ct[s:e], sm[s:e])
        out[s:e] = p.numpy()
    return list(np.split(out, np.cumsum(counts)[:-1]))


def load_data():
    d = REPO / "data" / "processed" / "IS"
    cols = ["user_idx", "item_idx", "rating", "timestamp"]
    train = pd.read_parquet(d / "train.parquet", columns=cols)
    val = pd.read_parquet(d / "val.parquet", columns=cols)
    test = pd.read_parquet(d / "test.parquet", columns=cols)
    hist = merge_histories(build_history(train), build_history(val))
    return train, val, test, hist


# --------------------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb-dir", type=Path,
                    default=REPO / "results" / "cascade" / "emb_recalibrated",
                    help="重排后的嵌入目录（scripts/recalibrate_artifact_emb.py 产出）")
    ap.add_argument("--art", type=Path, default=REPO / "artifacts" / "v1",
                    help="code_din.pt / itemknn_sim.npz 所在目录")
    ap.add_argument("--emb-dim", type=int, default=256,
                    help="排序模型的嵌入维度（第四章 CoDe-DIN 主口径为 256）")
    ap.add_argument("--ranker-pt", type=Path, default=None,
                    help="改用某个排序 run 的 model.pt（如 results/ch4_rank/.../seed0/model.pt）；"
                         "不给则用 artifacts 里的部署权重。a21 选型与正式评估都要指到这个文件")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个测试用户（0=全量）")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--batch-pairs", type=int, default=1024)
    ap.add_argument("--smoke", action="store_true", help="输出到 results/_smoke/")
    ap.add_argument("--split", choices=("test", "val"), default="test",
                    help="test：目标取 test.parquet、屏蔽 train∪val（最终报告）；"
                         "val：目标取 val.parquet、只屏蔽 train（选型用，不进论文）。"
                         "两者的输出目录不同，不会互相覆盖")
    ap.add_argument("--exp", default="cascade")
    ap.add_argument("--model-tag", default="hmrc_codedin")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-run-record", action="store_true", help="不经 common/run.py 记录")
    args = ap.parse_args()

    groups = {g.strip().upper() for g in args.groups.split(",") if g.strip()}
    if groups - set(GROUPS):
        raise SystemExit(f"未知对照组 {sorted(groups - set(GROUPS))}，可选 {GROUPS}")

    t_start = time.time()
    emb_item = np.load(args.emb_dir / "item_emb.npy")
    emb_user = np.load(args.emb_dir / "user_emb.npy")
    knn = sp.load_npz(args.art / "itemknn_sim.npz")
    ranker = CoDeDINRanker(N_ITEMS, emb_dim=args.emb_dim)
    ranker_src = str(args.art / "code_din.pt")
    if args.ranker_pt:
        ranker_src = str(args.ranker_pt)
    ranker.load_state_dict(torch.load(ranker_src, map_location="cpu"))
    ranker.eval()
    n_params = sum(p.numel() for p in ranker.parameters())
    print(f"[load] 排序模型参数 {n_params}，物品 {N_ITEMS}，k_rrf={K_RRF}", flush=True)

    train, val, test, hist = load_data()
    hist_train = build_history(train)

    pop = np.zeros(N_ITEMS)
    for df in (train, val):
        np.add.at(pop, df.item_idx.to_numpy(), 1.0)
    pop_rank_of = np.empty(N_ITEMS, dtype=np.int64)
    pop_rank_of[np.argsort(-pop, kind="stable")] = np.arange(N_ITEMS)

    # 口径：test 用 train∪val 做历史与屏蔽（最终报告）；val 只用 train
    # （选型阶段不能让召回看到 val 自己的目标物品）
    if args.split == "test":
        shield_hist, target_df = hist, test
    else:
        shield_hist, target_df = hist_train, val

    target = target_df.drop_duplicates("user_idx").set_index("user_idx")
    users_all = [int(u) for u in target.index]
    if args.limit:
        rng = np.random.default_rng(args.sample_seed)
        users_all = sorted(rng.choice(users_all, size=min(args.limit, len(users_all)),
                                      replace=False).tolist())
    tgt = target.loc[users_all]
    test_items = tgt["item_idx"].astype(int).to_numpy()
    test_rating = tgt["rating"].astype(int).to_numpy()
    test_time = tgt["timestamp"].astype(np.int64).to_numpy()

    shield: dict[int, np.ndarray] = {}
    for u in users_all:
        if u not in shield_hist:
            raise SystemExit(f"用户 {u} 无 {args.split} 口径下的历史，无法评估")
        shield[u] = np.asarray(shield_hist[u][0], dtype=np.int64)

    n_cover = max(COVER_NS)
    fields = ["user_id", "test_item", "test_rating", "recall_rank"]
    fields += [f"cover{n}" for n in COVER_NS]
    for tag in ("B", "C", "D", "E"):
        if tag in groups:
            fields += [f"rank_{tag}", f"auc_{tag}"]
            fields += [f"rank_{tag}_n{N_ALT}", f"auc_{tag}_n{N_ALT}"]
    rows: dict[str, list] = {f: [] for f in fields}

    def emit(tag: str, order: np.ndarray, scores: np.ndarray, recall_scores: np.ndarray,
             t: int):
        """写一个对照组在 N_MAIN / N_ALT 两个候选数下的级联名次与候选内 AUC。"""
        for n, suffix in ((N_MAIN, ""), (N_ALT, f"_n{N_ALT}")):
            head, sc = order[:n], scores[:n]
            pos = np.flatnonzero(head == t)
            rows[f"rank_{tag}{suffix}"].append(
                cascade_full_rank(head, sc, recall_scores, t, pop_rank_of))
            rows[f"auc_{tag}{suffix}"].append(
                within_auc(sc, int(pos[0])) if len(pos) else float("nan"))

    def run_chunk(base: int):
        uids = users_all[base:base + args.chunk]
        items = test_items[base:base + args.chunk]
        times = test_time[base:base + args.chunk]

        # ---------- 召回侧
        orders: dict[str, list[np.ndarray]] = {t: [] for t in ("D", "B", "E")}
        recall_scores: list[np.ndarray] = []
        recall_ranks: list[int] = []
        for j, u in enumerate(uids):
            h = shield[u]
            shield_set = set(int(x) for x in h.tolist())
            t = int(items[j])
            s_main = recall_main(emb_user[u], emb_item, shield_set)
            s_aux = recall_aux(h, knn, shield_set)
            _, _, rrf, _ = rrf_fusion(s_main, s_aux, k=K_RRF, M=N_ITEMS)
            _, _, rrf_trunc, _ = rrf_fusion(s_main, s_aux, k=K_RRF, M=1000)
            recall_scores.append(rrf)
            recall_ranks.append(rank_pessimistic(rrf, t, pop_rank_of))
            for tag, sc in (("D", rrf), ("B", s_main), ("E", rrf_trunc)):
                orders[tag].append(np.argsort(-sc, kind="stable")[:n_cover])

        # ---------- 排序侧（每组前向 N_MAIN 个候选；N_ALT 复用其前缀）
        scored = {tag: score_all_pairs(ranker, uids, [o[:N_MAIN] for o in orders[tag]],
                                       shield_hist, times, batch_pairs=args.batch_pairs)
                  for tag in orders if tag in groups}

        # ---------- 随机对照 C：固定 seed 打乱 top-N
        # 随机对照 C：把 top-N 候选打乱成固定顺序（等分递减的伪分数即可表达该顺序）
        rng = np.random.default_rng(RANDOM_SEED)
        rand_orders = [rng.permutation(orders["D"][j][:N_MAIN]) for j in range(len(uids))]
        rand_scores = (-np.arange(N_MAIN)).astype(np.float32)

        for j, u in enumerate(uids):
            t = int(items[j])
            rows["user_id"].append(u)
            rows["test_item"].append(t)
            rows["test_rating"].append(int(test_rating[base + j]))
            rows["recall_rank"].append(recall_ranks[j])
            cov = set(orders["D"][j][:N_MAIN].tolist())
            for n in COVER_NS:
                rows[f"cover{n}"].append(bool(t in set(orders["D"][j][:n].tolist())))

            for tag in ("D", "B", "E"):
                if tag in groups:
                    emit(tag, orders[tag][j], scored[tag][j], recall_scores[j], t)
            if "C" in groups:
                emit("C", rand_orders[j], rand_scores, recall_scores[j], t)

    for c0 in range(0, len(users_all), args.chunk):
        run_chunk(c0)
        print(f"[progress] {min(c0 + args.chunk, len(users_all))}/{len(users_all)} 用户，"
              f"{time.time() - t_start:.0f}s", flush=True)

    df = pd.DataFrame(rows)

    def block(sub: pd.DataFrame) -> dict:
        out = {"n_users": int(len(sub))}
        out["A_recall_only"] = metrics_from_ranks(sub["recall_rank"].to_numpy(float))
        out["candidate_coverage"] = {
            f"@{n}": round(float(sub[f"cover{n}"].to_numpy(bool).mean()), 6) for n in COVER_NS}
        for tag in ("D", "B", "C", "E"):
            if f"rank_{tag}" not in sub.columns:
                continue
            for n, suffix in ((N_MAIN, ""), (N_ALT, f"_n{N_ALT}")):
                key = f"rank_{tag}{suffix}"
                out[f"{tag}_cascade@N{n}"] = metrics_from_ranks(sub[key].to_numpy(float))
                auc = sub[f"auc_{tag}{suffix}"].to_numpy(float)
                out[f"{tag}_auc_in_candidates@N{n}"] = round(float(np.nanmean(auc)), 6)
                out[f"{tag}_n_covered@N{n}"] = int(np.isfinite(auc).sum())
        return out

    results = {
        "meta": {
            "script": "experiments/cascade_eval.py",
            "plan": "docs/plan/cascade_eval_plan_20261226.md",
            "dataset": "IS", "split": args.split,
            "shield": "train+val" if args.split == "test" else "train",
            "n_test_users": int(len(users_all)),
            "k_rrf": K_RRF, "n_main": N_MAIN, "n_alt": N_ALT,
            "emb_dir": str(args.emb_dir), "artifacts": str(args.art),
            "ranker_params": int(n_params),
            "recall_emb": "artifacts/v1 部署产物，行序已重排（results/cascade/emb_recalibrated）；"
                          "训练 seed 未记录，故为单点结果而非 5 seed 均值",
            "ranker_weights": ranker_src, "ranker_emb_dim": args.emb_dim,
            "groups": sorted(groups),
            "seconds": round(time.time() - t_start, 1),
            "caveat": "级联指标不可与第四章 1 正+99 负口径直接比较；候选覆盖率即级联上限",
        },
        "all_users": block(df),
        "rating_ge4": block(df[df.test_rating >= POS_THRESHOLD]),
    }

    # test 与 val 落在不同目录，避免 CLAUDE.md 复核校验第 5 条那种互相覆盖
    exp_dir = args.exp if args.split == "test" else f"{args.exp}_val"
    root = REPO / "results" / "_smoke" / exp_dir if args.smoke else REPO / "results" / exp_dir
    run_dir = root / args.model_tag / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(run_dir / "per_user.parquet", index=False)
    (run_dir / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    if not args.no_run_record:
        from common.run import start_run

        config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        with start_run(exp_dir, args.model_tag, args.seed, config) as handle:
            handle.write_metrics(results)
            handle.write_manifest(extra={
                "per_user": str(run_dir / "per_user.parquet"),
                "data_scope": "train+val",
                "emb_recalibrated": True,
            })

    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    print(f"\n✓ 输出 {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())