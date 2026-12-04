"""表3-12  RRF 平滑常数 k 的敏感性（RecDCL＋ItemKNN，NDCG@20）

对 k ∈ {0, 1, 10, 30, 60, 100} 分别做排名级融合，在验证集与测试集上各算一次。
k=0 即 RRF 公式取 k=0（score = 1/rank_main + 1/rank_aux，等权倒数排名）。

为什么必须重跑打分（而不是复用已落盘的 per_user 文件）：
    per_user__*.parquet 每用户只保存了「测试物品那一条」的 rank，
    没有完整 (N_ITEMS,) 的两路排名向量，无法重新融合。
    本脚本只做 GPU 前向推理，不训练。

实现复用（不复制；CLAUDE.md「边权构造/ID 映射/样本构造只有一个实现」）：
    build_itemknn / aux_scores / _ranks_from_scores / ranks_block /
    metrics_from_ranks / build_shield / targets_by_user / match_checkpoints
    全部 import 自 experiments/ablation_channel_selection.py。
    与表3-9 同一口径：每 seed 用自己 ckpt 的排名，5 seed 池化（n = 5×50,985）。

等价性自检（硬门槛，不过则不写结果）——两层，缺一不可：
  1) **进程内逐位等价**：每批用既有实现 ab.rrf_fuse([mb,kb],[mr,ar]) 算 k=60，
     必须与本脚本 rrf_fuse_k(mr,ar,60) 的结果逐位相同。这验证「新函数 == 既有实现」。
  2) **指标级一致**：本脚本 k=60 的 NDCG@20 与 ablation_v2 / ablation_v2_val 里
     已落盘的 per_user__recdcl__itemknn_rrf.parquet 算出的 NDCG@20 相对差 < 1e-4。

  为什么只比指标、不比逐用户 rank：RRF 分数是 1/(k+r1)+1/(k+r2) 的离散和，
  (r1,r2) 对调即精确并列，并列簇可达数个物品；而 RecDCL 的传播用 torch.sparse.mm，
  cuSPARSE 跨进程不确定（同进程两次前向逐位一致，两个进程分数 md5 不同、元素和相同），
  ~1e-7 的浮点噪声会改变个别 rank 取值、进而整簇换位。实测 seed0/test 有
  20~22/50,985（≈0.043%）条 rank 差、最大 |Δrank| = 4，但指标差 < 1e-6。
  表3-12 内部各 k 共享同一份 mb/kb（同进程内），k 之间的比较不受此影响。

产物：
    results/ch3_recall/ablation_v2/table3_12_rrf_k_sensitivity.json

用法：
    python experiments/table3_12_rrf_k_sensitivity.py --seeds 0 --splits test   # 冒烟
    python experiments/table3_12_rrf_k_sensitivity.py                          # 全量
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

# 复用同一实现（模块级会完成 RecDCL/SimGCL 的 get_model 注册与 sys.path 设置）
import ablation_channel_selection as ab  # noqa: E402

D = REPO / "data" / "processed" / "IS"
OUT_DIR = REPO / "results" / "ch3_recall" / "ablation_v2"
VAL_DIR = REPO / "results" / "ch3_recall" / "ablation_v2_val"
N_USERS, N_ITEMS = ab.N_USERS, ab.N_ITEMS

K_VALUES = [0, 1, 10, 30, 60, 100]
MODEL = "recdcl"


def rrf_fuse_k(main_rank: np.ndarray, aux_rank: np.ndarray, k: int) -> np.ndarray:
    """RRF 融合：score = 1/(k+rank_main) + 1/(k+rank_aux)。

    k=0 时退化为等权倒数排名 1/rank_main + 1/rank_aux（rank 从 1 起，无除零）。
    累加在 float64 上、最后转 float32，与 ab.rrf_fuse 的数值口径一致。
    """
    if k == 0:
        acc = 1.0 / main_rank.astype(np.float64) + 1.0 / aux_rank.astype(np.float64)
    else:
        acc = 1.0 / (k + main_rank) + 1.0 / (k + aux_rank)
    return acc.astype(np.float32)


def load_saved_k60(split: str, seed: int) -> pd.DataFrame | None:
    """读取同口径已落盘的 k=60 逐用户 rank，用于等价性自检。"""
    d = VAL_DIR if split == "val" else OUT_DIR
    p = d / f"seed{seed}" / f"per_user__{MODEL}__itemknn_rrf.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p)[["user_id", "rank"]]


def run_split(split: str, seeds: list[int], ckpt_map: dict[str, dict[int, Path]],
              check_equiv: bool = True) -> dict:
    """在指定 split 上逐 seed 打分 + 6 个 k 的融合，返回聚合与逐 seed 结果。"""
    t0 = time.time()
    train, val, test = ab.load_splits()
    if split == "val":
        shield = ab.build_shield([train])           # 验证集屏蔽：只用训练集
        targets = ab.targets_by_user(val)
    else:
        shield = ab.build_shield([train, val])      # 测试集屏蔽：训练∩验证
        targets = ab.targets_by_user(test)

    print(f"[{split}] 构造 ItemKNN…", flush=True)
    # aux_scores 期望 {"itemknn": (S, X)} 形式的 bundle（ablation 主流程即如此传参）
    knn = {"itemknn": ab.build_itemknn(train)}

    ranks_by_k: dict[int, list[np.ndarray]] = {k: [] for k in K_VALUES}
    equiv_ok = True
    equiv_detail = {}
    inproc_ok = True
    inproc_detail: list[dict] = []

    for seed in seeds:
        ckpt = ckpt_map[MODEL].get(seed)
        if ckpt is None:
            raise RuntimeError(f"{split}/seed{seed}: 无 RecDCL checkpoint")
        print(f"\n[{split}] seed {seed} ← {ckpt.name}", flush=True)

        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = st["config"]
        # 与 ablation 相同：强制每批约 4096 用户（默认 256 用户/批 → 200 批太慢）
        cfg.final_config_dict["eval_batch_size"] = 25849 * 4096
        ds = ab.create_dataset(cfg)
        tr, va, te = ab.data_preparation(cfg, ds)
        model = ab._ru.get_model(cfg["model"])(cfg, tr.dataset).to(cfg["device"])
        model.load_state_dict(st["state_dict"])
        model.eval()

        item_to_col = ab._tok2int(ds, ds.iid_field)
        user_to_col = ab._tok2int(ds, ds.uid_field)
        inv_user = {v: k for k, v in user_to_col.items()}
        n_items_internal = int(ds.item_num)
        cols = np.array([item_to_col[j] for j in range(N_ITEMS)], dtype=np.int64)

        # 与 ablation 一致：val 与 test 都迭代 test loader（用户集相同、均覆盖全部
        # 50,985 用户；val 的口径差异只体现在 shield 与 targets 上）。
        # 该口径已由 ablation_v2_val 落盘结果与本次 k=60 等价性自检共同确认。
        seed_ranks = {k: [] for k in K_VALUES}
        k60_users, k60_ranks = [], []
        n_batches = 0

        with torch.no_grad():
            for user_df, *_ in te:
                user_df = user_df.to(cfg["device"])
                out = model.full_sort_predict(user_df).view(-1, n_items_internal)
                out = out[:, torch.as_tensor(cols, device=cfg["device"])]
                internal = user_df[ds.uid_field].detach().cpu().numpy().astype(int)
                pu = np.array([inv_user[int(u)] for u in internal], dtype=np.int64)
                mb = out.detach().cpu().numpy().astype(np.float32)
                del out, user_df

                kb = ab.aux_scores("itemknn", knn, pu)
                msk = ab.shield_mask_for(shield, pu)

                main_rank = ab._ranks_from_scores(mb)
                aux_rank = ab._ranks_from_scores(kb)

                for k in K_VALUES:
                    fused = rrf_fuse_k(main_rank, aux_rank, k)
                    # 进程内逐位等价自检：k=60 必须与既有实现 ab.rrf_fuse 完全相同
                    if k == 60:
                        ref_fused = ab.rrf_fuse([mb, kb], [main_rank, aux_rank])
                        if not np.array_equal(fused, ref_fused):
                            inproc_ok = False
                            inproc_detail.append(
                                {"seed": seed, "batch": n_batches,
                                 "n_diff": int((fused != ref_fused).sum())})
                        del ref_fused
                    _u, _i, _rk = ab.ranks_block(fused, pu, msk, targets)
                    seed_ranks[k].append(_rk)
                    if k == 60:
                        k60_users.append(_u.copy())
                        k60_ranks.append(_rk.copy())
                    del fused

                del mb, kb, main_rank, aux_rank, msk
                n_batches += 1

        del model, tr, va, te, ds
        torch.cuda.empty_cache()

        for k in K_VALUES:
            ranks_by_k[k].append(np.concatenate(seed_ranks[k]))

        # ---- 指标级自检：k=60 的 NDCG@20 与已落盘 per_user 算出的值比对 ----
        EQUIV_MAX_REL = 1e-4   # 相对差上限（跨进程 cuSPARSE 噪声量级 ~1e-6）
        if check_equiv:
            saved = load_saved_k60(split, seed)
            if saved is None:
                print(f"  [自检] seed{seed}: 无已落盘 k=60 文件，跳过", flush=True)
                equiv_detail[str(seed)] = "no_reference"
            else:
                u = np.concatenate(k60_users)
                r = np.concatenate(k60_ranks)
                mine = pd.DataFrame({"user_id": u, "rank": r}).sort_values("user_id")
                ref = saved.sort_values("user_id")
                same_users = (len(mine) == len(ref)
                              and np.array_equal(mine["user_id"].to_numpy(),
                                                 ref["user_id"].to_numpy()))
                if same_users:
                    a = mine["rank"].to_numpy()
                    b = ref["rank"].to_numpy()
                    mine_ndcg = ab.metrics_from_ranks(a)["NDCG@20"]
                    ref_ndcg = ab.metrics_from_ranks(b)["NDCG@20"]
                    rel = abs(mine_ndcg - ref_ndcg) / max(ref_ndcg, 1e-12)
                    n_rank_diff = int((a != b).sum())
                    ok = rel <= EQUIV_MAX_REL
                else:
                    mine_ndcg = ref_ndcg = float("nan")
                    rel, n_rank_diff, ok = 1.0, -1, False
                equiv_detail[str(seed)] = {
                    "match_users": bool(same_users),
                    "ndcg20_mine": float(mine_ndcg),
                    "ndcg20_ref": float(ref_ndcg),
                    "rel_diff": float(rel),
                    "n_rank_diff": n_rank_diff,   # 仅供记录：跨进程并列翻转，不影响判定
                    "ok": bool(ok),
                }
                print(f"  [自检] seed{seed}: k=60 指标级 {'通过' if ok else '不通过'}"
                      f"（mine={mine_ndcg:.8f} ref={ref_ndcg:.8f} 相对差={rel:.2e}，"
                      f"rank 翻转 {n_rank_diff}/{len(a)}）", flush=True)
                equiv_ok = equiv_ok and bool(ok)

        print(f"  seed {seed} 完成（{n_batches} 批，累计 {time.time()-t0:.0f}s）", flush=True)

    pooled = {k: np.concatenate(ranks_by_k[k]) for k in K_VALUES}
    per_seed = {}
    for k in K_VALUES:
        per_seed[str(k)] = [ab.metrics_from_ranks(a) for a in ranks_by_k[k]]
    overall = {str(k): ab.metrics_from_ranks(pooled[k]) for k in K_VALUES}
    for k in K_VALUES:
        overall[str(k)]["n"] = int(len(pooled[k]))

    return {
        "split": split,
        "n_per_seed": int(len(pooled[K_VALUES[0]]) // max(len(seeds), 1)),
        "n_total": int(len(pooled[K_VALUES[0]])),
        "k": overall,
        "per_seed": per_seed,
        "equiv_k60": equiv_detail,
        "equiv_all_ok": bool(equiv_ok) if check_equiv else None,
        "inproc_k60_bitwise_equal": bool(inproc_ok),
        "inproc_k60_failures": inproc_detail,
        "elapsed_s": round(time.time() - t0, 1),
    }


def print_table(res_val: dict, res_test: dict) -> None:
    print("\n" + "=" * 78)
    print("表3-12  RRF平滑常数k的敏感性（RecDCL＋ItemKNN，NDCG@20）")
    print("=" * 78)
    header = f"{'k':<8}" + "".join(f"{k:>12}" for k in K_VALUES)
    print(header)
    print("-" * len(header))
    for name, res in (("验证集", res_val), ("测试集", res_test)):
        row = f"{name:<6}" + "".join(f"{res['k'][str(k)]['NDCG@20']:>12.5f}" for k in K_VALUES)
        print(row)
    print("\n（5 seed 池化，验证集 n = %d，测试集 n = %d）"
          % (res_val["n_total"], res_test["n_total"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--splits", nargs="+", choices=["val", "test"],
                    default=["val", "test"])
    ap.add_argument("--no-equiv-check", action="store_true")
    args = ap.parse_args()

    ckpt_map = ab.match_checkpoints([MODEL])
    print("checkpoint 匹配：", {m: len(v) for m, v in ckpt_map.items()}, flush=True)

    results = {}
    for split in args.splits:
        results[split] = run_split(split, args.seeds, ckpt_map,
                                   check_equiv=not args.no_equiv_check)

    for split in args.splits:
        if not results[split]["inproc_k60_bitwise_equal"]:
            raise RuntimeError(
                f"{split}: rrf_fuse_k(k=60) 与既有 ab.rrf_fuse 不逐位相同，实现错误"
                f"（{results[split]['inproc_k60_failures'][:3]}）")
        if results[split]["equiv_all_ok"] is False:
            raise RuntimeError(
                f"{split}: k=60 的 NDCG@20 与已落盘 per_user 相对差超阈值（1e-4），"
                f"实现或 checkpoint 可能有问题，结果作废（明细：{results[split]['equiv_k60']}）")

    res_val = results.get("val")
    res_test = results.get("test")
    if res_val is not None and res_test is not None:
        print_table(res_val, res_test)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "meta": {
            "dataset": "IS",
            "model": "RecDCL",
            "aux": "ItemKNN",
            "seeds": args.seeds,
            "k_values": K_VALUES,
            "k0_def": "score = 1/rank_main + 1/rank_aux（RRF 取 k=0）",
            "k60_ref": "与 ablation_v2 的 RRF 同口径",
        },
        **{s: results[s] for s in args.splits},
    }
    p = OUT_DIR / "table3_12_rrf_k_sensitivity.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n→ 结果已写入 {p}")


if __name__ == "__main__":
    main()