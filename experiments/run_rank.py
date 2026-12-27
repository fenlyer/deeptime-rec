"""第四章排序模型实验 runner（唯一实现）

用法
----
    # 冒烟（2 epoch，落 results/_smoke/）
    python -u experiments/run_rank.py --variant a1 --seeds 0 --epochs 2 --smoke

    # 正式
    python -u experiments/run_rank.py --variant a1 --seeds 0 1 2 3 4

口径（2026-12-05 决策，docs/decisions.md）
----
- 训练样本：每个用户 k=1..n-1 一条（修 L1/L2，见 rank/data.py）
- 评估：1 正 + 99 负（configs/rank/eval.yaml），负样本 seed 固定、跨模型共享
- val 的序列 = train；test 的序列 = train ∪ val（修 L3）
- val 只在训练期早停使用；test 只在训练结束后读一次
- 每个 run 经 common/run.py 落 results/ch4_rank/{model}/seed{n}/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from common.run import start_run  # noqa: E402
from rank.data import (  # noqa: E402
    build_eval_users,
    build_history,
    build_train_examples,
    load_candidate_index,
    merge_histories,
    pad_fixed_sequences,
    pad_sequences,
    user_gap_days,
)
from rank.models.rank_model import VARIANT_LABELS, build_model  # noqa: E402
from rank.models.ba_din import build_ba_din  # noqa: E402
from rank.models.adaptive_kernel import build_adaptive_kernel_din  # noqa: E402
from rank.models.cl_din import build_cl_din, contrastive_loss, LAMBDA_CL  # noqa: E402
from rank.models.debiased_cl import (  # noqa: E402
    build_tables, config_for, debiased_contrastive_loss,
)
from rank.models.aux_baselines import build_aux_din, dmr_match_loss  # noqa: E402

VARIANT_LABELS["a8"] = "BA-DIN（行为感知）"
VARIANT_LABELS["a9"] = "自适应时间核（可学习 γ/scale/p）"
VARIANT_LABELS["a10"] = "CL-DIN（对比正则化，零新参数）"
VARIANT_LABELS["a15"] = "DeCL-a：假负例硬屏蔽（D1-a）"
VARIANT_LABELS["a16"] = "DeCL-b：同目标多正例（D1-b）"
VARIANT_LABELS["a17"] = "DeCL-c：共现软去偏（D1-c）"
VARIANT_LABELS["a18"] = "DeCL-q：logQ 采样去偏（D2）"
VARIANT_LABELS["a19"] = "DeCL-co：共现引导物品侧对比（D3）"
VARIANT_LABELS["a20"] = "DeCL-q+co：logQ + 共现引导（D2+D3）"
VARIANT_LABELS["a21"] = "a20 + 面向召回候选的难负采样（级联适配）"
VARIANT_LABELS["a11"] = "DMR 辅助匹配（AAAI 2020，复现基线）"
VARIANT_LABELS["a12"] = "AT4CTR-UIM（AAAI 2024，复现基线）"
VARIANT_LABELS["a13"] = "AT4CTR-UIM+NIP（AAAI 2024，复现基线）"

# 防守基线族：DIN 前向 + 训练期辅助头（推理零开销）
AUX_FAMILY = {"a11", "a12", "a13"}

# 走对比损失族（同一前向 CLDIN + 不同训练期损失）
CL_FAMILY = {"a10", "a15", "a16", "a17", "a18", "a19", "a20", "a21"}

DATA = REPO / "data" / "processed" / "IS"
EVAL_CFG = REPO / "configs" / "rank" / "eval.yaml"

# variant → results 目录（满足 G4-5 / G5-1..3 的路径要求）
EXP_DIRS = {
    "a0": "baselines/din",
    "a1": "temporal_din",
    "a2": "temporal_adaptive",
    "a3": "ablation/a3_msta_equal",
    "a4": "msta",
    "a5": "ablation/a5_no_relative",
    "a6": "ablation/a6_no_long",
    "a7": "ablation/a7_no_recency",
    "a8": "ba_din",  # 行为感知 DIN（方向 A 创新点）
    "a9": "adaptive_kernel",  # 自适应时间核（方向 B 创新点）
    "a10": "cl_din",  # 对比正则化 DIN（方向 C 创新点）
    "a15": "decl/d1a_mask",       # D1-a 假负例硬屏蔽
    "a16": "decl/d1b_multipos",   # D1-b 同目标多正例
    "a17": "decl/d1c_softknn",    # D1-c 共现软去偏
    "a18": "decl/d2_logq",        # D2 logQ 采样去偏
    "a19": "decl/d3_cooc",        # D3 共现引导物品侧对比
    "a20": "decl/d2d3_combo",     # D2 + D3 组合
    "a21": "decl/a21_hardneg",     # a20 + 召回候选难负采样
    "a11": "aux_baselines/dmr",   # DMR 辅助匹配（复现）
    "a12": "aux_baselines/at4ctr_uim",   # AT4CTR-UIM（复现）
    "a13": "aux_baselines/at4ctr_full",  # AT4CTR-UIM+NIP（复现）
}


# --------------------------------------------------------------------------- 评估
@torch.no_grad()
def score_candidates(model, hist, seq_users, cand_items, cand_times,
                     gaps, max_seq, batch_size, device, variant=None):
    """对 (user, candidate) 对逐个打分。

    每个用户只切一次序列，在其 100 个候选上复用。
    variant: 模型变体，用于决定是否传递 behavior 信息
    """
    n = len(cand_items)
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        rows = slice(s, e)
        u_batch = seq_users[rows]
        # 序列：每个用户在其所有候选上重复
        pad_result = pad_sequences(
            u_batch, np.array([len(hist[int(u)][0]) for u in u_batch]), hist, max_seq)

        # BA-DIN 需要 behavior 序列，AK-DIN 不需要 gap
        if variant == "a8" and len(pad_result) == 4:
            seq_i, seq_t, seq_m, seq_b = pad_result
            si = torch.as_tensor(seq_i, device=device, dtype=torch.long)
            st = torch.as_tensor(seq_t, device=device, dtype=torch.long)
            sm = torch.as_tensor(seq_m, device=device, dtype=torch.float32)
            sb = torch.as_tensor(seq_b, device=device, dtype=torch.long)
            ci = torch.as_tensor(cand_items[rows], device=device, dtype=torch.long)
            ct = torch.as_tensor(cand_times[rows], device=device, dtype=torch.long)
            gp = torch.as_tensor(gaps[rows], device=device, dtype=torch.float32)
            out[rows] = model(si, st, sm, ci, ct, sb, gp).cpu().numpy()
        elif variant == "a9" or variant in CL_FAMILY or variant in AUX_FAMILY:
            seq_i, seq_t, seq_m = pad_result[:3]
            si = torch.as_tensor(seq_i, device=device, dtype=torch.long)
            st = torch.as_tensor(seq_t, device=device, dtype=torch.long)
            sm = torch.as_tensor(seq_m, device=device, dtype=torch.float32)
            ci = torch.as_tensor(cand_items[rows], device=device, dtype=torch.long)
            ct = torch.as_tensor(cand_times[rows], device=device, dtype=torch.long)
            res = model(si, st, sm, ci, ct)
            # CL 族返回 (p, h_u)；aux 族返回 (p, h_u, aux)——主路径 p 恒为第 0 个
            out[rows] = (res[0] if isinstance(res, tuple) else res).cpu().numpy()
        else:
            seq_i, seq_t, seq_m = pad_result[:3]
            si = torch.as_tensor(seq_i, device=device, dtype=torch.long)
            st = torch.as_tensor(seq_t, device=device, dtype=torch.long)
            sm = torch.as_tensor(seq_m, device=device, dtype=torch.float32)
            ci = torch.as_tensor(cand_items[rows], device=device, dtype=torch.long)
            ct = torch.as_tensor(cand_times[rows], device=device, dtype=torch.long)
            gp = torch.as_tensor(gaps[rows], device=device, dtype=torch.float32)
            out[rows] = model(si, st, sm, ci, ct, gp).cpu().numpy()
    return out


def per_user_metrics(scores: np.ndarray, n_cand: int, ks=(10, 20)) -> dict:
    """把 (n_users × n_cand) 的打分换成逐用户 AUC / pessimistic rank / NDCG@K。

    悲观并列：与正样本同分的负样本都算排在它前面。
    """
    m = scores.reshape(-1, n_cand)
    pos_score = m[:, 0][:, None]          # 正样本恒为候选列表第 0 位（rank/data.py）
    neg_mask = np.ones_like(m, dtype=bool)
    neg_mask[:, 0] = False
    neg = m[neg_mask].reshape(len(m), n_cand - 1)

    wins = (neg < pos_score).sum(axis=1)
    ties = (neg == pos_score).sum(axis=1)
    auc = (wins + 0.5 * ties) / (n_cand - 1)

    rank = (neg > pos_score).sum(axis=1) + ties + 1      # 1-based 悲观排名
    res = {"auc": float(auc.mean())}
    for k in ks:
        hit = (rank <= k)
        res[f"ndcg@{k}"] = float(np.where(hit, 1.0 / np.log2(rank + 1.0), 0.0).mean())
        res[f"hit@{k}"] = float(hit.mean())
    return res, auc, rank


def make_eval_arrays(users, hist, max_seq, gap_cache, device_np=True):
    """EvalUser 列表 → 扁平候选数组（序列在 score_candidates 里按批切）。"""
    seq_users = np.concatenate([np.full(len(u.cand_items), u.user, np.int32) for u in users])
    cand_items = np.concatenate([u.cand_items for u in users])
    cand_times = np.concatenate([np.full(len(u.cand_items), u.cand_time, np.int64) for u in users])
    pos_index = np.concatenate([np.full(len(u.cand_items), u.pos_index, np.int32) for u in users])
    gaps = np.array([gap_cache[u.user] for u in users for _ in u.cand_items], np.float32)
    return seq_users, cand_items, cand_times, pos_index, gaps


# --------------------------------------------------------------------------- 训练
def train_one(args, seed, cfg_eval, data, device):
    t0 = time.time()
    hist_train, hist_eval_test = data["hist_train"], data["hist_train_val"]
    n_items = data["n_items"]

    variant = args.variant
    is_ba = variant == "a8"
    is_ak = variant == "a9"
    is_cl = variant in CL_FAMILY

    # BA-DIN 用行为感知模型，AK-DIN 用自适应时间核，CL-DIN 用对比正则化，其余用 RankModel
    is_aux = variant in AUX_FAMILY
    if is_ba:
        model = build_ba_din(1, n_items, emb_dim=args.emb_dim).to(device)
    elif is_ak:
        model = build_adaptive_kernel_din(1, n_items, emb_dim=args.emb_dim).to(device)
    elif is_aux:
        model = build_aux_din(variant, 1, n_items, emb_dim=args.emb_dim).to(device)
    elif is_cl:
        model = build_cl_din(1, n_items, emb_dim=args.emb_dim).to(device)
    else:
        model = build_model(variant, 1, n_items, emb_dim=args.emb_dim).to(device)

    train_ex = build_train_examples(
        hist_train, n_items, neg_per_pos=args.neg_per_pos,
        seed=seed, pos_threshold=cfg_eval["POS_THRESHOLD"],
        hard_neg=data.get("hard_neg"), n_hard=args.n_hard,
    )
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 早停用的 val 子集（只用于选 epoch，不影响最终报告）
    val_active = data["val_users"]
    if args.early_stop_users and args.early_stop_users < len(val_active):
        sub = np.random.default_rng(1234).choice(len(val_active), args.early_stop_users, replace=False)
        val_es = [val_active[i] for i in sorted(sub)]
    else:
        val_es = val_active
    es_arrays = make_eval_arrays(val_es, hist_train, args.max_seq, data["gap_train"])
    es_scores_n = len(val_es) * (cfg_eval["NEG"] + 1)

    # 预计算 gap 数组（避免每个 batch 查 dict，提升 GPU 利用率）
    n_users_total = data["n_users"]
    gap_train_arr = np.zeros(n_users_total, dtype=np.float32)
    for u, g in data["gap_train"].items():
        gap_train_arr[u] = g

    # 预计算全用户序列为 numpy 数组，向量化切片替代 pad_sequences 的 Python 循环。
    # 原实现只对 BA-DIN 生效（GPU 23% → 84%）；现推广到所有变体。
    # 等价性：pad_sequences 取 n_used = min(k, max_seq, len(h))；
    # 这里 _pre_lengths = min(len(h), max_seq)，_fast_batch 取 min(k, _pre_lengths, max_seq)
    #             = min(k, len(h), max_seq)，两者逐位相同。
    # 注意：pad_sequences 的语义是"取 hi[k-n_used : k]"，其中
    #   n_used = min(k, max_seq, len(h)),  lo = k - n_used
    # 当 k < len 时取的是**绝对前缀**，而非"最近 max_seq 条"。
    # 因此预计算数组必须按完整历史长度分配（不能截断到 max_seq），
    # 否则 k < len 时源下标会整体偏移（2026-12-06 等价性检验发现）。
    _max_seq = args.max_seq
    _pu = n_users_total
    _hist_len = np.zeros(_pu, dtype=np.int32)
    for u, h in hist_train.items():
        _hist_len[u] = len(h[0])
    _H = int(_hist_len.max()) if _pu else _max_seq
    _pre_items = np.zeros((_pu, _H), dtype=np.int64)
    _pre_times = np.zeros((_pu, _H), dtype=np.int64)
    _pre_behaviors = np.zeros((_pu, _H), dtype=np.int64) if is_ba else None
    for u, h in hist_train.items():
        n = len(h[0])
        _pre_items[u, :n] = h[0]
        _pre_times[u, :n] = h[2]
        if is_ba:
            _pre_behaviors[u, :n] = h[3]
    _pre_lengths = _hist_len
    _col_idx = np.arange(_max_seq)[None, :]

    def _fast_batch(users, ks):
        """向量化 batch 切片，替代 pad_sequences。

        必须逐样本取**前缀** hi[k-n_used : k]，不能取整段历史的尾部
        （取尾部会引入未来物品，即 L2 泄漏；2026-12-06 等价性检验发现）。
        预计算数组右侧对齐：位置 j 存的是 h[0][n_full - (L - j)]。
        """
        n_used = np.minimum(np.minimum(ks, _pre_lengths[users]), _max_seq)  # (B,)
        L = _max_seq
        lo = ks - n_used                                   # (B,) 前缀起点（绝对下标）
        room = np.arange(L)[None, :]                       # (1, L)
        take = room >= (L - n_used[:, None])               # (B, L) 右侧对齐
        src_idx = np.clip(lo[:, None] + (room - (L - n_used[:, None])), 0, _H - 1)
        bi = np.where(take, np.take_along_axis(_pre_items[users], src_idx, axis=1), 0)
        bt = np.where(take, np.take_along_axis(_pre_times[users], src_idx, axis=1), 0)
        bm = take.astype(np.float32)
        if is_ba:
            bb = np.where(take, np.take_along_axis(_pre_behaviors[users], src_idx, axis=1), 0)
            return bi, bt, bb, bm
        return bi, bt, bm

    # 对比损失族（a15–a19）的训练期常量表：只用训练集构建
    decl_cfg, decl_tables = None, None
    if is_cl and variant != "a10":
        decl_cfg = config_for(variant, cooc_weight=args.cooc_weight)
        _tr = pd.read_parquet(DATA / "train.parquet",
                              columns=["user_idx", "item_idx", "timestamp"])
        decl_tables = build_tables(
            _tr, n_users_total, n_items, max_seq=args.max_seq,
            knn_k=10, device=str(device))

    best = {"auc": -1.0, "epoch": -1, "state": None}
    patience_left = args.patience
    stop_reason = "max_epoch"

    model_dir = EXP_DIRS[variant] + args.variant_name_suffix
    if args.dataset != "IS":
        model_dir = f"{args.dataset.lower()}/{model_dir}"
    with start_run("ch4_rank", model_dir, seed=seed, config={
        "variant": variant, "variant_label": VARIANT_LABELS[variant],
        "seed": seed, "epochs": args.epochs, "emb_dim": args.emb_dim,
        "lr": args.lr, "batch_size": args.batch_size,
        "neg_per_pos": args.neg_per_pos, "max_seq": args.max_seq,
        "n_hard": args.n_hard,
        "hard_neg_path": str(args.hard_neg_path) if args.hard_neg_path else None,
        "eval": cfg_eval, "early_stop_users": args.early_stop_users,
        "patience": args.patience, "n_items": n_items,
        "n_train_samples": int(len(train_ex)),
        "leakage_fix": "target_excluded_from_seq; no_future_in_seq; test_seq=train+val",
        "dataset": args.dataset,
        **({"decl": decl_cfg.__dict__} if decl_cfg is not None else {}),
    }) as h:
        print(f"[{variant}/seed{seed}] train samples={len(train_ex)} "
              f"val users={len(val_active)} es users={len(val_es)} device={device}", flush=True)
        for ep in range(args.epochs):
            ep_t0 = time.time()
            model.train()
            shuffled = train_ex.shuffle(rng)
            losses = []
            for s in range(0, len(shuffled), args.batch_size):
                sl = slice(s, min(s + args.batch_size, len(shuffled)))
                if is_ba:
                    seq_i, seq_t, seq_b, seq_m = _fast_batch(
                        shuffled.user[sl], shuffled.k[sl])
                else:
                    seq_i, seq_t, seq_m = _fast_batch(
                        shuffled.user[sl], shuffled.k[sl])
                    seq_b = None
                si = torch.as_tensor(seq_i, device=device, dtype=torch.long)
                st = torch.as_tensor(seq_t, device=device, dtype=torch.long)
                sm = torch.as_tensor(seq_m, device=device, dtype=torch.float32)
                ci = torch.as_tensor(shuffled.item[sl], device=device, dtype=torch.long)
                ct = torch.as_tensor(shuffled.time[sl], device=device, dtype=torch.long)
                gp = torch.as_tensor(gap_train_arr[shuffled.user[sl]], device=device, dtype=torch.float32)
                y = torch.as_tensor(shuffled.label[sl], device=device, dtype=torch.float32)
                opt.zero_grad()
                if is_aux:
                    p, h_u, aux = model(si, st, sm, ci, ct, need_nip=(variant == "a13"))
                    ce = F.binary_cross_entropy(p, y)
                    if variant == "a11":
                        aux_l = dmr_match_loss(h_u, model.item_emb(ci), y)
                    elif variant == "a12":
                        aux_l = model.uim_loss(h_u, model.item_emb(ci), y)
                    else:
                        aux_l = model.uim_loss(h_u, model.item_emb(ci), y)
                        aux_l = aux_l + model.nip_loss(
                            aux["nip_repr"], si, sm)
                    loss = ce + args.cl_lambda * aux_l
                elif is_ba and seq_b is not None:
                    sb = torch.as_tensor(seq_b, device=device, dtype=torch.long)
                    p = model(si, st, sm, ci, ct, sb, gp)
                    loss = F.binary_cross_entropy(p, y)
                elif is_ak:
                    p = model(si, st, sm, ci, ct)
                    loss = F.binary_cross_entropy(p, y)
                elif is_cl:
                    p, h_u = model(si, st, sm, ci, ct)
                    ce = F.binary_cross_entropy(p, y)
                    if variant == "a10":
                        cl = contrastive_loss(h_u, model.item_emb(ci), y)
                    else:
                        su = torch.as_tensor(shuffled.user[sl], device=device, dtype=torch.long)
                        si_id = torch.as_tensor(shuffled.item[sl], device=device, dtype=torch.long)
                        cl = debiased_contrastive_loss(
                            h_u, model.item_emb(ci), y, su, si_id,
                            decl_cfg, decl_tables, item_emb=model.item_emb)
                    loss = ce + args.cl_lambda * cl
                else:
                    p = model(si, st, sm, ci, ct, gp)
                    loss = F.binary_cross_entropy(p, y)
                loss.backward()
                opt.step()
                losses.append(float(loss))

            model.eval()
            es_scores = score_candidates(
                model, hist_train, es_arrays[0], es_arrays[1], es_arrays[2],
                es_arrays[4], args.max_seq, args.eval_batch_size, device,
                variant=variant)
            es_metrics, _, _ = per_user_metrics(
                es_scores, cfg_eval["NEG"] + 1, tuple(cfg_eval["K"]))
            ep_seconds = time.time() - ep_t0
            h.log_epoch(epoch=ep, loss=float(np.mean(losses)), seconds=ep_seconds,
                        n_eval=es_metrics["auc"])

            improved = es_metrics["auc"] > best["auc"]
            if improved:
                best = {"auc": es_metrics["auc"], "epoch": ep,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                patience_left = args.patience
            else:
                patience_left -= 1
            print(f"  ep{ep:>3d} loss={np.mean(losses):.5f} es_auc={es_metrics['auc']:.5f} "
                  f"{'*' if improved else ''} {ep_seconds:.1f}s", flush=True)
            if patience_left <= 0:
                stop_reason = "patience"
                print(f"  early stop at ep{ep}", flush=True)
                break

        model.load_state_dict({k: v.to(device) for k, v in best["state"].items()})
        model.eval()

        # ---------------- 最终评估：val（全量）+ test（只读一次）
        results = {}
        per_user_frames = []
        for split_name, users, hist in (
            ("val", val_active, hist_train),
            ("test", data["test_users"], hist_eval_test),
        ):
            gap_cache = data["gap_train"] if split_name == "val" else data["gap_test"]
            arr = make_eval_arrays(users, hist, args.max_seq, gap_cache)
            scores = score_candidates(model, hist, arr[0], arr[1], arr[2], arr[4],
                                      args.max_seq, args.eval_batch_size, device,
                                      variant=variant)
            metrics, auc, rank = per_user_metrics(
                scores, cfg_eval["NEG"] + 1, tuple(cfg_eval["K"]))
            for k, v in metrics.items():
                results[f"{split_name}_{k}"] = v
            results[f"{split_name}_n_users"] = int(len(users))
            per_user_frames.append(pd.DataFrame({
                "split": split_name,
                "user_id": np.array([u.user for u in users], np.int64),
                "test_item": np.array([int(u.cand_items[0]) for u in users], np.int64),
                "rank": rank.astype(np.int64),
                "auc": auc.astype(np.float32),
            }))
            print(f"  {split_name}: AUC={metrics['auc']:.5f} "
                  f"NDCG@10={metrics['ndcg@10']:.5f} NDCG@20={metrics['ndcg@20']:.5f}", flush=True)

        results.update({
            "variant": variant, "variant_label": VARIANT_LABELS[variant],
            "seed": seed, "best_epoch": best["epoch"], "best_es_auc": best["auc"],
            "stop_reason": stop_reason, "elapsed_s": round(time.time() - t0, 1),
        })
        h.write_metrics(results)
        pd.concat(per_user_frames).to_parquet(h.dir / "per_user.parquet", index=False)
        h.set_best_epoch(best["epoch"])
        h.set_stop_reason(stop_reason)
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
        if device.type == "cuda":
            h.set_peak_memory(peak)
        torch.save(model.state_dict(), h.dir / "model.pt")
        print(f"  done in {time.time() - t0:.0f}s  best_ep={best['epoch']} "
              f"stop={stop_reason}", flush=True)
    return results


# --------------------------------------------------------------------------- 主流程
def load_data(args):
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    for df in (train, val, test):
        for c in ("user_idx", "item_idx", "rating", "timestamp"):
            if c not in df.columns:
                raise ValueError(f"缺少列 {c}")
    hist_train = build_history(train)
    hist_train_val = merge_histories(hist_train, build_history(val))

    n_items = int(max(train["item_idx"].max(), val["item_idx"].max(),
                      test["item_idx"].max())) + 1
    n_users = int(max(train["user_idx"].max(), val["user_idx"].max())) + 1

    cfg_eval = yaml.safe_load(EVAL_CFG.read_text())

    val_users = build_eval_users(val, hist_train, n_items, cfg_eval["NEG"],
                                 cfg_eval["NEG_SEED"], cfg_eval["POS_THRESHOLD"],
                                 only_positive=True)
    test_users = build_eval_users(test, hist_train_val, n_items, cfg_eval["NEG"],
                                  cfg_eval["NEG_SEED"], cfg_eval["POS_THRESHOLD"],
                                  only_positive=True)

    gap_train = {u: float(g) for u, g in zip(
        list(hist_train.keys()),
        user_gap_days(hist_train, np.array(list(hist_train.keys()))))}
    gu, gd = list(hist_train_val.keys()), user_gap_days(
        hist_train_val, np.array(list(hist_train_val.keys())))
    gap_test = {u: float(g) for u, g in zip(gu, gd)}

    # a21：难负例候选表（只在 n_hard>0 时读）
    hard_neg = None
    if getattr(args, "n_hard", 0) > 0:
        if not args.hard_neg_path:
            raise SystemExit("a21 需要 --hard_neg_path 指向召回候选表（parquet）")
        hard_neg = load_candidate_index(args.hard_neg_path, n_users)
        print(f"难负例候选表：{args.hard_neg_path}，覆盖 {len(hard_neg)} 个用户，"
              f"每人中位 {int(np.median([len(v) for v in hard_neg.values()]))} 条", flush=True)

    print(f"users={n_users} items={n_items} val_users={len(val_users)} "
          f"test_users={len(test_users)}", flush=True)
    return {
        "hist_train": hist_train, "hist_train_val": hist_train_val,
        "n_items": n_items, "n_users": n_users,
        "val_users": val_users, "test_users": test_users,
        "gap_train": gap_train, "gap_test": gap_test,
        "hard_neg": hard_neg,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="第四章排序模型 runner")
    ap.add_argument("--variant", required=True, choices=sorted(EXP_DIRS),
                    help="变体代号 a0-a10；λ 扫描时配 --variant_name_suffix")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--emb_dim", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--eval_batch_size", type=int, default=8192)
    ap.add_argument("--neg_per_pos", type=int, default=1)
    ap.add_argument("--n_hard", type=int, default=0,
                    help="a21：每个正样本追加的召回候选难负例数；0 表示不做难负采样")
    ap.add_argument("--hard_neg_path", type=str, default="",
                    help="a21：召回候选表 parquet（列 user_idx/item_idx[/rank]）")
    ap.add_argument("--max_seq", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--early_stop_users", type=int, default=8000,
                    help="早停用的 val 用户子集（0 = 全量）")
    ap.add_argument("--cl_lambda", type=float, default=0.1,
                    help="CL-DIN 对比损失权重 λ（敏感性分析用）")
    ap.add_argument("--variant_name_suffix", type=str, default="",
                    help="结果目录后缀（λ 扫描时避免覆盖，如 _lam005）")
    ap.add_argument("--dataset", default="IS", choices=["IS", "MI"],
                    help="数据集；MI 用于跨域复现（沿用 IS 上选定配置，不重新调参）")
    ap.add_argument("--cooc_weight", type=float, default=0.1,
                    help="D3（a19）共现项权重 μ，只在验证集上从 {0.05,0.1,0.2} 选")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="2 epoch、小样本，产物落 results/_smoke/")
    args = ap.parse_args()

    # tools/ 与数据无关的确定性
    torch.set_num_threads(4)
    torch.manual_seed(args.seeds[0])
    np.random.seed(args.seeds[0])

    global DATA
    DATA = REPO / "data" / "processed" / args.dataset

    device = torch.device("cpu" if args.no_gpu or not torch.cuda.is_available() else "cuda")

    if args.smoke:
        # 冒烟产物必须落在 results/_smoke/，不能混进正式目录（CLAUDE.md 复核校验第 1 条）
        import common.run as _cr
        _cr.RESULTS_DIR = REPO / "results" / "_smoke"
        print(f"[smoke] 结果写入 {_cr.RESULTS_DIR}", flush=True)

    data = load_data(args)
    cfg_eval = yaml.safe_load(EVAL_CFG.read_text())

    if args.smoke:
        args.epochs = 2
        args.early_stop_users = 1000
        data["val_users"] = data["val_users"][:2000]
        data["test_users"] = data["test_users"][:2000]

    all_res = []
    for seed in args.seeds:
        all_res.append(train_one(args, seed, cfg_eval, data, device))
    print("\n=== summary ===")
    for r in all_res:
        print(f"seed{r['seed']} best_ep={r['best_epoch']:>2d} "
              f"val_auc={r['val_auc']:.5f} test_auc={r['test_auc']:.5f} "
              f"test_ndcg@10={r['test_ndcg@10']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())