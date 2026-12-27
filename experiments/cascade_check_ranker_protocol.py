"""（级联评估的配套核对）部署用 CoDe-DIN（artifacts/v1/code_din.pt）在第四章 1 正+99 负协议上的 AUC。

目的：解释级联候选内 AUC 为什么只有 ~0.66（同一模型在随机负样本上应≈0.79）。
协议与 experiments/run_rank.py 一致：only_positive=True、NEG=99、NEG_SEED=42。
抽样用户，负样本仍按全量顺序生成，保证与第四章同分布。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "serving"))
sys.path.insert(0, str(REPO / "experiments"))  # 复用级联评估的批量打分实现

from cascade_eval import N_ITEMS, score_all_pairs  # noqa: E402
from rank.data import build_eval_users, build_history, merge_histories  # noqa: E402
from serving.core.rank import CoDeDINRanker  # noqa: E402

D = REPO / "data" / "processed" / "IS"
cols = ["user_idx", "item_idx", "rating", "timestamp"]
train = pd.read_parquet(D / "train.parquet", columns=cols)
val = pd.read_parquet(D / "val.parquet", columns=cols)
test = pd.read_parquet(D / "test.parquet", columns=cols)
hist = merge_histories(build_history(train), build_history(val))

users = build_eval_users(test, hist, N_ITEMS, 99, 42, 4.0, only_positive=True)
print(f"eval users={len(users)}", flush=True)

N_SAMPLE = int(os.environ.get("N_SAMPLE", 8000))
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(len(users), size=min(N_SAMPLE, len(users)), replace=False))
sub = [users[i] for i in idx]

ranker = CoDeDINRanker(N_ITEMS, emb_dim=256)
ranker.load_state_dict(torch.load(REPO / "artifacts" / "v1" / "code_din.pt", map_location="cpu"))
ranker.eval()

uids = [int(u.user) for u in sub]
cands = [u.cand_items for u in sub]
times = np.array([int(u.cand_time) for u in sub], dtype=np.int64)

out = []
for c0 in range(0, len(uids), 1000):
    sc = score_all_pairs(ranker, uids[c0:c0 + 1000], cands[c0:c0 + 1000], hist,
                         times[c0:c0 + 1000], batch_pairs=1024)
    out.extend(sc)
    print(f"  {c0 + 1000}/{len(uids)}", flush=True)

aucs = []
for s in out:
    pos = s[0]
    neg = s[1:]
    aucs.append(((neg < pos).sum() + 0.5 * (neg == pos).sum()) / len(neg))
aucs = np.asarray(aucs)
print(json_result := {
    "n_users": int(len(aucs)),
    "auc_mean": round(float(aucs.mean()), 6),
    "auc_median": round(float(np.median(aucs)), 6),
})
out_path = REPO / "results" / "cascade" / "ranker_protocol_check.json"
out_path.write_text(json.dumps(json_result, ensure_ascii=False, indent=2))
print(f"已写入 {out_path}")