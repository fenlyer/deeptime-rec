"""排序模型样本构造（第四章唯一实现）

口径（2026-12-05 决策，docs/decisions.md）
----
训练样本（修 L1 / L2）
    对每个用户的训练集历史 rows（按 timestamp 升序），
        for k in 1 .. n-1:  seq = rows[:k]，target = rows[k]
    即目标物品只出现在候选位、不出现在输入序列里（L1），
    序列只含候选时刻之前的行为、不含未来（L2）。
    最早一条因序列为空被丢弃。每个正样本配 1 个随机负样本（同一候选时刻，
    排除该用户 rows[:k+1] 里出现过的物品）。

评估样本（1 正 + 99 负）
    默认负采样排序：每个用户的 val/test 目标视为 1 个正样本，另抽 99 个
    不在其历史中的物品。负样本由固定 seed 生成、跨模型共享，保证配对。
    val 的输入序列 = train；test 的输入序列 = train ∪ val（修 L3，与第三章
    屏蔽口径一致）。

    item_idx 从 0 开始，0 是合法物品（train.parquet 中有 11 行 item_idx=0），
    因此序列上下文必须用**实际长度**判定掩码，不能用 item_id != 0。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

DEFAULT_MAX_SEQ = 50
NEG_PER_POS = 1
EVAL_NEG = 99


# --------------------------------------------------------------------------- 历史
def load_split(path: Path | str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    need = {"user_idx", "item_idx", "rating", "timestamp"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path} 缺少列 {sorted(missing)}")
    return df[["user_idx", "item_idx", "rating", "timestamp"]]


def build_history(df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """{user_idx: (items, ratings, times)}，按 timestamp 升序（同一时刻保持原顺序）。"""
    df = df.sort_values(["user_idx", "timestamp"], kind="stable")
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for u, g in df.groupby("user_idx", sort=True):
        out[int(u)] = (
            g["item_idx"].to_numpy(np.int64),
            g["rating"].to_numpy(np.int64),
            g["timestamp"].to_numpy(np.int64),
        )
    return out


def merge_histories(*hists) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """把多份 split 的历史并成一份（test 的序列要用 train ∪ val）。"""
    merged: dict[int, list[tuple[int, int, int]]] = {}
    for h in hists:
        for u, (items, ratings, times) in h.items():
            merged.setdefault(u, []).extend(
                (int(i), int(r), int(t)) for i, r, t in zip(items, ratings, times)
            )
    out = {}
    for u, rows in merged.items():
        rows.sort(key=lambda x: x[2])
        arr = np.asarray(rows, dtype=np.int64)
        out[u] = (arr[:, 0], arr[:, 1], arr[:, 2])
    return out


# --------------------------------------------------------------------------- 训练样本
@dataclass
class TrainExamples:
    """扁平样本数组，逐条为 (user, k, item, time, label)。

    seq 由 k 在批次构造时切出（rows[:k]），不在这里物化，避免 52 万条样本
    各存一份 Python 列表。
    """

    user: np.ndarray      # int32
    k: np.ndarray         # int32，序列长度
    item: np.ndarray      # int32
    time: np.ndarray      # int64
    label: np.ndarray     # float32

    def __len__(self) -> int:
        return len(self.item)

    def shuffle(self, rng: np.random.Generator) -> "TrainExamples":
        perm = rng.permutation(len(self))
        return TrainExamples(self.user[perm], self.k[perm], self.item[perm],
                             self.time[perm], self.label[perm])


def build_train_examples(
    hist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_items: int,
    neg_per_pos: int = NEG_PER_POS,
    seed: int = 0,
    pos_threshold: float = 4.0,
) -> TrainExamples:
    """每个用户对 k=1..n-1 生成 1 条样本 + neg_per_pos 条随机负样本。"""
    rng = np.random.default_rng(seed)
    users, ks, items, times, labels = [], [], [], [], []

    for u, (hi, hr, ht) in hist.items():
        n = len(hi)
        if n < 2:
            continue
        for k in range(1, n):
            cand_item, cand_time = int(hi[k]), int(ht[k])
            users.append(u)
            ks.append(k)
            items.append(cand_item)
            times.append(cand_time)
            labels.append(1.0 if int(hr[k]) >= pos_threshold else 0.0)

            seen = set(int(x) for x in hi[: k + 1])
            for _ in range(neg_per_pos):
                neg = _sample_negative(rng, n_items, seen, 50)
                if neg is None:
                    continue
                users.append(u)
                ks.append(k)
                items.append(neg)
                times.append(cand_time)
                labels.append(0.0)

    return TrainExamples(
        np.asarray(users, np.int32),
        np.asarray(ks, np.int32),
        np.asarray(items, np.int32),
        np.asarray(times, np.int64),
        np.asarray(labels, np.float32),
    )


def _sample_negative(rng, n_items: int, exclude: set[int], retries: int = 50) -> int | None:
    for _ in range(retries):
        cand = int(rng.integers(0, n_items))
        if cand not in exclude:
            return cand
    return None


# --------------------------------------------------------------------------- 评估样本
@dataclass
class EvalUser:
    user: int
    cand_items: np.ndarray   # (n_cand,) 第 0 个是正样本
    cand_time: int
    pos_index: int           # 恒为 0，保留字段以便将来换采样布局


def build_eval_users(
    split: pd.DataFrame,
    seq_hist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_items: int,
    n_neg: int = EVAL_NEG,
    seed: int = 42,
    pos_threshold: float = 4.0,
    only_positive: bool = False,
) -> list[EvalUser]:
    """每个 val/test 目标 → 1 正 + n_neg 负（负样本由 seed 固定，跨模型共享）。

    seq_hist 是构造输入序列用的历史：val 传 train，test 传 train ∪ val。
    only_positive=True 时只保留 rating >= pos_threshold 的目标（与 eval.yaml 的
    target: pos 口径一致；"all" 口径下负样本标签也参与，所以默认 False）。
    """
    rng = np.random.default_rng(seed)
    out: list[EvalUser] = []
    for u, i, r, t in zip(split["user_idx"], split["item_idx"],
                          split["rating"], split["timestamp"]):
        u, i, r, t = int(u), int(i), int(r), int(t)
        if only_positive and r < pos_threshold:
            continue
        hist = seq_hist.get(u)
        seen = set(int(x) for x in hist[0]) if hist is not None else set()
        seen.add(i)
        cands = [i]
        for _ in range(n_neg):
            neg = _sample_negative(rng, n_items, seen, 50)
            if neg is None:
                continue
            cands.append(neg)
            seen.add(neg)
        out.append(EvalUser(u, np.asarray(cands, np.int64), t, 0))
    return out


# --------------------------------------------------------------------------- 批次
def pad_sequences(
    user_ids: np.ndarray,
    ks: np.ndarray,
    hist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_seq: int = DEFAULT_MAX_SEQ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按实际长度构造 (items, times, mask)，右侧对齐。

    mask 由长度决定，不看 item 值（item 0 是合法物品）。
    超出 max_seq 时取最近的 max_seq 条。
    """
    b = len(user_ids)
    items = np.zeros((b, max_seq), np.int64)
    times = np.zeros((b, max_seq), np.int64)
    mask = np.zeros((b, max_seq), np.float32)
    for row, (u, k) in enumerate(zip(user_ids, ks)):
        hi, _, ht = hist[int(u)]
        n_used = min(int(k), max_seq, len(hi))
        if n_used <= 0:
            continue
        lo = int(k) - n_used
        items[row, -n_used:] = hi[lo:lo + n_used]
        times[row, -n_used:] = ht[lo:lo + n_used]
        mask[row, -n_used:] = 1.0
    return items, times, mask


def pad_fixed_sequences(
    seq_items: np.ndarray,
    seq_times: np.ndarray,
    max_seq: int = DEFAULT_MAX_SEQ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """评估用：同一用户的序列在其全部候选上复用，直接整批 pad。"""
    b, n = seq_items.shape
    if n > max_seq:
        seq_items = seq_items[:, -max_seq:]
        seq_times = seq_times[:, -max_seq:]
        n = max_seq
    items = np.zeros((b, max_seq), np.int64)
    times = np.zeros((b, max_seq), np.int64)
    mask = np.zeros((b, max_seq), np.float32)
    items[:, -n:] = seq_items
    times[:, -n:] = seq_times
    mask[:, -n:] = 1.0
    return items, times, mask


def user_gap_days(
    hist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    users: np.ndarray,
    min_gap: float = 1.0,
    max_gap: float = 5000.0,
) -> np.ndarray:
    """用户历史交互间隔中位数（天），clip 到 [min_gap, max_gap]。

    单条历史的用户没有间隔，返回 max_gap（即最小 γ）。clip 同时避免
    γ=ln2/gap 发散（同日多条的 p10 组 gap=0）。
    """
    out = np.empty(len(users), np.float64)
    for idx, u in enumerate(users):
        _, _, ht = hist[int(u)]
        if len(ht) < 2:
            out[idx] = max_gap
            continue
        gaps = np.diff(ht) / 86400.0
        out[idx] = min(max(float(np.median(gaps)), min_gap), max_gap)
    return out


def iter_batches(n: int, batch_size: int, rng: np.random.Generator | None = None
                 ) -> Iterator[np.ndarray]:
    idx = np.arange(n)
    if rng is not None:
        idx = rng.permutation(idx)
    for s in range(0, n, batch_size):
        yield idx[s: s + batch_size]