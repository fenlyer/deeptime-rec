"""样本构造测试（rank/data.py）

覆盖 2026-12-05 决策里修的三处泄漏：
  L1 目标不在输入序列
  L2 序列不含目标时刻之后的行为
  L3 评估序列口径（调用方传 train ∪ val，此处只验证合并函数）
另覆盖 item 0 不是 padding 这一条。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rank.data import (
    BEHAVIOR_MAP,
    build_eval_users,
    build_history,
    build_train_examples,
    load_candidate_index,
    merge_histories,
    sanitize_hard_pool,
    pad_fixed_sequences,
    pad_sequences,
    user_gap_days,
)


def _df(rows, with_behavior=False):
    """rows: list of (user_idx, item_idx, rating, timestamp[, behavior])"""
    if with_behavior:
        return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "timestamp", "behavior"])
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "timestamp"])


class TestTrainExamples:
    def test_target_never_in_sequence(self):
        """L1：每条样本的目标物品不出现在它自己的输入序列里。"""
        hist = build_history(_df([
            (0, 11, 5, 100), (0, 22, 4, 200), (0, 33, 5, 300), (0, 44, 2, 400),
        ]))
        ex = build_train_examples(hist, n_items=100, neg_per_pos=0)
        assert len(ex) == 3                      # n-1 条，最早一条因序列为空丢弃
        items = hist[0][0]
        for u, k, item, t in zip(ex.user, ex.k, ex.item, ex.time):
            seq = items[:k]
            assert int(item) not in set(int(x) for x in seq)
            assert int(item) == int(items[k])

    def test_sequence_has_no_future(self):
        """L2：序列里最晚的时刻严格早于候选时刻。"""
        hist = build_history(_df([
            (1, 5, 5, 100), (1, 6, 5, 200), (1, 7, 5, 300),
        ]))
        ex = build_train_examples(hist, n_items=50, neg_per_pos=0)
        times = hist[1][2]
        for k, cand_t in zip(ex.k, ex.time):
            assert int(cand_t) == int(times[k])
            assert int(times[:k].max()) < int(cand_t)

    def test_negative_label_and_exclusion(self):
        hist = build_history(_df([(0, 1, 5, 10), (0, 2, 5, 20)]))
        ex = build_train_examples(hist, n_items=10, neg_per_pos=4, seed=0)
        negs = [(int(i), float(l)) for i, l in zip(ex.item, ex.label) if l == 0.0]
        assert len(negs) == 4
        for item, label in negs:
            assert label == 0.0
            assert item not in {1, 2}    # 排除该用户 rows[:k+1] 出现过的物品

    def test_low_rating_is_negative(self):
        hist = build_history(_df([(0, 1, 5, 10), (0, 2, 1, 20)]))
        ex = build_train_examples(hist, n_items=10, neg_per_pos=0)
        assert len(ex) == 1
        assert float(ex.label[0]) == 0.0

    def test_single_interaction_user_skipped(self):
        hist = build_history(_df([(0, 1, 5, 10), (1, 2, 5, 20), (1, 3, 5, 30)]))
        ex = build_train_examples(hist, n_items=10, neg_per_pos=0)
        assert set(ex.user.tolist()) == {1}


class TestEvalUsers:
    def test_positive_first_and_negatives_excluded(self):
        hist = build_history(_df([(0, 7, 5, 10), (0, 8, 5, 20)]))
        split = _df([(0, 9, 5, 30)])
        users = build_eval_users(split, hist, n_items=10, n_neg=5, seed=42)
        assert len(users) == 1
        cu = users[0]
        assert int(cu.cand_items[0]) == 9
        assert len(cu.cand_items) == 6
        assert len(set(cu.cand_items.tolist())) == 6
        for it in cu.cand_items[1:]:
            assert int(it) not in {7, 8, 9}

    def test_negative_sampling_is_deterministic(self):
        hist = build_history(_df([(0, 1, 5, 10)]))
        split = _df([(0, 2, 5, 20), (0, 3, 5, 30)])
        a = build_eval_users(split, hist, n_items=500, n_neg=20, seed=42)
        b = build_eval_users(split, hist, n_items=500, n_neg=20, seed=42)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x.cand_items, y.cand_items)

    def test_only_positive_filter(self):
        hist = build_history(_df([(0, 1, 5, 10)]))
        split = _df([(0, 2, 5, 20), (0, 3, 1, 30)])
        users = build_eval_users(split, hist, n_items=10, n_neg=1, only_positive=True)
        assert len(users) == 1
        assert int(users[0].cand_items[0]) == 2


class TestPadding:
    def test_mask_by_length_not_item_value(self):
        """item 0 是合法物品（train.parquet 有 11 行），不能被当 padding。"""
        hist = build_history(_df([(0, 0, 5, 10), (0, 5, 5, 20)]))
        items, times, mask = pad_sequences(np.array([0]), np.array([2]), hist, max_seq=4)
        assert items.tolist() == [[0, 0, 0, 5]]
        assert mask.tolist() == [[0.0, 0.0, 1.0, 1.0]]
        assert times.tolist() == [[0, 0, 10, 20]]

    def test_max_seq_truncates_from_left(self):
        rows = [(0, i + 1, 5, (i + 1) * 10) for i in range(6)]
        hist = build_history(_df(rows))
        items, _, mask = pad_sequences(np.array([0]), np.array([6]), hist, max_seq=3)
        assert items.tolist() == [[4, 5, 6]]
        assert mask.tolist() == [[1.0, 1.0, 1.0]]

    def test_fixed_sequences_truncate_from_left(self):
        # 调用方已按长度裁好；这里只验证超长时左截断、掩码全 1
        seq_items = np.array([[1, 2, 3, 4, 5, 6]])
        seq_times = np.array([[10, 20, 30, 40, 50, 60]])
        items, times, mask = pad_fixed_sequences(seq_items, seq_times, max_seq=4)
        assert mask.tolist() == [[1.0, 1.0, 1.0, 1.0]]
        assert items.tolist() == [[3, 4, 5, 6]]
        assert times.tolist() == [[30, 40, 50, 60]]


class TestMergeAndGap:
    def test_merge_sorts_by_time(self):
        a = build_history(_df([(0, 1, 5, 100)]))
        b = build_history(_df([(0, 2, 5, 50)]))
        m = merge_histories(a, b)
        assert m[0][0].tolist() == [2, 1]

    def test_gap_days_clipped(self):
        hist = build_history(_df([
            (0, 1, 5, 0), (0, 2, 5, 86400 * 2), (0, 3, 5, 86400 * 4),   # 中位 2 天
            (1, 4, 5, 0),                                               # 单条 → 上界
            (2, 5, 5, 0), (2, 6, 5, 0), (2, 7, 5, 0),                   # 同日 → 下界
        ]))
        gap = user_gap_days(hist, np.array([0, 1, 2]), min_gap=1.0, max_gap=5000.0)
        assert gap[0] == pytest.approx(2.0)
        assert gap[1] == pytest.approx(5000.0)
        assert gap[2] == pytest.approx(1.0)


class TestBehaviorAware:
    """行为类型感知相关的测试（方向 A 创新点）"""

    def test_behavior_mapping(self):
        """行为类型 → 整数编码映射正确"""
        assert BEHAVIOR_MAP == {"show": 0, "click": 1, "collect": 2, "buy": 3}

    def test_build_history_with_behavior(self):
        """build_history 能正确提取 behavior 列"""
        df = _df([
            (0, 1, 5, 10, "buy"),
            (0, 2, 3, 20, "click"),
            (0, 3, 4, 30, "collect"),
        ], with_behavior=True)
        hist = build_history(df)
        assert 0 in hist
        items, ratings, times, behaviors = hist[0]
        assert items.tolist() == [1, 2, 3]
        assert behaviors.tolist() == [3, 1, 2]  # buy=3, click=1, collect=2

    def test_build_history_without_behavior(self):
        """无 behavior 列时返回 3 元组"""
        df = _df([(0, 1, 5, 10), (0, 2, 3, 20)])
        hist = build_history(df)
        assert len(hist[0]) == 3

    def test_merge_histories_with_behavior(self):
        """merge_histories 保留 behavior 信息"""
        a = build_history(_df([(0, 1, 5, 100, "buy")], with_behavior=True))
        b = build_history(_df([(0, 2, 3, 50, "click")], with_behavior=True))
        m = merge_histories(a, b)
        items, ratings, times, behaviors = m[0]
        assert items.tolist() == [2, 1]
        assert behaviors.tolist() == [1, 3]  # click=1, buy=3

    def test_pad_sequences_with_behavior(self):
        """pad_sequences 返回 behavior 序列"""
        df = _df([
            (0, 1, 5, 10, "buy"),
            (0, 2, 3, 20, "click"),
            (0, 3, 4, 30, "collect"),
        ], with_behavior=True)
        hist = build_history(df)
        result = pad_sequences(np.array([0]), np.array([3]), hist, max_seq=4)
        assert len(result) == 4  # items, times, mask, behaviors
        items, times, mask, behaviors = result
        assert behaviors.tolist() == [[0, 3, 1, 2]]  # pad 0, then buy=3, click=1, collect=2

    def test_pad_fixed_sequences_with_behavior(self):
        """pad_fixed_sequences 支持 behavior"""
        seq_items = np.array([[1, 2, 3, 4]])
        seq_times = np.array([[10, 20, 30, 40]])
        seq_behaviors = np.array([[3, 1, 2, 0]])
        result = pad_fixed_sequences(seq_items, seq_times, seq_behaviors, max_seq=5)
        assert len(result) == 4
        items, times, mask, behaviors = result
        assert behaviors.tolist() == [[0, 3, 1, 2, 0]]  # 左填充 0

    def test_user_gap_days_with_behavior(self):
        """user_gap_days 兼容 4 元组 hist"""
        df = _df([
            (0, 1, 5, 0, "buy"),
            (0, 2, 5, 86400 * 2, "click"),
            (0, 3, 5, 86400 * 4, "collect"),
        ], with_behavior=True)
        hist = build_history(df)
        gap = user_gap_days(hist, np.array([0]), min_gap=1.0, max_gap=5000.0)
        assert gap[0] == pytest.approx(2.0)

class TestHardNegativeSampling:
    """a21：面向召回候选的难负采样（docs/级联与难负采样_后续计划_20261227.md §3）"""

    def _hist(self):
        return build_history(_df([
            (0, 11, 5, 100), (0, 22, 4, 200), (0, 33, 5, 300), (0, 44, 2, 400),
            (1, 55, 5, 100), (1, 66, 4, 200),
        ]))

    def _hist_all_pos(self):
        """全部 rating>=4：label=0 的行只可能来自负样本，便于按标签计数。"""
        return build_history(_df([
            (0, 11, 5, 100), (0, 22, 5, 200), (0, 33, 5, 300),
            (1, 55, 5, 100), (1, 66, 5, 200),
        ]))

    def test_n_hard_zero_is_identical_to_baseline(self):
        """回归护栏：n_hard=0 时与不传 hard_neg 逐条相同。"""
        hist = self._hist()
        base = build_train_examples(hist, 100, neg_per_pos=2, seed=7)
        same = build_train_examples(hist, 100, neg_per_pos=2, seed=7, n_hard=0)
        assert np.array_equal(base.user, same.user)
        assert np.array_equal(base.k, same.k)
        assert np.array_equal(base.item, same.item)
        assert np.array_equal(base.label, same.label)

    def test_empty_pool_leaves_random_stream_unchanged(self):
        """空池时与基线完全一致——随机负的抽样流不被难负例逻辑扰动。"""
        hist = self._hist()
        base = build_train_examples(hist, 100, neg_per_pos=2, seed=7)
        ext = build_train_examples(hist, 100, neg_per_pos=2, seed=7,
                                   hard_neg={}, n_hard=3)
        assert np.array_equal(base.item, ext.item)
        assert np.array_equal(base.label, ext.label)

    def test_added_rows_come_only_from_pool(self):
        """加难负例后多出来的行全部落在候选池内，且数量 = 正样本位 × n_hard。"""
        hist = self._hist_all_pos()
        pool = {0: np.array([71, 72, 73, 74, 75, 76]), 1: np.array([81, 82, 83])}
        base = build_train_examples(hist, 100, neg_per_pos=2, seed=7)
        ext = build_train_examples(hist, 100, neg_per_pos=2, seed=7,
                                   hard_neg=pool, n_hard=3)
        n_positions = sum(len(hist[u][0]) - 1 for u in hist)
        assert len(ext) - len(base) == n_positions * 3
        added = set(np.asarray(pool[0]).tolist() + pool[1].tolist())
        extra = [int(x) for x in ext.item if int(x) in added]
        assert len(extra) == n_positions * 3

    def test_hard_negatives_never_in_user_history(self):
        """难负例不得是该用户交互过的任何物品（含 k 之后的未来交互）。"""
        hist = self._hist_all_pos()
        # 候选池故意混入用户自己的历史物品，验证建池时被剔除
        pool = {0: np.array([11, 22, 33, 71, 72, 73, 74, 75]),
                1: np.array([55, 66, 81, 82, 83])}
        ex = build_train_examples(hist, 100, neg_per_pos=0, seed=3,
                                  hard_neg=pool, n_hard=4)
        neg = ex.item[ex.label == 0.0]
        assert len(neg) > 0
        for u in (0, 1):
            own = set(int(x) for x in hist[u][0])
            assert not (set(neg[ex.user[ex.label == 0.0] == u].tolist()) & own)

    def test_sample_count(self):
        """每个正样本位产出 1 条目标 + neg_per_pos 条随机负 + n_hard 条难负。"""
        hist = self._hist_all_pos()      # 用户 0：3 个位置，用户 1：1 个位置
        pool = {0: np.array([71, 72, 73, 74]), 1: np.array([81])}
        ex = build_train_examples(hist, 100, neg_per_pos=1, seed=0,
                                  hard_neg=pool, n_hard=2)
        # 用户 0：2 个位置（k=1,2），池 4 个 → 每位 1 目标 + 1 随机 + 2 难负
        # 用户 1：1 个位置，池只有 1 个 → 难负取 1 个（不足不回补）
        assert len(ex) == 2 * (1 + 1 + 2) + 1 * (1 + 1 + 1)     # 11
        assert int((ex.label == 1.0).sum()) == 3

    def test_pool_shorter_than_n_hard_uses_all(self):
        """池不足时取全部，不回补随机负（避免难负例比例随历史长度漂移）。"""
        hist = self._hist_all_pos()
        ex = build_train_examples(hist, 100, neg_per_pos=0, seed=0,
                                  hard_neg={0: np.array([71, 72])}, n_hard=5)
        neg = ex.item[(ex.label == 0.0) & (ex.user == 0)]
        assert set(neg.tolist()) == {71, 72}
        assert len(neg) == 2 * 2       # 用户 0 的 2 个位置 × 池内 2 个

    def test_sanitize_hard_pool(self):
        pool = np.array([1, 2, 3, 4, 5])
        out = sanitize_hard_pool(pool, np.array([3, 5]))
        assert out.tolist() == [1, 2, 4]
        assert sanitize_hard_pool(np.array([], dtype=np.int64),
                                  np.array([1])).tolist() == []

    def test_load_candidate_index(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        df = pd.DataFrame({"user_idx": [1, 1, 0, 0], "item_idx": [9, 8, 7, 6],
                           "rank": [2, 1, 2, 1]})
        p = tmp_path / "cand.parquet"
        pq.write_table(pa.Table.from_pandas(df), p)
        idx = load_candidate_index(p, n_users=5)
        assert idx[0].tolist() == [6, 7]     # 按 rank 升序（名次 1 在前）
        assert idx[1].tolist() == [8, 9]
        with pytest.raises(ValueError):
            load_candidate_index(p, n_users=1)
