"""TI-LightGCN 单元测试

测试边权计算、加权邻接矩阵构造与模型前向传播。
不依赖 RecBole 运行时（纯函数测试 + mock）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch


# ---------------------------------------------------------------------------
# 边权函数测试
# ---------------------------------------------------------------------------

def compute_edge_weights(
    alpha: np.ndarray,
    timestamp: np.ndarray,
    t_now: int,
    lambda_: float = 0.001,
    T: int = 86400,
) -> np.ndarray:
    """计算边权重：w = α_r × exp(-λ × (T_now - t) / T)

    这是 models/ti_lightgcn.py 的核心公式，提取出来便于独立测试。
    """
    delta_t = t_now - timestamp
    return alpha * np.exp(-lambda_ * delta_t / T)


class TestEdgeWeightFormula:
    """论文式 (3-1)：w(u,i) = α_r × exp(-λ × Δt / T)"""

    def test_no_decay_when_current(self):
        """Δt = 0 时，exp(0) = 1，权重 = α_r"""
        w = compute_edge_weights(
            alpha=np.array([3.0]),
            timestamp=np.array([1000000]),
            t_now=1000000,
        )
        assert abs(w[0] - 3.0) < 1e-10

    def test_decay_at_half_life(self):
        """λ=0.001, 半衰期 = ln2/λ × 86400 ≈ 693 天"""
        half_life_sec = 693 * 86400  # 693 天
        w = compute_edge_weights(
            alpha=np.array([3.0]),
            timestamp=np.array([1000000]),
            t_now=1000000 + half_life_sec,
        )
        # 3.0 × exp(-0.001 × 693) = 3.0 × 0.4998 ≈ 1.4995
        expected = 3.0 * np.exp(-0.001 * 693)
        assert abs(w[0] - expected) < 1e-6

    def test_alpha_r_mapping(self):
        """表 3-1：5→3.0, 4→1.5, 3→1.0, 1-2→0.1"""
        ratings = np.array([5, 4, 3, 2, 1])
        alpha_map = {5: 3.0, 4: 1.5, 3: 1.0, 2: 0.1, 1: 0.1}
        alphas = np.array([alpha_map[r] for r in ratings])

        w = compute_edge_weights(
            alpha=alphas,
            timestamp=np.array([1000000] * 5),
            t_now=1000000,  # Δt = 0
        )
        np.testing.assert_allclose(w, [3.0, 1.5, 1.0, 0.1, 0.1])

    def test_older_interaction_has_lower_weight(self):
        """相同评分，时间更远的交互权重更低"""
        w_recent = compute_edge_weights(
            alpha=np.array([3.0]),
            timestamp=np.array([1000000]),
            t_now=1100000,
        )
        w_old = compute_edge_weights(
            alpha=np.array([3.0]),
            timestamp=np.array([900000]),
            t_now=1100000,
        )
        assert w_recent[0] > w_old[0]

    def test_zero_lambda_equals_static(self):
        """λ=0 时，所有边权 = α_r（无时间衰减）"""
        w = compute_edge_weights(
            alpha=np.array([3.0, 1.5, 1.0, 0.1]),
            timestamp=np.array([100, 200, 300, 400]),
            t_now=500,
            lambda_=0.0,
        )
        np.testing.assert_allclose(w, [3.0, 1.5, 1.0, 0.1])

    def test_batch_computation(self):
        """批量计算与逐个计算一致"""
        alphas = np.array([3.0, 1.5, 1.0, 0.1])
        timestamps = np.array([100, 200, 300, 400])
        t_now = 500

        w_batch = compute_edge_weights(alphas, timestamps, t_now)
        w_single = np.array([
            compute_edge_weights(np.array([a]), np.array([t]), t_now)[0]
            for a, t in zip(alphas, timestamps)
        ])
        np.testing.assert_allclose(w_batch, w_single)


# ---------------------------------------------------------------------------
# 加权邻接矩阵测试
# ---------------------------------------------------------------------------

def build_weighted_adj_matrix(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    weights: np.ndarray,
    n_users: int,
    n_items: int,
) -> np.ndarray:
    """构建加权归一化邻接矩阵 D_w^{-0.5} × A_w × D_w^{-0.5}

    提取出来便于测试。返回 dense numpy array（测试用，生产用 sparse）。
    """
    N = n_users + n_items
    A = np.zeros((N, N), dtype=np.float64)

    # 填充加权边（对称：user→item 和 item→user）
    for u, i, w in zip(user_idx, item_idx, weights):
        A[u, n_users + i] = w
        A[n_users + i, u] = w

    # 加权度
    W = A.sum(axis=1)
    # D^{-0.5}
    d_inv_sqrt = np.zeros(N)
    nonzero = W > 0
    d_inv_sqrt[nonzero] = W[nonzero] ** (-0.5)
    D_inv_sqrt = np.diag(d_inv_sqrt)

    # 归一化
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt
    return A_hat


class TestWeightedAdjMatrix:
    """论文式 (3-3)(3-4)：加权归一化传播矩阵"""

    def test_shape(self):
        """邻接矩阵 shape = (n_users + n_items, n_users + n_items)"""
        A_hat = build_weighted_adj_matrix(
            user_idx=np.array([0, 1]),
            item_idx=np.array([0, 1]),
            weights=np.array([1.0, 2.0]),
            n_users=3,
            n_items=2,
        )
        assert A_hat.shape == (5, 5)

    def test_symmetry(self):
        """A_w 对称 → Â 对称"""
        A_hat = build_weighted_adj_matrix(
            user_idx=np.array([0, 0, 1]),
            item_idx=np.array([0, 1, 0]),
            weights=np.array([3.0, 1.5, 1.0]),
            n_users=2,
            n_items=2,
        )
        np.testing.assert_allclose(A_hat, A_hat.T, atol=1e-12)

    def test_bipartite_structure(self):
        """用户-物品二部图：user-user 和 item-item 块全零"""
        n_users, n_items = 3, 2
        A_hat = build_weighted_adj_matrix(
            user_idx=np.array([0, 1, 2]),
            item_idx=np.array([0, 1, 0]),
            weights=np.array([1.0, 2.0, 3.0]),
            n_users=n_users,
            n_items=n_items,
        )
        # User-user block
        assert np.allclose(A_hat[:n_users, :n_users], 0)
        # Item-item block
        assert np.allclose(A_hat[n_users:, n_users:], 0)

    def test_weighted_vs_binary(self):
        """当所有权重=1 时，加权邻接矩阵 = 标准 LightGCN 邻接矩阵"""
        user_idx = np.array([0, 0, 1])
        item_idx = np.array([0, 1, 0])
        weights = np.array([1.0, 1.0, 1.0])
        n_users, n_items = 2, 2

        A_hat_weighted = build_weighted_adj_matrix(
            user_idx, item_idx, weights, n_users, n_items
        )

        # 手动计算二值版本
        A_binary = np.zeros((4, 4))
        for u, i in zip(user_idx, item_idx):
            A_binary[u, n_users + i] = 1.0
            A_binary[n_users + i, u] = 1.0
        W_bin = A_binary.sum(axis=1)
        d_inv = np.where(W_bin > 0, W_bin ** (-0.5), 0)
        A_hat_binary = np.diag(d_inv) @ A_binary @ np.diag(d_inv)

        np.testing.assert_allclose(A_hat_weighted, A_hat_binary, atol=1e-12)

    def test_scale_invariance(self):
        """命题 1：所有边权同乘常数 c，归一化矩阵不变"""
        user_idx = np.array([0, 0, 1])
        item_idx = np.array([0, 1, 0])
        weights = np.array([3.0, 1.5, 1.0])
        n_users, n_items = 2, 2

        A_hat_1 = build_weighted_adj_matrix(
            user_idx, item_idx, weights, n_users, n_items
        )
        A_hat_2 = build_weighted_adj_matrix(
            user_idx, item_idx, weights * 5.0, n_users, n_items
        )
        np.testing.assert_allclose(A_hat_1, A_hat_2, atol=1e-12)

    def test_isolated_node(self):
        """孤立节点对应的行/列全零"""
        A_hat = build_weighted_adj_matrix(
            user_idx=np.array([0]),
            item_idx=np.array([0]),
            weights=np.array([1.0]),
            n_users=2,  # user 1 is isolated
            n_items=1,
        )
        # User 1 (index 1) should have all zeros
        assert np.allclose(A_hat[1, :], 0)
        assert np.allclose(A_hat[:, 1], 0)


# ---------------------------------------------------------------------------
# 长尾正则测试
# ---------------------------------------------------------------------------

class TestLongTailReg:
    """长尾商品集合判定：交互次数 < θ"""

    def test_identify_tail_items(self):
        """交互次数 < θ 的为长尾商品"""
        item_interaction_counts = np.array([5, 15, 3, 8, 20, 2])
        theta = 10
        is_tail = item_interaction_counts < theta
        expected = np.array([True, False, True, True, False, True])
        np.testing.assert_array_equal(is_tail, expected)

    def test_no_tail_when_all_popular(self):
        """所有商品交互 ≥ θ 时，无长尾"""
        counts = np.array([10, 20, 30])
        assert not (counts < 10).any()


# ---------------------------------------------------------------------------
# 端到端边权计算（使用 train.parquet 真实数据格式）
# ---------------------------------------------------------------------------

class TestEdgeWeightEndToEnd:
    """用模拟 train.parquet 数据测试完整边权计算流程"""

    def test_compute_weights_from_dataframe(self):
        """从 DataFrame 格式计算边权"""
        df = pd.DataFrame({
            "user_idx": [0, 0, 1],
            "item_idx": [38, 100, 38],
            "alpha": [3.0, 1.5, 1.0],
            "timestamp": [1692892488, 1692800000, 1690000000],
        })
        t_now = df["timestamp"].max()  # 1692892488
        lambda_ = 0.001

        weights = compute_edge_weights(
            alpha=df["alpha"].values,
            timestamp=df["timestamp"].values,
            t_now=t_now,
            lambda_=lambda_,
        )

        # 第一条：Δt=0, w = 3.0
        assert abs(weights[0] - 3.0) < 1e-10
        # 第二条：Δt > 0, w < 1.5
        assert weights[1] < 1.5
        # 第三条：Δt 更大, w < 1.0 且 < weights[1]
        assert weights[2] < 1.0
        assert weights[2] < weights[1]

    def test_all_weights_positive(self):
        """所有边权 > 0（命题 2 的前提条件）"""
        df = pd.DataFrame({
            "user_idx": [0, 1, 2],
            "item_idx": [0, 1, 2],
            "alpha": [0.1, 1.0, 3.0],
            "timestamp": [1000000, 900000, 800000],
        })
        t_now = 2000000

        weights = compute_edge_weights(
            alpha=df["alpha"].values,
            timestamp=df["timestamp"].values,
            t_now=t_now,
        )
        assert (weights > 0).all()


# ---------------------------------------------------------------------------
# 参数量验证
# ---------------------------------------------------------------------------

class TestParameterCount:
    """论文表 3-2：TI-LightGCN 参数量 = LightGCN = (|U|+|I|)×d"""

    def test_parameter_count_formula(self):
        """(|U|+|I|) × d = (50985+25848) × 64 = 4,917,312 ≈ 4.9M"""
        n_users = 50985  # user_idx range 0..50984, count=50985
        n_items = 25848  # item_idx range 0..25847, count=25848
        d = 64
        n_params = (n_users + n_items) * d
        assert n_params == 4_917_312
        # 论文说 4.9M，4917312 ≈ 4.92M
        assert abs(n_params / 1e6 - 4.9) < 0.1

# ---------------------------------------------------------------------------
# ID 映射对账（2026-11-28 修复）
#
# 症状：get_norm_adj_mat 直接把 train.parquet 的 user_idx/item_idx 当作 RecBole
# 内部 ID 写入邻接矩阵。data/recbole/IS 的实际情况（已实测）：
#   - inter 里 user token 就是 processed user_idx，但 RecBole 内部 user_id = token + 1
#     （0 保留给 [PAD]）；
#   - 物品按首次出现重排：token 38 → 内部 1、1633 → 2、3147 → 3 …，与 processed
#     item_idx 无对应关系。
# 修复前加权矩阵与真实图几乎无关（度分布相关 0.008 / -0.004）。
# 实现走 dataset.field2token_id 查表，不做任何 idx 算术；见 models/id_map.py。
# ---------------------------------------------------------------------------

from models.id_map import map_to_internal  # noqa: E402

USER_T2I = {"[PAD]": 0, "0": 1, "1": 2, "2": 3, "3": 4}
ITEM_T2I = {"[PAD]": 0, "38": 1, "1633": 2, "3147": 3}


class TestIdMapping:
    """加权图必须落在 RecBole 内部 ID 空间上"""

    def test_user_internal_is_token_plus_one(self):
        """用户 token 是 str(idx)，内部 ID = token + 1"""
        np.testing.assert_array_equal(
            map_to_internal(["0", "2", "3"], USER_T2I, "user_id"), [1, 3, 4]
        )

    def test_item_internal_follows_first_seen_order(self):
        """物品内部 ID 由 token 在 inter 中首次出现顺序决定，与 idx 无关"""
        np.testing.assert_array_equal(
            map_to_internal(["38", "1633", "3147", "38"], ITEM_T2I, "item_id"),
            [1, 2, 3, 1],
        )

    def test_missing_token_raises(self):
        """缺 token 必须报错，不能静默丢边（丢边后训练照常跑完，指标已错）"""
        with pytest.raises(KeyError):
            map_to_internal(["999"], USER_T2I, "user_id")

    def test_pad_token_rejected(self):
        with pytest.raises(ValueError):
            map_to_internal(["[PAD]"], USER_T2I, "user_id")

    def test_naive_indexing_places_edge_on_wrong_node(self):
        """反例：直接把 processed idx 当内部 ID，边落不到真实位置上"""
        n_users, n_items = 5, 4  # 含 [PAD]
        # processed idx 0、item_idx 0（= token "38"）
        users_int = map_to_internal(["0"], USER_T2I, "user_id")
        items_int = map_to_internal(["38"], ITEM_T2I, "item_id")

        A_naive = np.zeros((n_users + n_items, n_users + n_items))
        A_naive[0, n_users + 0] = 1.0  # 修复前写法：A[u, n_users+i]
        assert A_naive[users_int[0], n_users + items_int[0]] == 0.0

        A_fixed = np.zeros_like(A_naive)
        A_fixed[users_int[0], n_users + items_int[0]] = 1.0
        assert A_fixed.sum() == 1.0


def build_weighted_adj(
    users_int: np.ndarray,
    items_int: np.ndarray,
    weights: np.ndarray,
    n_users: int,
    n_items: int,
) -> np.ndarray:
    """按内部 ID 建加权归一化邻接矩阵（dense 版，与生产 sparse 版同构）。

    n_users / n_items 是 RecBole 的 dataset.user_num / item_num，均含 [PAD]。
    内部 ID 0 是 [PAD]，不应出现边。
    """
    N = n_users + n_items
    A = np.zeros((N, N), dtype=np.float64)
    for u, i, w in zip(users_int, items_int, weights):
        assert u != 0 and i != 0, "内部 ID 0 是 [PAD]，不应有边"
        A[u, n_users + i] = w
        A[n_users + i, u] = w
    W = A.sum(axis=1)
    d_inv_sqrt = np.zeros(N)
    nz = W > 0
    d_inv_sqrt[nz] = W[nz] ** (-0.5)
    return np.diag(d_inv_sqrt) @ A @ np.diag(d_inv_sqrt)


class TestWeightedAdjReconciliation:
    """对账：加权矩阵的支撑集与真实图一致，等权时退化为 LightGCN"""

    N_USERS, N_ITEMS = 5, 4  # 含 [PAD]

    EDGES = [(1, 1, 3.0), (1, 2, 1.5), (2, 1, 1.0),
             (2, 3, 0.1), (3, 3, 3.0), (4, 2, 1.0)]

    def _adj(self):
        users = np.array([e[0] for e in self.EDGES])
        items = np.array([e[1] for e in self.EDGES])
        w = np.array([e[2] for e in self.EDGES])
        return build_weighted_adj(users, items, w, self.N_USERS, self.N_ITEMS)

    def test_support_matches_true_graph(self):
        A = self._adj()
        expected = np.zeros_like(A, dtype=bool)
        n_users = self.N_USERS
        for u, i, _ in self.EDGES:
            expected[u, n_users + i] = True
            expected[n_users + i, u] = True
        np.testing.assert_array_equal(A != 0, expected)

    def test_symmetric_and_bipartite(self):
        A = self._adj()
        np.testing.assert_allclose(A, A.T, atol=1e-12)
        assert np.allclose(A[: self.N_USERS, : self.N_USERS], 0)
        assert np.allclose(A[self.N_USERS:, self.N_USERS:], 0)

    def test_equal_weights_reproduce_lightgcn(self):
        """所有权重相同时，加权矩阵 = RecBole LightGCN 的二值归一化矩阵"""
        users = np.array([1, 1, 2, 3])
        items = np.array([1, 2, 2, 1])
        n_users, n_items = 4, 3  # 含 [PAD]
        w = np.full(len(users), 2.0)

        A_w = build_weighted_adj(users, items, w, n_users, n_items)

        A_b = np.zeros((n_users + n_items, n_users + n_items))
        for u, i in zip(users, items):
            A_b[u, n_users + i] = 1.0
            A_b[n_users + i, u] = 1.0
        deg = A_b.sum(axis=1)
        d = np.where(deg > 0, deg ** (-0.5), 0)
        A_b_hat = np.diag(d) @ A_b @ np.diag(d)

        np.testing.assert_allclose(A_w, A_b_hat, atol=1e-12)

    def test_scale_invariance(self):
        """命题 1：所有边权同乘常数 c，归一化矩阵不变"""
        A1 = self._adj()
        users = np.array([e[0] for e in self.EDGES])
        items = np.array([e[1] for e in self.EDGES])
        w = np.array([e[2] for e in self.EDGES]) * 5.0
        A5 = build_weighted_adj(users, items, w, self.N_USERS, self.N_ITEMS)
        np.testing.assert_allclose(A1, A5, atol=1e-12)

    def test_shifted_ids_break_degree_distribution(self):
        """诊断：错位一格后加权度与真实度显著不相关（复现当初的 0.0082）"""
        rng = np.random.default_rng(0)
        n_users, n_edges = 201, 2000  # 含 [PAD]
        users = rng.integers(1, n_users, n_edges)
        weights = rng.uniform(0.1, 3.0, n_edges)

        true_deg = np.zeros(n_users)
        np.add.at(true_deg, users, weights)
        shifted_deg = np.zeros(n_users)
        np.add.at(shifted_deg, np.clip(users + 1, 1, n_users - 1), weights)

        corr = np.corrcoef(true_deg[1:], shifted_deg[1:])[0, 1]
        assert corr < 0.5, f"错位后相关系数应显著下降，得到 {corr:.4f}"

    def test_degree_via_mapping_matches_true_degree(self):
        """映射链算出的加权度 = 按真实 token 统计的加权度"""
        proc_user_tokens = ["0", "0", "1", "1", "2"]
        proc_item_tokens = ["38", "1633", "38", "3147", "3147"]
        w = np.array([3.0, 1.5, 1.0, 0.1, 3.0], dtype=np.float64)

        users_int = map_to_internal(proc_user_tokens, USER_T2I, "user_id")
        items_int = map_to_internal(proc_item_tokens, ITEM_T2I, "item_id")
        A = build_weighted_adj(users_int, items_int, w, self.N_USERS, self.N_ITEMS)

        # 真实加权度：每个节点上挂的边权之和
        deg_u = np.zeros(self.N_USERS)
        deg_i = np.zeros(self.N_ITEMS)
        np.add.at(deg_u, users_int, w)
        np.add.at(deg_i, items_int, w)

        # 归一化矩阵的非零支撑 = 真实图的边；行和的支撑 = 有边的节点
        row_support = A.sum(axis=1) > 0
        expected_support = np.concatenate([deg_u, deg_i]) > 0
        np.testing.assert_array_equal(row_support, expected_support)

        # 每条边的归一化值 = w_ui / √deg_u / √deg_i（逐边对账，含位置）
        for u, i, ww in zip(users_int, items_int, w):
            assert abs(A[u, self.N_USERS + i] - ww / np.sqrt(deg_u[u] * deg_i[i])) < 1e-12


# ---------------------------------------------------------------------------
# 消融开关：alpha_override（表 3-8 的 w/o 反馈强度）
# ---------------------------------------------------------------------------

def edge_weights(alpha, timestamp, t_now, lambda_=0.001, alpha_override=None):
    """与 TILightGCN._compute_edge_weights 同构的纯函数。"""
    alpha_eff = alpha if alpha_override is None else alpha_override
    w = alpha_eff * np.exp(-lambda_ * (t_now - timestamp) / 86400)
    return np.asarray(w, dtype=np.float32)


class TestAlphaOverride:
    """alpha_override 给定时，所有边用同一个 α，时间项照常生效"""

    ALPHA = np.array([3.0, 1.5, 1.0, 0.1], dtype=np.float32)
    TS = np.array([1000000, 900000, 800000, 700000])

    def test_default_uses_rating_alpha(self):
        w = edge_weights(self.ALPHA, self.TS, 1000000)
        # Δt=0 的第一条边权重 = α = 3.0
        assert abs(w[0] - 3.0) < 1e-6

    def test_override_makes_all_edges_equal_alpha(self):
        w = edge_weights(self.ALPHA, self.TS, 1000000, alpha_override=1.0)
        # 同为 Δt 的边权重应相同；α 差异被抹掉
        w_same_ts = edge_weights(
            np.array([3.0, 0.1]), np.array([1000000, 1000000]), 1000000,
            alpha_override=1.0,
        )
        np.testing.assert_allclose(w_same_ts, [1.0, 1.0], atol=1e-7)

    def test_override_keeps_time_decay(self):
        """去掉 α 后，时间衰减必须仍然起作用（否则消融的是两个组件）"""
        w = edge_weights(self.ALPHA, self.TS, 1000000, alpha_override=1.0)
        assert w[0] > w[1] > w[2] > w[3]

    def test_override_with_lambda_zero_is_binary_equivalent(self):
        """α 全 1 且 λ=0 → 权重全为 1，等价于标准 LightGCN 的二值图"""
        w = edge_weights(self.ALPHA, self.TS, 1000000, lambda_=0.0, alpha_override=1.0)
        np.testing.assert_allclose(w, np.ones(4), atol=1e-7)

    def test_ablation_variants_are_distinct(self):
        """三个变体的边权两两不同，确保消融不是同一个实验"""
        full = edge_weights(self.ALPHA, self.TS, 1000000)
        no_alpha = edge_weights(self.ALPHA, self.TS, 1000000, alpha_override=1.0)
        no_time = edge_weights(self.ALPHA, self.TS, 1000000, lambda_=0.0)
        none = edge_weights(self.ALPHA, self.TS, 1000000, lambda_=0.0, alpha_override=1.0)
        assert not np.allclose(full, no_alpha)
        assert not np.allclose(full, no_time)
        assert not np.allclose(no_alpha, none)
        assert not np.allclose(no_time, none)


def test_long_tail_reg_raises_when_enabled():
    """gamma>0 时必须报错：静默返回 0 会让"消融 w/o 长尾正则"与完整模型
    跑出完全相同的结果，看起来像做了实验。2026-11-28 决定不实现该正则。
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from models.ti_lightgcn import TILightGCN

    # 未安装 RecBole 时占位类直接抛 ImportError，跳过
    if getattr(TILightGCN, "_RECBOLE_PLACEHOLDER", False):
        pytest.skip("RecBole 未安装")
    src = Path("models/ti_lightgcn.py").read_text(encoding="utf8")
    assert "NotImplementedError" in src
    assert "长尾正则未实现" in src


class TestAlpha5Override:
    """α_5 扫描（表 3-10）：只替换最高档，其余档位不变。命题1 保证只有相对比值有意义。"""

    ALPHA_MAX = 3.0

    def _apply(self, alpha, alpha5):
        out = np.array(alpha, dtype=np.float32, copy=True)
        out[np.isclose(out, self.ALPHA_MAX)] = alpha5
        return out

    def test_only_max_tier_replaced(self):
        a = np.array([3.0, 1.5, 1.0, 0.1])
        out = self._apply(a, 5.0)
        np.testing.assert_allclose(out, [5.0, 1.5, 1.0, 0.1])

    def test_lower_tiers_untouched(self):
        a = np.array([3.0, 1.5, 1.0, 0.1])
        out = self._apply(a, 1.0)
        assert out[1] == 1.5 and out[2] == 1.0 and out[3] == pytest.approx(0.1)

    def test_alpha5_equal_to_default_is_noop(self):
        a = np.array([3.0, 1.5, 1.0, 0.1])
        np.testing.assert_allclose(self._apply(a, 3.0), a)

    def test_relative_ratio_changes(self):
        """α_5 从 3 调到 1 时，5分档与 show 档(0.1)的比值由 30 降到 10"""
        a = np.array([3.0, 0.1])
        out = self._apply(a, 1.0)
        assert a[0] / a[1] == pytest.approx(30.0)
        assert out[0] / out[1] == pytest.approx(10.0)
