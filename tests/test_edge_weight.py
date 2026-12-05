"""边权共享实现与 TISGL 的单元测试

覆盖：
  - edge_weights 的公式、α 覆盖、时间衰减、边界
  - normalized_weighted_adj 的对称性、尺度不变性、孤立节点
  - row_normalize_keep 与 gcn_norm 在等权时的一致性
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from models.edge_weight import (
    ALPHA_MAX,
    edge_weights,
    normalized_weighted_adj,
    row_normalize_keep,
)


class TestEdgeWeights:
    def test_no_decay_at_now(self):
        w = edge_weights(np.array([3.0]), np.array([1000]), 1000)
        assert abs(w[0] - 3.0) < 1e-6

    def test_half_life(self):
        """λ=0.001 时半衰期 = ln2/0.001 天 ≈ 693 天。"""
        half = int(693 * 86400)
        w = edge_weights(np.array([1.0]), np.array([0]), 0 + half)
        assert abs(w[0] - np.exp(-0.001 * 693)) < 1e-6

    def test_monotone_in_time(self):
        ts = np.array([900, 800, 700, 0])
        w = edge_weights(np.array([1.0] * 4), ts, 1000)
        assert w[0] > w[1] > w[2] > w[3]

    def test_alpha_override(self):
        w = edge_weights(np.array([3.0, 0.1]), np.array([1000, 1000]), 1000,
                         alpha_override=1.0)
        np.testing.assert_allclose(w, [1.0, 1.0], atol=1e-7)

    def test_alpha5_override_only_max_tier(self):
        a = np.array([ALPHA_MAX, 1.5, 1.0, 0.1], dtype=np.float32)
        w = edge_weights(a, np.array([1000] * 4), 1000, alpha5_override=5.0)
        np.testing.assert_allclose(w, [5.0, 1.5, 1.0, 0.1], atol=1e-6)

    def test_lambda_zero_and_alpha_one_is_binary(self):
        w = edge_weights(np.array([3.0, 1.5]), np.array([1, 2]), 100,
                         lambda_=0.0, alpha_override=1.0)
        np.testing.assert_allclose(w, [1.0, 1.0], atol=1e-7)

    def test_t_base_overrides_global_clock(self):
        """用户相对时钟：基准时刻由 t_base 逐边给出。"""
        w_global = edge_weights(np.array([1.0, 1.0]), np.array([100, 200]), 1000)
        w_rel = edge_weights(np.array([1.0, 1.0]), np.array([100, 200]), 0,
                             t_base=np.array([100, 200]))
        assert w_global[0] < w_global[1]
        np.testing.assert_allclose(w_rel, [1.0, 1.0], atol=1e-7)

    def test_all_weights_positive(self):
        w = edge_weights(np.array([0.1] * 5), np.array([0] * 5), 10 ** 8)
        assert np.all(w > 0)


class TestNormalizedWeightedAdj:
    def test_symmetric(self):
        L = normalized_weighted_adj(
            np.array([1, 2]), np.array([3, 4]), np.array([2.0, 3.0]), 5, 5)
        M = L.tocsr()
        np.testing.assert_allclose(M.toarray(), M.toarray().T, atol=1e-7)

    def test_bipartite_structure(self):
        """用户—用户、物品—物品之间不应有边。"""
        L = normalized_weighted_adj(
            np.array([1]), np.array([2]), np.array([1.0]), 5, 5).tocsr().toarray()
        n_u = 5
        assert L[1, 1] == 0 and L[n_u + 2, n_u + 2] == 0
        assert L[1, n_u + 2] > 0 and L[n_u + 2, 1] > 0

    def test_per_edge_value(self):
        """每条边的归一化值 = w / √d_u / √d_i。"""
        u = np.array([1, 1])
        i = np.array([3, 4])
        w = np.array([2.0, 3.0])
        L = normalized_weighted_adj(u, i, w, 5, 5).tocsr()
        d_u = 5.0
        d_i3, d_i4 = 2.0, 3.0
        assert abs(L[1, 5 + 3] - 2.0 / np.sqrt(d_u * d_i3)) < 1e-6
        assert abs(L[1, 5 + 4] - 3.0 / np.sqrt(d_u * d_i4)) < 1e-6

    def test_scale_invariance(self):
        """所有边同乘常数，归一化后矩阵不变（论文命题 1）。"""
        u = np.array([1, 1, 2])
        i = np.array([3, 4, 3])
        w = np.array([1.0, 2.0, 3.0])
        A = normalized_weighted_adj(u, i, w, 5, 5).tocsr().toarray()
        B = normalized_weighted_adj(u, i, w * 7.0, 5, 5).tocsr().toarray()
        np.testing.assert_allclose(A, B, atol=1e-6)

    def test_isolated_node_row_is_zero(self):
        """只有 (user0, item0) 一条边；其余用户与物品均为孤立节点。"""
        L = normalized_weighted_adj(
            np.array([0]), np.array([0]), np.array([1.0]), 3, 3).tocsr().toarray()
        n_u = 3
        assert L[0, n_u] > 0 and L[n_u, 0] > 0   # 唯一存在的边（对称）
        assert np.all(L[1:n_u, :] == 0)          # 用户 1、2 全 0
        assert np.all(L[:, 1:] == 0) or np.all(L[n_u + 1:, :] == 0)  # 物品 1、2 全 0
        assert np.all(L[n_u + 1:, :] == 0)
        assert np.all(L[:, n_u + 1:] == 0)


class TestRowNormalizeKeep:
    def test_matches_gcn_norm_when_equal(self):
        """等权时与 gcn_norm 结果一致。"""
        from torch_geometric.nn.conv.gcn_conv import gcn_norm

        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
        w = torch.ones(3)
        ours = row_normalize_keep(edge_index, w)

        ei, ew = gcn_norm(edge_index, w, num_nodes=3, add_self_loops=False)
        # gcn_norm 用 (row, col) 的度做 1/√d 对称归一
        np.testing.assert_allclose(ours.numpy(), ew.numpy(), atol=1e-6)

    def test_preserves_relative_weight(self):
        edge_index = torch.tensor([[0, 0], [1, 2]])
        w = torch.tensor([1.0, 4.0])
        out = row_normalize_keep(edge_index, w)
        # 同出度，比值应保持 1:4
        assert abs(float(out[1] / out[0]) - 4.0) < 1e-5


def test_tisgl_importable():
    """TISGL 只有在 RecBole 环境可导入；此处只断言模块可解析。"""
    import models.ti_sgl as m
    assert hasattr(m, 'TISGL')


class TestUserRelativeClock:
    """诊断4（表 3-17）：用户相对时钟。"""

    def test_base_is_per_user_latest(self):
        from models.edge_weight import user_relative_base

        base = user_relative_base(
            np.array([0, 0, 1, 1, 1]), np.array([100, 500, 20, 900, 400]))
        np.testing.assert_allclose(base, [500, 500, 900, 900, 900])

    def test_single_interaction_user_has_no_decay(self):
        from models.edge_weight import user_relative_base

        base = user_relative_base(np.array([7]), np.array([12345]))
        assert base[0] == 12345

    def test_relative_clock_ignores_global_gap(self):
        """全局时钟下越晚的交互权重越大；相对时钟下只比用户内部的新旧。"""
        from models.edge_weight import user_relative_base

        ts = np.array([100, 200, 1000])
        users = np.array([0, 0, 1])
        w_global = edge_weights(np.ones(3), ts, 2000)
        w_rel = edge_weights(np.ones(3), ts, 2000,
                             t_base=user_relative_base(users, ts))
        # 用户0 内部：100 早于 200；用户1 只有一条，Δt=0
        assert w_rel[0] < w_rel[1]
        assert abs(w_rel[2] - 1.0) < 1e-6
        # 全局时钟会按绝对时间拉开，用户1 的 1000 反而更重
        assert w_global[2] > w_global[1]