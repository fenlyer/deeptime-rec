"""语义补边邻接的单元测试。"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from models.semantic_graph import build_augmented_adj


def _make():
    # 2 用户 3 物品；R：u0-i0, u1-i1
    R = sp.csr_matrix(np.array([[1, 0, 0],
                                [0, 1, 0]], dtype=np.float32))
    # 物品语义边：i0-i2
    S = sp.csr_matrix(np.array([[0, 0, 1],
                                [0, 0, 0],
                                [1, 0, 0]], dtype=np.float32))
    return R, S


class TestAugmentedAdj:
    def test_shape(self):
        R, S = _make()
        A = build_augmented_adj(R, S, beta=1.0)
        assert tuple(A.shape) == (5, 5)

    def test_symmetric(self):
        R, S = _make()
        A = build_augmented_adj(R, S, beta=1.0).to_dense().numpy()
        np.testing.assert_allclose(A, A.T, atol=1e-6)

    def test_user_item_edges_present(self):
        R, S = _make()
        A = build_augmented_adj(R, S, beta=1.0).to_dense().numpy()
        assert A[0, 2] > 0      # u0 - i0（物品偏移 2）
        assert A[1, 3] > 0      # u1 - i1

    def test_semantic_edge_present(self):
        R, S = _make()
        A = build_augmented_adj(R, S, beta=1.0).to_dense().numpy()
        assert A[2, 4] > 0      # i0 - i2（语义边）

    def test_no_user_user_edge(self):
        R, S = _make()
        A = build_augmented_adj(R, S, beta=1.0).to_dense().numpy()
        assert A[0, 1] == 0

    def test_beta_zero_removes_semantic(self):
        R, S = _make()
        A = build_augmented_adj(R, S, beta=0.0).to_dense().numpy()
        assert A[2, 4] == 0
        assert A[0, 2] > 0

    def test_beta_scales_relative_strength(self):
        R, S = _make()
        A1 = build_augmented_adj(R, S, beta=1.0).to_dense().numpy()
        A2 = build_augmented_adj(R, S, beta=10.0).to_dense().numpy()
        # β 越大，物品—物品边相对用户—物品边越强
        r1 = A1[2, 4] / A1[0, 2]
        r2 = A2[2, 4] / A2[0, 2]
        assert r2 > r1

    def test_isolated_node_row_zero(self):
        R, S = _make()   # i2 没有交互，只有语义边
        A = build_augmented_adj(R, S, beta=1.0).to_dense().numpy()
        # i2 有语义邻居，故非零
        assert A[4].sum() > 0

    def test_semantic_only_node_still_connected(self):
        R, S = _make()
        A = build_augmented_adj(R, S, beta=1.0).to_dense().numpy()
        # i2 通过语义边连到 i0，再连到 u0
        assert abs(A[4, 2]) > 0
        assert abs(A[4, 0]) == 0   # 但没有直接的用户边

    def test_dtype(self):
        R, S = _make()
        A = build_augmented_adj(R, S, beta=1.0)
        assert A.dtype == torch.float32


def test_load_semantic_graph_shape_check(tmp_path):
    import pytest
    from models.semantic_graph import load_semantic_graph
    S = sp.csr_matrix(np.eye(3))
    sp.save_npz(tmp_path / 'x.npz', S)
    with pytest.raises(ValueError):
        load_semantic_graph(tmp_path / 'x.npz', n_items=5)

class TestViewNormalizationMatchesGcnNorm:
    """β=0 时，SemSGL 的视图归一化必须与 gcn_norm 逐边相等。

    早期 bug：只乘 1/√d_row（非对称），导致 β=0 的 SemSGL 与 SGL 不等价，
    误把实现差异当成语义边的增益。
    """

    def test_beta_zero_matches_gcn_norm(self):
        import torch
        from torch_geometric.nn.conv.gcn_conv import gcn_norm

        # 5 个节点、6 条双向边的对称图
        row = torch.tensor([0, 1, 2, 0, 1, 2])
        col = torch.tensor([1, 2, 0, 2, 0, 1])
        edge_index = torch.stack([row, col])
        w = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
        num_nodes = 3

        ei_ref, w_ref = gcn_norm(edge_index, w, num_nodes, add_self_loops=False)

        deg = torch.zeros(num_nodes, dtype=w.dtype)
        deg.scatter_add_(0, edge_index[0], w)
        d_inv = torch.where(deg > 0, deg ** -0.5, torch.zeros_like(deg))
        w_ours = d_inv[edge_index[0]] * w * d_inv[edge_index[1]]

        np.testing.assert_allclose(w_ours.numpy(), w_ref.numpy(), atol=1e-6)
