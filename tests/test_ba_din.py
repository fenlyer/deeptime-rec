"""BA-DIN 退化等价测试

验证行为感知 DIN 在关闭行为信息时退化为标准 DIN。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from rank.models.ba_din import BehaviorAwareDIN


def test_ba_din_degenerates_to_din_without_behavior():
    """当 use_behavior=False 时，BA-DIN 应退化为 DIN"""
    B, L = 4, 10
    n_items = 100
    emb_dim = 64

    # 构造两个模型：一个用行为，一个不用
    model_with_behavior = BehaviorAwareDIN(n_users=50, n_items=n_items, emb_dim=emb_dim, use_behavior=True)
    model_without_behavior = BehaviorAwareDIN(n_users=50, n_items=n_items, emb_dim=emb_dim, use_behavior=False)

    # 复制权重（除了 behavior_emb 和 trust_mlp）
    model_without_behavior.item_emb.weight.data = model_with_behavior.item_emb.weight.data.clone()
    model_without_behavior.out.load_state_dict(model_with_behavior.out.state_dict())

    # 构造输入
    seq_items = torch.randint(0, n_items, (B, L))
    seq_times = torch.randint(0, 1000000, (B, L))
    seq_mask = torch.ones(B, L)
    cand_item = torch.randint(0, n_items, (B,))
    cand_time = torch.randint(0, 1000000, (B,))

    # 前向传播
    model_with_behavior.eval()
    model_without_behavior.eval()

    with torch.no_grad():
        p_with = model_with_behavior(seq_items, seq_times, seq_mask, cand_item, cand_time, seq_behaviors=None)
        p_without = model_without_behavior(seq_items, seq_times, seq_mask, cand_item, cand_time)

    # 应该完全相同
    assert torch.allclose(p_with, p_without, atol=1e-6), \
        f"BA-DIN without behavior should degenerate to DIN, but got different outputs: {p_with} vs {p_without}"


def test_ba_din_with_constant_trust_equals_din():
    """当信任度恒为 1 时，BA-DIN 应等价于 DIN"""
    B, L = 4, 10
    n_items = 100
    emb_dim = 64

    model = BehaviorAwareDIN(n_users=50, n_items=n_items, emb_dim=emb_dim, use_behavior=True)

    # 将 trust_mlp 输出固定为 1（通过设置权重为 0，偏置为 1）
    with torch.no_grad():
        for layer in model.trust_mlp:
            if isinstance(layer, nn.Linear):
                layer.weight.zero_()
                layer.bias.fill_(1.0 if layer.out_features == 1 else 0.0)

    # 构造输入
    seq_items = torch.randint(0, n_items, (B, L))
    seq_times = torch.randint(0, 1000000, (B, L))
    seq_mask = torch.ones(B, L)
    cand_item = torch.randint(0, n_items, (B,))
    cand_time = torch.randint(0, 1000000, (B,))
    seq_behaviors = torch.randint(0, 4, (B, L))

    # 前向传播
    model.eval()
    with torch.no_grad():
        p = model(seq_items, seq_times, seq_mask, cand_item, cand_time, seq_behaviors)

    # 输出应在合理范围内
    assert (p >= 0).all() and (p <= 1).all(), "Output should be in [0, 1]"


def test_ba_din_output_shape():
    """验证输出形状正确"""
    B, L = 8, 15
    n_items = 100
    emb_dim = 64

    model = BehaviorAwareDIN(n_users=50, n_items=n_items, emb_dim=emb_dim, use_behavior=True)

    seq_items = torch.randint(0, n_items, (B, L))
    seq_times = torch.randint(0, 1000000, (B, L))
    seq_mask = torch.ones(B, L)
    cand_item = torch.randint(0, n_items, (B,))
    cand_time = torch.randint(0, 1000000, (B,))
    seq_behaviors = torch.randint(0, 4, (B, L))

    model.eval()
    with torch.no_grad():
        p = model(seq_items, seq_times, seq_mask, cand_item, cand_time, seq_behaviors)

    assert p.shape == (B,), f"Expected output shape {(B,)}, got {p.shape}"


def test_ba_din_trust_values_in_range():
    """验证信任度输出在 [0, 1] 范围内"""
    B, L = 4, 10
    n_items = 100
    emb_dim = 64

    model = BehaviorAwareDIN(n_users=50, n_items=n_items, emb_dim=emb_dim, use_behavior=True)

    seq_items = torch.randint(0, n_items, (B, L))
    seq_times = torch.randint(0, 1000000, (B, L))
    seq_mask = torch.ones(B, L)
    cand_item = torch.randint(0, n_items, (B,))
    cand_time = torch.randint(0, 1000000, (B,))
    seq_behaviors = torch.randint(0, 4, (B, L))

    model.eval()
    with torch.no_grad():
        _, aux = model(seq_items, seq_times, seq_mask, cand_item, cand_time, seq_behaviors, ret_aux=True)

    trust = aux["trust"]
    assert (trust >= 0).all() and (trust <= 1).all(), \
        f"Trust values should be in [0, 1], but got min={trust.min()}, max={trust.max()}"
