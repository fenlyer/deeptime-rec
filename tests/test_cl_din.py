"""CL-DIN 退化等价测试

T1: λ=0 时前向与 DIN 逐位相同
T2: 对比损失在 batch 全负样本时为 0
T3: 对比损失在正样本对齐时更小
T4: 训练一步后 item 嵌入收到对比梯度
"""

from __future__ import annotations

import torch

from rank.models.cl_din import CLDIN, contrastive_loss


def _toy():
    torch.manual_seed(0)
    B, L, D = 6, 5, 8
    seq_items = torch.randint(1, 30, (B, L))
    seq_times = torch.arange(0, B * L, dtype=torch.float32).reshape(B, L) * 86400
    seq_mask = torch.ones(B, L)
    cand_item = torch.randint(1, 30, (B,))
    cand_time = torch.full((B,), 100 * 86400, dtype=torch.float32)
    return seq_items, seq_times, seq_mask, cand_item, cand_time


def test_t1_forward_matches_din_when_lambda_zero():
    """前向与 RankModel(variant='din') 逐位相同（同一份权重、同一输入）。"""
    from rank.models.rank_model import build_model
    D = 8
    seq_items, seq_times, seq_mask, cand_item, cand_time = _toy()

    din = build_model("a0", 50, 30, emb_dim=D)
    cl = CLDIN(50, 30, emb_dim=D)
    # 拷贝共享权重：item_emb / pool.mlp / out
    cl.item_emb.weight.data = din.item_emb.weight.data.clone()
    cl.pool.load_state_dict(din.pool.state_dict())
    cl.out.load_state_dict(din.out.state_dict())
    din.eval(); cl.eval()

    gap = torch.full((6,), 5.0)
    with torch.no_grad():
        p_din = din(seq_items, seq_times, seq_mask, cand_item, cand_time, gap)
        p_cl, _ = cl(seq_items, seq_times, seq_mask, cand_item, cand_time)
    assert torch.equal(p_din, p_cl), (p_din - p_cl).abs().max().item()


def test_t2_cl_zero_when_no_positive():
    h = torch.randn(4, 8)
    e = torch.randn(4, 8)
    labels = torch.zeros(4)
    assert contrastive_loss(h, e, labels).item() == 0.0


def test_t3_cl_lower_when_aligned():
    torch.manual_seed(1)
    e = torch.randn(4, 8)
    h_aligned = e + 0.1 * torch.randn(4, 8)     # 近似对齐
    h_random = torch.randn(4, 8)
    labels = torch.ones(4)
    l_aligned = contrastive_loss(h_aligned, e, labels).item()
    l_random = contrastive_loss(h_random, e, labels).item()
    assert l_aligned < l_random


def test_t4_gradient_flows_to_embeddings():
    torch.manual_seed(0)
    B, L, D = 8, 5, 8
    seq_items = torch.randint(1, 30, (B, L))
    seq_times = torch.arange(0, B * L, dtype=torch.float32).reshape(B, L) * 86400
    seq_mask = torch.ones(B, L)
    cand_item = torch.randint(1, 30, (B,))
    cand_time = torch.full((B,), 100 * 86400, dtype=torch.float32)
    labels = torch.tensor([1.0] * 6 + [0.0] * 2)

    cl = CLDIN(50, 30, emb_dim=D)
    p, h_u = cl(seq_items, seq_times, seq_mask, cand_item, cand_time)
    cand_e = cl.item_emb(cand_item)
    loss = p.sum() * 0 + contrastive_loss(h_u, cand_e, labels)
    loss.backward()
    assert cl.item_emb.weight.grad is not None
    assert cl.item_emb.weight.grad.abs().sum() > 0
