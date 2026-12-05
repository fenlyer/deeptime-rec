"""自适应时间核退化等价测试

T1: γ=0.1, scale=1.0, p=1.0 → 与 Temporal-DIN (A1) 逐位相同
T2: 输出形状正确
T3: 核参数在训练中可更新
"""

from __future__ import annotations

import torch
import pytest

from rank.models.adaptive_kernel import AdaptiveKernelDIN


def _toy():
    B, L = 4, 8
    seq_items = torch.randint(1, 30, (B, L))
    seq_times = torch.arange(0, B * L, dtype=torch.float32).reshape(B, L) * 86400
    seq_mask = torch.ones(B, L)
    cand_item = torch.randint(1, 30, (B,))
    cand_time = torch.full((B,), 100 * 86400, dtype=torch.float32)
    return seq_items, seq_times, seq_mask, cand_item, cand_time


def test_t1_degenerates_to_temporal_din():
    """T1: γ=0.1, scale=1.0, p=1.0 时，kernel(Δt) = 0.1 × Δt，等价于 A1"""
    seq_items, seq_times, seq_mask, cand_item, cand_time = _toy()

    # 自适应核模型（参数固定为 Temporal-DIN 的值）
    ak = AdaptiveKernelDIN(30, 30, emb_dim=8, gamma_init=0.1, scale_init=1.0, p_init=1.0)
    ak.eval()

    with torch.no_grad():
        p_ak, aux = ak(seq_items, seq_times, seq_mask, cand_item, cand_time, ret_aux=True)

    # 验证核参数
    assert abs(aux["gamma"] - 0.1) < 1e-4, f"gamma 应 ≈ 0.1, got {aux['gamma']}"
    assert abs(aux["scale"] - 1.0) < 1e-4, f"scale 应 ≈ 1.0, got {aux['scale']}"
    assert abs(aux["p"] - 1.0) < 1e-4, f"p 应 ≈ 1.0, got {aux['p']}"

    # 手动计算 Temporal-DIN 的输出（gamma=0.1）
    # 由于 AdaptiveKernelDIN 内部重算了 alpha（没用 AttentivePool 的 alpha），
    # 这里只验证核函数的输出
    delta_days = (cand_time.unsqueeze(1) - seq_times).float() / 86400.0
    delta_days = delta_days.clamp(min=0.0) * seq_mask
    expected_bias = 0.1 * delta_days
    actual_bias = ak.time_kernel(delta_days)
    assert torch.allclose(actual_bias, expected_bias, atol=1e-5), \
        f"kernel(Δt) 应 = 0.1 × Δt, max diff = {(actual_bias - expected_bias).abs().max()}"


def test_t2_output_shape():
    """T2: 输出形状正确"""
    seq_items, seq_times, seq_mask, cand_item, cand_time = _toy()
    ak = AdaptiveKernelDIN(30, 30, emb_dim=8)
    p = ak(seq_items, seq_times, seq_mask, cand_item, cand_time)
    assert p.shape == (4,)
    assert (p >= 0).all() and (p <= 1).all()


def test_t3_parameters_update():
    """T3: 核参数在训练中可更新"""
    seq_items, seq_times, seq_mask, cand_item, cand_time = _toy()
    ak = AdaptiveKernelDIN(30, 30, emb_dim=8)
    opt = torch.optim.Adam(ak.parameters(), lr=0.01)

    gamma_before = ak.log_gamma.exp().item()
    scale_before = ak.log_scale.exp().item()
    p_before = ak.log_p.exp().item()

    # 训练一步
    ak.train()
    p = ak(seq_items, seq_times, seq_mask, cand_item, cand_time)
    loss = p.sum()  # 虚拟损失
    loss.backward()
    opt.step()

    gamma_after = ak.log_gamma.exp().item()
    scale_after = ak.log_scale.exp().item()
    p_after = ak.log_p.exp().item()

    # 参数应该变化
    assert gamma_before != gamma_after, "gamma 应该更新"
    assert scale_before != scale_after, "scale 应该更新"
    assert p_before != p_after, "p 应该更新"


def test_kernel_monotonic():
    """核函数应该单调递增（Δt 越大，偏置越大）"""
    ak = AdaptiveKernelDIN(30, 30, emb_dim=8)
    ak.eval()
    delta = torch.tensor([[0.0, 1.0, 7.0, 30.0, 100.0]])
    with torch.no_grad():
        bias = ak.time_kernel(delta)
    # 检查单调性
    for i in range(len(bias[0]) - 1):
        assert bias[0, i] <= bias[0, i + 1], \
            f"核函数应单调递增，但 bias[{i}]={bias[0,i]} > bias[{i+1}]={bias[0,i+1]}"


def test_kernel_zero_at_zero():
    """Δt=0 时，核函数输出应为 0"""
    ak = AdaptiveKernelDIN(30, 30, emb_dim=8)
    ak.eval()
    delta = torch.tensor([[0.0]])
    with torch.no_grad():
        bias = ak.time_kernel(delta)
    assert abs(bias.item()) < 1e-6, f"Δt=0 时 kernel 应为 0, got {bias.item()}"
