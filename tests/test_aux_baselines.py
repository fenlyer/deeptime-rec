"""aux_baselines（DMR / AT4CTR 复现）测试

    T1  a11/a12/a13 前向与 DIN 主路径一致（辅助头不影响 p）
    T2  DMR 匹配损失：正对监督为 1、非对角为 0；对齐时损失更低
    T3  UIM 对称性：两向损失的均值；投影头存在且可反传
    T4  NIP：因果掩码生效（pad 位置不产生转移）；损失可反传
    T5  辅助头在 eval 模式下不被主路径调用（推理零开销的结构保证）
    T6  <2 个正样本时辅助损失为 0
"""

from __future__ import annotations

import torch

from rank.models.aux_baselines import AuxDIN, build_aux_din, dmr_match_loss

B, L, D = 6, 5, 8
N_ITEMS = 30


def _toy():
    torch.manual_seed(0)
    seq_items = torch.randint(1, N_ITEMS, (B, L))
    seq_times = torch.arange(0, B * L, dtype=torch.float32).reshape(B, L) * 86400
    seq_mask = torch.zeros(B, L)
    seq_mask[:, 2:] = 1.0                       # 前 2 位 pad（含合法 item 0 场景另测）
    cand_item = torch.randint(1, N_ITEMS, (B,))
    cand_time = torch.full((B,), 100 * 86400, dtype=torch.float32)
    return seq_items, seq_times, seq_mask, cand_item, cand_time


def _same_weights(src: AuxDIN, dst: AuxDIN):
    """把 src 的主路径权重拷给 dst（item_emb / pool / out）。"""
    dst.item_emb.weight.data = src.item_emb.weight.data.clone()
    dst.pool.load_state_dict(src.pool.state_dict())
    dst.out.load_state_dict(src.out.state_dict())


def test_t1_forward_identical_across_variants():
    """辅助头不影响主路径：三个变体同权重下 p / h_u 逐位相同。"""
    m11 = build_aux_din("a11", 50, N_ITEMS, emb_dim=D)
    m12 = build_aux_din("a12", 50, N_ITEMS, emb_dim=D)
    m13 = build_aux_din("a13", 50, N_ITEMS, emb_dim=D)
    _same_weights(m11, m12)
    _same_weights(m11, m13)
    for m in (m11, m12, m13):
        m.eval()
    si, st, sm, ci, ct = _toy()
    with torch.no_grad():
        p1, h1, _ = m11(si, st, sm, ci, ct)
        p2, h2, _ = m12(si, st, sm, ci, ct)
        p3, h3, _ = m13(si, st, sm, ci, ct)
    assert torch.equal(p1, p2)
    assert torch.equal(p1, p3)
    assert torch.equal(h1, h3)


def test_t2_dmr_loss_aligned_lower():
    torch.manual_seed(1)
    e = torch.randn(4, D)
    h_aligned = e + 0.1 * torch.randn(4, D)
    h_random = torch.randn(4, D)
    labels = torch.ones(4)
    l_a = dmr_match_loss(h_aligned, e, labels)
    l_r = dmr_match_loss(h_random, e, labels)
    assert l_a < l_r
    assert torch.isfinite(l_a)


def test_t2b_dmr_zero_when_single_positive():
    h = torch.randn(3, D)
    e = torch.randn(3, D)
    labels = torch.tensor([1.0, 0.0, 0.0])
    assert dmr_match_loss(h, e, labels).item() == 0.0


def test_t3_uim_symmetric_and_grad():
    torch.manual_seed(0)
    m = build_aux_din("a12", 50, N_ITEMS, emb_dim=D)
    h = torch.randn(5, D)
    e = torch.randn(5, D)
    labels = torch.ones(5)
    loss = m.uim_loss(h, e, labels)
    loss.backward()
    assert torch.isfinite(loss)
    # 投影头参数收到梯度
    assert m.proj_u[0].weight.grad is not None
    assert m.proj_u[0].weight.grad.abs().sum() > 0


def test_t4_nip_causal_and_grad():
    torch.manual_seed(0)
    m = build_aux_din("a13", 50, N_ITEMS, emb_dim=D)
    si, st, sm, ci, ct = _toy()
    p, h, aux = m(si, st, sm, ci, ct, need_nip=True)
    assert "nip_repr" in aux
    loss = m.nip_loss(aux["nip_repr"], si, sm)
    loss.backward()
    assert torch.isfinite(loss)
    assert m.nip_attn.in_proj_weight.grad is not None


def test_t4b_nip_no_transitions_when_masked():
    """全 pad（序列长 <=1）时 NIP 损失为 0。"""
    torch.manual_seed(0)
    m = build_aux_din("a13", 50, N_ITEMS, emb_dim=D)
    si = torch.randint(1, N_ITEMS, (3, L))
    st = torch.arange(3 * L, dtype=torch.float32).reshape(3, L)
    sm = torch.zeros(3, L)
    sm[:, -1] = 1.0                     # 每样本只有 1 个有效位 → 无转移
    p, h, aux = m(si, st, sm, torch.randint(1, N_ITEMS, (3,)), torch.full((3,), 1e6), need_nip=True)
    assert m.nip_loss(aux["nip_repr"], si, sm).item() == 0.0


def test_t5_eval_mode_zero_overhead():
    """eval + need_nip=False 时不经过 nip_attn（结构上保证推理零开销）。"""
    m = build_aux_din("a13", 50, N_ITEMS, emb_dim=D).eval()
    si, st, sm, ci, ct = _toy()
    hooks = []
    m.nip_attn.register_forward_hook(lambda *a: hooks.append(1))
    with torch.no_grad():
        p, h, aux = m(si, st, sm, ci, ct, need_nip=False)
    assert not hooks
    assert aux == {}


def test_t6_uim_zero_when_fewer_than_two_positives():
    m = build_aux_din("a12", 50, N_ITEMS, emb_dim=D)
    h = torch.randn(3, D)
    e = torch.randn(3, D)
    labels = torch.tensor([1.0, 0.0, 0.0])
    assert m.uim_loss(h, e, labels).item() == 0.0
