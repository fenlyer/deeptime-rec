"""排序模型层与变体的退化等价测试

强约束（CLAUDE.md 代码规范 / 工作原则）：新模块关掉时必须精确复现基线，
否则"增益"可能来自实现差异而非机制。因此这里全部用 torch.equal 逐位断言，
不用 allclose。

    T1 MSTA 只用近因尺度 + 门控 one-hot → 与 Temporal-DIN 逐位相同
    T2 MSTA 三尺度取同一 γ → 与单尺度逐位相同
    T3 用户自适应 γ_u 全部取 0.1 → 与 Temporal-DIN 逐位相同
    T4 序列含 item 0 时不被掩码
    T5 门控权重归一、空历史不产生 NaN
"""

from __future__ import annotations

import math

import pytest
import torch

from rank.layers import CandidateGatedFusion, delta_days_from_times, gamma_relative
from rank.models.rank_model import RankModel, build_model


B, L, D = 6, 5, 8
N_ITEMS = 30


def _toy():
    g = torch.Generator().manual_seed(0)
    seq_items = torch.randint(1, N_ITEMS, (B, L), generator=g)
    seq_items[0, :2] = 0                      # 含合法 item 0（L=3）
    seq_times = torch.arange(0, B * L, dtype=torch.float32).reshape(B, L) * 86400
    seq_times[0, :2] = 0
    seq_mask = torch.zeros(B, L)
    seq_mask[:, 1:] = 1.0
    seq_mask[0, :2] = 0.0
    seq_mask[0, 2:] = 1.0
    cand_item = torch.randint(1, N_ITEMS, (B,), generator=g)
    cand_time = torch.full((B,), 100 * 86400, dtype=torch.float32)
    gap_days = torch.tensor([1.0, 3.0, 7.0, 30.0, 365.0, 5000.0])
    return seq_items, seq_times, seq_mask, cand_item, cand_time, gap_days


def _clone_state(src, dst):
    dst.load_state_dict(src.state_dict(), strict=False)


def _temporal_din_reference(emb_item, seq_items, seq_times, seq_mask, cand_item,
                            cand_time, gamma=0.1):
    """独立写一遍 Temporal-DIN 的公式，作为对照（不复用 rank/layers.py）。"""
    hist_e = emb_item(seq_items)
    cand_e = emb_item(cand_item)
    delta = ((cand_time.unsqueeze(1) - seq_times) / 86400.0).clamp(min=0) * seq_mask
    return hist_e, cand_e, delta


class TestDeltaAndGamma:
    def test_delta_clamped_and_masked(self):
        seq_times = torch.tensor([[0.0, 100 * 86400, 200 * 86400]])
        cand = torch.tensor([150 * 86400.0])
        mask = torch.tensor([[1.0, 1.0, 1.0]])
        delta = delta_days_from_times(cand, seq_times, mask)
        assert delta[0, 0].item() == pytest.approx(150.0)
        assert delta[0, 1].item() == pytest.approx(50.0)
        assert delta[0, 2].item() == 0.0          # 未来行为 clamp 到 0

    def test_gamma_relative_half_life(self):
        gap = torch.tensor([64.72])
        g = gamma_relative(gap)
        assert g.item() == pytest.approx(math.log(2) / 64.72)
        assert (math.log(2) / g.item()) == pytest.approx(64.72)


class TestDegenerateEquivalence:
    def test_t1_msta_onehot_gate_equals_temporal_din(self):
        """T1：单尺度 + one-hot 门控 = Temporal-DIN（逐位）。"""
        seq_items, seq_times, seq_mask, cand_item, cand_time, gap = _toy()
        a1 = build_model("a1", 50, N_ITEMS, emb_dim=D, use_gate=False)
        a4 = build_model("a4", 50, N_ITEMS, emb_dim=D, scales=("recency",), use_gate=True)
        a1.eval(); a4.eval()
        a4.load_state_dict(a1.state_dict(), strict=False)

        with torch.no_grad():
            # 门控硬置 one-hot（K=1 时 softmax 恒为 1，等价性应自动成立）
            p1 = a1(seq_items, seq_times, seq_mask, cand_item, cand_time, gap)
            p4 = a4(seq_items, seq_times, seq_mask, cand_item, cand_time, gap)
        assert torch.equal(p1, p4), (p1 - p4).abs().max().item()

    def test_t2_same_gamma_all_scales_equals_single(self):
        """T2：三尺度取同一 γ → 门控混合退化为恒等。"""
        seq_items, seq_times, seq_mask, cand_item, cand_time, gap = _toy()
        single = build_model("a1", 50, N_ITEMS, emb_dim=D, use_gate=False)
        multi = build_model("a4", 50, N_ITEMS, emb_dim=D, use_gate=False)
        single.eval(); multi.eval()
        multi.load_state_dict(single.state_dict(), strict=False)

        c = 0.1
        with torch.no_grad():
            p_single = single(seq_items, seq_times, seq_mask, cand_item, cand_time, gap)
            # 三个尺度的 γ 全部改成 c
            multi.gamma_recency = c
            multi.gamma_long = c
            orig = multi.scale_gammas

            def all_same(gap_days, _c=c):
                return torch.full((3, len(gap_days)), _c)

            multi.scale_gammas = all_same
            try:
                p_multi = multi(seq_items, seq_times, seq_mask, cand_item, cand_time, gap)
            finally:
                multi.scale_gammas = orig
        assert torch.equal(p_single, p_multi), (p_single - p_multi).abs().max().item()

    def test_t3_relative_gamma_equals_recency_when_gap_fixed(self):
        """T3：γ_u ≡ 0.1 时，用户自适应单尺度 = Temporal-DIN（逐位）。"""
        seq_items, seq_times, seq_mask, cand_item, cand_time, _ = _toy()
        gap_const = torch.full((B,), math.log(2) / 0.1)   # 使 γ_r = 0.1
        a1 = build_model("a1", 50, N_ITEMS, emb_dim=D, use_gate=False)
        a2 = build_model("a2", 50, N_ITEMS, emb_dim=D, use_gate=False)
        a1.eval(); a2.eval()
        a2.load_state_dict(a1.state_dict(), strict=False)
        with torch.no_grad():
            p1 = a1(seq_items, seq_times, seq_mask, cand_item, cand_time, gap_const)
            p2 = a2(seq_items, seq_times, seq_mask, cand_item, cand_time, gap_const)
        assert torch.equal(p1, p2), (p1 - p2).abs().max().item()

    def test_din_zero_gamma_equals_attention_only(self):
        """A0 的 γ≡0 与 A1 在 γ=0 时逐位相同（时间偏置真的是唯一差别）。"""
        seq_items, seq_times, seq_mask, cand_item, cand_time, gap = _toy()
        a0 = build_model("a0", 50, N_ITEMS, emb_dim=D, use_gate=False)
        a1 = build_model("a1", 50, N_ITEMS, emb_dim=D, use_gate=False)
        a1.eval(); a0.eval()
        a0.load_state_dict(a1.state_dict(), strict=False)
        a1.gamma_recency = 0.0
        with torch.no_grad():
            p0 = a0(seq_items, seq_times, seq_mask, cand_item, cand_time, gap)
            p1 = a1(seq_items, seq_times, seq_mask, cand_item, cand_time, gap)
        assert torch.equal(p0, p1)


class TestMaskAndGate:
    def test_t4_item_zero_not_masked(self):
        """T4：序列中的 item 0 参与注意力（掩码只看长度）。"""
        seq_items = torch.zeros(1, 3, dtype=torch.long)
        seq_items[0, 2] = 5
        seq_times = torch.tensor([[0.0, 10 * 86400, 20 * 86400]])
        seq_mask = torch.tensor([[1.0, 1.0, 1.0]])
        model = build_model("a1", 10, N_ITEMS, emb_dim=D)
        model.eval()
        with torch.no_grad():
            _, aux = model(seq_items, seq_times, seq_mask,
                           torch.tensor([1]), torch.tensor([30 * 86400.0]),
                           torch.tensor([5.0]), ret_aux=True)
        alpha = aux["alpha"][0, 0]
        assert (alpha[:2] > 0).all()                     # 两条 item=0 有非零权重
        assert alpha.sum().item() == pytest.approx(1.0, abs=1e-6)

    def test_t5_gate_sums_to_one_and_empty_history_safe(self):
        gate = CandidateGatedFusion(3, D)
        h = torch.randn(3, 4, D)
        cand = torch.randn(4, D)
        fused, g = gate(h, cand)
        assert torch.allclose(g.sum(dim=-1), torch.ones(4))
        assert fused.shape == (4, D)

        # 空历史（全 mask 为 0）不产生 NaN
        seq_items = torch.zeros(2, 3, dtype=torch.long)
        seq_mask = torch.zeros(2, 3)
        seq_times = torch.zeros(2, 3)
        model = build_model("a4", 10, N_ITEMS, emb_dim=D)
        with torch.no_grad():
            p = model(seq_items, seq_times, seq_mask, torch.tensor([1, 2]),
                      torch.tensor([0, 0]), torch.tensor([5.0, 5.0]))
        assert torch.isfinite(p).all()

    def test_gate_init_is_uniform(self):
        gate = CandidateGatedFusion(3, D)
        h = torch.rand(3, 5, D)
        cand = torch.rand(5, D)
        _, g = gate(h, cand)
        assert torch.allclose(g, torch.full((5, 3), 1 / 3), atol=1e-6)


class TestVariants:
    @pytest.mark.parametrize("code", ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"])
    def test_all_variants_forward(self, code):
        seq_items, seq_times, seq_mask, cand_item, cand_time, gap = _toy()
        m = build_model(code, 50, N_ITEMS, emb_dim=D)
        p = m(seq_items, seq_times, seq_mask, cand_item, cand_time, gap)
        assert p.shape == (B,)
        assert torch.isfinite(p).all()
        assert (p >= 0).all() and (p <= 1).all()

    def test_scale_subsets(self):
        assert build_model("a5", 10, N_ITEMS).scales == ("recency", "long")
        assert build_model("a6", 10, N_ITEMS).scales == ("recency", "relative")
        assert build_model("a7", 10, N_ITEMS).scales == ("long", "relative")
        assert build_model("a4", 10, N_ITEMS).scales == ("recency", "long", "relative")

    def test_msta_has_gate_and_a3_does_not(self):
        assert build_model("a4", 10, N_ITEMS).gate is not None
        assert build_model("a3", 10, N_ITEMS).gate is None

    def test_bad_variant(self):
        with pytest.raises(ValueError):
            build_model("zz", 10, N_ITEMS)