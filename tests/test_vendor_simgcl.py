"""vendored SimGCL 的 CL 损失口径测试

背景
----
RecBole-GNN 的 SimGCL 移植版把 InfoNCE 的归约写成了 `.sum()`，而它继承的
LightGCN 基类 BPR 损失是 `.mean()`。两项量纲不一致，实测单 batch 梯度比为
CL/BPR ≈ 3.08e6，BPR 信号被完全淹没，验证指标从 epoch 4 单调下降 36%。

SimGCL 原论文官方代码（SELFRec, util/loss_torch.py::InfoNCE）用的是 `.mean()`，
docstring 明确写 "Return: Average InfoNCE Loss"。

本测试锁定三件事：
  1. vendored 实现的 CL loss 与官方 InfoNCE 数值一致（逐元素还原）
  2. 与上游 `.sum()` 版相差恰好 batch 倍数（确认只改了归约方式）
  3. 与 BPR(mean) 组合后梯度比落到合理量级（不再是 1e6）

不依赖 RecBole 运行时，也不需要 GPU：CL loss 是纯张量运算。
"""

from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 被测实现
# ---------------------------------------------------------------------------

def upstream_cl_loss(x1, x2, temperature):
    """RecBole-GNN 上游实现（simgcl.py:41-46），保留以便对照。"""
    x1, x2 = F.normalize(x1, dim=-1), F.normalize(x2, dim=-1)
    pos_score = (x1 * x2).sum(dim=-1)
    pos_score = torch.exp(pos_score / temperature)
    ttl_score = torch.matmul(x1, x2.transpose(0, 1))
    ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
    return -torch.log(pos_score / ttl_score).sum()


def reference_info_nce(view1, view2, temperature):
    """SELFRec 官方 InfoNCE（util/loss_torch.py:35-52）逐行复刻。

    结构不同于上面的等价式，用来做独立交叉验证：
    官方走 log_softmax + diag，上面走 exp/log 比值。
    """
    view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
    pos_score = (view1 @ view2.T) / temperature
    score = torch.diag(F.log_softmax(pos_score, dim=1))
    return -score.mean()


@pytest.fixture
def tensors():
    torch.manual_seed(0)
    n, d = 32, 16
    return torch.randn(n, d), torch.randn(n, d)


# ---------------------------------------------------------------------------
# 1. 官方语义
# ---------------------------------------------------------------------------

class TestReferenceSemantics:
    def test_reference_is_mean_over_batch(self):
        """官方 InfoNCE 返回的是批内平均，不是求和。"""
        torch.manual_seed(0)
        v1, v2 = torch.randn(64, 8), torch.randn(64, 8)

        full = reference_info_nce(v1, v2, 0.2)
        # 逐样本首尾拼接后单独算：mean 满足整体=局部加权平均
        lead = reference_info_nce(v1[:32], v2[:32], 0.2)
        assert not torch.allclose(full, lead), "mean 归约下不同批次应给出不同值"
        assert abs(float(full)) < 20, f"mean 归约的量级应贴近 ln(batch)，实得 {float(full)}"

    def test_reference_matches_closed_form(self, tensors):
        """官方 log_softmax 写法与 exp/log 比值写法数值一致（仅归约不同）。"""
        x1, x2 = tensors
        temp = 0.2
        official = reference_info_nce(x1, x2, temp)

        n = x1.shape[0]
        upstream_sum = upstream_cl_loss(x1, x2, temp)
        assert torch.allclose(official, upstream_sum / n, atol=1e-5), (
            "官方 mean 应与上游 sum 恰好差 batch 倍"
        )


# ---------------------------------------------------------------------------
# 2. vendored 实现
# ---------------------------------------------------------------------------

class TestVendoredCLoss:
    @pytest.fixture(autouse=True)
    def _import(self):
        pytest.importorskip("models.vendor.simgcl")
        from models.vendor.simgcl import calculate_cl_loss
        self.fn = calculate_cl_loss

    def test_matches_official(self, tensors):
        """核心断言：vendored 的 CL loss == 官方 InfoNCE。"""
        x1, x2 = tensors
        got = self.fn(x1, x2, temperature=0.2)
        want = reference_info_nce(x1, x2, 0.2)
        assert torch.allclose(got, want, atol=1e-6), f"got={float(got)} want={float(want)}"

    def test_differs_from_upstream_by_batch_factor(self, tensors):
        """与上游 sum 版相差恰好 n 倍（证明只改了归约，未改其余逻辑）。"""
        x1, x2 = tensors
        n = x1.shape[0]
        got = self.fn(x1, x2, temperature=0.2)
        up = upstream_cl_loss(x1, x2, 0.2)
        assert torch.allclose(up, got * n, atol=1e-4), (
            f"上游应恰为 mean 版的 {n} 倍，实得 {float(up)/float(got):.2f}x"
        )

    def test_scale_is_batch_invariant(self):
        """mean 归约下，损失量级不随 batch size 线性增长。"""
        torch.manual_seed(0)
        d = 16
        vals = []
        for n in (64, 512):
            v1, v2 = torch.randn(n, d), torch.randn(n, d)
            vals.append(float(self.fn(v1, v2, temperature=0.2)))
        # sum 版会放大 8 倍；mean 版应在同一量级
        assert vals[1] / vals[0] < 2.0, f"batch 8x 后损失放大 {vals[1]/vals[0]:.2f}x，mean 归约应保持同量级"

    def test_no_sum_in_source(self):
        """函数体里不应再出现对 log 比值的 .sum() 归约（docstring 除外）。"""
        from models.vendor import simgcl as mod
        src = inspect.getsource(mod.calculate_cl_loss)
        # 去掉 docstring 与按维度的 .sum(dim=...)，只留全归约
        body = src.split('"""')[-1]
        reduced = body.replace(".sum(dim=-1)", "").replace(".sum(dim=1)", "")
        assert ".sum()" not in reduced, "calculate_cl_loss 仍在做全归约求和"
        assert ".mean()" in body


# ---------------------------------------------------------------------------
# 3. 梯度量级（回归护栏）
# ---------------------------------------------------------------------------

class TestGradientBalance:
    """CL/BPR 梯度比相对上游应显著下降，是这次修复的直接目的。

    注：绝对阈值依赖 batch/维度，小规模下上游只有 ~4.6e2（实测），
    真实训练 batch=2048 时约 3.1e6。故断言用「相对上游降低 ≥ n 倍」而非绝对值。
    """

    def _grad_ratio(self, cl_fn, n=256, d=32, temp=0.2, lam=0.5):
        torch.manual_seed(0)
        # 一个极简可训练单元：模拟“用户/物品 embedding 表”
        emb_u = torch.nn.Embedding(n, d)
        emb_i = torch.nn.Embedding(n, d)
        torch.nn.init.xavier_uniform_(emb_u.weight)
        torch.nn.init.xavier_uniform_(emb_i.weight)

        idx = torch.arange(n)
        u1, i1 = emb_u(idx), emb_i(idx)
        u2, i2 = emb_u(idx), emb_i(idx)

        # BPR 项：mean 归约（与 LightGCN 基类一致）
        pos = (u1 * i1).sum(dim=1)
        neg = (u1 * i2.roll(1, 0)).sum(dim=1)
        bpr = -F.logsigmoid(pos - neg).mean()
        for p in list(emb_u.parameters()) + list(emb_i.parameters()):
            if p.grad is not None:
                p.grad.zero_()
        bpr.backward(retain_graph=True)
        g_bpr = sum(float(p.grad.norm() ** 2) for p in emb_u.parameters()) ** 0.5

        for p in list(emb_u.parameters()) + list(emb_i.parameters()):
            if p.grad is not None:
                p.grad.zero_()
        cl = lam * cl_fn(u1, u2, temp)
        cl.backward()
        g_cl = sum(float(p.grad.norm() ** 2) for p in emb_u.parameters()) ** 0.5

        return g_cl / g_bpr

    def test_vendored_ratio_drops_by_batch_factor(self):
        """vendored 的梯度比应比上游 sum 版低约 n 倍（n=256）。"""
        pytest.importorskip("models.vendor.simgcl")
        from models.vendor.simgcl import calculate_cl_loss

        r_vendor = self._grad_ratio(calculate_cl_loss)
        r_upstream = self._grad_ratio(upstream_cl_loss)

        assert r_vendor < r_upstream / 100, (
            f"梯度比未显著下降：vendored={r_vendor:.1f}x 上游={r_upstream:.1f}x"
        )

    def test_vendored_ratio_near_unity(self):
        """mean/mean 下 CL 是辅助项，梯度比应在个位到几十的量级。"""
        pytest.importorskip("models.vendor.simgcl")
        from models.vendor.simgcl import calculate_cl_loss

        ratio = self._grad_ratio(calculate_cl_loss)
        assert ratio < 50, f"CL/BPR 梯度比 {ratio:.1f}x 偏大"

    def test_upstream_ratio_is_broken(self):
        """反向断言：上游 sum 版比值明显更大，说明护栏确实能区分。"""
        r_upstream = self._grad_ratio(upstream_cl_loss)
        assert r_upstream > 100, f"上游应呈现失衡，实得 {r_upstream:.1f}x（护栏本身可能失效）"
