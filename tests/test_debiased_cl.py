"""debiased_cl 对比损失测试（CLAUDE.md 核心模块：先测试后实现）

强约束：ContrastiveConfig() 全默认时，debiased_contrastive_loss 必须与
cl_din.contrastive_loss 逐位相同（torch.equal，不用 allclose）。

    T1 退化等价（全关 = 标准 InfoNCE，逐位）
    T2 D1-a 同物品屏蔽：mask 正确、被屏蔽负例不影响损失
    T3 D1-a 历史屏蔽：历史物品被剔除，item 0 不被误判为 pad
    T4 D1-c 软权重值域与对角线
    T5 D2 logQ 对对角线保持不变、对热门负例降分
    T6 D1-b 多正例：无同目标物品时损失为 0；有则有限
    T7 D3 共现项：返回标量且可反传
    T8 全部 <2 个正样本时返回 0
    T9 开关打开后损失有限（无 NaN/inf）
"""

from __future__ import annotations

import pytest
import torch

from rank.models.cl_din import contrastive_loss
from rank.models.debiased_cl import (
    BatchTables,
    ContrastiveConfig,
    build_tables,
    config_for,
    debiased_contrastive_loss,
    history_mask,
    knn_soft_weights,
    same_item_mask,
)


N_USERS, N_ITEMS, D = 20, 15, 8


def _tables():
    """构造小型 BatchTables：用户 0..19，历史为 item 0..5 递增。"""
    L, K = 6, 3
    hist_pad = torch.zeros(N_USERS, L, dtype=torch.long)
    hist_len = torch.zeros(N_USERS, dtype=torch.long)
    for u in range(N_USERS):
        # 用户 u 的历史：最近 3 个物品 = (u+3)%N_ITEMS 等
        items = torch.tensor([(u + j) % N_ITEMS for j in range(3)], dtype=torch.long)
        hist_pad[u, -3:] = items
        hist_len[u] = 3

    knn_items = torch.full((N_ITEMS, K), -1, dtype=torch.long)
    knn_sims = torch.zeros(N_ITEMS, K)
    for i in range(N_ITEMS):
        for r in range(K):
            j = (i + r + 1) % N_ITEMS
            knn_items[i, r] = j
            knn_sims[i, r] = 0.5 - 0.1 * r
    log_q = torch.log(torch.arange(1, N_ITEMS + 1, dtype=torch.float32) / N_ITEMS)
    return BatchTables(hist_pad, hist_len, knn_items, knn_sims, log_q, N_ITEMS)


def _batch(P=6):
    torch.manual_seed(0)
    h_u = torch.randn(P, D)
    cand_e = torch.randn(P, D)
    labels = torch.ones(P)
    users = torch.arange(P, dtype=torch.long)
    items = torch.arange(1, P + 1, dtype=torch.long)
    return h_u, cand_e, labels, users, items


# ---------------------------------------------------------------- T1 退化等价
def test_t1_degenerate_equivalence():
    h_u, cand_e, labels, users, items = _batch()
    ref = contrastive_loss(h_u, cand_e, labels)
    got = debiased_contrastive_loss(
        h_u, cand_e, labels, users, items,
        ContrastiveConfig(), _tables())
    assert torch.equal(ref, got), (ref.item(), got.item())


def test_t1b_equivalence_with_negatives_in_batch():
    """批内混有负样本时也逐位一致（负样本不参与对比项）。"""
    h_u, cand_e, labels, users, items = _batch(P=8)
    labels[6:] = 0.0
    ref = contrastive_loss(h_u, cand_e, labels)
    got = debiased_contrastive_loss(
        h_u, cand_e, labels, users, items, ContrastiveConfig(), _tables())
    assert torch.equal(ref, got)


# ---------------------------------------------------------------- T2 / T3 掩码
def test_t2_same_item_mask():
    items = torch.tensor([1, 2, 1, 3])
    m = same_item_mask(items)
    assert m.tolist() == [
        [False, False, True, False],
        [False, False, False, False],
        [True, False, False, False],
        [False, False, False, False],
    ]


def test_t3_history_mask_and_item_zero():
    tables = _tables()
    users = torch.tensor([0, 1, 2])
    # 用户 0 历史 = [0, 1, 2]（(0+j)%15）；锚点物品取 [2, 5, 5]
    items = torch.tensor([2, 5, 5])
    m = history_mask(users, items, tables)
    # b=0 物品 2 在用户 0 历史中
    assert m[0, 0] is False or m[0, 0].item() is False   # 对角线恒 False
    # b=1 物品 5 不在用户 1 历史 [1,2,3] 中
    assert not m[1, 1].item()
    # 用户 0 历史含 0，物品列表没有 0 → 不应错误屏蔽
    assert not m[0].all().item()


def test_t3b_item_zero_not_treated_as_pad():
    """pad 位是 0，但 item 0 是合法物品：历史里真正的 0 必须能命中。"""
    L = 4
    hist_pad = torch.zeros(1, L, dtype=torch.long)
    hist_len = torch.tensor([2])          # 有效 2 位：[-2:] = [0, 7]
    hist_pad[0, -2:] = torch.tensor([0, 7])
    knn_items = torch.full((N_ITEMS, 1), -1)
    tables = BatchTables(hist_pad, hist_len, knn_items,
                         torch.zeros(N_ITEMS, 1), torch.zeros(N_ITEMS), N_ITEMS)
    items = torch.tensor([0, 7])
    m = history_mask(torch.tensor([0, 0]), items, tables)
    assert m[0, 0].item() is False        # 对角线
    assert m[0, 1].item() is True         # 7 在历史里
    assert m[1, 0].item() is True         # 合法 item 0 被正确识别


def test_mask_changes_loss():
    h_u, cand_e, labels, users, items = _batch()
    items[2] = items[0]                   # 制造同物品重复
    cfg = ContrastiveConfig(mask_dup=True)
    base = debiased_contrastive_loss(h_u, cand_e, labels, users, items,
                                     ContrastiveConfig(), _tables())
    masked = debiased_contrastive_loss(h_u, cand_e, labels, users, items, cfg, _tables())
    assert not torch.allclose(base, masked)


# ---------------------------------------------------------------- T4 软权重
def test_t4_soft_weights_range():
    tables = _tables()
    items = torch.arange(1, 7)
    w = knn_soft_weights(items, tables)
    assert w.shape == (6, 6)
    assert torch.all(torch.diagonal(w) == 1.0)
    assert (w > 0).all() and (w <= 1.0).all()


# ---------------------------------------------------------------- T5 logQ
def test_t5_logq_keeps_diagonal():
    h_u, cand_e, labels, users, items = _batch()
    cfg = ContrastiveConfig(logq=True)
    base = debiased_contrastive_loss(h_u, cand_e, labels, users, items,
                                     ContrastiveConfig(), _tables())
    adj = debiased_contrastive_loss(h_u, cand_e, labels, users, items, cfg, _tables())
    assert torch.isfinite(adj) and not torch.allclose(base, adj)


def test_t5b_logq_lowers_popular_scores():
    """热门负例（q 大 → log q 小）扣分少，冷门负例扣分多？——校正后 s-log q，
    q 越大 log q 越接近 0，扣得越少。这里验证方向：热门负例相似度被抬高的幅度更大。"""
    from rank.models.debiased_cl import _log_q_adjust
    sim = torch.zeros(2, 2)
    sim[0, 1] = 0.5
    sim[1, 0] = 0.5
    log_q = torch.tensor([-0.1, -3.0])       # 物品 0 热门，物品 1 冷门
    items = torch.tensor([0, 1])
    out = _log_q_adjust(sim, items, log_q)
    # 列 k=0 扣 -logq=+0.1，列 k=1 扣 +3.0
    assert torch.isclose(out[1, 0], torch.tensor(0.5 + 0.1))
    assert torch.isclose(out[0, 1], torch.tensor(0.5 + 3.0))
    assert torch.isclose(out[0, 0], torch.tensor(0.0))     # 对角线不变


# ---------------------------------------------------------------- T6 多正例
def test_t6_multi_pos_zero_when_no_shared_items():
    P = 4
    h_u = torch.randn(P, D)
    e = torch.randn(P, D)
    cfg = ContrastiveConfig(multi_pos=True)
    items = torch.tensor([1, 2, 3, 4])
    loss = debiased_contrastive_loss(h_u, e, torch.ones(P), torch.arange(P), items,
                                     cfg, _tables())
    assert loss.item() == 0.0


def test_t6b_multi_pos_finite_with_shared_items():
    P = 4
    h_u = torch.randn(P, D)
    e = torch.randn(P, D)
    cfg = ContrastiveConfig(multi_pos=True)
    items = torch.tensor([1, 1, 3, 3])
    loss = debiased_contrastive_loss(h_u, e, torch.ones(P), torch.arange(P), items,
                                     cfg, _tables())
    assert torch.isfinite(loss)


# ---------------------------------------------------------------- T7 D3
def test_t7_cooc_item_term_finite_and_grad():
    torch.manual_seed(0)
    P = 5
    h_u = torch.randn(P, D)
    emb = torch.nn.Embedding(N_ITEMS, D)
    items = torch.tensor([1, 2, 3, 4, 5])
    cand_e = emb(items)
    cfg = config_for("a19", cooc_weight=0.1)
    loss = debiased_contrastive_loss(h_u, cand_e, torch.ones(P), torch.arange(P),
                                     items, cfg, _tables(), item_emb=emb)
    loss.backward()
    assert torch.isfinite(loss)
    assert emb.weight.grad is not None and emb.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------- T8 / T9
def test_t8_fewer_than_two_positives():
    h_u = torch.randn(3, D)
    e = torch.randn(3, D)
    labels = torch.tensor([1.0, 0.0, 0.0])
    loss = debiased_contrastive_loss(h_u, e, labels, torch.arange(3), torch.arange(3),
                                     ContrastiveConfig(mask_dup=True), _tables())
    assert loss.item() == 0.0


@pytest.mark.parametrize("variant", ["a15", "a16", "a17", "a18"])
def test_t9_all_variants_finite(variant):
    h_u, cand_e, labels, users, items = _batch(P=8)
    items[3] = items[0]
    loss = debiased_contrastive_loss(
        h_u, cand_e, labels, users, items, config_for(variant), _tables())
    assert torch.isfinite(loss)


def test_t9b_config_for_a19_sets_mu():
    cfg = config_for("a19", cooc_weight=0.2)
    assert cfg.cooc_item and cfg.cooc_weight == 0.2
    assert config_for("a15").cooc_weight == 0.0
