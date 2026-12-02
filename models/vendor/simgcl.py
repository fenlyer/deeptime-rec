"""SimGCL（SIGIR'22）—— vendored 自 RecBole-GNN，修正 CL 损失的归约方式

原始文件：recbole_gnn/model/general_recommender/simgcl.py（57 行）

改动（仅一处，算法其余部分一字未改）
------------------------------------
`calculate_cl_loss` 的返回由 `.sum()` 改为 `.mean()`：

    上游:  return -torch.log(pos_score / ttl_score).sum()
    本文件: return -torch.log(pos_score / ttl_score).mean()

依据
----
SimGCL 原论文官方代码 SELFRec（https://github.com/Coder-Yu/SELFRec）
在 `util/loss_torch.py::InfoNCE` 中用 `.mean()`，docstring 明写
"Return: Average InfoNCE Loss"。RecBole-GNN 移植时改成了 `.sum()`。

为什么这处改动是必须的
----------------------
SimGCL 继承 recbole_gnn 的 LightGCN，其 BPR 损失走 `BPRLoss`（**mean** 归约）。
而 CL 项用 `.sum()`（按 batch 求和）。两者量纲不一致。

实测（单 batch，embedding_size=64，batch=2048）梯度范数：

    BPR 项 grad_norm ≈ 5.2e-5
    CL  项 grad_norm ≈ 1.6e2      → 比值 3.08e6

BPR 信号被完全淹没，训练表现为：验证 NDCG@20 从 epoch 4 的 0.0199 单调降到
epoch 59 的 0.0129（-35%），loss 只降 9.6%（正常模型降 99%）。最终 NDCG@20=
0.0114，比 LightGCN（0.0202）低 44%。

超参对齐官方默认（n_layers 3→2、lambda 0.2→0.5）后复现同样现象（-36.6%），
证明根因是归约方式而非超参。

对照：同仓库的 SGL 也用 `.sum()`，但它的 BPR 同样用 `torch.sum`
（sgl.py:164 `l1 = torch.sum(...)`），两项同量纲，实测梯度比仅 33.8x，
训练正常（NDCG@20=0.0216）。所以「用 sum」本身不是问题，
**BPR 与 CL 归约不一致**才是。

已知局限
--------
- `forward()` / `full_sort_predict()` 完全沿用上游，未改动。
- 本仓库只用 `full_sort_predict` 做全排序评估，不走 `predict`。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from recbole_gnn.model.general_recommender import LightGCN


def calculate_cl_loss(x1: torch.Tensor, x2: torch.Tensor, temperature: float) -> torch.Tensor:
    """InfoNCE（SimGCL 版），批内平均归约。

    与上游唯一的差别是末尾 `.sum()` → `.mean()`。
    抽成模块级函数便于单测（tests/test_vendor_simgcl.py）。
    """
    x1, x2 = F.normalize(x1, dim=-1), F.normalize(x2, dim=-1)
    pos_score = (x1 * x2).sum(dim=-1)
    pos_score = torch.exp(pos_score / temperature)
    ttl_score = torch.matmul(x1, x2.transpose(0, 1))
    ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
    return -torch.log(pos_score / ttl_score).mean()


class SimGCL(LightGCN):
    """与上游同结构，仅 CL 损失归约改为 mean。"""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.cl_rate = config["lambda"]
        self.eps = config["eps"]
        self.temperature = config["temperature"]

    def forward(self, perturbed: bool = False):
        all_embs = self.get_ego_embeddings()
        embeddings_list = []

        for layer_idx in range(self.n_layers):
            all_embs = self.gcn_conv(all_embs, self.edge_index, self.edge_weight)
            if perturbed:
                random_noise = torch.rand_like(all_embs, device=all_embs.device)
                all_embs = all_embs + torch.sign(all_embs) * F.normalize(random_noise, dim=-1) * self.eps
            embeddings_list.append(all_embs)
        lightgcn_all_embeddings = torch.stack(embeddings_list, dim=1)
        lightgcn_all_embeddings = torch.mean(lightgcn_all_embeddings, dim=1)

        user_all_embeddings, item_all_embeddings = torch.split(
            lightgcn_all_embeddings, [self.n_users, self.n_items]
        )
        return user_all_embeddings, item_all_embeddings

    def calculate_loss(self, interaction):
        loss = super().calculate_loss(interaction)

        user = torch.unique(interaction[self.USER_ID])
        pos_item = torch.unique(interaction[self.ITEM_ID])

        perturbed_user_embs_1, perturbed_item_embs_1 = self.forward(perturbed=True)
        perturbed_user_embs_2, perturbed_item_embs_2 = self.forward(perturbed=True)

        user_cl_loss = calculate_cl_loss(
            perturbed_user_embs_1[user], perturbed_user_embs_2[user], self.temperature
        )
        item_cl_loss = calculate_cl_loss(
            perturbed_item_embs_1[pos_item], perturbed_item_embs_2[pos_item], self.temperature
        )

        return loss + self.cl_rate * (user_cl_loss + item_cl_loss)
