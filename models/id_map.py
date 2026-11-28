# -*- coding: utf-8 -*-
"""processed 数据 → RecBole 内部 ID 的映射（唯一实现）

为什么需要
----------
data/processed/IS/*.parquet 里的 user_idx / item_idx 是预处理阶段的连续编号，
与 RecBole 的内部 ID 不是同一个空间：

- 用户：inter 中 user token 就是 processed 里的 idx，但 RecBole 的内部 user_id
  从 1 开始（0 保留给 [PAD]），所以内部 ID = token + 1；
- 物品：RecBole 按首次出现顺序重排（token "38" → 内部 1、"1633" → 内部 2 …），
  与 processed item_idx 无固定对应关系。

两者统一走 ``dataset.field2token_id``（token → 内部 ID），不做任何算术假设
（例如"内部 = idx + 1"对物品不成立）。任一 token 缺失都直接抛 KeyError：
静默丢弃会让图缺边而训练照常跑完，指标看似正常实则已错。

本模块不依赖 RecBole / torch，便于在纯 CPU 环境下单测。
"""

from __future__ import annotations

import numpy as np

# 内部 ID 0 是 RecBole 的 [PAD]，不允许出现边
PAD_INTERNAL_ID = 0


def map_to_internal(
    tokens: list[str] | np.ndarray,
    token2id: dict[str, int],
    name: str = "field",
) -> np.ndarray:
    """把一批 token 翻成 RecBole 内部 ID。

    Args:
        tokens: 与 processed 数据同源的字符串 token（user_id / item_id）。
        token2id: ``dataset.field2token_id[field]`` 的拷贝。
        name: 字段名，仅用于报错信息。

    Returns:
        int64 数组，取值 > 0。

    Raises:
        KeyError: 某个 token 不在 token2id 中。
    """
    tokens = np.asarray(tokens, dtype=object)
    out = np.empty(len(tokens), dtype=np.int64)
    for k, tok in enumerate(tokens):
        key = str(tok)
        if key not in token2id:
            raise KeyError(f"{name} token {key!r} 不在 RecBole 数据集中")
        internal = int(token2id[key])
        if internal == PAD_INTERNAL_ID:
            raise ValueError(f"{name} token {key!r} 映射到了 [PAD]")
        out[k] = internal
    return out