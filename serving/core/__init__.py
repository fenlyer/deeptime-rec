"""
serving.core — 在线服务核心模块。

- recall: HMRC 召回（RecDCL 内积 + ItemKNN 累加 + RRF 融合）
- rank: CoDe-DIN 排序
- reason: 推荐理由生成
- artifacts: 产物管理（加载、校验、原子切换）
- fallback: 降级策略
"""
