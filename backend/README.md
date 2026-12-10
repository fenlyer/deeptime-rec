# 原型后端（FastAPI）

> **已冻结**：本目录是 V9 早期原型（mock 数据、40 条假商品、5 个虚构用户）。
> 论文第五章与演示截图以 `serving/` 为准，本目录不再演进，仅作对照保留。

- **用途**：多路召回 → 深度排序 → LLM 增强解释的三阶段推荐系统 MVP API；依赖锁定用 uv。
- **输入**：`data/processed/` 冻结数据、`results/` 实验产物、LLM 返回。
- **产出**：REST 推荐接口（`/recommend`、`/search`、`/products`、`/user`）。
- **现状**：推荐结果是预生成的 `mock/recommendations.json`，不是模型推理；召回通道是五分类（temporal_cf/item_cf/user_cf/hot/content），与论文 5.4.4 的四分类不一致。
- **启动**：`cd backend && uv run uvicorn app:app --reload --port 8000`
