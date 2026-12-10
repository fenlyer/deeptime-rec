# 原型前端（React + Vite）

- **用途**：工业资产商城推荐系统 MVP 前端；antd v5 + React 18 + react-router v6；依赖用 npm。
- **输入**：`serving/` 的 REST 接口（`/api/*`，经 vite 代理到 `http://localhost:8000`）。
- **产出**：推荐结果展示页、商品浏览与搜索、解释可视化页面（`frontend/dist/`）。

## 页面

| 路由 | 文件 | 内容 |
|---|---|---|
| `/` | `src/pages/Home.tsx` | 首页推荐（四类召回标签 + 理由）、热门商品 |
| `/product/:id` | `src/pages/ProductDetail.tsx` | 商品详情、为什么推荐这些商品、看了又看 |
| `/search` | `src/pages/SearchResult.tsx` | 关键词搜索结果 |
| `/user/:id` | `src/pages/UserProfile.tsx` | 行为时间线、类目偏好分布、长期/短期兴趣 |

## 启动

```bash
npm install          # 首次
npm run dev          # 5173，/api 代理到 8000
npm run build        # tsc -b && vite build → dist/
```

## 说明

- 顶栏用户切换列表来自 `GET /api/users`，默认用户 `user_8306`（写入 localStorage 的 `currentUser` 会覆盖默认值）。
- 商品图统一走 `src/components/ProductImage.tsx`，`img_url` 缺失或加载失败时降级为占位块。
