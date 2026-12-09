"""
离线脚本：从 IS 数据构造业务快照 JSON（商品、用户、行为）。

产出（放到 serving/data/）：
- products.json: 商品元数据（title/brand/category/price/params）
- users.json: 用户画像（分层抽样 500 人 + 2 个特殊用户）
- interactions.json: 用户行为（上述用户的全量历史）

关键点：
- 商品用 item_meta 全量（25848 条）
- 用户按活跃度分层抽样（0-4 / 5-9 / 10-29 / ≥30）
- 行为取这批用户的 train∪val 全量
- 价格空值用类目中位数填补
- 无图：img_url 留空，前端用占位图

用法：
    python serving/offline/export_business_data.py --out serving/data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def export_products(item_meta: pd.DataFrame, out_dir: Path):
    """导出商品元数据。"""
    products = []
    for i, row in item_meta.iterrows():
        # 解析 details JSON（如果有）
        params = {}
        if pd.notna(row.get("details")):
            try:
                details = json.loads(row["details"])
                # 取前 6 个字段
                for k, v in list(details.items())[:6]:
                    params[k] = str(v)
            except json.JSONDecodeError:
                pass

        products.append({
            "id": f"item_{i}",
            "name": row["title"] if pd.notna(row["title"]) else f"商品 {i}",
            "brand": row["brand"] if pd.notna(row["brand"]) else "未知品牌",
            "category": row["category"] if pd.notna(row["category"]) else "未分类",
            "price": float(row["price"]) if pd.notna(row["price"]) else 0.0,
            "params": params,
            "desc": row["description"][:200] if pd.notna(row["description"]) else "",
        })

    # 价格空值用类目中位数填补
    price_by_cat = {}
    for p in products:
        cat = p["category"]
        if p["price"] > 0:
            price_by_cat.setdefault(cat, []).append(p["price"])

    for p in products:
        if p["price"] == 0:
            cat = p["category"]
            if cat in price_by_cat and price_by_cat[cat]:
                p["price"] = float(np.median(price_by_cat[cat]))

    with open(out_dir / "products.json", "w", encoding="utf-8") as f:
        json.dump(products, f, ensure_ascii=False, indent=2)

    print(f"✓ products.json: {len(products)} 商品")


def export_users_and_interactions(train, val, item_meta, out_dir: Path):
    """导出用户画像与行为。"""
    # 统计每个用户的交互数（train∪val）
    user_counts = train.groupby("user_idx").size()
    val_counts = val.groupby("user_idx").size()
    total_counts = user_counts.add(val_counts, fill_value=0).astype(int)

    # 分层抽样
    strata = {
        "0-4": (0, 4),
        "5-9": (5, 9),
        "10-29": (10, 29),
        "≥30": (30, float("inf")),
    }

    sampled_users = []
    rng = np.random.default_rng(42)

    for stratum, (lo, hi) in strata.items():
        users_in_stratum = total_counts[(total_counts >= lo) & (total_counts <= hi)].index.tolist()
        n_sample = min(125, len(users_in_stratum))  # 每层抽 125 人，共 500
        if users_in_stratum:
            sampled = rng.choice(users_in_stratum, size=n_sample, replace=False).tolist()
            sampled_users.extend(sampled)
            print(f"  {stratum}: {len(users_in_stratum)} 用户，抽 {n_sample}")

    # 加 2 个特殊用户
    # TC-07: 有历史无嵌入（用一个真实用户，但不在 user_emb 里——简化处理，用第 501 个用户）
    # TC-08: 无历史用户（用一个不存在的 user_idx）
    special_users = [500, 99999]
    sampled_users.extend(special_users)

    # 构造用户画像
    users = []
    for uid in sampled_users:
        n_interactions = int(total_counts.get(uid, 0))
        users.append({
            "id": f"user_{uid}",
            "name": f"用户 {uid}",
            "role": "采购员",
            "industry": "工业品",
            "company_scale": "中型",
        })

    with open(out_dir / "users.json", "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)

    print(f"✓ users.json: {len(users)} 用户")

    # 构造行为快照
    # 只取 sampled_users 的 train∪val 历史
    interactions = []
    for uid in sampled_users:
        if uid in train["user_idx"].values:
            user_train = train[train["user_idx"] == uid]
            for _, row in user_train.iterrows():
                interactions.append({
                    "user_id": f"user_{uid}",
                    "item_id": f"item_{row['item_idx']}",
                    "action": "buy",  # IS 数据只有 rating，简化为 buy
                    "timestamp": str(int(row["timestamp"])),
                })

        if uid in val["user_idx"].values:
            user_val = val[val["user_idx"] == uid]
            for _, row in user_val.iterrows():
                interactions.append({
                    "user_id": f"user_{uid}",
                    "item_id": f"item_{row['item_idx']}",
                    "action": "buy",
                    "timestamp": str(int(row["timestamp"])),
                })

    with open(out_dir / "interactions.json", "w", encoding="utf-8") as f:
        json.dump(interactions, f, ensure_ascii=False, indent=2)

    print(f"✓ interactions.json: {len(interactions)} 条行为")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="输出目录（serving/data/）")
    ap.add_argument("--dataset", default="IS")
    args = ap.parse_args()

    # 加载数据
    data_dir = REPO_ROOT / "data" / "processed" / args.dataset
    item_meta = pd.read_parquet(data_dir / "item_meta.parquet")
    train = pd.read_parquet(data_dir / "train.parquet")
    val = pd.read_parquet(data_dir / "val.parquet")

    print(f"数据规模：{len(item_meta)} 商品，{len(train)} 训练，{len(val)} 验证")

    args.out.mkdir(parents=True, exist_ok=True)

    # 导出商品
    export_products(item_meta, args.out)

    # 导出用户与行为
    export_users_and_interactions(train, val, item_meta, args.out)

    print(f"\n✓ 导出完成，输出目录：{args.out}")


if __name__ == "__main__":
    main()
