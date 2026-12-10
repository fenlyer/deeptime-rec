"""
离线脚本：从 IS 数据构造业务快照 JSON（商品、用户、行为）。

产出（放到 serving/data/）：
- products.json: 商品元数据（title/brand/category/price/params/img_url）
- users.json: 用户画像（分层抽样 500 人 + 2 个特殊用户）
- interactions.json: 用户行为（上述用户的全量历史）

关键点：
- 商品用 item_meta 全量（25848 条）
- **编号统一走 id_maps/item2idx.json**：item_{idx} 的 idx 必须是 item2idx 的取值，
  与 interactions.json 的 item_id 同一套编号。item_meta 的行序与 item2idx 不同，
  不能直接拿 iterrows() 的行号当 idx（否则商品名与行为对不上）。
- 用户按活跃度分层抽样（0-4 / 5-9 / 10-29 / ≥30）
- 行为取这批用户的 train∪val 全量
- 价格空值用类目中位数填补
- 图片从 IS_meta.jsonl.gz 的 images 字段提取，优先 MAIN 的 hi_res/large，取不到留空

用法：
    python serving/offline/export_business_data.py --out serving/data
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_images(meta_gz: Path, wanted_asins: set[str]) -> dict[str, str]:
    """从 IS_meta.jsonl.gz 提取 ASIN → 主图 URL。

    优先 MAIN 变体的 hi_res，其次 large，再其次是任意一张。
    不在 wanted_asins 里的记录直接跳过（流式读，不整文件加载）。
    """
    images: dict[str, str] = {}
    if not meta_gz.exists():
        print(f"⚠ 未找到 {meta_gz}，img_url 全部留空")
        return images

    with gzip.open(meta_gz, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = rec.get("parent_asin")
            if asin not in wanted_asins:
                continue

            imgs = rec.get("images") or []
            if not imgs:
                images[asin] = ""
                continue

            main = next((i for i in imgs if i.get("variant") == "MAIN"), None)
            pick = main or imgs[0]
            url = pick.get("hi_res") or pick.get("large") or pick.get("thumb") or ""
            images[asin] = url

            if len(images) == len(wanted_asins):
                break

    print(f"✓ 图片：{len(images)}/{len(wanted_asins)} 个商品取到图")
    return images


def export_products(item_meta: pd.DataFrame, item2idx: dict[str, int], images: dict[str, str], out_dir: Path):
    """导出商品元数据。

    编号规则：item_id = f"item_{item2idx[asin]}"，与 interactions.json 一致。
    """
    products = []
    missing_img = 0
    for _, row in item_meta.iterrows():
        asin = row["item_id"]
        idx = item2idx.get(asin)
        if idx is None:
            # 不在 id_maps 里的商品（理论上不该有，跳过并计数）
            continue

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

        img_url = images.get(asin, "")
        if not img_url:
            missing_img += 1

        products.append({
            "id": f"item_{idx}",
            "name": row["title"] if pd.notna(row["title"]) else f"商品 {asin}",
            "brand": row["brand"] if pd.notna(row["brand"]) else "未知品牌",
            "category": row["category"] if pd.notna(row["category"]) else "未分类",
            "price": float(row["price"]) if pd.notna(row["price"]) else 0.0,
            "params": params,
            "desc": row["description"][:200] if pd.notna(row["description"]) else "",
            "img_url": img_url,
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

    # 按 idx 排序，便于人工核对
    products.sort(key=lambda p: int(p["id"].split("_")[1]))

    with open(out_dir / "products.json", "w", encoding="utf-8") as f:
        json.dump(products, f, ensure_ascii=False, indent=2)

    print(f"✓ products.json: {len(products)} 商品（{missing_img} 个无图）")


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
    ap.add_argument(
        "--meta-gz",
        type=Path,
        default=REPO_ROOT / "data" / "raw_2023" / "raw" / "IS_meta.jsonl.gz",
        help="原始 meta 文件（提取图片 URL 用）",
    )
    args = ap.parse_args()

    # 加载数据
    data_dir = REPO_ROOT / "data" / "processed" / args.dataset
    item_meta = pd.read_parquet(data_dir / "item_meta.parquet")
    train = pd.read_parquet(data_dir / "train.parquet")
    val = pd.read_parquet(data_dir / "val.parquet")

    # 编号映射：item_{idx} 的 idx 取自 item2idx，与 interactions.json 同一套
    with open(data_dir / "id_maps" / "item2idx.json") as f:
        item2idx = json.load(f)

    print(f"数据规模：{len(item_meta)} 商品，{len(train)} 训练，{len(val)} 验证")
    print(f"ID 映射：item2idx {len(item2idx)} 项")

    args.out.mkdir(parents=True, exist_ok=True)

    # 提取图片（只需要会出现在快照里的商品）
    wanted = {asin for asin in item_meta["item_id"] if asin in item2idx}
    images = load_images(args.meta_gz, wanted)

    # 导出商品
    export_products(item_meta, item2idx, images, args.out)

    # 导出用户与行为
    export_users_and_interactions(train, val, item_meta, args.out)

    print(f"\n✓ 导出完成，输出目录：{args.out}")


if __name__ == "__main__":
    main()
