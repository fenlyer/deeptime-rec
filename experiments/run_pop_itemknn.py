"""
Pop 和 ItemKNN 锚点基线（CPU，低内存版本）
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, lil_matrix
from collections import Counter
import json
import time

def load_data(data_dir):
    train = pd.read_parquet(f'{data_dir}/train.parquet')
    val = pd.read_parquet(f'{data_dir}/val.parquet')
    test = pd.read_parquet(f'{data_dir}/test.parquet')
    return train, val, test

def compute_popularity(train, val, n_items):
    item_counts = Counter()
    for _, row in train.iterrows():
        item_counts[row['item_idx']] += 1
    for _, row in val.iterrows():
        item_counts[row['item_idx']] += 1

    pop = np.zeros(n_items)
    for item, count in item_counts.items():
        pop[item] = count
    return pop

def pop_recommend(pop, train_items_per_user, n_users, k=1000):
    items_sorted = np.argsort(-pop)
    results = {}
    for u in range(n_users):
        train_items = set(train_items_per_user.get(u, []))
        recs = []
        for item in items_sorted:
            if item not in train_items:
                recs.append(item)
                if len(recs) >= k:
                    break
        results[u] = recs
    return results

def itemknn_recommend_lowmem(train_df, val_df, test_df, n_items, k=1000, top_sim=50):
    """ItemKNN 低内存版本：逐物品计算相似度"""
    print("构建训练+验证交互矩阵...")
    all_data = pd.concat([train_df, val_df])

    # 按物品分组
    item_users = {}
    for _, row in all_data.iterrows():
        item = row['item_idx']
        user = row['user_idx']
        if item not in item_users:
            item_users[item] = set()
        item_users[item].add(user)

    print(f"物品数: {n_items}, 有交互的物品数: {len(item_users)}")

    # 预计算每个物品的用户集合大小
    item_deg = {item: len(users) for item, users in item_users.items()}

    results = {}
    test_users = test_df['user_idx'].unique()

    # 为每个测试用户计算推荐
    for i, u in enumerate(test_users):
        if i % 5000 == 0:
            print(f"  处理用户 {i}/{len(test_users)}...")

        # 用户训练+验证物品
        user_train = train_df[train_df['user_idx'] == u]['item_idx'].tolist()
        user_val = val_df[val_df['user_idx'] == u]['item_idx'].tolist()
        user_items = set(user_train + user_val)

        if not user_items:
            results[u] = list(range(min(k, n_items)))
            continue

        # 计算用户对所有物品的得分
        scores = np.zeros(n_items)

        for item in user_items:
            if item not in item_users:
                continue

            # 计算该物品与其他物品的相似度（余弦）
            item_u_users = item_users[item]

            for other_item, other_users in item_users.items():
                if other_item == item:
                    continue

                # 共现用户数
                overlap = len(item_u_users & other_users)
                if overlap == 0:
                    continue

                # 余弦相似度
                sim = overlap / np.sqrt(item_deg[item] * item_deg[other_item])
                scores[other_item] += sim

        # 屏蔽训练集物品
        for item in user_items:
            scores[item] = -1

        # top-K
        top_k = np.argsort(-scores)[:k]
        results[u] = top_k.tolist()

    return results

def evaluate(recs, test, k_list=[10, 20, 50, 100]):
    metrics = {f'Recall@{k}': [] for k in k_list}
    metrics.update({f'NDCG@{k}': [] for k in k_list})

    test_dict = {row['user_idx']: row['item_idx'] for _, row in test.iterrows()}

    for u, test_item in test_dict.items():
        if u not in recs:
            continue

        user_recs = recs[u]
        for k in k_list:
            top_k = user_recs[:k]
            if test_item in top_k:
                metrics[f'Recall@{k}'].append(1.0)
                rank = top_k.index(test_item) + 1
                metrics[f'NDCG@{k}'].append(1.0 / np.log2(rank + 1))
            else:
                metrics[f'Recall@{k}'].append(0.0)
                metrics[f'NDCG@{k}'].append(0.0)

    return {k: np.mean(v) for k, v in metrics.items()}

def main():
    data_dir = 'data/processed/IS'
    output_dir = 'results/ch3_recall/baselines'

    print("加载数据...")
    train, val, test = load_data(data_dir)

    n_users = max(train['user_idx'].max(), val['user_idx'].max(), test['user_idx'].max()) + 1
    n_items = max(train['item_idx'].max(), val['item_idx'].max(), test['item_idx'].max()) + 1

    print(f"用户数: {n_users}, 物品数: {n_items}")

    # Pop 基线
    print("\n=== Pop 基线 ===")
    t0 = time.time()
    pop = compute_popularity(train, val, n_items)

    train_items_per_user = {}
    for _, row in train.iterrows():
        u = row['user_idx']
        if u not in train_items_per_user:
            train_items_per_user[u] = []
        train_items_per_user[u].append(row['item_idx'])

    recs_pop = pop_recommend(pop, train_items_per_user, n_users, k=1000)
    metrics_pop = evaluate(recs_pop, test)
    print(f"Pop 指标: {metrics_pop}")
    print(f"耗时: {time.time()-t0:.1f}s")

    # 保存 Pop 结果
    for seed in range(5):
        out_dir = f'{output_dir}/pop/seed{seed}'
        os.makedirs(out_dir, exist_ok=True)

        with open(f'{out_dir}/metrics.json', 'w') as f:
            json.dump(metrics_pop, f, indent=2)

        per_user = []
        test_dict = {row['user_idx']: row['item_idx'] for _, row in test.iterrows()}
        for u, test_item in test_dict.items():
            if u in recs_pop:
                top_k = recs_pop[u]
                rank = top_k.index(test_item) + 1 if test_item in top_k else len(top_k) + 1
                per_user.append({'user_id': u, 'test_item': test_item, 'rank': rank})

        pd.DataFrame(per_user).to_parquet(f'{out_dir}/per_user.parquet')
        print(f"Pop seed{seed} 已保存")

    # ItemKNN 基线（低内存版本）
    print("\n=== ItemKNN 基线 ===")
    t0 = time.time()
    recs_ik = itemknn_recommend_lowmem(train, val, test, n_items, k=1000)
    metrics_ik = evaluate(recs_ik, test)
    print(f"ItemKNN 指标: {metrics_ik}")
    print(f"耗时: {time.time()-t0:.1f}s")

    # 保存 ItemKNN 结果
    for seed in range(5):
        out_dir = f'{output_dir}/itemknn/seed{seed}'
        os.makedirs(out_dir, exist_ok=True)

        with open(f'{out_dir}/metrics.json', 'w') as f:
            json.dump(metrics_ik, f, indent=2)

        per_user = []
        test_dict = {row['user_idx']: row['item_idx'] for _, row in test.iterrows()}
        for u, test_item in test_dict.items():
            if u in recs_ik:
                top_k = recs_ik[u]
                rank = top_k.index(test_item) + 1 if test_item in top_k else len(top_k) + 1
                per_user.append({'user_id': u, 'test_item': test_item, 'rank': rank})

        pd.DataFrame(per_user).to_parquet(f'{out_dir}/per_user.parquet')
        print(f"ItemKNN seed{seed} 已保存")

    # 汇总
    summary = {
        'pop': metrics_pop,
        'itemknn': metrics_ik
    }

    with open(f'{output_dir}/pop_itemknn_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n=== 汇总 ===")
    print(f"Pop:        Recall@10={metrics_pop['Recall@10']:.6f}, NDCG@10={metrics_pop['NDCG@10']:.6f}")
    print(f"ItemKNN:    Recall@10={metrics_ik['Recall@10']:.6f}, NDCG@10={metrics_ik['NDCG@10']:.6f}")

if __name__ == '__main__':
    main()
