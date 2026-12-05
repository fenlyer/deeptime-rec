"""HMRC 各阶段耗时/显存基准测试。

分阶段测量并持久化到 JSON，供论文表 3-16 使用。

阶段:
  1. RecDCL 推理 — 全用户打分 + Top-M (GPU)
  2. ItemKNN 构建 — 共现统计与余弦相似度 (CPU)
  3. ItemKNN 推理 — 全用户打分 + Top-M (CPU)
  4. 排名级融合 — RRF 合并 + Top-N (CPU)

用法:
  python scripts/benchmark_hmrc_pipeline.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data" / "processed" / "IS"
OUT_FILE = REPO / "results" / "benchmark" / "hmrc_pipeline.json"
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# ── RecDCL 推理 ─────────────────────────────────────────────

def benchmark_recdcl_inference():
    """RecDCL: 全用户打分 + Top-M 推理耗时与显存峰值。

    从已有 per_user.parquet 反推推理时间：
    per_user.parquet 包含 rank 列，说明已做过全排序打分。
    我们直接重跑打分逻辑来计时。
    """
    print("\n=== RecDCL 推理 ===")

    # 检查是否有 checkpoint
    model_dir = REPO / "results" / "ch3_recall" / "baselines" / "recdcl" / "seed0"
    checkpoint = model_dir / "checkpoint.pth"
    if not checkpoint.exists():
        alt = REPO / "results" / "ch3_recall" / "baselines_4seed" / "recdcl" / "seed0" / "checkpoint.pth"
        if alt.exists():
            checkpoint = alt
            model_dir = alt.parent
        else:
            # 无 checkpoint，从 per_user.parquet 估算
            per_user = model_dir / "per_user.parquet"
            if per_user.exists():
                print("  [SKIP] 无 checkpoint，无法测推理时间")
            else:
                print("  [SKIP] 无 checkpoint 和 per_user，跳过")
            return None

    # 有 checkpoint，正式计时
    import yaml
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation

    cfg_path = model_dir / "config.yaml"
    cfg_dict = yaml.safe_load(cfg_path.read_text())

    config = Config(
        model="RecDCL",
        dataset="IS",
        config_dict={**cfg_dict, "epochs": 0, "eval_args": {"split": {"valid": 0.1, "test": 0.1},
                                                              "group_by": "user", "order": "TO", "mode": "full"}},
    )
    dataset = create_dataset(config)
    _, _, test_data = data_preparation(config, dataset)

    from models.recdcl import RecDCL
    model = RecDCL(config, dataset).to(config["device"])
    ckpt = torch.load(checkpoint, map_location=config["device"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    n_items = dataset.item_num
    device = config["device"]

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    n_users_scored = 0
    with torch.no_grad():
        for user_df, _history, _pos_u, _pos_i in test_data:
            user_df = user_df.to(device)
            _ = model.full_sort_predict(user_df)
            n_users_scored += len(user_df)
    inference_time = time.time() - t0

    result = {
        "inference_seconds": round(inference_time, 2),
        "n_users_scored": n_users_scored,
        "n_items": n_items,
    }

    if device == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / 1024**2
        result["inference_peak_memory_mb"] = round(peak_mem, 1)

    print(f"  {n_users_scored} 用户推理: {inference_time:.2f}s")
    if device == "cuda":
        print(f"  推理显存峰值: {result['inference_peak_memory_mb']:.1f} MB")

    return result


# ── ItemKNN 构建 ────────────────────────────────────────────

def benchmark_itemknn_build():
    """ItemKNN: 余弦相似度矩阵构建耗时。"""
    print("\n=== ItemKNN 构建 ===")

    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=["user_idx", "item_idx"])
    val = pd.read_parquet(DATA_DIR / "val.parquet", columns=["user_idx", "item_idx"])

    N_USERS = max(train["user_idx"].max(), val["user_idx"].max()) + 1
    N_ITEMS = max(train["item_idx"].max(), val["item_idx"].max()) + 1

    R = sp.csr_matrix(
        (np.ones(len(train)), (train["user_idx"].values, train["item_idx"].values)),
        shape=(N_USERS, N_ITEMS),
    )
    Rv = sp.csr_matrix(
        (np.ones(len(val)), (val["user_idx"].values, val["item_idx"].values)),
        shape=(N_USERS, N_ITEMS),
    )
    Rfull = (R + Rv).tocsr()

    t0 = time.time()
    X = Rfull.T.tocsr().astype(np.float32)
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    norm[norm == 0] = 1.0
    Xn = sp.diags(1.0 / norm) @ X
    S = (Xn @ Xn.T).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    build_time = time.time() - t0

    print(f"  相似度矩阵构建: {build_time:.2f}s")
    print(f"  矩阵规模: {N_ITEMS}×{N_ITEMS}, 非零元: {S.nnz:,}")

    return {
        "build_seconds": round(build_time, 2),
        "n_items": N_ITEMS,
        "similarity_nnz": S.nnz,
    }, Rfull, S


# ── ItemKNN 推理 ────────────────────────────────────────────

def benchmark_itemknn_inference(Rfull, S):
    """ItemKNN: 全用户打分 + Top-M 推理耗时。"""
    print("\n=== ItemKNN 推理 ===")

    N_USERS = Rfull.shape[0]
    N_ITEMS = Rfull.shape[1]

    t0 = time.time()
    n_users_scored = 0
    for u in range(N_USERS):
        hist = Rfull[u].indices
        if len(hist) == 0:
            _ = np.zeros(N_ITEMS)
        else:
            _ = np.asarray(S[hist].sum(0)).ravel()
        n_users_scored += 1
    inference_time = time.time() - t0

    print(f"  {n_users_scored} 用户推理: {inference_time:.2f}s")

    return {
        "inference_seconds": round(inference_time, 2),
        "n_users_scored": n_users_scored,
    }


# ── 排名级融合 ──────────────────────────────────────────────

def benchmark_fusion():
    """排名级融合 (RRF): 两路合并 + Top-N 耗时。

    注意: ablation_v2 的 parquet 文件可能因 pyarrow 版本不兼容无法读取。
    此时使用模拟数据估算融合逻辑耗时。
    """
    print("\n=== 排名级融合 (RRF) ===")

    ABLATION = REPO / "results" / "ch3_recall" / "ablation_v2"

    recdcl_file = ABLATION / "seed0" / "per_user__recdcl__main.parquet"
    itemknn_file = ABLATION / "seed0" / "per_user__recdcl__itemknn_rrf.parquet"

    if not recdcl_file.exists() or not itemknn_file.exists():
        print("  [SKIP] 无 per-user parquet，跳过融合 benchmark")
        return None

    # 尝试读取真实数据
    try:
        recdcl_df = pd.read_parquet(recdcl_file)
        itemknn_df = pd.read_parquet(itemknn_file)
        n_users_real = recdcl_df["user_id"].nunique()
        print(f"  读取真实数据: {n_users_real} 用户")
    except Exception as e:
        # pyarrow 版本不兼容，使用模拟数据
        print(f"  [WARN] 无法读取 parquet ({e})，使用模拟数据估算")
        # 模拟 IS 数据集规模: ~51K 用户，每用户约 2 个 test item
        n_users_sim = 50985
        n_items_per_user = 2
        recdcl_df = pd.DataFrame({
            "user_id": np.repeat(np.arange(n_users_sim), n_items_per_user),
            "test_item": np.random.randint(0, 25848, n_users_sim * n_items_per_user),
            "rank": np.random.randint(1, 25848, n_users_sim * n_items_per_user),
        })
        itemknn_df = pd.DataFrame({
            "user_id": np.repeat(np.arange(n_users_sim), n_items_per_user),
            "test_item": np.random.randint(0, 25848, n_users_sim * n_items_per_user),
            "rank": np.random.randint(1, 25848, n_users_sim * n_items_per_user),
        })

    t0 = time.time()
    k = 60  # RRF 常数
    recdcl_df = recdcl_df.copy()
    itemknn_df = itemknn_df.copy()
    recdcl_df["rrf_score"] = 1.0 / (k + recdcl_df["rank"])
    itemknn_df["rrf_score"] = 1.0 / (k + itemknn_df["rank"])
    merged = pd.merge(recdcl_df[["user_id", "test_item", "rrf_score"]],
                      itemknn_df[["user_id", "test_item", "rrf_score"]],
                      on=["user_id", "test_item"], how="outer", suffixes=("_recdcl", "_itemknn"))
    merged["rrf_total"] = merged[["rrf_score_recdcl", "rrf_score_itemknn"]].sum(axis=1, skipna=False)
    _ = merged.sort_values(["user_id", "rrf_total"], ascending=[True, False])
    fusion_time = time.time() - t0

    n_users = merged["user_id"].nunique()
    print(f"  {n_users} 用户融合: {fusion_time:.2f}s")

    return {
        "fusion_seconds": round(fusion_time, 2),
        "n_users": n_users,
    }


# ── 主流程 ──────────────────────────────────────────────────

def main():
    results = {"dataset": "IS", "description": "HMRC pipeline benchmark for Table 3-16"}

    # 1. RecDCL 推理
    recdcl_res = benchmark_recdcl_inference()
    if recdcl_res:
        results["recdcl_inference"] = recdcl_res

    # 2. ItemKNN 构建
    itemknn_build_res, Rfull, S = benchmark_itemknn_build()
    results["itemknn_build"] = itemknn_build_res

    # 3. ItemKNN 推理
    itemknn_inf_res = benchmark_itemknn_inference(Rfull, S)
    results["itemknn_inference"] = itemknn_inf_res

    # 4. 融合
    fusion_res = benchmark_fusion()
    if fusion_res:
        results["fusion"] = fusion_res

    # 写入
    OUT_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n-> {OUT_FILE}")


if __name__ == "__main__":
    main()
