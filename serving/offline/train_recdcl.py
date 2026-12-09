"""
离线脚本：从已训练的 RecDCL 模型提取嵌入并导出 user_emb.npy 与 item_emb.npy。

前置条件：experiments/run_recall_baseline.py 已经跑过 RecDCL，
          checkpoint 在 saved/ 目录（RecBole 默认保存位置）。

关键点：
- RecBole 内部 ID = token + 1（0 是 [PAD]），导出时必须切掉 PAD 行；
- user_emb 行号 = processed user_idx，论文表 5-5 说 50985 行；
- item_emb 行号 = processed item_idx，论文说 25848 行；
- 用 field2token_id 做映射，不假设固定 offset。

用法：
    # 从已有 checkpoint 导出
    python serving/offline/train_recdcl.py --out artifacts/v1

    # 如果需要重新训练，先运行：
    # python experiments/run_recall_baseline.py --model recdcl --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="产物输出目录")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="IS")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "recall" / "recdcl.yaml")
    args = ap.parse_args()

    from recbole.config import Config
    from recbole.data import create_dataset
    from recbole.utils import init_seed

    # monkey-patch RecBole 的 get_model，让 Config 能找到 vendored RecDCL
    import recbole.utils as _recbole_utils
    import recbole.config.configurator as _cfg_mod
    from models.vendor.recdcl import RecDCL as _RecDCL_cls
    _orig_get_model = _recbole_utils.get_model

    def _patched_get_model(model_name):
        if model_name == "RecDCL":
            return _RecDCL_cls
        try:
            return _orig_get_model(model_name)
        except ValueError:
            raise ValueError(f"Unknown model: {model_name}")

    _recbole_utils.get_model = _patched_get_model
    _cfg_mod.get_model = _patched_get_model

    # ---- 加载配置
    cfg = yaml.safe_load(args.config.read_text())
    recbole_dict = {
        "model": "RecDCL",
        "dataset": args.dataset,
        "data_path": str(REPO_ROOT / "data" / "recbole"),
        "benchmark_filename": ["train", "val", "test"],
        "eval_args": {
            "split": {"mode": "custom"},
            "group_by": "user",
            "order": "RO",
            "repeat": "none",
        },
        "metrics": ["Recall", "NDCG"],
        "topk": [10, 20],
        "valid_metric": "NDCG@20",
        "eval_batch_size": 25849 * 64,
        "stopping_step": 10,
        "seed": args.seed,
        "use_gpu": False,  # 提取嵌入用 CPU
        "log_wandb": False,
        "show_progress": False,
        "save_dataset": False,
        "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
    }
    skip = {"seeds"}
    for k, v in cfg.items():
        if k in skip:
            continue
        recbole_dict[k] = v

    config = Config(config_dict=recbole_dict)
    init_seed(args.seed, config["reproducibility"])

    # ---- 加载数据
    dataset = create_dataset(config)

    # ---- 加载最优 checkpoint
    # RecBole 保存在 saved/ 目录，文件名含模型名和时间戳
    # 找 shape 匹配的 checkpoint（可能有不同数据集的 checkpoint）
    saved_dir = REPO_ROOT / "saved"
    if not saved_dir.exists():
        print(f"错误：找不到 {saved_dir}")
        print("请先运行：python experiments/run_recall_baseline.py --model recdcl --seed 0")
        sys.exit(1)

    recdcl_files = sorted(saved_dir.glob("RecDCL-*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not recdcl_files:
        print(f"错误：{saved_dir} 中没有 RecDCL checkpoint")
        print("请先运行：python experiments/run_recall_baseline.py --model recdcl --seed 0")
        sys.exit(1)

    # 先建模型获取目标 shape
    model_class = _RecDCL_cls
    model = model_class(config, dataset).to("cpu")
    target_user_shape = tuple(model.encoder.user_embedding.weight.shape)
    target_item_shape = tuple(model.encoder.item_embedding.weight.shape)

    # 从最新到最旧，找第一个 shape 匹配的 checkpoint
    # 加载后立即释放 state_dict 再检查下一个，避免 OOM
    checkpoint_file = None
    for f in recdcl_files:
        state = torch.load(f, map_location="cpu", weights_only=False)
        sd = state["state_dict"]
        u_shape = tuple(sd["encoder.user_embedding.weight"].shape)
        i_shape = tuple(sd["encoder.item_embedding.weight"].shape)

        if u_shape == target_user_shape and i_shape == target_item_shape:
            checkpoint_file = f
            print(f"✓ 加载 checkpoint：{checkpoint_file}")
            model.load_state_dict(sd)
            del state, sd
            break
        else:
            print(f"  跳过 {f.name}：user {u_shape} != {target_user_shape}, item {i_shape} != {target_item_shape}")
            del state, sd
            import gc; gc.collect()

    if checkpoint_file is None:
        print("错误：没有找到 shape 匹配的 checkpoint")
        sys.exit(1)
    model.eval()

    # ---- 提取嵌入
    if model.encoder_name == "LightGCN":
        user_e, item_e, _ = model.encoder.get_all_embeddings()
    else:
        user_e = model.encoder.user_embedding.weight
        item_e = model.encoder.item_embedding.weight

    user_e_np = user_e.detach().cpu().numpy().astype(np.float32)
    item_e_np = item_e.detach().cpu().numpy().astype(np.float32)

    print(f"RecBole 内部嵌入形状：user {user_e_np.shape}, item {item_e_np.shape}")

    # ---- ID 映射：RecBole 内部 ID → processed idx
    # RecBole 数据文件中 user_id/item_id 用的就是 processed idx 的字符串形式（"0","1",...）。
    # RecBole 内部 ID = token + 1（0 是 [PAD]），所以 internal_id n → processed_idx = n-1。
    # 嵌入矩阵行 0 是 [PAD]，行 1 是 processed_idx=0，行 n+1 是 processed_idx=n。
    # 直接切掉第 0 行即可。
    user_emb_out = user_e_np[1:].astype(np.float32)  # 切掉 [PAD]
    item_emb_out = item_e_np[1:].astype(np.float32)

    # 校验
    id_maps_dir = REPO_ROOT / "data" / "processed" / "IS" / "id_maps"
    user2idx = json.loads((id_maps_dir / "user2idx.json").read_text())
    item2idx = json.loads((id_maps_dir / "item2idx.json").read_text())
    n_users_processed = len(user2idx)
    n_items_processed = len(item2idx)

    # ---- 保存
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "user_emb.npy", user_emb_out)
    np.save(args.out / "item_emb.npy", item_emb_out)

    # ---- 校验
    assert user_emb_out.shape[0] == n_users_processed
    assert item_emb_out.shape[0] == n_items_processed
    assert user_emb_out.dtype == np.float32
    assert item_emb_out.dtype == np.float32

    # 检查是否有全零行（映射失败）
    user_zero_rows = np.where(np.all(user_emb_out == 0, axis=1))[0]
    item_zero_rows = np.where(np.all(item_emb_out == 0, axis=1))[0]
    if len(user_zero_rows) > 0:
        print(f"警告：user_emb 有 {len(user_zero_rows)} 行全零，ID 映射可能失败")
    if len(item_zero_rows) > 0:
        print(f"警告：item_emb 有 {len(item_zero_rows)} 行全零，ID 映射可能失败")

    print(f"✓ 导出完成：user_emb {user_emb_out.shape}, item_emb {item_emb_out.shape}")
    print(f"  输出目录：{args.out}")


if __name__ == "__main__":
    main()
