"""
离线脚本：训练 CoDe-DIN（a20 = D2+D3 组合）并导出推理路径参数到 code_din.pt。

两步走：
1. 调用 experiments/run_rank.py 训练 a20（GPU，约 3-5 分钟）；
2. 从 results/ch4_rank/decl/d2d3_combo/seed0/model.pt 导出到 --out/code_din.pt。

也可以直接导出已有的 model.pt（如果 experiments/run_rank.py 已经跑过）。

用法：
    # 训练 + 导出（推荐）
    python serving/offline/train_code_din.py --out artifacts/v1 --train

    # 只导出（如果已经跑过 run_rank.py）
    python serving/offline/train_code_din.py --out artifacts/v1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rank.models.cl_din import CLDIN


EXPECTED_PARAM_COUNT = 6_822_402


def train_a20():
    """调用 experiments/run_rank.py 训练 a20。"""
    cmd = [
        sys.executable, "experiments/run_rank.py",
        "--variant", "a20",
        "--seeds", "0",
        "--emb_dim", "256",
        "--batch_size", "8192",
        "--cooc_weight", "0.1",
    ]
    print(f"运行：{' '.join(cmd)}")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    print("✓ 训练完成")


def export(model_pt: Path, out_file: Path, n_items: int, emb_dim: int):
    """从 model.pt 导出推理路径参数。"""
    state_dict = torch.load(model_pt, map_location="cpu")

    # 校验参数数量
    param_count = sum(p.numel() for p in state_dict.values())
    print(f"模型参数量：{param_count}")
    assert param_count == EXPECTED_PARAM_COUNT, \
        f"参数量 {param_count} != 期望 {EXPECTED_PARAM_COUNT}"

    # 构造模型验证结构
    model = CLDIN(1, n_items, emb_dim=emb_dim)
    model.load_state_dict(state_dict)

    # 导出
    torch.save(model.state_dict(), out_file)

    # 校验导出结果
    exported = torch.load(out_file, map_location="cpu")
    exported_count = sum(p.numel() for p in exported.values())
    assert exported_count == EXPECTED_PARAM_COUNT

    print(f"✓ 导出完成：{len(exported)} 个参数张量，共 {exported_count} 个参数")
    print(f"  输出文件：{out_file}")
    print(f"  参数名：{sorted(exported.keys())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="产物输出目录")
    ap.add_argument("--train", action="store_true", help="先训练再导出")
    ap.add_argument("--seed", type=int, default=0, help="使用哪个 seed 的模型")
    ap.add_argument("--n_items", type=int, default=25848)
    ap.add_argument("--emb_dim", type=int, default=256)
    args = ap.parse_args()

    if args.train:
        train_a20()

    # 导出
    model_pt = REPO_ROOT / "results" / "ch4_rank" / "decl" / "d2d3_combo" / f"seed{args.seed}" / "model.pt"
    if not model_pt.exists():
        print(f"错误：找不到 {model_pt}")
        print("请先运行：python serving/offline/train_code_din.py --out artifacts/v1 --train")
        sys.exit(1)

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "code_din.pt"
    export(model_pt, out_file, args.n_items, args.emb_dim)


if __name__ == "__main__":
    main()
