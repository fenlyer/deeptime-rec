"""
离线脚本：生成版本清单 manifest.json。

读取 artifacts/v1/ 下的所有产物，计算 SHA256，写入 manifest.json。

用法：
    python serving/offline/publish.py --dir artifacts/v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path


def sha256_file(filepath: Path) -> str:
    """计算文件的 SHA256 校验和。"""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True, help="产物目录")
    ap.add_argument("--version", type=str, default=None, help="版本号（默认用目录名）")
    ap.add_argument("--data-scope", default="train+val", help="数据范围（论文 5.3.3）")
    args = ap.parse_args()

    if not args.dir.exists():
        print(f"错误：{args.dir} 不存在")
        return

    version = args.version or args.dir.name
    files = {}

    # 扫描目录下的产物文件
    for filename in [
        "user_emb.npy",
        "item_emb.npy",
        "itemknn_sim.npz",
        "itemknn_top10.npy",
        "code_din.pt",
        "item_pop.json",
    ]:
        filepath = args.dir / filename
        if filepath.exists():
            files[filename] = sha256_file(filepath)
        else:
            print(f"警告：{filename} 不存在，跳过")

    manifest = {
        "version": version,
        "created_at": datetime.now().isoformat(),
        "data_scope": args.data_scope,
        "files": files,
    }

    manifest_file = args.dir / "manifest.json"
    with open(manifest_file, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"✓ 生成 manifest.json：{manifest_file}")
    print(f"  版本：{version}")
    print(f"  文件数：{len(files)}")
    print(f"  数据范围：{args.data_scope}")


if __name__ == "__main__":
    main()
