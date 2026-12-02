#!/usr/bin/env bash
# Amazon Reviews 2023 · 5-core 评分文件批量下载
#
# 用途：下载跨域验证所需的 Amazon 类目数据
# 用法：
#   bash scripts/download_amazon_categories.sh              # 下载默认列表
#   bash scripts/download_amazon_categories.sh AU OP        # 只下指定类目
#
# 输出：data/raw_2023/{短名}_5core.csv.gz
#
# 校验：下载后逐文件比对字节数 + gzip -t

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$REPO_ROOT/data/raw_2023"
BASE="https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only"

mkdir -p "$OUT_DIR"

# 短名 -> (官方类目名, 精确字节数)
declare -A CATEGORY=(
  [IS]="Industrial_and_Scientific"
  [OP]="Office_Products"
  [TH]="Tools_and_Home_Improvement"
  [AU]="Automotive"
  [MI]="Musical_Instruments"
  [SP]="Sports_and_Outdoors"
  [PL]="Patio_Lawn_and_Garden"
  [EL]="Electronics"
)

# 精确字节数（2026-12-02 实测，用于完整性校验）
declare -A BYTES=(
  [IS]=7114449
  [OP]=30826376
  [TH]=134267062
  [AU]=101393265
  [MI]=0      # 未实测，只做 gzip 校验
  [SP]=0      # 未实测
  [PL]=0      # 未实测
  [EL]=0      # 未实测
)

TARGETS=("$@")
if [ ${#TARGETS[@]} -eq 0 ]; then
  TARGETS=(AU OP TH)
fi

echo "=========================================="
echo " Amazon 2023 5-core 下载"
echo " 输出目录: $OUT_DIR"
echo " 目标: ${TARGETS[*]}"
echo "=========================================="

for short in "${TARGETS[@]}"; do
  full="${CATEGORY[$short]:-}"
  if [ -z "$full" ]; then
    echo "❌ 未知类目短名: $short（可选: ${!CATEGORY[*]}）"
    continue
  fi

  out="$OUT_DIR/${short}_5core.csv.gz"
  url="$BASE/${full}.csv.gz"
  expect="${BYTES[$short]:-0}"

  echo ""
  echo "--- $short ($full) ---"
  echo "  URL: $url"
  echo "  保存: $out"

  if [ -f "$out" ]; then
    cur=$(stat -c %s "$out" 2>/dev/null || stat -f %z "$out" 2>/dev/null || echo 0)
    if [ "$expect" -gt 0 ] && [ "$cur" -eq "$expect" ]; then
      echo "  ✅ 已存在且大小精确，跳过"
      continue
    fi
    echo "  部分文件（$cur 字节），续传..."
  fi

  # -C - 续传；-L 跟随重定向；--retry 网络抖动重试
  curl -L -C - --retry 5 --retry-delay 3 --retry-all-errors \
       -o "$out" "$url"

  # 校验
  got=$(stat -c %s "$out" 2>/dev/null || stat -f %z "$out" 2>/dev/null || echo 0)
  echo "  下载完成: $got 字节（期望 $expect）"
  if [ "$expect" -gt 0 ] && [ "$got" -ne "$expect" ]; then
    echo "  ⚠️ 字节数不匹配，可能不完整"
  fi
  if gzip -t "$out" 2>/dev/null; then
    echo "  ✅ gzip 完整性 OK"
  else
    echo "  ❌ gzip 校验失败（文件损坏或截断）"
  fi
done

echo ""
echo "=========================================="
echo " 完成。校验汇总："
echo "=========================================="
for short in "${TARGETS[@]}"; do
  out="$OUT_DIR/${short}_5core.csv.gz"
  if [ -f "$out" ]; then
    sz=$(stat -c %s "$out" 2>/dev/null || echo 0)
    if gzip -t "$out" 2>/dev/null; then
      printf "  %-4s %12s 字节  gzip OK\n" "$short" "$sz"
    else
      printf "  %-4s %12s 字节  ❌ gzip FAILED\n" "$short" "$sz"
    fi
  else
    printf "  %-4s 缺失\n" "$short"
  fi
done
