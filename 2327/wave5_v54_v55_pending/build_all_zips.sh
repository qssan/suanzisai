#!/usr/bin/env bash
# 一键在 910B3 生成 2327 Wave 5 全部 19 份待实测提交包
# 用法：bash 2327/wave5_v54_v55_pending/build_all_zips.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "${SCRIPT_DIR}/generate_variants.py"
