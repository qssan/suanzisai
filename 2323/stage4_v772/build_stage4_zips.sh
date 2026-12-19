#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BASE_ZIP="$REPO_ROOT/2323/stage3_v771/2323_S3A_BATCH_ONLY_CLEAN38.zip"
OUT_DIR="$SCRIPT_DIR/zips"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

mkdir -p "$OUT_DIR"

build_one() {
    local name="$1"
    local patch_file="$2"
    local stage="$WORK_DIR/$name"
    mkdir -p "$stage"
    python3 -m zipfile -e "$BASE_ZIP" "$stage"
    patch -d "$stage" -p0 --fuzz=0 < "$patch_file"
    local cnt
    cnt="$(find "$stage/code" -type f | wc -l)"
    [ "$cnt" -eq 38 ] || { echo "ERROR: $name file count=$cnt (expected 38)"; exit 1; }
    [ "$(find "$stage/code" \( -name '*.orig' -o -name '*.rej' \) | wc -l)" -eq 0 ] || { echo "ERROR: stray orig/rej"; exit 1; }
    [ "$(grep -n 'std::' "$stage/code/op_kernel/confusion_transpose_d.cpp" "$stage/code/op_kernel/confusion_transpose_d.h" | wc -l || true)" -eq 0 ] || { echo "ERROR: std:: in kernel"; exit 1; }
    rm -f "$OUT_DIR/${name}.zip"
    (cd "$stage" && python3 -m zipfile -c "$OUT_DIR/${name}.zip" code)
    echo "BUILT: $OUT_DIR/${name}.zip (38 files, verified)"
}

build_one "2323_S4A_ZERO_TPIPE_TINY_NOINLINE_CLEAN38" "$SCRIPT_DIR/patches/S4A_vs_S3A.patch"
build_one "2323_S4B_SAFE_OFF32_AND_4D5HD_CLEAN38" "$SCRIPT_DIR/patches/S4B_vs_S3A.patch"
