#!/bin/bash
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: bash run_bench.sh <code_dir_or_zip> <tag_name> [device_id] [filter] [--paired|--msprof]"
    echo "Example:"
    echo "  bash run_bench.sh ../历史压缩包/2326_G3B_WIDE64_MEDBF16_SPLITFP32_CLEAN38.zip g3b 0 '' --paired"
    echo "  bash run_bench.sh ../历史压缩包/2326_G5B_BATCHES_EARLY_PREFETCH_MIXEDBF16_CLEAN38.zip g5b 0 '' --paired"
    exit 1
fi

SRC="$1"
TAG="$2"
DEV="${3:-0}"
FILTER="${4:-}"
MODE="${5:-}"

BENCH_DIR="$(cd "$(dirname "$0")" && pwd)"
: "${ASCEND_HOME_PATH:?Please source CANN set_env.sh first (e.g. source /usr/local/Ascend/ascend-toolkit/set_env.sh)}"

WORK_DIR="$BENCH_DIR/work_${TAG}"
mkdir -p "$WORK_DIR"

if [[ "$SRC" == *.zip ]]; then
    echo "[1/3] Unzipping $SRC -> $WORK_DIR ..."
    rm -rf "$WORK_DIR/code"
    unzip -q "$SRC" -d "$WORK_DIR"
    CODE_DIR="$WORK_DIR/code"
else
    CODE_DIR="$(cd "$SRC" && pwd)"
fi

OPP_ROOT="$CODE_DIR/build/packages/vendors/layer_norm_v3_custom"
if [ ! -d "$OPP_ROOT/op_api/lib" ]; then
    echo "[2/3] Building custom operator in $CODE_DIR ..."
    (cd "$CODE_DIR" && bash build.sh -j8)
else
    echo "[2/3] Reusing built custom operator at $OPP_ROOT"
fi

echo "[3/3] Building & running bench_2326 (device=$DEV, tag=$TAG, mode=${MODE:-single}) ..."
BUILD_DIR="$WORK_DIR/bench_build"
cmake -S "$BENCH_DIR" -B "$BUILD_DIR" -DOPP_ROOT="$OPP_ROOT" >/dev/null
cmake --build "$BUILD_DIR" --parallel 4 >/dev/null

export ASCEND_CUSTOM_OPP_PATH="$OPP_ROOT${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$OPP_ROOT/op_api/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"

EXTRA_ARGS=()
if [ -n "$FILTER" ]; then
    EXTRA_ARGS+=(--filter "$FILTER")
fi

if [ "$MODE" == "--paired" ]; then
    CSV_FWD="$BENCH_DIR/results_${TAG}_fwd.csv"
    CSV_REV="$BENCH_DIR/results_${TAG}_rev.csv"
    echo ">>> Forward pass -> $CSV_FWD"
    timeout 240s "$BUILD_DIR/bench_2326" --device "$DEV" --warmup 5 --iters 20 --csv "$CSV_FWD" "${EXTRA_ARGS[@]}"
    echo ">>> Reverse pass -> $CSV_REV"
    timeout 240s "$BUILD_DIR/bench_2326" --device "$DEV" --warmup 5 --iters 20 --reverse --csv "$CSV_REV" "${EXTRA_ARGS[@]}"
elif [ "$MODE" == "--msprof" ]; then
    PROF_OUT="$BENCH_DIR/msprof_${TAG}"
    mkdir -p "$PROF_OUT"
    CMD="$BUILD_DIR/bench_2326 --device $DEV --warmup 5 --iters 20"
    if [ -n "$FILTER" ]; then CMD="$CMD --filter $FILTER"; fi
    msprof --application="$CMD" --output="$PROF_OUT"
    echo "Saved msprof -> $PROF_OUT"
else
    CSV_OUT="$BENCH_DIR/results_${TAG}.csv"
    timeout 240s "$BUILD_DIR/bench_2326" --device "$DEV" --warmup 5 --iters 20 --csv "$CSV_OUT" "${EXTRA_ARGS[@]}"
    echo "Saved CSV -> $CSV_OUT"
fi
