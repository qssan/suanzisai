#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash run_910b_bench.sh <path_to_code_dir> [filter_substr] [--msprof]
# Example:
#   bash run_910b_bench.sh ./code
#   bash run_910b_bench.sh ./code T3 --msprof

CODE_DIR="${1:?Usage: bash run_910b_bench.sh <code_dir> [filter] [--msprof]}"
FILTER="${2:-}"
MSPROF_FLAG="${3:-}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[1/3] Building LayerNormV3 in ${CODE_DIR}..."
(cd "${CODE_DIR}" && bash build.sh -j8)

OUT_LIB="${CODE_DIR}/build_out/op_api/lib"
OUT_INC="${CODE_DIR}/build_out/op_api/include"
CANN_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

echo "[2/3] Compiling bench_2326_910b..."
g++ -std=c++17 -O2 \
    -I"${CANN_HOME}/include" \
    -I"${OUT_INC}" \
    "${SCRIPT_DIR}/bench_2326_910b.cpp" \
    -L"${CANN_HOME}/lib64" \
    -L"${OUT_LIB}" \
    -Wl,-rpath,"${OUT_LIB}:${CANN_HOME}/lib64" \
    -lascendcl -lcust_opapi -lnnopbase \
    -o "${SCRIPT_DIR}/bench_2326_910b"

echo "[3/3] Running on Ascend 910B..."
if [[ "${MSPROF_FLAG}" == "--msprof" ]]; then
    PROF_OUT="${SCRIPT_DIR}/msprof_out_${FILTER:-all}"
    rm -rf "${PROF_OUT}"
    msprof --output="${PROF_OUT}" --aic-metrics=PipeUtilization \
        --application="${SCRIPT_DIR}/bench_2326_910b ${FILTER} --msprof"
    echo "msprof saved to ${PROF_OUT}"
else
    "${SCRIPT_DIR}/bench_2326_910b" "${FILTER}"
fi
