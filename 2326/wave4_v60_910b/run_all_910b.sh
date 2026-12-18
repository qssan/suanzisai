#!/usr/bin/env bash
set -uo pipefail

# Usage:
#   bash run_all_910b.sh                     # Generate, build & benchmark all 9 isolated variants
#   bash run_all_910b.sh --msprof            # Also run msprof PipeUtilization on 01_V57A_BASE (T1/T3/A1/W3)
#   bash run_all_910b.sh 01_V57A 07_V60D     # Run only selected variant prefixes

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RES_DIR="${SCRIPT_DIR}/results"
mkdir -p "${RES_DIR}"

if [[ ! -d "${SCRIPT_DIR}/variants/01_V57A_BASE/code" ]] || [[ ! -f "${SCRIPT_DIR}/bench_2326_910b.cpp" ]]; then
    echo ">>> Materializing 9 isolated single-variable variants..."
    python3 "${SCRIPT_DIR}/generate_variants.py"
fi

CANN_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
NPROC="$(nproc 2>/dev/null || echo 8)"
JOBS=$(( NPROC > 16 ? 16 : NPROC ))

DO_MSPROF=0
FILTERS=()
for arg in "$@"; do
    if [[ "${arg}" == "--msprof" ]]; then
        DO_MSPROF=1
    else
        FILTERS+=("${arg}")
    fi
done

should_run() {
    local name="$1"
    if [[ ${#FILTERS[@]} -eq 0 ]]; then return 0; fi
    for f in "${FILTERS[@]}"; do
        if [[ "${name}" == *"${f}"* ]]; then return 0; fi
    done
    return 1
}

echo "=================================================================="
echo " Ascend 910B LayerNormV3 (2326) Wave 4 Isolated Single-Var Suite"
echo " CANN_HOME=${CANN_HOME} | BUILD_JOBS=${JOBS} | MSPROF=${DO_MSPROF}"
echo "=================================================================="

for vdir in "${SCRIPT_DIR}/variants"/*; do
    [[ -d "${vdir}/code" ]] || continue
    vname="$(basename "${vdir}")"
    should_run "${vname}" || continue

    echo ""
    echo ">>> [${vname}] Step 1/3: Building (bash build.sh -j${JOBS})..."
    BUILD_LOG="${RES_DIR}/${vname}_build.log"
    if (cd "${vdir}/code" && bash build.sh -j"${JOBS}") > "${BUILD_LOG}" 2>&1; then
        echo ">>> [${vname}] Build OK"
    else
        echo ">>> [${vname}] Build FAILED! Last 25 lines of ${BUILD_LOG}:"
        tail -n 25 "${BUILD_LOG}"
        echo "BUILD_FAILED" > "${RES_DIR}/${vname}.log"
        continue
    fi

    OUT_LIB="${vdir}/code/build_out/op_api/lib"
    OUT_INC="${vdir}/code/build_out/op_api/include"
    BIN="${RES_DIR}/bench_${vname}"

    echo ">>> [${vname}] Step 2/3: Linking native ACLNN benchmark..."
    if ! g++ -std=c++17 -O2 \
        -I"${CANN_HOME}/include" \
        -I"${OUT_INC}" \
        "${SCRIPT_DIR}/bench_2326_910b.cpp" \
        -L"${CANN_HOME}/lib64" \
        -L"${OUT_LIB}" \
        -Wl,-rpath,"${OUT_LIB}:${CANN_HOME}/lib64" \
        -lascendcl -lcust_opapi -lnnopbase \
        -o "${BIN}" >> "${BUILD_LOG}" 2>&1; then
        echo ">>> [${vname}] Link FAILED! See ${BUILD_LOG}"
        echo "LINK_FAILED" > "${RES_DIR}/${vname}.log"
        continue
    fi

    echo ">>> [${vname}] Step 3/3: Running 31 shapes on Ascend 910B..."
    RUN_LOG="${RES_DIR}/${vname}.log"
    if "${BIN}" | tee "${RUN_LOG}"; then
        echo ">>> [${vname}] Run DONE -> ${RUN_LOG}"
    else
        echo ">>> [${vname}] Run exited non-zero! See ${RUN_LOG}"
    fi
done

echo ""
echo "=================================================================="
echo " Side-by-Side Real 910B Summary Table"
echo "=================================================================="
python3 "${SCRIPT_DIR}/summarize_910b.py" "${RES_DIR}" | tee "${RES_DIR}/SUMMARY_TABLE.txt"

if [[ "${DO_MSPROF}" -eq 1 ]] && [[ -x "${RES_DIR}/bench_01_V57A_BASE" ]]; then
    echo ""
    echo ">>> Running msprof PipeUtilization on 01_V57A_BASE (T1, T3, A1, W3)..."
    for tag in T1 T3 A1 W3; do
        POUT="${RES_DIR}/msprof_${tag}"
        rm -rf "${POUT}"
        msprof --output="${POUT}" --aic-metrics=PipeUtilization \
            --application="${RES_DIR}/bench_01_V57A_BASE ${tag} --msprof" \
            > "${RES_DIR}/msprof_${tag}.log" 2>&1 || true
        echo "    msprof ${tag} -> ${POUT}"
        find "${POUT}" -name "op_summary_*.csv" -exec head -n 5 {} \; 2>/dev/null || true
    done
fi

echo ""
echo "ALL DONE! Please share ${RES_DIR}/SUMMARY_TABLE.txt (and any FAIL lines)."
