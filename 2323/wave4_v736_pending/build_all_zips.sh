#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE_ZIP="${REPO_ROOT}/2323/历史压缩包/ConfusionTransposeD_2323_V736_V731_NLAST_GRAIN2048.zip"
PATCH_DIR="${SCRIPT_DIR}/patches"
OUT_DIR="${SCRIPT_DIR}/zips"
FILTER="${1:-}"

if [[ ! -f "${BASE_ZIP}" ]]; then
    echo "ERROR: Base V736 zip not found: ${BASE_ZIP}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
TMP_ROOT="$(mktemp -d)"
trap 'rm -rf "${TMP_ROOT}"' EXIT

count=0
for patch_file in "${PATCH_DIR}"/*.patch; do
    name="$(basename "${patch_file}" .patch)"
    if [[ -n "${FILTER}" && "${name}" != *"${FILTER}"* ]]; then
        continue
    fi
    work="${TMP_ROOT}/${name}"
    mkdir -p "${work}"
    python3 -m zipfile -e "${BASE_ZIP}" "${work}"
    (cd "${work}" && patch -p1 --batch --no-backup-if-mismatch -s < "${patch_file}")
    if find "${work}" \( -name '*.orig' -o -name '*.rej' \) | grep -q .; then
        echo "ERROR: Reject/orig files found for ${name}" >&2
        exit 1
    fi
    file_cnt="$(find "${work}/code" -type f | wc -l | tr -d ' ')"
    if [[ "${file_cnt}" != "38" ]]; then
        echo "ERROR: Expected 38 files in ${name}, got ${file_cnt}" >&2
        exit 1
    fi
    out_zip="${OUT_DIR}/ConfusionTransposeD_2323_${name}.zip"
    rm -f "${out_zip}"
    (cd "${work}" && python3 -m zipfile -c "${out_zip}" code)
    python3 -m zipfile -t "${out_zip}" >/dev/null
    echo "OK: ${out_zip} (${file_cnt} files)"
    count=$((count + 1))
done

echo "Done: generated ${count} zip package(s) in ${OUT_DIR}"
