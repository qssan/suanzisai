#!/usr/bin/env bash
set -euo pipefail

ROOT="/working_dir/c_abd73db04a908d28/2323/validation_v715_gemini"
WORK="${ROOT}/ref_v714/regression_suite/work"
OUT="${ROOT}/results"
mkdir -p "${OUT}/build"

echo "=== 1. Static Constraints & File Tree / LF / ABI Checks ==="
python3 - << 'EOF' | tee "${OUT}/static_checks.log"
from pathlib import Path
import json, hashlib, re

root = Path("/working_dir/c_abd73db04a908d28/2323/validation_v715_gemini")
base = root / "baseline_v714/code"
variants = {
    "baseline_v714": base,
    "cand_01_padded_gather_lut": root / "candidates/cand_01_padded_gather_lut",
    "cand_02_grouped_seed_expand": root / "candidates/cand_02_grouped_seed_expand",
}

def tree_files(d: Path):
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())

def sha256_file(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def tree_sha256(d: Path):
    h = hashlib.sha256()
    for rel in tree_files(d):
        p = d / rel
        h.update(rel.encode("utf-8") + b"\0" + sha256_file(p).encode("ascii") + b"\n")
    return h.hexdigest()

base_files = tree_files(base)
assert len(base_files) == 38, f"Expected 38 files, got {len(base_files)}"
print(f"Baseline file count: {len(base_files)}")

fingerprints = {"baseline_zip": {
    "path": "ConfusionTransposeD_2323_v7.14.zip",
    "bytes": (root / "ConfusionTransposeD_2323_v7.14.zip").stat().st_size,
    "sha256": sha256_file(root / "ConfusionTransposeD_2323_v7.14.zip"),
}, "variants": {}, "patches": {}}

for name, d in variants.items():
    files = tree_files(d)
    assert files == base_files, f"{name}: file list mismatch!"
    changed = []
    for rel in files:
        p = d / rel
        raw = p.read_bytes()
        assert b"\r" not in raw, f"{name}/{rel}: contains CR!"
        if len(raw) > 0:
            assert raw.endswith(b"\n"), f"{name}/{rel}: missing trailing LF!"
        if sha256_file(p) != sha256_file(base / rel):
            changed.append(rel)
    ktxt = (d / "op_kernel/confusion_transpose_d.cpp").read_text(encoding="utf-8")
    htxt = (d / "op_host/confusion_transpose_d_tiling.cpp").read_text(encoding="utf-8")
    assert "WordTile" not in ktxt and "WordTile" not in htxt, f"{name}: WordTile forbidden"
    assert "TransDataTo5HD" not in ktxt, f"{name}: TransDataTo5HD forbidden"
    tsha = tree_sha256(d)
    ksha = sha256_file(d / "op_kernel/confusion_transpose_d.cpp")
    hsha = sha256_file(d / "op_host/confusion_transpose_d_tiling.cpp")
    print(f"[{name}] files=38 LF=OK changed={changed} tree_sha256={tsha} kernel_sha256={ksha}")
    fingerprints["variants"][name] = {
        "file_count": len(files),
        "changed_files": changed,
        "tree_sha256": tsha,
        "kernel_cpp_sha256": ksha,
        "tiling_cpp_sha256": hsha,
        "files": {rel: sha256_file(d / rel) for rel in files},
    }

for p in sorted((root / "patches").glob("*.patch")):
    raw = p.read_bytes()
    assert b"\r" not in raw, f"{p.name}: contains CR!"
    fingerprints["patches"][p.name] = {
        "bytes": len(raw),
        "sha256": sha256_file(p),
    }
    print(f"[patch:{p.name}] bytes={len(raw)} sha256={sha256_file(p)}")

(root / "results/candidate_fingerprints.json").write_text(
    json.dumps(fingerprints, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
    newline="\n",
)
print("STATIC_CHECKS=PASS")
EOF

echo "=== 2. Patch Clean-Apply Verification ==="
for P in patches/01_padded_gather_lut.patch patches/02_grouped_seed_expand.patch; do
  TMPD="${OUT}/build/patch_test_$(basename "$P" .patch)"
  rm -rf "${TMPD}"
  cp -a "${ROOT}/baseline_v714/code" "${TMPD}"
  patch -p2 -d "${TMPD}" < "${ROOT}/${P}" >/dev/null
  echo "PATCH_APPLY_OK: ${P}"
done

echo "=== 3. Full V7.14 Local Regression Suite (regression + extended + stratified + 11 dtypes + raw_model) ==="
for PAIR in \
  "baseline_v714:baseline_v714/code" \
  "cand_01_padded_gather_lut:candidates/cand_01_padded_gather_lut" \
  "cand_02_grouped_seed_expand:candidates/cand_02_grouped_seed_expand"
do
  NAME="${PAIR%%:*}"
  DIR="${ROOT}/${PAIR#*:}"
  LOG="${OUT}/regression_${NAME}.log"
  : > "${LOG}"
  echo "--- Variant: ${NAME} ---" | tee -a "${LOG}"

  # 3a. regression.cpp
  g++ -std=c++17 -O2 -DCTD_SOFT_MOCK -I"${DIR}" -I"${WORK}" -I"${WORK}/mock_inc" \
    "${WORK}/regression.cpp" -o "${OUT}/build/reg_${NAME}"
  "${OUT}/build/reg_${NAME}" | tee -a "${LOG}"

  # 3b. extended.cpp
  g++ -std=c++17 -O2 -DCTD_SOFT_MOCK -I"${DIR}" -I"${WORK}" -I"${WORK}/mock_inc" \
    "${WORK}/extended.cpp" -o "${OUT}/build/ext_${NAME}"
  "${OUT}/build/ext_${NAME}" | tee -a "${LOG}"

  # 3c. stratified.cpp (needs stratified-cases.txt in cwd)
  g++ -std=c++17 -O2 -DCTD_SOFT_MOCK -I"${DIR}" -I"${WORK}" -I"${WORK}/mock_inc" \
    "${WORK}/stratified.cpp" -o "${OUT}/build/strat_${NAME}"
  (cd "${WORK}" && "${OUT}/build/strat_${NAME}") | tee -a "${LOG}"

  # 3d. All 11 dtype_specialized builds
  DT_PASS=0
  for DT in 0 1 27 2 4 6 7 3 8 9 10; do
    g++ -std=c++17 -O2 -DCTD_SOFT_MOCK -DCTD_TEST_DTYPE="${DT}" \
      -I"${DIR}" -I"${WORK}" -I"${WORK}/mock_inc" \
      "${WORK}/dtype_specialized.cpp" -o "${OUT}/build/dt_${NAME}_${DT}"
    "${OUT}/build/dt_${NAME}_${DT}" >> "${LOG}"
    DT_PASS=$((DT_PASS + 1))
  done
  echo "DTYPE_SPECIALIZED_BUILDS_PASSED=${DT_PASS}/11" | tee -a "${LOG}"

  # 3e. V7.14 raw_model.cpp against real extracted raw body
  python3 "${ROOT}/scripts/make_v715_raw_model.py" "${DIR}/op_kernel/confusion_transpose_d.cpp" "${OUT}/build/${NAME}_v714_body.inc"
  sed "s|\"raw_model_body.inc\"|\"${NAME}_v714_body.inc\"|g" "${ROOT}/ref_v714/raw_model.cpp" > "${OUT}/build/${NAME}_v714_raw_model.cpp"
  g++ -std=c++17 -O2 -DCTD_SOFT_MOCK -DCTD_BATCH_LARGE \
    -I"${DIR}" -I"${WORK}" -I"${WORK}/mock_inc" -I"${OUT}/build" \
    "${OUT}/build/${NAME}_v714_raw_model.cpp" -o "${OUT}/build/v714raw_${NAME}"
  "${OUT}/build/v714raw_${NAME}" | tee -a "${LOG}"
done

echo "=== ALL LOCAL CHECKS PASSED ==="
