#!/usr/bin/env python3
"""Build Wave 8b candidate V716_H2_ULTRA_BATCH (V716_H_ULTRA + surgically widened BatchGatherPlan):
  Widens BatchGatherPlan (Keys 11/12, zero-TPipe RawBatch, 1 contiguous read + 1 contiguous write per core)
  STRICTLY for rows in [4, 31] so it NEVER steals rows>=32 matrices from 5HD GridTranspose:
    - totalBytes: 16KB .. cores * 32KB (up to 1.28MB on 40 cores, was 128KB)
    - batch: 2KB .. 32KB (was 16KB), 512B aligned, bounded by UB (perBatch <= available)
    - rows: 4 .. 31 (was 16..31), cols: 8 .. 1024 (was 32..256)
    - scalar seed entries bounded <= 256 so LUT build stays < 0.1us
  Eliminates 129x - 4,096x write_segment explosions on 3D batches like [32,8,512] and [24,24,128]!
"""
import pathlib
import shutil

ROOT = pathlib.Path("/working_dir/c_abd73db04a908d28/2323/validation_v722_gemini")
BASE_H = ROOT / "cases/V716_H_ULTRA/code"


def copy_from(src: pathlib.Path, name: str) -> pathlib.Path:
    dst = ROOT / "cases" / name / "code"
    if dst.parent.exists():
        shutil.rmtree(dst.parent)
    shutil.copytree(src, dst)
    return dst


def replace_exact(path: pathlib.Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] Expected 1 match in {path}, found {count}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")


def main() -> None:
    code = copy_from(BASE_H, "V716_H2_ULTRA_BATCH")
    host = code / "op_host/confusion_transpose_d_tiling.cpp"

    old_bg = """    // Larger unaligned tensors must retain the existing parallel 512B owners.
    if (p.axisCount != 3 || p.totalBytes < 16384 || p.totalBytes > 131072 || p.extent[0] < 2 ||
        p.extent[0] > cores || p.extent[0] >= 32768 ||
        (p.runBytes != 2 && p.runBytes != 4 && p.runBytes != 8)) return false;
    const uint64_t rows = p.extent[2], cols = p.extent[1];
    const uint64_t batch = rows * cols * p.runBytes;
    if (rows < 16 || rows >= 32 || cols < 32 || cols > 256 ||
        batch < 2048 || batch > 16384 || batch % 512 ||
        p.srcStride[0] != batch || p.srcStride[1] != p.runBytes ||
        p.srcStride[2] != cols * p.runBytes) return false;
    if (ub <= 8192) return false;
    const uint64_t available = std::min<uint64_t>(ub - 8192, 184U * 1024U) - 256U;
    const uint32_t word = wordHint ? wordHint : (p.runBytes % 4 == 0 ? 4U : 2U);
    const uint64_t perBatch = 2 * batch + batch / word * 4;
    if (perBatch > available) return false;
    uint32_t seedCols = 1;
    while ((rows * (p.runBytes / word) * seedCols) % 8) seedCols *= 2;
    if (cols % seedCols) return false;"""

    new_bg = """    // Larger unaligned tensors must retain the existing parallel 512B owners.
    if (p.axisCount != 3 || p.totalBytes < 16384 || p.totalBytes > uint64_t(cores) * 32768ULL ||
        p.extent[0] < 2 || p.extent[0] > cores || p.extent[0] >= 32768 ||
        (p.runBytes != 2 && p.runBytes != 4 && p.runBytes != 8)) return false;
    const uint64_t rows = p.extent[2], cols = p.extent[1];
    const uint64_t batch = rows * cols * p.runBytes;
    if (rows < 4 || rows >= 32 || cols < 8 || cols > 1024 ||
        batch < 2048 || batch > 32768 || batch % 512 ||
        p.srcStride[0] != batch || p.srcStride[1] != p.runBytes ||
        p.srcStride[2] != cols * p.runBytes) return false;
    if (ub <= 8192) return false;
    const uint64_t available = std::min<uint64_t>(ub - 8192, 184U * 1024U) - 256U;
    const uint32_t word = wordHint ? wordHint : (p.runBytes % 4 == 0 ? 4U : 2U);
    const uint64_t perBatch = 2 * batch + batch / word * 4;
    if (perBatch > available) return false;
    uint32_t seedCols = 1;
    while ((rows * (p.runBytes / word) * seedCols) % 8) seedCols *= 2;
    if (cols % seedCols || rows * (p.runBytes / word) * seedCols > 256) return false;"""

    replace_exact(host, old_bg, new_bg, "H2 widen BatchGatherPlan rows<32")
    print("Built V716_H2_ULTRA_BATCH")


if __name__ == "__main__":
    main()
