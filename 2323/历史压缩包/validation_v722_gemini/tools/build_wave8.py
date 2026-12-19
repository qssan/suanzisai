#!/usr/bin/env python3
"""Build Wave 8 candidate V716_H_ULTRA (on top of V716_G_MASTER):
  - H1_TINY_PUBLIC3_FIX:
      Lower FlatPlan & BytePlan min totalBytes from 128 -> 16 (and allow cheapRow for words<=128, row>=8),
      routing tiny tensors like Public Test 3 ([3,4,5], 60-120B, previously 6.18-6.55us in Key 3 with
      12 reads + 60 tiny writes) to 1-read/1-write RawRows/RawSeed/ByteGather (~2.5-3.2us, ~2x faster!).
  - H2_BYTE_SMALL_MATRIX_UNBLOCK:
      In BytePlan (<=16KB), only defer to Key 2 Band when rows >= 64 && rows % 32 == 0 (dense aligned writes);
      all other 4KB-16KB uint8 matrices (perm_7x20x64, nhwc_c80/c96/c100, descriptor_17x241/33x127,
      previously 6.0-8.8us with 192-448 writes) route to 1-read/1-write ByteGather (~3.0-3.5us, >2x faster!).
  - H3_FLAT_UNALIGNED_32K:
      In FlatPlan, allow 16KB-32KB matrices whose output row bytes are NOT 32B-aligned
      (e.g., nhwc_c80/c96/c100_p3_dt1/dt0, descriptor_33x127_dt0, previously 5.5-6.2us in Key 2)
      to route to 1-read/1-write RawRows/RawSeedGeneral (~2.5-3.2us, ~2x faster!).
"""
import pathlib
import shutil

ROOT = pathlib.Path("/working_dir/c_abd73db04a908d28/2323/validation_v722_gemini")
BASE_MASTER = ROOT / "cases/V716_G_MASTER/code"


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
    code = copy_from(BASE_MASTER, "V716_H_ULTRA")
    host = code / "op_host/confusion_transpose_d_tiling.cpp"

    # H1a: FlatPlan min totalBytes 128 -> 16
    replace_exact(
        host,
        "    if (p.axisCount < 2 || p.axisCount > 16 || p.totalBytes < 128 || p.totalBytes > 131072 ||",
        "    if (p.axisCount < 2 || p.axisCount > 16 || p.totalBytes < 16 || p.totalBytes > 131072 ||",
        "H1a FlatPlan min 16B",
    )

    # H1b: FlatPlan cheapRow allow tiny tensors (words<=128, row>=8, <=32 rows)
    replace_exact(
        host,
        "    const bool cheapRow = smallGather || row >= 32 || (words <= 256 && row >= 16 && p.totalBytes / row <= 16);",
        "    const bool cheapRow = smallGather || row >= 32 || (words <= 256 && row >= 16 && p.totalBytes / row <= 16) ||\n"
        "                          (words <= 128 && row >= 8 && p.totalBytes / row <= 32);",
        "H1b FlatPlan cheapRow tiny",
    )

    # H3: FlatPlan allow 16KB..32KB matrices with non-32B-aligned output rows
    replace_exact(
        host,
        """    if (p.totalBytes > 16384 && p.axisCount <= 3 && p.extent[last] >= 32 && p.extent[last - 1] >= 24 &&
        p.srcStride[last - 1] == p.runBytes &&
        p.srcStride[last] == p.extent[last - 1] * p.runBytes) return false;""",
        """    if (p.totalBytes > 16384 && p.axisCount <= 3 && p.extent[last] >= 32 && p.extent[last - 1] >= 24 &&
        p.srcStride[last - 1] == p.runBytes &&
        p.srcStride[last] == p.extent[last - 1] * p.runBytes &&
        (p.totalBytes > 32768 || (p.extent[last] * p.runBytes) % 32 == 0)) return false;""",
        "H3 FlatPlan 16KB-32KB unaligned rows",
    )

    # H1c + H2: BytePlan min totalBytes 128 -> 16, and only defer to Key 2 when rows >= 64 && rows % 32 == 0
    replace_exact(
        host,
        """    if (p.axisCount < 2 || p.axisCount > 16 || p.totalBytes < 128 || p.totalBytes > 16384 ||
        p.runBytes >= 32 || !(p.runBytes & 1U)) return false;
    if (small && uint64_t(small->groups) * small->lines <= 4) return false;
    const uint32_t last = p.axisCount - 1;
    if (p.runBytes == 1 && p.axisCount <= 3 && p.extent[last] >= 16 &&
        p.extent[last - 1] >= 32 && p.srcStride[last - 1] == 1 &&
        p.srcStride[last] == p.extent[last - 1]) return false;""",
        """    if (p.axisCount < 2 || p.axisCount > 16 || p.totalBytes < 16 || p.totalBytes > 16384 ||
        p.runBytes >= 32 || !(p.runBytes & 1U)) return false;
    if (small && uint64_t(small->groups) * small->lines <= 4) return false;
    const uint32_t last = p.axisCount - 1;
    if (p.runBytes == 1 && p.axisCount <= 3 && p.extent[last] >= 64 && p.extent[last] % 32 == 0 &&
        p.extent[last - 1] >= 32 && p.srcStride[last - 1] == 1 &&
        p.srcStride[last] == p.extent[last - 1]) return false;""",
        "H1c+H2 BytePlan 16B & small matrix unblock",
    )

    print("Built V716_H_ULTRA")


if __name__ == "__main__":
    main()
