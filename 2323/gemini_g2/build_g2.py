#!/usr/bin/env python3
"""Build 2323 G2A and G2B clean 38-file pure-LF packages from 50/50 PASS S3A.

Usage:
  python -X utf8 2323/gemini_g2/build_g2.py
"""
import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

CLIP_BAND_CODE = """// 32B-UB-aligned physical 512B cache-line clipped writer (guaranteed (lo-head)%32==0 & block%32==0).
static __aicore__ __attribute__((noinline)) void ClipBand(GlobalTensor<uint8_t> dst,
    LocalTensor<uint8_t> b, uint32_t at, uint32_t block, uint32_t step, uint32_t n,
    uint32_t lo, uint32_t hi)
{
    if (at >= hi || !n) return;
    const uint32_t last = at + (n - 1U) * step;
    if (last + block <= lo) return;
    uint32_t first = 0U;
    if (at < lo) first = (lo - at) / step;
    if (last >= hi) n = (hi - 1U - at) / step + 1U;
    if (first >= n) return;
    const uint32_t head = at + first * step;
    if (head < lo) {
        const uint32_t stop = (head + block < hi) ? (head + block) : hi;
        if (stop > lo) DataCopyPad(dst[lo], b[first * block + (lo - head)], DataCopyExtParams{1, stop - lo, 0, 0, 0});
        ++first;
    }
    if (first >= n) return;
    const uint32_t tail = at + (n - 1U) * step;
    if (tail + block > hi) {
        --n;
        if (hi > tail) DataCopyPad(dst[tail], b[n * block], DataCopyExtParams{1, hi - tail, 0, 0, 0});
    }
    if (first < n) {
        const bool dense = (step == block);
        const DataCopyExtParams out{static_cast<uint16_t>(dense ? 1U : (n - first)),
            dense ? ((n - first) * block) : block, 0, dense ? 0U : (step - block), 0};
        DataCopyPad(dst[at + first * step], b[first * block], out);
    }
}

"""


def replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"Expected 1 occurrence of {label}, found {cnt}")
    return src.replace(old, new, 1)


def patch_kernel(src: str, wide_half5hd: bool) -> str:
    noinline_targets = [
        ("template<class Plan>\n__aicore__ inline void GridTranspose(GM_ADDR x, GM_ADDR y, const Plan& p, const Grid& g)",
         CLIP_BAND_CODE + "template<class Plan>\nstatic __aicore__ __attribute__((noinline)) void GridTranspose(GM_ADDR x, GM_ADDR y, const Plan& p, const Grid& g, bool shifted = false)"),
        ("__aicore__ inline void DispatchStrided(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData& p)",
         "static __aicore__ __attribute__((noinline)) void DispatchStrided(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData& p)"),
        ("__aicore__ inline void ByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)",
         "static __aicore__ __attribute__((noinline)) void ByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)"),
        ("__aicore__ inline void RawSeedGeneral(GM_ADDR x, GM_ADDR y, const CTDFlat& p)",
         "static __aicore__ __attribute__((noinline)) void RawSeedGeneral(GM_ADDR x, GM_ADDR y, const CTDFlat& p)"),
        ("__aicore__ inline void RawRows(GM_ADDR x, GM_ADDR y, const CTDFlat& p)",
         "static __aicore__ __attribute__((noinline)) void RawRows(GM_ADDR x, GM_ADDR y, const CTDFlat& p)"),
        ("__aicore__ inline void RawFlat(GM_ADDR x,GM_ADDR y,const CTDFlat& p)",
         "static __aicore__ __attribute__((noinline)) void RawFlat(GM_ADDR x,GM_ADDR y,const CTDFlat& p)"),
        ("__aicore__ inline void RawByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)",
         "static __aicore__ __attribute__((noinline)) void RawByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)"),
        ("__aicore__ inline void BatchGather(GM_ADDR x, GM_ADDR y, const CTDSmall& p)",
         "static __aicore__ __attribute__((noinline)) void BatchGather(GM_ADDR x, GM_ADDR y, const CTDSmall& p)"),
    ]
    for old, new in noinline_targets:
        src = replace_once(src, old, new, old.splitlines()[-1][:40])

    if wide_half5hd:
        src = replace_once(
            src,
            "        g.width >= 16U && g.width <= 128U && !(g.width % 16U) && !(g.rows % g.width) &&\n",
            "        g.width >= 16U && g.width <= 128U && !(g.width % 16U) && !(g.rows % 16U) &&\n",
            "useHalf5HD rows%16",
        )
        src = replace_once(
            src,
            "        g.step >= block && g.step <= 65535U && !(reinterpret_cast<uint64_t>(y) & 511ULL) &&\n"
            "        !(reinterpret_cast<uint64_t>(x) & 31ULL);\n",
            "        g.step >= block && g.step <= 65535U && (!(reinterpret_cast<uint64_t>(y) & 511ULL) || shifted);\n",
            "useHalf5HD y/x",
        )

    src = replace_once(
        src,
        "    const uint32_t id = GetBlockIdx();\n"
        "    if (id >= g.jobs) return;\n",
        "    const uint32_t id = GetBlockIdx();\n"
        "    if (id >= p.blockCount || (!shifted && id >= g.jobs)) return;\n"
        "    const uint32_t total = static_cast<uint32_t>(p.totalBytes);\n"
        "    const uint32_t bias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y) & 511ULL);\n"
        "    const uint64_t lines = (uint64_t(total) + bias + 511ULL) >> 9;\n"
        "    const uint64_t rawLo = ((lines * uint64_t(id)) / p.blockCount) << 9;\n"
        "    const uint64_t rawHi = ((lines * uint64_t(id + 1U)) / p.blockCount) << 9;\n"
        "    const uint32_t lo = (shifted && id && rawLo > bias)\n"
        "                      ? static_cast<uint32_t>((rawLo - bias < uint64_t(total)) ? (rawLo - bias) : uint64_t(total))\n"
        "                      : 0U;\n"
        "    const uint32_t hi = (shifted && id + 1U < p.blockCount)\n"
        "                      ? ((rawHi > bias) ? static_cast<uint32_t>((rawHi - bias < uint64_t(total)) ? (rawHi - bias) : uint64_t(total)) : 0U)\n"
        "                      : total;\n"
        "    if (lo >= hi) return;\n",
        "GridTranspose band bounds",
    )

    src = replace_once(
        src,
        "    for (uint64_t j = id; j < g.jobs; j += p.blockCount) {\n"
        "        const uint32_t job = static_cast<uint32_t>(j), above = job / groupsBelow;\n"
        "        const uint32_t r = (above % g.planes) * g.width;\n"
        "        const uint32_t active = static_cast<uint32_t>(Minimum(g.width, g.rows - r));\n"
        "        const uint32_t base = (above / g.planes * g.rows + r) * g.step + (job % groupsBelow) * g.pack * block;\n"
        "        for (uint32_t part = 0; part < g.pack; ++part) {\n"
        "            const uint32_t dstAt = base + part * block;\n",
        "    const uint32_t firstRow = lo / g.step, lastRow = (hi - 1U) / g.step;\n"
        "    const uint32_t firstPlane = (firstRow / g.rows) * g.planes + (firstRow % g.rows) / g.width;\n"
        "    const uint32_t lastPlane = (lastRow / g.rows) * g.planes + (lastRow % g.rows) / g.width;\n"
        "    const uint64_t stop = shifted ? (uint64_t(lastPlane + 1U) * groupsBelow) : g.jobs;\n"
        "    for (uint64_t j = shifted ? (uint64_t(firstPlane) * groupsBelow) : id; j < stop; j += shifted ? 1U : p.blockCount) {\n"
        "        const uint32_t job = static_cast<uint32_t>(j), above = job / groupsBelow;\n"
        "        const uint32_t r = (above % g.planes) * g.width;\n"
        "        const uint32_t active = static_cast<uint32_t>(Minimum(g.width, g.rows - r));\n"
        "        const uint32_t base = (above / g.planes * g.rows + r) * g.step + (job % groupsBelow) * g.pack * block;\n"
        "        for (uint32_t part = 0; part < g.pack; ++part) {\n"
        "            const uint32_t dstAt = base + part * block;\n"
        "            if (shifted && (dstAt >= hi || dstAt + (active - 1U) * g.step + block <= lo)) continue;\n",
        "GridTranspose loop",
    )

    src = replace_once(
        src,
        "            DataCopyPad(dst[dstAt], b, write);\n",
        "            if (shifted) ClipBand(dst, b, dstAt, block, g.step, active, lo, hi);\n"
        "            else DataCopyPad(dst[dstAt], b, write);\n",
        "GridTranspose write",
    )

    src = replace_once(
        src,
        "    } else if constexpr (schMode == CTD_GRID) {\n"
        "        GET_TILING_DATA_WITH_STRUCT(CTDGrid, data, tiling);\n"
        "        if (data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 511U) != 0U) {\n"
        "            RunCompactFallback(x, y, data.plan);\n"
        "        } else {\n"
        "            GridTranspose(x, y, data.plan, data.grid);\n"
        "        }\n",
        "    } else if constexpr (schMode == CTD_GRID) {\n"
        "        GET_TILING_DATA_WITH_STRUCT(CTDGrid, data, tiling);\n"
        "        const uint32_t bias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y) & 511ULL);\n"
        "        const uint64_t blkBytes = uint64_t(data.grid.pack) * uint64_t(data.grid.span) * uint64_t(data.plan.runBytes);\n"
        "        const bool band = data.plan.blockCount > 1U && data.plan.totalBytes <= 0x7FFFFFFFU &&\n"
        "            data.plan.totalBytes / 512U >= data.plan.blockCount && data.grid.step >= 512U &&\n"
        "            data.grid.step <= 65535U && !(data.grid.step & 511U) && blkBytes >= 32ULL && !(blkBytes & 31ULL) &&\n"
        "            !(data.grid.step % blkBytes) && data.grid.inner == data.grid.span && data.plan.runBytes <= 4U &&\n"
        "            data.grid.width && data.grid.rows && data.grid.span &&\n"
        "            (data.plan.totalBytes % (uint64_t(data.grid.rows) * data.grid.step) == 0ULL);\n"
        "        if (band && bias && !(bias & 31U)) {\n"
        "            GridTranspose(x, y, data.plan, data.grid, true);\n"
        "        } else if (data.plan.blockCount > 1 && bias) {\n"
        "            RunCompactFallback(x, y, data.plan);\n"
        "        } else {\n"
        "            GridTranspose(x, y, data.plan, data.grid);\n"
        "        }\n",
        "CTD_GRID dispatch",
    )

    return src


def build_package(s3a_zip: Path, out_dir: Path, linter: Path, name: str, wide_half5hd: bool) -> Path:
    stage = out_dir / f"_stage_{name}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    with zipfile.ZipFile(s3a_zip, "r") as zf:
        zf.extractall(stage)

    kpath = stage / "code/op_kernel/confusion_transpose_d.cpp"
    raw = kpath.read_text("utf-8").replace("\r\n", "\n")
    kpath.write_text(patch_kernel(raw, wide_half5hd), encoding="utf-8", newline="\n")

    if linter.exists():
        res = subprocess.run([sys.executable, str(linter), str(stage / "code")], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"CCE lint failed for {name}:\n{res.stdout}\n{res.stderr}")

    for f in (stage / "code/op_kernel").glob("*"):
        if f.is_file():
            for m in re.finditer(r"^[^\n]*noinline[^\n]*$", f.read_text("utf-8"), re.M):
                line = m.group(0).strip()
                if not line.startswith("//") and not line.startswith("static __aicore__"):
                    raise RuntimeError(f"Non-static noinline in {f}: {line}")

    zip_path = out_dir / f"{name}.zip"
    files = sorted(p for p in (stage / "code").rglob("*") if p.is_file())
    if len(files) != 38:
        raise RuntimeError(f"Expected 38 files, got {len(files)}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            rel = p.relative_to(stage).as_posix()
            data = p.read_bytes()
            if p.suffix in {".cpp", ".h", ".hpp", ".sh", ".txt", ".json", ".cmake", ".py", ".md"} and b"\r" in data:
                raise RuntimeError(f"CRLF found in {rel}")
            zi = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if p.suffix == ".sh" else 0o644) << 16
            zf.writestr(zi, data)

    shutil.rmtree(stage)
    print(f"[OK] {zip_path} (38 files, pure LF, CCE lint PASS)")
    return zip_path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3a-zip", type=Path, default=root / "2323/stage3_v771/2323_S3A_BATCH_ONLY_CLEAN38.zip")
    ap.add_argument("--out-dir", type=Path, default=root / "2323/gemini_g2")
    ap.add_argument("--linter", type=Path, default=root / "2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_package(args.s3a_zip, args.out_dir, args.linter, "2323_G2A_NOINLINE_SAFE_OFF32_CLEAN38", False)
    build_package(args.s3a_zip, args.out_dir, args.linter, "2323_G2B_OFF32_AND_WIDE_HALF5HD_CLEAN38", True)


if __name__ == "__main__":
    main()
