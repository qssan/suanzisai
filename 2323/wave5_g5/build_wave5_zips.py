#!/usr/bin/env python3
"""Build 2323 Wave 5 910B3 real-machine test packages directly from 2323/code (G2A 55.14 PB)."""
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
OUT_DIR = Path(__file__).resolve().parent / "zips"


def check_and_zip(src_code_dir: Path, zip_path: Path) -> int:
    files = []
    for dp, _, fns in os.walk(src_code_dir):
        for fn in fns:
            full = Path(dp) / fn
            rel = Path("code") / full.relative_to(src_code_dir)
            files.append((rel.as_posix(), full))
    files.sort()
    assert len(files) == 38, f"{zip_path.name}: expected 38 files, got {len(files)}"
    reg_count = 0
    for rel, full in files:
        assert not rel.endswith((".orig", ".rej", ".swp")), f"Junk file: {rel}"
        data = full.read_bytes()
        assert b"\r" not in data, f"CR found in {rel}"
        if rel.endswith((".h", ".cpp")):
            txt = data.decode("utf-8")
            reg_count += len(re.findall(r"\bREGISTER_TILING_DEFAULT\b", txt))
            for bad in ("sqrtf(", "fabsf(", "Rsqrt(", "Reciprocal("):
                assert bad not in txt, f"Forbidden {bad} in {rel}"
            for m in re.finditer(r"__attribute__\(\(noinline\)\)", txt):
                ls = txt.rfind("\n", 0, m.start()) + 1
                le = txt.find("\n", m.end())
                assert "static" in txt[ls:le], f"Non-static noinline in {rel}"
    assert reg_count == 1, f"REGISTER_TILING_DEFAULT count={reg_count}"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel, full in files:
            zf.write(full, rel)
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None
        assert len(zf.namelist()) == 38
    return zip_path.stat().st_size


def patch_once(path: Path, old: str, new: str, label: str) -> None:
    txt = path.read_text(encoding="utf-8")
    cnt = txt.count(old)
    assert cnt == 1, f"[{label}] expected 1 match in {path.name}, got {cnt}"
    path.write_text(txt.replace(old, new, 1), encoding="utf-8", newline="\n")


def apply_g5a(code_dir: Path) -> None:
    h = code_dir / "op_kernel/confusion_transpose_d.h"
    patch_once(
        h,
        """                PipeBarrier<PIPE_V>();
            }
        }
    }

    template<class T>""",
        """                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void HalfTile(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src, uint32_t h, uint32_t cols)
    {
        const uint32_t reps = h / 16U;
        const uint64_t srcBase = (uint64_t)src.GetPhyAddr();
        const uint64_t dstBase = (uint64_t)dst.GetPhyAddr();
        uint64_t srcList[16], dstList[16];
        TransDataTo5HDParams p;
        p.dstHighHalf = false;
        p.srcHighHalf = false;
        p.repeatTimes = static_cast<uint8_t>(reps);
        p.srcRepStride = reps > 1U ? (rectWidth_ / 2U) : 0U;
        p.dstRepStride = reps > 1U ? 1U : 0U;
        for (uint32_t c = 0U; c < cols; c += 16U) {
            for (uint32_t i = 0U; i < 16U; ++i) {
                srcList[i] = srcBase + i * rectWidth_ + c * 2U;
                dstList[i] = dstBase + (c + i) * rectRows_ * 2U;
            }
            TransDataTo5HD<uint16_t>(dstList, srcList, p);
            PipeBarrier<PIPE_V>();
        }
    }

    template<class T>""",
        "G5A HalfTile def",
    )
    patch_once(
        h,
        """            if constexpr (sizeof(T) == 1) {
                ByteTile(output, input, computeRows, cols);
            } else {""",
        """            if constexpr (sizeof(T) == 1) {
                ByteTile(output, input, computeRows, cols);
            } else if constexpr (sizeof(T) == 2 && kPayloadBytes == 2U) {
                HalfTile(output, input, computeRows, cols);
            } else {""",
        "G5A Band dispatch",
    )
    patch_once(
        h,
        "                if (!IsByteRun(run) && !indexed) { BuildIndex(); indexed = true; }",
        "                if (!IsByteRun(run) && !(kPayloadBytes == 2U && run == 2U) && !indexed) { BuildIndex(); indexed = true; }",
        "G5A skip BuildIndex",
    )


def main() -> None:
    src_code = Path(sys.argv[1]) if len(sys.argv) > 1 else CODE_DIR
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT_DIR
    assert src_code.is_dir(), f"Missing code dir: {src_code}"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        g5a = tmp / "g5a"
        shutil.copytree(src_code, g5a)
        apply_g5a(g5a)
        targets = [("2323_G5A_G2A_HOST_PLUS_HALF5HD_CLEAN38.zip", g5a)]

        # W5_1: Move PipeBarrier<PIPE_V>() outside 16-col loop in HalfGrid & HalfTile
        w1 = tmp / "w5_1"
        shutil.copytree(g5a, w1)
        patch_once(
            w1 / "op_kernel/confusion_transpose_d.cpp",
            "        TransDataTo5HD<uint16_t>(to, from, prm);\n        PipeBarrier<PIPE_V>();\n    }\n}",
            "        TransDataTo5HD<uint16_t>(to, from, prm);\n    }\n    PipeBarrier<PIPE_V>();\n}",
            "W5_1 HalfGrid",
        )
        patch_once(
            w1 / "op_kernel/confusion_transpose_d.h",
            "            TransDataTo5HD<uint16_t>(dstList, srcList, p);\n            PipeBarrier<PIPE_V>();\n        }\n    }",
            "            TransDataTo5HD<uint16_t>(dstList, srcList, p);\n        }\n        PipeBarrier<PIPE_V>();\n    }",
            "W5_1 HalfTile",
        )
        targets.append(("2323_W5_1_HALF5HD_NOPB_CLEAN38.zip", w1))

        # W5_2: Non-power-of-2 span candidates in SelectGridHost
        w2 = tmp / "w5_2"
        shutil.copytree(g5a, w2)
        patch_once(
            w2 / "op_host/confusion_transpose_d_tiling.cpp",
            "    for (uint32_t span = 8; span <= 512; span *= 2) {",
            "    static constexpr uint32_t kSpans[13] = {8, 16, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512};\n    for (uint32_t si = 0; si < 13; ++si) {\n        const uint32_t span = kSpans[si];",
            "W5_2 SelectGridHost spans",
        )
        targets.append(("2323_W5_2_GRID_NONPOW2_STEP_CLEAN38.zip", w2))

        # W5_3: FlatPlan 4D+ single-core cap 128 KiB -> 32 KiB
        w3 = tmp / "w5_3"
        shutil.copytree(g5a, w3)
        patch_once(
            w3 / "op_host/confusion_transpose_d_tiling.cpp",
            "    if (p.axisCount < 2 || p.axisCount > 16 || p.totalBytes < 16 || p.totalBytes > 131072 ||",
            "    if (p.axisCount < 2 || p.axisCount > 16 || p.totalBytes < 16 || p.totalBytes > (p.axisCount >= 4 ? 32768ULL : 131072ULL) ||",
            "W5_3 FlatPlan 4D cap",
        )
        targets.append(("2323_W5_3_FLAT_CAP32K_4D_CLEAN38.zip", w3))

        # W5_4: fp16 HalfGrid 5HD width up to 256 (UB guarded <= 172 KiB)
        w4 = tmp / "w5_4"
        shutil.copytree(g5a, w4)
        patch_once(
            w4 / "op_host/confusion_transpose_d_tiling.cpp",
            "        uint32_t width = std::min<uint32_t>(rows, 128);",
            "        const uint32_t maxW = (run == 2U && p.axisCount <= 3U && span >= 16U && span <= 256U && n1 == 1U) ? 256U : 128U;\n        uint32_t width = std::min<uint32_t>(rows, maxW);",
            "W5_4 SelectGridHost maxW",
        )
        patch_once(
            w4 / "op_kernel/confusion_transpose_d.cpp",
            "        g.width >= 16U && g.width <= 128U && !(g.width % 16U) && !(g.rows % g.width) &&",
            "        g.width >= 16U && g.width <= 256U && !(g.width % 16U) && !(g.rows % g.width) &&",
            "W5_4 GridTranspose maxW",
        )
        targets.append(("2323_W5_4_GRID_5HD_W256_CLEAN38.zip", w4))

        for name, d in targets:
            sz = check_and_zip(d, out_dir / name)
            print(f"OK {name}: {sz} bytes")


if __name__ == "__main__":
    main()
