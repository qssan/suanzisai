#!/usr/bin/env python3
"""
Self-contained generator for Wave 4 (V60) 9 isolated single-variable real-910B3 variants (Problem 2326).
Extracts verified Wave 2 champion 07_V57A_TINY_W512_BRS from ../LayerNormV3_2326_910B_AllInOne_14Variants_Suite.zip
and materializes 9 standalone 38-file operator packages under ./variants/<name>/code/ (pure LF).
Pass --zip to also emit 9 individual standalone .zip archives under ./zips/.
"""
import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ZIP = HERE.parent / "LayerNormV3_2326_910B_AllInOne_14Variants_Suite.zip"
VARIANTS_DIR = HERE / "variants"
ZIPS_DIR = HERE / "zips"
BASE_PREFIX = "variants/07_V57A_TINY_W512_BRS/code/"


def replace_exact(path: Path, old: str, new: str, label: str):
    s = path.read_text(encoding="utf-8")
    cnt = s.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] Expected 1 occurrence in {path}, found {cnt}")
    path.write_text(s.replace(old, new, 1), encoding="utf-8", newline="\n")


def patch_v57g_pre_mte2(cdir: Path):
    tiling = cdir / "op_host/layer_norm_v3_tiling.cpp"
    old_t = """    auto* data = c->GetTilingData<LayerNormV3TilingData>();
    auto* raw = c->GetRawTilingData();
    auto* ws = c->GetWorkspaceSizes(1);
    if (!data || !raw || raw->GetCapacity() < sizeof(p) || !ws) return ge::GRAPH_FAILED;
    *data = p;
    const bool needColdTail = (p.expanded != 0U) || (p.rowBroadcastParams == 1U);
    raw->SetDataSize(needColdTail ? sizeof(LayerNormV3TilingData) : sizeof(LayerNormV3FastTilingData));
    ws[0] = wsSize ? (wsSize + platform.GetLibApiWorkSpaceSize()) : 0;
    c->SetBlockDim(p.cores);
    const bool fastSimple = simpleParams && !p.floatParams && (p.useWorkspace != 2U) && (p.width <= 2048 || p.wideRow);
    const uint64_t tinyBlk = 32ULL / elemSize;
    const uint64_t tinyStride = (p.width + tinyBlk - 1ULL) / tinyBlk * tinyBlk;
    const uint64_t unitRows = p.rowUnit ? static_cast<uint64_t>(p.rowUnit) : 1ULL;
    const uint64_t totalGroups = (p.rows + unitRows - 1ULL) / unitRows;
    const uint64_t maxGroupsPerCore = (totalGroups + p.cores - 1ULL) / p.cores;
    const uint64_t maxRowsPerCore = std::min<uint64_t>(p.rows, maxGroupsPerCore * unitRows);
    const uint64_t tinyElemCap = (type == ge::DT_FLOAT) ? 8192ULL : 6144ULL;
    const bool tinyFast = fastSimple && !p.bf16 && p.useWorkspace == 0U &&
                          p.rows > 0ULL && maxRowsPerCore <= 255ULL &&
                          p.width > 0ULL && p.width <= 512ULL &&
                          (maxRowsPerCore * tinyStride) <= tinyElemCap;
    const bool tinyBf16 = fastSimple && p.bf16 && p.useWorkspace == 0U &&
                          p.rows > 0ULL && maxRowsPerCore <= 64ULL &&
                          p.width > 0ULL && p.width <= 64ULL &&
                          (maxRowsPerCore * tinyStride) <= 2048ULL;"""
    new_t = """    const bool fastSimple = simpleParams && !p.floatParams && (p.useWorkspace != 2U) && (p.width <= 2048 || p.wideRow);
    const uint64_t tinyBlk = 32ULL / elemSize;
    const uint64_t tinyStride = (p.width + tinyBlk - 1ULL) / tinyBlk * tinyBlk;
    const uint64_t unitRows = p.rowUnit ? static_cast<uint64_t>(p.rowUnit) : 1ULL;
    const uint64_t totalGroups = (p.rows + unitRows - 1ULL) / unitRows;
    const uint64_t maxGroupsPerCore = (totalGroups + p.cores - 1ULL) / p.cores;
    const uint64_t maxRowsPerCore = std::min<uint64_t>(p.rows, maxGroupsPerCore * unitRows);
    const uint64_t tinyElemCap = (type == ge::DT_FLOAT) ? 8192ULL : 6144ULL;
    const bool tinyFast = fastSimple && !p.bf16 && p.useWorkspace == 0U &&
                          p.rows > 0ULL && maxRowsPerCore <= 255ULL &&
                          p.width > 0ULL && p.width <= 512ULL &&
                          (maxRowsPerCore * tinyStride) <= tinyElemCap;
    const bool tinyBf16 = fastSimple && p.bf16 && p.useWorkspace == 0U &&
                          p.rows > 0ULL && maxRowsPerCore <= 64ULL &&
                          p.width > 0ULL && p.width <= 64ULL &&
                          (maxRowsPerCore * tinyStride) <= 2048ULL;
    if (p.cores > 1U && (tinyFast || tinyBf16)) {
        const uint64_t bg = totalGroups / p.cores;
        const uint64_t eg = totalGroups % p.cores;
        p.statSlotBytes = static_cast<uint32_t>(bg) | (static_cast<uint32_t>(eg) << 16U);
    }
    auto* data = c->GetTilingData<LayerNormV3TilingData>();
    auto* raw = c->GetRawTilingData();
    auto* ws = c->GetWorkspaceSizes(1);
    if (!data || !raw || raw->GetCapacity() < sizeof(p) || !ws) return ge::GRAPH_FAILED;
    *data = p;
    const bool needColdTail = (p.expanded != 0U) || (p.rowBroadcastParams == 1U);
    raw->SetDataSize(needColdTail ? sizeof(LayerNormV3TilingData) : sizeof(LayerNormV3FastTilingData));
    ws[0] = wsSize ? (wsSize + platform.GetLibApiWorkSpaceSize()) : 0;
    c->SetBlockDim(p.cores);"""
    replace_exact(tiling, old_t, new_t, "v57g_tiling")

    kern = cdir / "op_kernel/layer_norm_v3.h"
    s = kern.read_text(encoding="utf-8")
    old_div = """            const uint64_t groups = (p->rows + unit - 1ULL) / unit;
            const uint64_t base = groups / p->cores;
            const uint64_t extra = groups % p->cores;"""
    new_div = """            const uint64_t base = static_cast<uint64_t>(p->statSlotBytes & 0xFFFFU);
            const uint64_t extra = static_cast<uint64_t>(p->statSlotBytes >> 16U);"""
    assert s.count(old_div) == 2
    kern.write_text(s.replace(old_div, new_div), encoding="utf-8", newline="\n")


def patch_brs_w192(cdir: Path):
    kern = cdir / "op_kernel/layer_norm_v3.h"
    replace_exact(
        kern,
        "const bool useBrs = (width >= 128U && width <= 512U && tail == 0U && width == rowStride);",
        "const bool useBrs = (width >= 192U && width <= 512U && tail == 0U && width == rowStride);",
        "brs_tiny_192",
    )
    replace_exact(
        kern,
        "if (width >= 128U && width <= 512U && tail == 0U && width == rowStride && rows * (width / 8U) <= 1024U) {",
        "if (width >= 192U && width <= 512U && tail == 0U && width == rowStride && rows * (width / 8U) <= 1024U) {",
        "brs_vecrowsum_192",
    )


def patch_a2_a4_dirgroups4(cdir: Path):
    tiling = cdir / "op_host/layer_norm_v3_tiling.cpp"
    replace_exact(
        tiling,
        "} else if (dirGroups512 >= 2 && (dirGroups512 >= cores || !vecParams || (dirGroups512 >= 24 && totalBytes >= 262144ULL) || (totalBytes < 32768ULL && dirGroups512 >= dirGroupsFb))) {",
        "} else if (dirGroups512 >= 2 && (dirGroups512 >= cores || !vecParams || (dirGroups512 >= 24 && totalBytes >= 262144ULL) || ((totalBytes < 32768ULL || (dirGroups512 >= 4 && totalBytes <= 131072ULL)) && dirGroups512 >= dirGroupsFb))) {",
        "a2_a4_dir512",
    )
    replace_exact(
        tiling,
        "} else if (dirGroupsFb >= 2 && (dirGroupsFb >= cores || dirGroupsFb >= 32 || (dirGroupsFb >= 16 && totalBytes <= 262144ULL) || (!p.bf16 && totalBytes <= 32768ULL))) {",
        "} else if (dirGroupsFb >= 2 && (dirGroupsFb >= cores || dirGroupsFb >= 32 || (dirGroupsFb >= 16 && totalBytes <= 262144ULL) || (!p.bf16 && (totalBytes <= 32768ULL || (dirGroupsFb >= 4 && totalBytes <= 131072ULL))))) {",
        "a2_a4_dirFb",
    )


def patch_vecrowsum_w768_aligned(cdir: Path):
    kern = cdir / "op_kernel/layer_norm_v3.h"
    anchor = """        if (full <= 64U) {
            const uint32_t wStride = (full + 7U) / 8U * 8U;"""
    addition = """        if (width > 512U && width < 1024U && tail == 0U && width == rowStride) {
            const uint32_t blkCols = width / 8U;
            const uint32_t remCols = blkCols - 64U;
            const uint32_t maxByRep = 255U / full;
            const uint32_t maxByBuf = 1024U / (blkCols + 1U);
            const uint32_t rawStep = (maxByRep < maxByBuf) ? maxByRep : maxByBuf;
            const uint32_t stepR = (rawStep / 8U) * 8U;
            if (stepR >= 8U) {
                for (uint32_t r0 = 0; r0 < rows; r0 += stepR) {
                    const uint32_t rn = (rows - r0 < stepR) ? (rows - r0) : stepR;
                    const uint32_t tailOff = rn * blkCols;
                    BlockReduceSum(work, src[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(dst[r0], work, 64, static_cast<int32_t>(rn), 1, 1, static_cast<int32_t>(full));
                    WholeReduceSum(work[tailOff], work[64], static_cast<int32_t>(remCols), static_cast<int32_t>(rn), 1, 1, static_cast<int32_t>(full));
                    PipeBarrier<PIPE_V>();
                    Add(dst[r0], dst[r0], work[tailOff], rn);
                    if (r0 + stepR < rows) PipeBarrier<PIPE_V>();
                }
                return;
            }
        }
"""
    replace_exact(kern, anchor, addition + anchor, "w768_aligned")


def patch_bf16_multicore_2kb(cdir: Path):
    tiling = cdir / "op_host/layer_norm_v3_tiling.cpp"
    replace_exact(
        tiling,
        "} else if (p.rows <= 1 || totalBytes < 8192ULL) {",
        "} else if (p.rows <= 1 || totalBytes < (p.bf16 ? 2048ULL : 8192ULL)) {",
        "bf16_mc_2kb",
    )


def patch_tiny_floor(cdir: Path):
    kern = cdir / "op_kernel/layer_norm_v3.h"
    old_setup = """        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oWVec = off; if constexpr (sizeof(T) == 4) { if (!pow2W) off += bStat32; }
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oY32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oOut = (sizeof(T) == 2) ? oX32 : off;
        if constexpr (sizeof(T) == 4) off += bData;
        const uint32_t oG = off; off += bParam;
        const uint32_t oB = off; off += bParam;
        const uint32_t oG32 = off; if constexpr (sizeof(T) == 2) { if (!gScalar) off += bParam32; }
        const uint32_t oB32 = off; if constexpr (sizeof(T) == 2) { if (!bScalar) off += bParam32; }
        const uint32_t oM16 = off; if constexpr (sizeof(T) == 2) off += bStat16;
        const uint32_t oR16 = off; if constexpr (sizeof(T) == 2) off += bStat16;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto input = slab[oIn].template ReinterpretCast<T>();
        auto output = slab[oOut].template ReinterpretCast<T>();
        auto scales = slab[oG].template ReinterpretCast<T>();
        auto biases = slab[oB].template ReinterpretCast<T>();

        LocalTensor<float> x32, y32, g32, b32, widthVec;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
            g32 = scales.template ReinterpretCast<float>();
            b32 = biases.template ReinterpretCast<float>();
        } else {
            x32 = slab[oX32].template ReinterpretCast<float>();
            y32 = slab[oY32].template ReinterpretCast<float>();
            if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();
            means16 = slab[oM16].template ReinterpretCast<T>();
            invs16 = slab[oR16].template ReinterpretCast<T>();
        }

        if (gAl) DataCopy(scales, gamma, width);
        else Load1D(scales, gamma, gScalar ? 1U : width);
        if (bAl) DataCopy(biases, beta, width);
        else Load1D(biases, beta, bScalar ? 1U : width);
        if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        Duplicate(ones, p->sqrtWidth, rows);
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) Duplicate(widthVec, p->widthAsFloat, rows);
        }
        Sync<HardEvent::MTE2_V>();
        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar || bScalar) {
            Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = Number<T>::Read(scales.GetValue(0));
            if (bScalar) b0 = Number<T>::Read(biases.GetValue(0));
        }"""
    new_setup = """        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oWVec = off; if constexpr (sizeof(T) == 4) { if (!pow2W) off += bStat32; }
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oY32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oOut = (sizeof(T) == 2) ? oX32 : off;
        if constexpr (sizeof(T) == 4) off += bData;
        const uint32_t oG = off; if (!gScalar) off += bParam;
        const uint32_t oB = off; if (!bScalar) off += bParam;
        const uint32_t oG32 = off; if constexpr (sizeof(T) == 2) { if (!gScalar) off += bParam32; }
        const uint32_t oB32 = off; if constexpr (sizeof(T) == 2) { if (!bScalar) off += bParam32; }
        const uint32_t oM16 = off; if constexpr (sizeof(T) == 2) off += bStat16;
        const uint32_t oR16 = off; if constexpr (sizeof(T) == 2) off += bStat16;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto input = slab[oIn].template ReinterpretCast<T>();
        LocalTensor<T> scales, biases;
        if (!gScalar) {
            scales = slab[oG].template ReinterpretCast<T>();
            if (gAl) DataCopy(scales, gamma, width);
            else Load1D(scales, gamma, width);
        }
        if (!bScalar) {
            biases = slab[oB].template ReinterpretCast<T>();
            if (bAl) DataCopy(biases, beta, width);
            else Load1D(biases, beta, width);
        }
        if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto output = slab[oOut].template ReinterpretCast<T>();

        LocalTensor<float> x32, y32, g32, b32, widthVec;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
            if (!gScalar) g32 = scales.template ReinterpretCast<float>();
            if (!bScalar) b32 = biases.template ReinterpretCast<float>();
        } else {
            x32 = slab[oX32].template ReinterpretCast<float>();
            y32 = slab[oY32].template ReinterpretCast<float>();
            if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();
            means16 = slab[oM16].template ReinterpretCast<T>();
            invs16 = slab[oR16].template ReinterpretCast<T>();
        }

        Duplicate(ones, p->sqrtWidth, rows);
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) Duplicate(widthVec, p->widthAsFloat, rows);
        }
        const float g0 = gScalar ? Number<T>::Read(gamma.GetValue(0)) : 1.0f;
        const float b0 = bScalar ? Number<T>::Read(beta.GetValue(0)) : 0.0f;
        Sync<HardEvent::MTE2_V>();"""
    replace_exact(kern, old_setup, new_setup, "tiny_floor_setup")

    old_g0 = """        if (gScalar) {
            Muls(x32, x32, g0, elems);
        } else if (width <= 64U) {
            Mul(x32, x32, g32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(x32[c * 64U], x32[c * 64U], g32[c * 64U], 64, rCnt, repParam);
            if (tail) Mul(x32[full * 64U], x32[full * 64U], g32[full * 64U], tail, rCnt, repParam);
        }
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->wEps, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
        }
        Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});"""
    new_g0 = """        if (!gScalar) {
            if (width <= 64U) {
                Mul(x32, x32, g32, width, rCnt, repParam);
            } else {
                for (uint32_t c = 0; c < full; ++c) Mul(x32[c * 64U], x32[c * 64U], g32[c * 64U], 64, rCnt, repParam);
                if (tail) Mul(x32[full * 64U], x32[full * 64U], g32[full * 64U], tail, rCnt, repParam);
            }
        }
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->wEps, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
        }
        if (gScalar) {
            Muls(sumWork, rstd32, g0, rows);
            PipeBarrier<PIPE_V>();
            Brcb(brc, sumWork, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        } else {
            Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        }"""
    replace_exact(kern, old_g0, new_g0, "tiny_floor_g0")


def patch_tiny_early_mte3_standalone(cdir: Path):
    kern = cdir / "op_kernel/layer_norm_v3.h"
    replace_exact(
        kern,
        """        PipeBarrier<PIPE_V>();
        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});""",
        """        PipeBarrier<PIPE_V>();
        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        if (wantM) {
            Sync<HardEvent::V_MTE3>();
            if constexpr (sizeof(T) == 4) Write1D(mean[rowStart], mean32.template ReinterpretCast<T>(), rows);
            else Write1D(mean[rowStart], means16, rows);
        }""",
        "standalone_early_mte3_mean",
    )
    replace_exact(
        kern,
        """        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
        }
        Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});""",
        """        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
        }
        if (wantR) {
            Sync<HardEvent::V_MTE3>();
            if constexpr (sizeof(T) == 4) Write1D(rstd[rowStart], rstd32.template ReinterpretCast<T>(), rows);
            else Write1D(rstd[rowStart], invs16, rows);
        }
        Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});""",
        "standalone_early_mte3_rstd",
    )
    replace_exact(
        kern,
        """        Sync<HardEvent::V_MTE3>();
        if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);
        if (wantM) {
            if constexpr (sizeof(T) == 4) Write1D(mean[rowStart], mean32.template ReinterpretCast<T>(), rows);
            else Write1D(mean[rowStart], means16, rows);
        }
        if (wantR) {
            if constexpr (sizeof(T) == 4) Write1D(rstd[rowStart], rstd32.template ReinterpretCast<T>(), rows);
            else Write1D(rstd[rowStart], invs16, rows);
        }""",
        """        Sync<HardEvent::V_MTE3>();
        if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);""",
        "standalone_early_mte3_tail",
    )


def patch_widetiled_bf16_vec(cdir: Path):
    kern = cdir / "op_kernel/layer_norm_v3.h"
    replace_exact(
        kern,
        """            float avg = 0.0f;
            float var = 0.0f;
            if (plan->bf16) {""",
        """            float avg = 0.0f;
            float var = 0.0f;
            if (false && plan->bf16) {""",
        "wt_bf16_vec",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-zip", type=Path, default=DEFAULT_ZIP)
    ap.add_argument("--zip", action="store_true", help="Also emit 9 individual standalone zip packages under ./zips/")
    args = ap.parse_args()

    if not args.base_zip.exists():
        raise SystemExit(f"Base archive not found: {args.base_zip}")

    if VARIANTS_DIR.exists():
        shutil.rmtree(VARIANTS_DIR)
    VARIANTS_DIR.mkdir(parents=True)

    base_tmp = VARIANTS_DIR / "_base_tmp"
    with zipfile.ZipFile(args.base_zip) as zf:
        for name in zf.namelist():
            if name.startswith(BASE_PREFIX) and not name.endswith("/"):
                rel = name[len(BASE_PREFIX):]
                dst = base_tmp / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(name))
        if not (HERE / "bench_2326_910b.cpp").exists() and "bench_2326_910b.cpp" in zf.namelist():
            (HERE / "bench_2326_910b.cpp").write_bytes(zf.read("bench_2326_910b.cpp"))

    specs = [
        ("01_V57A_BASE",              []),
        ("02_V58A_V57G_ONLY",         [patch_v57g_pre_mte2]),
        ("03_V58B_BRS192_ONLY",       [patch_brs_w192]),
        ("04_V58C_DIRGROUPS4_ONLY",   [patch_a2_a4_dirgroups4]),
        ("05_V60B_W768_ALIGN_ONLY",   [patch_vecrowsum_w768_aligned]),
        ("06_V60C_BF16_MC2K_ONLY",    [patch_bf16_multicore_2kb]),
        ("07_V60D_TINY_FLOOR_ONLY",   [patch_tiny_floor]),
        ("08_V60E_EARLY_MTE3_ONLY",   [patch_tiny_early_mte3_standalone]),
        ("09_V60G_WT_BF16_VEC_PROBE", [patch_widetiled_bf16_vec]),
    ]

    if args.zip:
        if ZIPS_DIR.exists():
            shutil.rmtree(ZIPS_DIR)
        ZIPS_DIR.mkdir(parents=True)

    for name, fns in specs:
        cdir = VARIANTS_DIR / name / "code"
        shutil.copytree(base_tmp, cdir)
        for fn in fns:
            fn(cdir)
        h_sha = hashlib.sha256((cdir / "op_kernel/layer_norm_v3.h").read_bytes()).hexdigest()[:12]
        t_sha = hashlib.sha256((cdir / "op_host/layer_norm_v3_tiling.cpp").read_bytes()).hexdigest()[:12]
        print(f"[OK] {name:26s} | h={h_sha} tiling={t_sha}")
        if args.zip:
            zout = ZIPS_DIR / f"LayerNormV3_2326_{name}.zip"
            with zipfile.ZipFile(zout, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(cdir.rglob("*")):
                    if p.is_file():
                        zf.write(p, f"code/{p.relative_to(cdir).as_posix()}")

    shutil.rmtree(base_tmp)
    print(f"Done. Generated {len(specs)} isolated variants in {VARIANTS_DIR}")


if __name__ == "__main__":
    main()
