#!/usr/bin/env python3
"""
基于 2327/历史压缩包/MultilabelMarginLoss_2327_v49.5_SORT_LOW_submit.zip
一键在 910B3 生成 Wave 5 全部 19 份已通过本地双门禁 + 4x ASan 验证的待实测提交包。
"""
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
BASE_ZIP = REPO_ROOT / "2327/历史压缩包/MultilabelMarginLoss_2327_v49.5_SORT_LOW_submit.zip"
PATCH_DIR = SCRIPT_DIR / "patches"
OUT_DIR = SCRIPT_DIR / "zips"


def replace_exact(text: str, old: str, new: str, label: str) -> str:
    c = text.count(old)
    if c != 1:
        raise RuntimeError(f"[{label}] expected 1 match, got {c}")
    return text.replace(old, new, 1)


def add_smalltiny_overlap(h: str) -> str:
    h = replace_exact(
        h,
        '        Adds(shifted, x32, 1.0f, totalStride);\n'
        '        Wait<HardEvent::MTE2_S>();\n'
        '        Wait<HardEvent::V_S>();',
        '        Adds(shifted, x32, 1.0f, totalStride);\n'
        '        if (classes == cStride) {\n'
        '            PipeBarrier<PIPE_V>();\n'
        '            if (chunks64 == 1U) {\n'
        '                WholeReduceSum(finSumVec, shifted, static_cast<int32_t>(cStride), static_cast<int32_t>(rows),\n'
        '                               1, 1, static_cast<int32_t>(cStride >> 3));\n'
        '            } else {\n'
        '                WholeReduceSum(finSumVec, shifted, 64, static_cast<int32_t>(rows * chunks64), 1, 1, 8);\n'
        '            }\n'
        '        }\n'
        '        Wait<HardEvent::MTE2_S>();\n'
        '        Wait<HardEvent::V_S>();',
        "smalltiny_overlap_finsum"
    )
    h = replace_exact(
        h,
        '            Wait<HardEvent::S_V>();\n'
        '            // Overlap masked non-target finiteness sum with target loop; read at single end V_S!\n'
        '            Mul(work, shifted, mask, totalStride);\n'
        '            PipeBarrier<PIPE_V>();\n'
        '            if (chunks64 == 1U) {\n'
        '                WholeReduceSum(finSumVec, work, static_cast<int32_t>(cStride), static_cast<int32_t>(rows),\n'
        '                               1, 1, static_cast<int32_t>(cStride >> 3));\n'
        '            } else {\n'
        '                WholeReduceSum(finSumVec, work, 64, static_cast<int32_t>(rows * chunks64), 1, 1, 8);\n'
        '            }\n'
        '            PipeBarrier<PIPE_V>();',
        '            Wait<HardEvent::S_V>();\n'
        '            if (classes < cStride) {\n'
        '                Mul(work, shifted, mask, totalStride);\n'
        '                PipeBarrier<PIPE_V>();\n'
        '                if (chunks64 == 1U) {\n'
        '                    WholeReduceSum(finSumVec, work, static_cast<int32_t>(cStride), static_cast<int32_t>(rows),\n'
        '                                   1, 1, static_cast<int32_t>(cStride >> 3));\n'
        '                } else {\n'
        '                    WholeReduceSum(finSumVec, work, 64, static_cast<int32_t>(rows * chunks64), 1, 1, 8);\n'
        '                }\n'
        '                PipeBarrier<PIPE_V>();\n'
        '            }',
        "smalltiny_skip_dup_finsum"
    )
    h = replace_exact(
        h,
        '        Wait<HardEvent::MTE3_S>();\n'
        '        Wait<HardEvent::S_MTE3>();\n'
        '        const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};',
        '        Wait<HardEvent::S_MTE3>();\n'
        '        const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};',
        "smalltiny_drop_mte3_s"
    )
    return h


def add_smalltiny_wbrcb(h: str) -> str:
    h = replace_exact(
        h,
        '        if (rows > 1U && cStride <= 64U) pipe->InitBuffer(brcBuf, (rowsPad * 16U + 64U * rowsPad * 2U) * 4U);',
        '        if (rows > 1U) pipe->InitBuffer(brcBuf, (rowsPad * 16U + 64U * rowsPad * 2U) * 4U);',
        "smalltiny_brcbuf"
    )
    h = replace_exact(
        h,
        '            if (rows == 1U || cStride > 64U || maxNumT > 64U) {',
        '            if (rows == 1U || maxNumT > 64U) {',
        "smalltiny_brcb_cond"
    )
    h = replace_exact(
        h,
        '                for (uint32_t t = 0; t < maxNumT; ++t) {\n'
        '                    const uint32_t slot = t * rowsPad;\n'
        '                    Brcb(brcS, srcSAll[slot], bRep, BrcbRepeatParams{1, 8});\n'
        '                    if (!allW1[t]) Brcb(brcW, srcWAll[slot], bRep, BrcbRepeatParams{1, 8});\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    Add(work, shifted, brcS, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    Maxs(work, work, 0.0f, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    if (!allW1[t]) {\n'
        '                        Mul(work, work, brcW, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                        PipeBarrier<PIPE_V>();\n'
        '                    }\n'
        '                    Add(acc, acc, work, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                }',
        '                for (uint32_t t = 0; t < maxNumT; ++t) {\n'
        '                    const uint32_t slot = t * rowsPad;\n'
        '                    Brcb(brcS, srcSAll[slot], bRep, BrcbRepeatParams{1, 8});\n'
        '                    if (!allW1[t]) Brcb(brcW, srcWAll[slot], bRep, BrcbRepeatParams{1, 8});\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    if (chunks64 == 1U) {\n'
        '                        Add(work, shifted, brcS, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                    } else {\n'
        '                        for (uint32_t c64 = 0; c64 < chunks64; ++c64) {\n'
        '                            const uint32_t colOff = c64 << 6;\n'
        '                            Add(work[colOff], shifted[colOff], brcS, 64, static_cast<uint8_t>(rows), brcAddP);\n'
        '                        }\n'
        '                    }\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    Maxs(work, work, 0.0f, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    if (!allW1[t]) {\n'
        '                        if (chunks64 == 1U) {\n'
        '                            Mul(work, work, brcW, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                        } else {\n'
        '                            for (uint32_t c64 = 0; c64 < chunks64; ++c64) {\n'
        '                                const uint32_t colOff = c64 << 6;\n'
        '                                Mul(work[colOff], work[colOff], brcW, 64, static_cast<uint8_t>(rows), brcAddP);\n'
        '                            }\n'
        '                        }\n'
        '                        PipeBarrier<PIPE_V>();\n'
        '                    }\n'
        '                    Add(acc, acc, work, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                }',
        "smalltiny_brcb_loop"
    )
    return h


def add_batch_thresh(h: str, a: int, b: int, c: int, d: int, tag: str) -> str:
    h = replace_exact(
        h,
        '        const uint32_t sortThreshPre = (vecMask && classes == cPad64Pre) ? (useBrcb ? 24U : 12U) : (useBrcb ? 48U : 28U);',
        f'        const uint32_t sortThreshPre = (classes >= 64U)\n'
        f'            ? ((vecMask && classes == cPad64Pre) ? (useBrcb ? {a}U : {b}U) : (useBrcb ? {c}U : {d}U))\n'
        f'            : ((vecMask && classes == cPad64Pre) ? (useBrcb ? 24U : 12U) : (useBrcb ? 48U : 28U));',
        f"{tag}_pre"
    )
    h = replace_exact(
        h,
        '        const uint32_t sortThresh = (vecMask && classes == cPad64) ? (useBrcb ? 24U : 12U) : (useBrcb ? 48U : 28U);',
        f'        const uint32_t sortThresh = (classes >= 64U)\n'
        f'            ? ((vecMask && classes == cPad64) ? (useBrcb ? {a}U : {b}U) : (useBrcb ? {c}U : {d}U))\n'
        f'            : ((vecMask && classes == cPad64) ? (useBrcb ? 24U : 12U) : (useBrcb ? 48U : 28U));',
        f"{tag}_main"
    )
    return h


def add_rowfast_uncap(h: str, s1: int, sn: int, tag: str) -> str:
    return replace_exact(
        h,
        '        const uint32_t sortThresh = (subWorkers == 1U && size >= 1024U) ? 10U : (16U * subWorkers);',
        f'        const uint32_t sortThresh = (size >= 512U) ? ((subWorkers == 1U) ? {s1}U : {sn}U) : (24U * subWorkers);',
        tag
    )


def add_multitile_gate(h: str, g_multi: int, g_single: int, tag: str) -> str:
    return replace_exact(
        h,
        '            const uint32_t gateRaw = (subWorkers > 1U) ? (96U * subWorkers) : 128U;',
        f'            const uint32_t gateRaw = (subWorkers > 1U) ? {g_multi}U : {g_single}U;',
        tag
    )


def add_evalsort_blockred(h: str) -> str:
    return replace_exact(
        h,
        '        Mul(s1, keyVec, s0, sizePad64);\n'
        '        if (B > 1U) {\n'
        '            WholeReduceSum(swork, s0, 64, static_cast<int32_t>(B), 1, 1, 8);\n'
        '        }\n'
        '        EnsureScanOffsets(B);\n'
        '        PipeBarrier<PIPE_V>();\n'
        '        if (B > 1U) {\n'
        '            WholeReduceSum(swork[64U], s1, 64, static_cast<int32_t>(B), 1, 1, 8);\n'
        '        }\n'
        '        PrefixSum64Dual(prefNT, prefSumA, s0, s1, B);',
        '        Mul(s1, keyVec, s0, sizePad64);\n'
        '        if (B > 1U) {\n'
        '            BlockReduceSum<float>(swork[128U], s0, static_cast<int32_t>(B), 64, 1, 1, 8);\n'
        '        }\n'
        '        EnsureScanOffsets(B);\n'
        '        PipeBarrier<PIPE_V>();\n'
        '        if (B > 1U) {\n'
        '            BlockReduceSum<float>(swork[640U], s1, static_cast<int32_t>(B), 64, 1, 1, 8);\n'
        '            WholeReduceSum(swork, swork[128U], 8, static_cast<int32_t>(B), 1, 1, 1);\n'
        '            PipeBarrier<PIPE_V>();\n'
        '            WholeReduceSum(swork[64U], swork[640U], 8, static_cast<int32_t>(B), 1, 1, 1);\n'
        '        }\n'
        '        PrefixSum64Dual(prefNT, prefSumA, s0, s1, B);',
        "evalsort_blockred"
    )


def add_host_small_mc(t: str) -> str:
    return replace_exact(
        t,
        '    if (un > 0 && uc > 0 && (un * uc > 2048ULL || (un >= 2ULL && uc >= 256ULL) || (un >= 4ULL && uc >= 32ULL && un * uc >= 1024ULL) || (mode == 0 && uc < 32ULL && un >= 2ULL * yRowUnit && un * uc >= 512ULL))) {',
        '    if (un > 0 && uc > 0 && (un * uc > 2048ULL || (un >= 2ULL && uc >= 64ULL && un * uc >= 256ULL) || (un >= 4ULL && uc >= 32ULL && un * uc >= 512ULL) || (mode == 0 && uc < 32ULL && un >= 2ULL * yRowUnit && un * uc >= 512ULL))) {',
        "host_small_mc"
    )


def disable_intrarow_c4096(t: str) -> str:
    return replace_exact(
        t,
        '            if (un < cores && uc >= 512ULL && effRowUnit == 1ULL) {',
        '            if (un < cores && uc > 4096ULL && effRowUnit == 1ULL) {',
        "no_intrarow_c4096"
    )


def disable_intrarow_all(t: str) -> str:
    return replace_exact(
        t,
        '            if (un < cores && uc >= 512ULL && effRowUnit == 1ULL) {',
        '            if (un < cores && uc > 16384ULL && effRowUnit == 1ULL) {',
        "no_intrarow_all"
    )


def add_smalltiny_2x_unroll(h: str) -> str:
    h = add_smalltiny_overlap(h)
    h = replace_exact(
        h,
        '        pipe->InitBuffer(workBuf, (totalStridePad * 4U + rowSumElems * 2U) * 4U);\n'
        '        if (rows > 1U && cStride <= 64U) pipe->InitBuffer(brcBuf, (rowsPad * 16U + 64U * rowsPad * 2U) * 4U);',
        '        pipe->InitBuffer(workBuf, (totalStridePad * 5U + rowSumElems * 2U) * 4U);\n'
        '        if (rows > 1U) pipe->InitBuffer(brcBuf, (rowsPad * 32U + 64U * rowsPad * 2U) * 4U);',
        "st2x_bufs"
    )
    h = replace_exact(
        h,
        '        auto work = shifted[totalStridePad * 3U];\n'
        '        auto rowSumVec = shifted[totalStridePad * 4U];\n'
        '        auto finSumVec = shifted[totalStridePad * 4U + rowSumElems];',
        '        auto work = shifted[totalStridePad * 3U];\n'
        '        auto work1 = shifted[totalStridePad * 4U];\n'
        '        auto rowSumVec = shifted[totalStridePad * 5U];\n'
        '        auto finSumVec = shifted[totalStridePad * 5U + rowSumElems];',
        "st2x_ptrs"
    )
    h = replace_exact(
        h,
        '            if (rows == 1U || cStride > 64U || maxNumT > 64U) {',
        '            if (rows == 1U || maxNumT > 64U) {',
        "st2x_cond"
    )
    h = replace_exact(
        h,
        '                auto brcS = brcBuf.Get<float>();\n'
        '                auto brcW = brcS[rowsPad * 8U];\n'
        '                auto srcSAll = brcS[rowsPad * 16U];\n'
        '                auto srcWAll = srcSAll[64U * rowsPad];',
        '                auto brcS = brcBuf.Get<float>();\n'
        '                auto brcS1 = brcS[rowsPad * 8U];\n'
        '                auto brcW = brcS[rowsPad * 16U];\n'
        '                auto brcW1 = brcS[rowsPad * 24U];\n'
        '                auto srcSAll = brcS[rowsPad * 32U];\n'
        '                auto srcWAll = srcSAll[64U * rowsPad];',
        "st2x_brc_ptrs"
    )
    h = replace_exact(
        h,
        '                for (uint32_t t = 0; t < maxNumT; ++t) {\n'
        '                    const uint32_t slot = t * rowsPad;\n'
        '                    Brcb(brcS, srcSAll[slot], bRep, BrcbRepeatParams{1, 8});\n'
        '                    if (!allW1[t]) Brcb(brcW, srcWAll[slot], bRep, BrcbRepeatParams{1, 8});\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    Add(work, shifted, brcS, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    Maxs(work, work, 0.0f, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    if (!allW1[t]) {\n'
        '                        Mul(work, work, brcW, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                        PipeBarrier<PIPE_V>();\n'
        '                    }\n'
        '                    Add(acc, acc, work, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                }',
        '                uint32_t t = 0U;\n'
        '                for (; t + 1U < maxNumT; t += 2U) {\n'
        '                    const uint32_t slot0 = t * rowsPad;\n'
        '                    const uint32_t slot1 = (t + 1U) * rowsPad;\n'
        '                    Brcb(brcS, srcSAll[slot0], bRep, BrcbRepeatParams{1, 8});\n'
        '                    Brcb(brcS1, srcSAll[slot1], bRep, BrcbRepeatParams{1, 8});\n'
        '                    if (!allW1[t]) Brcb(brcW, srcWAll[slot0], bRep, BrcbRepeatParams{1, 8});\n'
        '                    if (!allW1[t + 1U]) Brcb(brcW1, srcWAll[slot1], bRep, BrcbRepeatParams{1, 8});\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    if (chunks64 == 1U) {\n'
        '                        Add(work, shifted, brcS, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                        Add(work1, shifted, brcS1, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                    } else {\n'
        '                        for (uint32_t c64 = 0; c64 < chunks64; ++c64) {\n'
        '                            const uint32_t colOff = c64 << 6;\n'
        '                            Add(work[colOff], shifted[colOff], brcS, 64, static_cast<uint8_t>(rows), brcAddP);\n'
        '                            Add(work1[colOff], shifted[colOff], brcS1, 64, static_cast<uint8_t>(rows), brcAddP);\n'
        '                        }\n'
        '                    }\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    Maxs(work, work, 0.0f, totalStride);\n'
        '                    Maxs(work1, work1, 0.0f, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    if (!allW1[t] || !allW1[t + 1U]) {\n'
        '                        if (chunks64 == 1U) {\n'
        '                            if (!allW1[t]) Mul(work, work, brcW, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                            if (!allW1[t + 1U]) Mul(work1, work1, brcW1, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                        } else {\n'
        '                            for (uint32_t c64 = 0; c64 < chunks64; ++c64) {\n'
        '                                const uint32_t colOff = c64 << 6;\n'
        '                                if (!allW1[t]) Mul(work[colOff], work[colOff], brcW, 64, static_cast<uint8_t>(rows), brcAddP);\n'
        '                                if (!allW1[t + 1U]) Mul(work1[colOff], work1[colOff], brcW1, 64, static_cast<uint8_t>(rows), brcAddP);\n'
        '                            }\n'
        '                        }\n'
        '                        PipeBarrier<PIPE_V>();\n'
        '                    }\n'
        '                    Add(work, work, work1, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    Add(acc, acc, work, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                }\n'
        '                if (t < maxNumT) {\n'
        '                    const uint32_t slot = t * rowsPad;\n'
        '                    Brcb(brcS, srcSAll[slot], bRep, BrcbRepeatParams{1, 8});\n'
        '                    if (!allW1[t]) Brcb(brcW, srcWAll[slot], bRep, BrcbRepeatParams{1, 8});\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    if (chunks64 == 1U) {\n'
        '                        Add(work, shifted, brcS, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                    } else {\n'
        '                        for (uint32_t c64 = 0; c64 < chunks64; ++c64) {\n'
        '                            const uint32_t colOff = c64 << 6;\n'
        '                            Add(work[colOff], shifted[colOff], brcS, 64, static_cast<uint8_t>(rows), brcAddP);\n'
        '                        }\n'
        '                    }\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    Maxs(work, work, 0.0f, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                    if (!allW1[t]) {\n'
        '                        if (chunks64 == 1U) {\n'
        '                            Mul(work, work, brcW, cStride, static_cast<uint8_t>(rows), brcAddP);\n'
        '                        } else {\n'
        '                            for (uint32_t c64 = 0; c64 < chunks64; ++c64) {\n'
        '                                const uint32_t colOff = c64 << 6;\n'
        '                                Mul(work[colOff], work[colOff], brcW, 64, static_cast<uint8_t>(rows), brcAddP);\n'
        '                            }\n'
        '                        }\n'
        '                        PipeBarrier<PIPE_V>();\n'
        '                    }\n'
        '                    Add(acc, acc, work, totalStride);\n'
        '                    PipeBarrier<PIPE_V>();\n'
        '                }',
        "st2x_loop"
    )
    return h


def remove_fallback_tpipe(h: str, cpp: str):
    h = replace_exact(
        h,
        'union FloatWord { float f; uint32_t u; };\n',
        'union FloatWord { float f; uint32_t u; };\n'
        'template<bool ExtPipe>\n'
        'struct PipeHolder {\n'
        '    __aicore__ inline TPipe* Get(TPipe* pipeIn) { return pipeIn; }\n'
        '};\n'
        'template<>\n'
        'struct PipeHolder<false> {\n'
        '    TPipe fallbackPipe;\n'
        '    __aicore__ inline TPipe* Get(TPipe* pipeIn) { return pipeIn ? pipeIn : &fallbackPipe; }\n'
        '};\n',
        "add_pipe_holder"
    )
    h = replace_exact(
        h,
        '    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp, GM_ADDR wp,\n'
        '                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn = nullptr) {\n'
        '        TPipe fallbackPipe;\n'
        '        pipe = pipeIn ? pipeIn : &fallbackPipe;',
        '    template<bool ExtPipe = false>\n'
        '    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp, GM_ADDR wp,\n'
        '                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn = nullptr) {\n'
        '        PipeHolder<ExtPipe> pipeHolder;\n'
        '        pipe = pipeHolder.Get(pipeIn);',
        "mml_run_ext_pipe"
    )
    h = replace_exact(
        h,
        '    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,\n'
        '                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn = nullptr) {\n'
        '        TPipe fallbackPipe;\n'
        '        pipe = pipeIn ? pipeIn : &fallbackPipe;',
        '    template<bool ExtPipe = false>\n'
        '    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,\n'
        '                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn = nullptr) {\n'
        '        PipeHolder<ExtPipe> pipeHolder;\n'
        '        pipe = pipeHolder.Get(pipeIn);',
        "st_run_ext_pipe"
    )
    cpp = cpp.replace("op.Run(", "op.Run<true>(")
    return h, cpp


def collapse_smalltiny_initbuf(h: str) -> str:
    h = add_smalltiny_overlap(h)
    h = replace_exact(
        h,
        '        if (classes < 16U) {\n'
        '            pipe->InitBuffer(countsBuf, (totalElems * 4U + 31U) / 32U * 32U);\n'
        '            pipe->InitBuffer(xBuf, (totalElems * sizeof(T) + 31U) / 32U * 32U);\n'
        '            pipe->InitBuffer(labelsBuf, (totalLabels * 4U + 31U) / 32U * 32U);\n'
        '            pipe->InitBuffer(outBuf, (yCount * sizeof(T) + 31U) / 32U * 32U);\n'
        '\n'
        '            auto vals = xBuf.Get<T>();\n'
        '            auto ids = labelsBuf.Get<int32_t>();\n'
        '            auto cnt = countsBuf.Get<int32_t>();\n'
        '            auto out32 = outBuf.Get<float>();\n'
        '            auto out16 = outBuf.Get<uint16_t>();',
        '        if (classes < 16U) {\n'
        '            const uint32_t cntBytes = (totalElems * 4U + 31U) & ~31U;\n'
        '            const uint32_t xBytes = (totalElems * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;\n'
        '            const uint32_t lBytes = (totalLabels * 4U + 31U) & ~31U;\n'
        '            const uint32_t oBytes = (yCount * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;\n'
        '            pipe->InitBuffer(workBuf, cntBytes + xBytes + lBytes + oBytes);\n'
        '            auto rawU8 = workBuf.Get<uint8_t>();\n'
        '            auto cnt = rawU8.template ReinterpretCast<int32_t>();\n'
        '            auto vals = rawU8[cntBytes].template ReinterpretCast<T>();\n'
        '            auto ids = rawU8[cntBytes + xBytes].template ReinterpretCast<int32_t>();\n'
        '            auto out32 = rawU8[cntBytes + xBytes + lBytes].template ReinterpretCast<float>();\n'
        '            auto out16 = rawU8[cntBytes + xBytes + lBytes].template ReinterpretCast<uint16_t>();',
        "st_branchA_single_initbuf"
    )
    h = replace_exact(
        h,
        '        pipe->InitBuffer(countsBuf, (totalElems * 4U + 31U) / 32U * 32U);\n'
        '        pipe->InitBuffer(xBuf, (totalStride * sizeof(T) + 31U) / 32U * 32U);\n'
        '        if constexpr (sizeof(T) == 2) pipe->InitBuffer(x32Buf, totalStridePad * 4U);\n'
        '        pipe->InitBuffer(labelsBuf, (totalLabels * 4U + 31U) / 32U * 32U);\n'
        '        pipe->InitBuffer(workBuf, (totalStridePad * 4U + rowSumElems * 2U) * 4U);\n'
        '        if (rows > 1U && cStride <= 64U) pipe->InitBuffer(brcBuf, (rowsPad * 16U + 64U * rowsPad * 2U) * 4U);\n'
        '        pipe->InitBuffer(outBuf, (yCount * sizeof(T) + 31U) / 32U * 32U);\n'
        '\n'
        '        auto vals = xBuf.Get<T>();\n'
        '        auto ids = labelsBuf.Get<int32_t>();\n'
        '        auto cnt = countsBuf.Get<int32_t>();\n'
        '        auto out32 = outBuf.Get<float>();\n'
        '        auto out16 = outBuf.Get<uint16_t>();\n'
        '        LocalTensor<float> x32;\n'
        '        if constexpr (sizeof(T) == 4) x32 = vals.template ReinterpretCast<float>();\n'
        '        else x32 = x32Buf.Get<float>();\n'
        '\n'
        '        auto shifted = workBuf.Get<float>();',
        '        const uint32_t cntBytes = (totalElems * 4U + 31U) & ~31U;\n'
        '        const uint32_t xBytes = (totalStride * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;\n'
        '        const uint32_t x32Bytes = (sizeof(T) == 2) ? (totalStridePad * 4U) : 0U;\n'
        '        const uint32_t lBytes = (totalLabels * 4U + 31U) & ~31U;\n'
        '        const uint32_t wBytes = (totalStridePad * 4U + rowSumElems * 2U) * 4U;\n'
        '        const uint32_t brcBytes = (rows > 1U && cStride <= 64U) ? ((rowsPad * 16U + 64U * rowsPad * 2U) * 4U) : 0U;\n'
        '        const uint32_t oBytes = (yCount * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;\n'
        '        pipe->InitBuffer(workBuf, cntBytes + xBytes + x32Bytes + lBytes + wBytes + brcBytes + oBytes);\n'
        '        auto rawU8 = workBuf.Get<uint8_t>();\n'
        '        auto cnt = rawU8.template ReinterpretCast<int32_t>();\n'
        '        auto vals = rawU8[cntBytes].template ReinterpretCast<T>();\n'
        '        LocalTensor<float> x32;\n'
        '        if constexpr (sizeof(T) == 4) x32 = vals.template ReinterpretCast<float>();\n'
        '        else x32 = rawU8[cntBytes + xBytes].template ReinterpretCast<float>();\n'
        '        const uint32_t offL = cntBytes + xBytes + x32Bytes;\n'
        '        auto ids = rawU8[offL].template ReinterpretCast<int32_t>();\n'
        '        const uint32_t offW = offL + lBytes;\n'
        '        auto shifted = rawU8[offW].template ReinterpretCast<float>();\n'
        '        const uint32_t offBrc = offW + wBytes;\n'
        '        const uint32_t offOut = offBrc + brcBytes;\n'
        '        auto out32 = rawU8[offOut].template ReinterpretCast<float>();\n'
        '        auto out16 = rawU8[offOut].template ReinterpretCast<uint16_t>();',
        "st_branchB_single_initbuf"
    )
    h = replace_exact(
        h,
        '                auto brcS = brcBuf.Get<float>();',
        '                auto brcS = rawU8[offBrc].template ReinterpretCast<float>();',
        "st_branchB_brcS_slice"
    )
    return h


def apply_patch(stage_dir: Path, patch_file: Path):
    res = subprocess.run(
        ["patch", "-p1", "--silent"],
        cwd=stage_dir,
        input=patch_file.read_bytes(),
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"patch {patch_file.name} failed: {res.stderr.decode(errors='ignore')}")


def pack_zip(code_dir: Path, zip_path: Path):
    files = sorted(p for p in code_dir.rglob("*") if p.is_file())
    if len(files) != 38:
        raise RuntimeError(f"Expected 38 files in {zip_path.name}, got {len(files)}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files:
            rel = fp.relative_to(code_dir).as_posix()
            zf.writestr(f"code/{rel}", fp.read_bytes())


def main():
    if not BASE_ZIP.exists():
        raise FileNotFoundError(f"Base zip not found: {BASE_ZIP}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        base_stage = tmp / "v54_00"
        base_stage.mkdir()
        with zipfile.ZipFile(BASE_ZIP) as zf:
            zf.extractall(base_stage)
        apply_patch(base_stage, PATCH_DIR / "00_base_v54_00.patch")

        base_code = base_stage / "code"
        h0 = (base_code / "op_kernel/multilabel_margin_loss.h").read_text(encoding="utf-8")
        c0 = (base_code / "op_kernel/multilabel_margin_loss.cpp").read_text(encoding="utf-8")
        t0 = (base_code / "op_host/multilabel_margin_loss_tiling.cpp").read_text(encoding="utf-8")

        specs = [
            ("v54_00_BASE_V51_1", lambda h, c, t: (h, c, t)),
            ("v54_01_SMALLTINY_OVERLAP_WBRCB", lambda h, c, t: (add_smalltiny_wbrcb(add_smalltiny_overlap(h)), c, t)),
            ("v54_02_SMALLTINY_OVERLAP_ONLY", lambda h, c, t: (add_smalltiny_overlap(h), c, t)),
            ("v54_03_SMALL_MULTICORE_HOST", lambda h, c, t: (h, c, add_host_small_mc(t))),
            ("v54_04_V51_0_ORIG_SORTTHRESH", "patch:v54_04_V51_0_ORIG_SORTTHRESH.patch"),
            ("v54_05_BATCH_SORT_ULTRA_6_4", lambda h, c, t: (add_batch_thresh(h, 6, 4, 12, 8, "b64"), c, t)),
            ("v54_06_BATCH_SORT_MID_12_8", lambda h, c, t: (add_batch_thresh(h, 12, 8, 24, 16, "b128"), c, t)),
            ("v54_07_NO_VECMAX_PRUNE_CTRL", "patch:v54_07_NO_VECMAX_PRUNE_CTRL.patch"),
            ("v54_08_ROWFAST_UNCAP_8_12", lambda h, c, t: (add_rowfast_uncap(h, 8, 12, "rf812"), c, t)),
            ("v54_09_ROWFAST_UNCAP_ULTRA_4", lambda h, c, t: (add_rowfast_uncap(h, 4, 4, "rf44"), c, t)),
            ("v54_10_MULTITILE_SORT_32_24", lambda h, c, t: (add_multitile_gate(h, 32, 24, "mt3224"), c, t)),
            ("v54_11_EVALSORT_BLOCKRED_ONLY", lambda h, c, t: (add_evalsort_blockred(h), c, t)),
            ("v54_12_MEGA_COMBO", lambda h, c, t: (
                add_evalsort_blockred(
                    add_multitile_gate(
                        add_rowfast_uncap(
                            add_batch_thresh(add_smalltiny_wbrcb(add_smalltiny_overlap(h)), 12, 8, 24, 16, "cmb_b"),
                            8, 12, "cmb_rf"
                        ),
                        32, 24, "cmb_mt"
                    )
                ),
                c, t
            )),
            ("v55_01_NO_INTRAROW_C4096", lambda h, c, t: (h, c, disable_intrarow_c4096(t))),
            ("v55_02_NO_INTRAROW_ALL_MT_SORT", lambda h, c, t: (add_multitile_gate(h, 24, 24, "mt24"), c, disable_intrarow_all(t))),
            ("v55_03_SMALLTINY_2X_UNROLL", lambda h, c, t: (add_smalltiny_2x_unroll(h), c, t)),
            ("v55_04_ARCH_COMBO_ALL", lambda h, c, t: (
                add_multitile_gate(
                    add_batch_thresh(add_smalltiny_2x_unroll(h), 12, 8, 24, 16, "a_b"),
                    32, 24, "a_mt"
                ),
                c, disable_intrarow_c4096(t)
            )),
            ("v55_05_NO_FALLBACK_TPIPE", lambda h, c, t: (*remove_fallback_tpipe(h, c), t)),
            ("v55_06_SMALLTINY_SINGLE_INITBUF", lambda h, c, t: (*remove_fallback_tpipe(collapse_smalltiny_initbuf(h), c), t)),
        ]

        for name, spec in specs:
            stage = tmp / name
            shutil.copytree(base_stage, stage)
            cdir = stage / "code"
            if isinstance(spec, str) and spec.startswith("patch:"):
                apply_patch(stage, PATCH_DIR / spec.split(":", 1)[1])
            else:
                hn, cn, tn = spec(h0, c0, t0)
                if hn != h0:
                    (cdir / "op_kernel/multilabel_margin_loss.h").write_text(hn, encoding="utf-8", newline="\n")
                if cn != c0:
                    (cdir / "op_kernel/multilabel_margin_loss.cpp").write_text(cn, encoding="utf-8", newline="\n")
                if tn != t0:
                    (cdir / "op_host/multilabel_margin_loss_tiling.cpp").write_text(tn, encoding="utf-8", newline="\n")
            zp = OUT_DIR / f"MultilabelMarginLoss_2327_{name}.zip"
            pack_zip(cdir, zp)
            print(f"[OK] {zp.name} (38 files)")

    print(f"\nBuilt 19 verified 910B3 packages in: {OUT_DIR}")


if __name__ == "__main__":
    main()
