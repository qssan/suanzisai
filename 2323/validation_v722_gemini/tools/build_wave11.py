#!/usr/bin/env python3
"""Build Wave 11 flagship candidate V716_K_RAWBAND (on top of V716_J_RAWNLAST):
  Adds zero-TPipe, zero-TQue, 3-stage hardware-pipelined RawRect5HD for Key 2 (CTD_COMPACT)
  whenever run in {1, 2, 4} and y % run == 0 and a Rect (w, h) fits in 4 * size <= 192,512 B:
    - Eliminates TPipe/TQue/TQueBind/GlobalTensor/DataCopyPad overhead (~1.2-2.0us)
    - Eliminates redundant Duplicate() zero-padding on tail band rows
    - Pipelines BOTH Band tiles AND RectTail5HD chunks on the same 2-slot MTE2 || V || MTE3
      hardware Ping-Pong (EVENT_ID0 / EVENT_ID1)
    - Clean fallback to ConfusionTransposeD<CTD_COMPACT> for run=8, y%run!=0, low-UB, or non-Rect
"""
import pathlib
import shutil

ROOT = pathlib.Path("/working_dir/c_abd73db04a908d28/2323/validation_v722_gemini")
BASE_J = ROOT / "cases/V716_J_RAWNLAST/code"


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
    code = copy_from(BASE_J, "V716_K_RAWBAND")
    kcpp = code / "op_kernel/confusion_transpose_d.cpp"

    raw_rect_code = """
__aicore__ inline void ByteRectAddr(uint64_t dstBase, uint64_t srcBase,
                                    uint32_t h, uint32_t cols, uint32_t rectW, uint32_t rectH)
{
    const uint32_t reps = h / 32;
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(reps);
    prm.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectW) : 0;
    prm.dstRepStride = reps > 1 ? 1 : 0;
    for (uint32_t c = 0; c < cols; c += 32) {
        for (uint32_t a = 0; a < 2; ++a) {
            prm.dstHighHalf = a != 0;
            for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + (16 * a + i) * rectW + c;
            for (uint32_t b = 0; b < 2; ++b) {
                prm.srcHighHalf = b != 0;
                for (uint32_t i = 0; i < 16; ++i) dstList[i] = dstBase + (c + 16 * b + i) * rectH;
                TransDataTo5HD<uint8_t>(dstList, srcList, prm);
            }
            PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void HalfRectAddr(uint64_t dstBase, uint64_t srcBase,
                                    uint32_t h, uint32_t cols, uint32_t rectW, uint32_t rectH)
{
    const uint32_t reps = h / 16;
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(reps);
    prm.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectW / 2) : 0;
    prm.dstRepStride = reps > 1 ? 1 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t widthBytes = cols * 2;
    const uint32_t colStride = rectH * 2;
    for (uint32_t c = 0; c < widthBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + i * rectW + c;
        for (uint32_t i = 0; i < 16; ++i) dstList[i] = dstBase + (c / 2 + i) * colStride;
        TransDataTo5HD<uint16_t>(dstList, srcList, prm);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void WordRectAddr(uint64_t dstBase, uint64_t srcBase,
                                    uint32_t h, uint32_t cols, uint32_t rectW, uint32_t rectH)
{
    const uint32_t reps = h / 16;
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(reps);
    prm.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectW / 2) : 0;
    prm.dstRepStride = reps > 1 ? 2 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t widthBytes = cols * 4;
    const uint32_t colStride = rectH * 4;
    for (uint32_t c = 0; c < widthBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + i * rectW + c;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t colBase = dstBase + (c / 4 + i) * colStride;
            dstList[2 * i] = colBase;
            dstList[2 * i + 1] = colBase + 32;
        }
        TransDataTo5HD<uint32_t>(dstList, srcList, prm);
    }
    PipeBarrier<PIPE_V>();
}

template<event_t ev>
__aicore__ inline void RawBandStep(
    GM_ADDR x, GM_ADDR y, uint64_t src, uint64_t dst, uint64_t r,
    uint32_t h, uint64_t rows, uint64_t stride, uint32_t cols,
    uint32_t run, uint32_t rectW, uint32_t rectH, uint64_t inAddr, uint64_t outAddr)
{
    const uint32_t width = cols * run;
    const uint32_t readDstStride = (rectW - Align32(width)) / 32;
    const uint32_t computeRows = IsByteRun(run) ? Align32(h) : ((h + 15U) / 16U * 16U);
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)inAddr, (__gm__ uint8_t*)(x + src + r * stride),
                             0, static_cast<uint16_t>(h), width, 0, 0,
                             static_cast<uint32_t>(stride - width), readDstStride);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
    if (IsByteRun(run)) {
        ByteRectAddr(outAddr, inAddr, computeRows, cols, rectW, rectH);
    } else if (run == 2) {
        HalfRectAddr(outAddr, inAddr, computeRows, cols, rectW, rectH);
    } else {
        WordRectAddr(outAddr, inAddr, computeRows, cols, rectW, rectH);
    }
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + dst + r * run), (__ubuf__ uint8_t*)outAddr,
                             0, static_cast<uint16_t>(cols), h * run, 0, 0,
                             (rectH * run - Align32(h * run)) / 32,
                             static_cast<uint32_t>((rows - h) * run));
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

template<event_t ev>
__aicore__ inline void RawRectTailStep(
    GM_ADDR x, GM_ADDR y, uint64_t src, uint64_t pos,
    uint32_t n, uint32_t run, uint32_t srcGap, uint64_t inAddr, uint64_t outAddr)
{
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)inAddr, (__gm__ uint8_t*)(x + src),
                             0, static_cast<uint16_t>(n), run, 0, 0, srcGap, 0);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    if (IsByteRun(run)) {
        const uint32_t m = Align32(n);
        const uint32_t reps = m / 32;
        prm.repeatTimes = static_cast<uint8_t>(reps);
        prm.srcRepStride = reps > 1 ? 32 : 0;
        prm.dstRepStride = reps > 1 ? 1 : 0;
        prm.srcHighHalf = false;
        for (uint32_t halfIdx = 0; halfIdx < 2; ++halfIdx) {
            prm.dstHighHalf = halfIdx != 0;
            for (uint32_t i = 0; i < 16; ++i) srcList[i] = inAddr + (16 * halfIdx + i) * 32;
            for (uint32_t i = 0; i < 16; ++i) dstList[i] = outAddr + i * m;
            TransDataTo5HD<uint8_t>(dstList, srcList, prm);
        }
        PipeBarrier<PIPE_V>();
    } else if (run == 2) {
        const uint32_t m = (n + 15U) / 16U * 16U;
        const uint32_t reps = m / 16;
        prm.repeatTimes = static_cast<uint8_t>(reps);
        prm.srcRepStride = reps > 1 ? 16 : 0;
        prm.dstRepStride = reps > 1 ? 1 : 0;
        prm.srcHighHalf = false;
        prm.dstHighHalf = false;
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = inAddr + i * 32;
        for (uint32_t i = 0; i < 16; ++i) dstList[i] = outAddr + i * (m * 2);
        TransDataTo5HD<uint16_t>(dstList, srcList, prm);
        PipeBarrier<PIPE_V>();
    } else {
        const uint32_t m = (n + 15U) / 16U * 16U;
        const uint32_t reps = m / 16;
        prm.repeatTimes = static_cast<uint8_t>(reps);
        prm.srcRepStride = reps > 1 ? 16 : 0;
        prm.dstRepStride = reps > 1 ? 2 : 0;
        prm.srcHighHalf = false;
        prm.dstHighHalf = false;
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = inAddr + i * 32;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t colBase = outAddr + i * (m * 4);
            dstList[2 * i] = colBase;
            dstList[2 * i + 1] = colBase + 32;
        }
        TransDataTo5HD<uint32_t>(dstList, srcList, prm);
        PipeBarrier<PIPE_V>();
    }
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + pos), (__ubuf__ uint8_t*)outAddr,
                             0, 1, n * run, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

__aicore__ inline bool TryRawRect5HD(GM_ADDR x, GM_ADDR y, const CTDCompact& p)
{
    if (!p.totalBytes || p.axisCount < 2 || p.tileBytes < 32768U) return false;
    const uint32_t run = static_cast<uint32_t>(p.runBytes);
    if (!IsByteRun(run) && run != 2 && run != 4) return false;
    const uint32_t d = p.axisCount - 1;
    if (p.srcStride[d - 1] != run) return false;
    if ((reinterpret_cast<uint64_t>(y) % run) != 0U) return false;
    const uint64_t rows = p.extent[d], rowBytes = rows * run;
    if (rows < 16 || rowBytes > UINT32_MAX || p.srcStride[d] < run || p.srcStride[d] - run > UINT32_MAX) return false;
    uint64_t begin = 0, end = p.totalBytes;
    if (p.blockCount > 1) {
        const uint64_t bias = reinterpret_cast<uint64_t>(y) % 512;
        const uint64_t groups = (end + bias + 511) / 512;
        const uint32_t id = GetBlockIdx(), cores = p.blockCount;
        const uint64_t extra = groups % cores, base = groups / cores;
        const uint64_t first = id * base + Minimum(id, extra);
        begin = id == 0 ? 0 : first * 512 - bias;
        if (id + 1 < cores) end = (first + base + (id < extra)) * 512 - bias;
    }
    if (begin >= end) return true;
    const uint64_t firstFull = begin / rowBytes + (begin % rowBytes != 0);
    if (end / rowBytes <= firstFull) return false;
    const uint64_t wholeInit = Minimum(p.extent[d - 1], end / rowBytes - firstFull);
    uint32_t rectW = 0, rectH = 0, colsMax = 0;
    for (uint32_t w = 256; w >= 32 && !colsMax; w /= 2) {
        const uint32_t minCols = w == 32 ? 1U : static_cast<uint32_t>(3 * w / (4 * run));
        if (wholeInit < minCols) continue;
        for (uint32_t h = 256; h >= 32; h /= 2) {
            const uint32_t size = h * w;
            if (h > (rows < 32 ? 32 : rows) || 256U + 4U * size > 192768U) continue;
            colsMax = w / run;
            rectH = h;
            rectW = w;
            break;
        }
    }
    if (!colsMax) return false;
    const uint32_t size = rectH * rectW;
    const uint32_t tailLimit = size / 32;
    const uint32_t srcGap = static_cast<uint32_t>(p.srcStride[d] - run);
    const uint64_t in0 = 256U, in1 = 256U + size;
    const uint64_t out0 = 256U + 2U * size, out1 = 256U + 3U * size;
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    uint32_t slot = 0;
    uint64_t coord[16];
    uint64_t src = 0;
    uint64_t pos = begin;
    while (pos < end) {
        const uint64_t left = end - pos, inside = pos % rowBytes;
        const uint64_t col = (pos / rowBytes) % p.extent[d - 1];
        const uint64_t whole = Minimum(left / rowBytes, p.extent[d - 1] - col);
        if (!inside && whole >= 1) {
            const uint32_t cols = static_cast<uint32_t>(Minimum(whole, colsMax));
            RawNLastLocate(p, pos / run, coord, src);
            for (uint64_t r = 0; r < rows; r += rectH) {
                const uint32_t h = static_cast<uint32_t>(Minimum(rectH, rows - r));
                if (slot == 0) {
                    RawBandStep<EVENT_ID0>(x, y, src, pos, r, h, rows, p.srcStride[d], cols,
                                           run, rectW, rectH, in0, out0);
                } else {
                    RawBandStep<EVENT_ID1>(x, y, src, pos, r, h, rows, p.srcStride[d], cols,
                                           run, rectW, rectH, in1, out1);
                }
                slot ^= 1U;
            }
            pos += cols * rowBytes;
        } else {
            uint64_t rem = inside ? Minimum(left, rowBytes - inside) : (whole ? whole * rowBytes : left);
            RawNLastLocate(p, pos / run, coord, src);
            while (rem) {
                const uint32_t n = static_cast<uint32_t>(Minimum(rem / run, tailLimit));
                if (slot == 0) {
                    RawRectTailStep<EVENT_ID0>(x, y, src, pos, n, run, srcGap, in0, out0);
                } else {
                    RawRectTailStep<EVENT_ID1>(x, y, src, pos, n, run, srcGap, in1, out1);
                }
                slot ^= 1U;
                pos += uint64_t(n) * run;
                rem -= uint64_t(n) * run;
                RawNLastAdvance(p, coord, src, d, n);
            }
        }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return true;
}
#endif"""

    replace_exact(
        kcpp,
        """    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif""",
        """    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}""" + raw_rect_code,
        "K1 add RawRect5HD",
    )

    old_compact_dispatch = """    } else if constexpr (schMode == CTD_COMPACT) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
        ConfusionTransposeD<CTD_COMPACT, CTDCompact> op;
        op.Init(x, y, &data);
        op.Process();"""

    new_compact_dispatch = """    } else if constexpr (schMode == CTD_COMPACT) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
        if (!TryRawRect5HD(x, y, data)) {
            ConfusionTransposeD<CTD_COMPACT, CTDCompact> op;
            op.Init(x, y, &data);
            op.Process();
        }
#else
        ConfusionTransposeD<CTD_COMPACT, CTDCompact> op;
        op.Init(x, y, &data);
        op.Process();
#endif"""

    replace_exact(kcpp, old_compact_dispatch, new_compact_dispatch, "K2 dispatch CTD_COMPACT to TryRawRect5HD")
    print("Built V716_K_RAWBAND")


if __name__ == "__main__":
    main()
