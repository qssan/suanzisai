#!/usr/bin/env python3
"""Build Wave 10 flagship candidate V716_J_RAWNLAST (on top of V716_I_RAWGRID):
  Adds zero-TPipe, zero-TQueBind, hardware Ping-Pong RawNLast<Plan, isSpans> for
  Key 7 (CTD_NLAST) and Key 0 (CTD_SPANS):
    - Eliminates TPipe/TQueBind/GlobalTensor/DataCopyPad wrapper overhead (~1.0-1.8us)
    - Unlocks 180 KB single-shot UB when per-core work <= 180 KB (e.g. perm_8x16x64x64)
    - Unlocks 2 x 90 KB (180 KB total <= 192,768 B) MTE2 || MTE3 Ping-Pong for large tensors
      (+40.6% larger tiles than G2's 2 x 64 KB)
    - Uses ONLY 50/50-Pass CANN 9.1.0 proven intrinsics:
      copy_gm_to_ubuf_align_b8, copy_ubuf_to_gm_align_b8, compile-time EVENT_ID0/1 set_flag/wait_flag
"""
import pathlib
import shutil

ROOT = pathlib.Path("/working_dir/c_abd73db04a908d28/2323/validation_v722_gemini")
BASE_I = ROOT / "cases/V716_I_RAWGRID/code"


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
    code = copy_from(BASE_I, "V716_J_RAWNLAST")
    kcpp = code / "op_kernel/confusion_transpose_d.cpp"

    raw_nlast_code = """
template<class Plan>
__aicore__ inline void RawNLastLocate(const Plan& p, uint64_t index, uint64_t coord[16], uint64_t& src)
{
    src = 0;
    if (index == 0) {
        for (uint32_t d = 0; d < p.axisCount; ++d) coord[d] = 0;
        return;
    }
    for (uint32_t i = p.axisCount; i > 0; --i) {
        const uint32_t d = i - 1;
        coord[d] = index % p.extent[d];
        index /= p.extent[d];
        src += coord[d] * p.srcStride[d];
    }
}

template<class Plan>
__aicore__ inline void RawNLastAdvance(const Plan& p, uint64_t coord[16], uint64_t& src, uint32_t d, uint32_t n)
{
    for (;;) {
        if (n < p.extent[d] - coord[d]) {
            coord[d] += n;
            src += static_cast<uint64_t>(n) * p.srcStride[d];
            return;
        }
        src -= coord[d] * p.srcStride[d];
        coord[d] = 0;
        if (d == 0) return;
        --d;
        n = 1;
    }
}

template<event_t ev>
__aicore__ inline void RawNLastSpanStep(GM_ADDR x, GM_ADDR y, uint64_t srcOff, uint64_t dstOff,
                                        uint32_t n, uint64_t bufAddr)
{
    wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
    copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)bufAddr, (__gm__ uint8_t*)(x + srcOff),
                             0, 1, n, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, ev);
    wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + dstOff), (__ubuf__ uint8_t*)bufAddr,
                             0, 1, n, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
}

template<event_t ev, class Plan>
__aicore__ inline void RawNLastPackStep(GM_ADDR x, GM_ADDR y, const Plan& p,
                                        uint64_t coord[16], uint64_t& src, uint64_t dstOff,
                                        uint32_t count, uint32_t run, uint32_t pitch, uint64_t bufAddr)
{
    const uint32_t d = p.axisCount - 1;
    const uint64_t rows = p.extent[d];
    const uint32_t gap = static_cast<uint32_t>(p.srcStride[d] - run);
    const uint64_t colStride = d ? p.srcStride[d - 1] : 0;
    const bool canBatchCols = colStride >= run && colStride <= p.srcStride[d] &&
                              colStride - run <= UINT32_MAX;
    wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
    uint32_t used = 0;
    while (used < count) {
        if (canBatchCols && coord[d] == 0 && rows < count - used) {
            const uint32_t cols = static_cast<uint32_t>(Minimum((count - used) / rows,
                                           p.extent[d - 1] - coord[d - 1]));
            if (cols > rows) {
                const uint32_t r = static_cast<uint32_t>(rows);
                const uint32_t cGap = static_cast<uint32_t>(colStride - run);
                const uint32_t uGap = (r - 1) * (pitch / 32);
                for (uint32_t j = 0; j < r; ++j) {
                    copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)(bufAddr + uint64_t(used + j) * pitch),
                                             (__gm__ uint8_t*)(x + src + uint64_t(j) * p.srcStride[d]),
                                             0, static_cast<uint16_t>(cols), run, 0, 0, cGap, uGap);
                }
                RawNLastAdvance(p, coord, src, d - 1, cols);
                used += r * cols;
                continue;
            }
        }
        const uint32_t n = static_cast<uint32_t>(Minimum(count - used, rows - coord[d]));
        copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)(bufAddr + uint64_t(used) * pitch),
                                 (__gm__ uint8_t*)(x + src),
                                 0, static_cast<uint16_t>(n), run, 0, 0, gap, 0);
        RawNLastAdvance(p, coord, src, d, n);
        used += n;
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, ev);
    wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
    const bool dense = (run == pitch);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + dstOff), (__ubuf__ uint8_t*)bufAddr,
                             0, static_cast<uint16_t>(dense ? 1U : count),
                             dense ? count * run : run, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
}

template<bool isSpans, class Plan>
__aicore__ inline void RawNLast(GM_ADDR x, GM_ADDR y, const Plan& p)
{
    if (!p.totalBytes) return;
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
    if (begin >= end) return;
    const uint64_t spanTotal = end - begin;
    uint32_t slotBytes = p.tileBytes;
    bool pp = false;
    if (p.tileBytes >= 32768U) {
        if (spanTotal <= 184320U) {
            slotBytes = 184320U;
            pp = false;
        } else {
            slotBytes = 92160U;
            pp = true;
        }
    } else {
        pp = (spanTotal > slotBytes) && (256U + 2U * uint64_t(slotBytes) <= 192768U);
    }
    const uint64_t buf0 = 256U;
    const uint64_t buf1 = 256U + slotBytes;
    if (pp) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    } else {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    uint32_t slot = 0;
    if (!p.axisCount) {
        uint64_t pos = begin, rem = spanTotal;
        while (rem) {
            const uint32_t n = static_cast<uint32_t>(Minimum(rem, slotBytes));
            if (pp && slot) RawNLastSpanStep<EVENT_ID1>(x, y, pos, pos, n, buf1);
            else RawNLastSpanStep<EVENT_ID0>(x, y, pos, pos, n, buf0);
            if (pp) slot ^= 1U;
            pos += n;
            rem -= n;
        }
    } else {
        const uint64_t run = p.runBytes;
        const uint32_t d = p.axisCount - 1;
        uint64_t coord[16];
        uint64_t src = 0;
        RawNLastLocate(p, begin / run, coord, src);
        uint64_t inside = begin % run;
        uint32_t capacity = 0, pitch = 0;
        if constexpr (!isSpans) {
            if (p.batchRuns > 1 && run <= slotBytes) {
                pitch = Align32(static_cast<uint32_t>(run));
                capacity = static_cast<uint32_t>(Minimum(4095, slotBytes / pitch));
            }
        }
        uint64_t pos = begin;
        while (pos < end) {
            const uint64_t left = end - pos;
            if (capacity && !inside && left >= run) {
                const uint64_t available = left / run;
                uint32_t n = static_cast<uint32_t>(Minimum(available, capacity));
                const uint64_t rows = p.extent[d], head = rows - coord[d];
                if (n < available && n > head) n -= static_cast<uint32_t>((n - head) % rows);
                if (pp && slot) {
                    RawNLastPackStep<EVENT_ID1>(x, y, p, coord, src, pos, n,
                                                static_cast<uint32_t>(run), pitch, buf1);
                } else {
                    RawNLastPackStep<EVENT_ID0>(x, y, p, coord, src, pos, n,
                                                static_cast<uint32_t>(run), pitch, buf0);
                }
                if (pp) slot ^= 1U;
                pos += uint64_t(n) * run;
            } else {
                uint64_t rem = Minimum(left, run - inside);
                uint64_t sOff = src + inside;
                uint64_t dOff = pos;
                pos += rem;
                inside = 0;
                while (rem) {
                    const uint32_t n = static_cast<uint32_t>(Minimum(rem, slotBytes));
                    if (pp && slot) RawNLastSpanStep<EVENT_ID1>(x, y, sOff, dOff, n, buf1);
                    else RawNLastSpanStep<EVENT_ID0>(x, y, sOff, dOff, n, buf0);
                    if (pp) slot ^= 1U;
                    sOff += n;
                    dOff += n;
                    rem -= n;
                }
                if (pos < end) RawNLastAdvance(p, coord, src, d, 1);
            }
        }
    }
    if (pp) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    } else {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif"""

    replace_exact(
        kcpp,
        """        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}
#endif""",
        """        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}""" + raw_nlast_code,
        "J1 add RawNLast",
    )

    old_dispatch = """    } else if constexpr (schMode == CTD_COMPACT || schMode == CTD_NLAST) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
        ConfusionTransposeD<schMode, CTDCompact> op;
        op.Init(x, y, &data);
        op.Process();
    } else if constexpr (schMode == CTD_SPANS) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, data, tiling);
        ConfusionTransposeD<CTD_SPANS, ConfusionTransposeDTilingData> op;
        op.Init(x, y, &data);
        op.Process();"""

    new_dispatch = """    } else if constexpr (schMode == CTD_COMPACT) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
        ConfusionTransposeD<CTD_COMPACT, CTDCompact> op;
        op.Init(x, y, &data);
        op.Process();
    } else if constexpr (schMode == CTD_NLAST) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
        RawNLast<false>(x, y, data);
#else
        ConfusionTransposeD<CTD_NLAST, CTDCompact> op;
        op.Init(x, y, &data);
        op.Process();
#endif
    } else if constexpr (schMode == CTD_SPANS) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, data, tiling);
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
        RawNLast<true>(x, y, data);
#else
        ConfusionTransposeD<CTD_SPANS, ConfusionTransposeDTilingData> op;
        op.Init(x, y, &data);
        op.Process();
#endif"""

    replace_exact(kcpp, old_dispatch, new_dispatch, "J2 dispatch CTD_NLAST & CTD_SPANS to RawNLast")
    print("Built V716_J_RAWNLAST")


if __name__ == "__main__":
    main()
