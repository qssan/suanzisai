#!/usr/bin/env python3
"""Build Wave 9 flagship candidate V716_I_RAWGRID (on top of V716_H2_ULTRA_BATCH):
  Adds zero-TPipe, zero-TQue, 3-stage hardware-pipelined RawGrid5HD for Key 6 (CTD_GRID)
  whenever use5hd holds (run = 1, 2, or (run == 4 && span >= 16)):
    - Eliminates TPipe/TQue/GlobalTensor/DataCopyPad wrapper overhead (~1.2-2.0us per launch!)
    - Uses ONLY 50/50-Pass CANN 9.1.0 proven intrinsics:
        copy_gm_to_ubuf_align_b8, copy_ubuf_to_gm_align_b8,
        TransDataTo5HD<uint8_t/uint16_t/uint32_t>, set_flag/wait_flag (compile-time EVENT_ID0/1), pipe_barrier
    - Full 2-slot MTE2 || V || MTE3 hardware Ping-Pong with strictly balanced event flags
    - Fallback to existing GridTranspose for run=8 (LUT) and RunCompactFallback for unaligned y%512!=0
"""
import pathlib
import shutil

ROOT = pathlib.Path("/working_dir/c_abd73db04a908d28/2323/validation_v722_gemini")
BASE_H2 = ROOT / "cases/V716_H2_ULTRA_BATCH/code"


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
    code = copy_from(BASE_H2, "V716_I_RAWGRID")
    kcpp = code / "op_kernel/confusion_transpose_d.cpp"

    # 1. Refactor ByteGrid/HalfGrid/WordGrid to share raw-address helpers
    old_5hd = """// A byte transpose uses four 16-by-16 quadrants per 32-by-32 block on the A2.
__aicore__ inline void ByteGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    const uint64_t a = (uint64_t)src.GetPhyAddr(), b = (uint64_t)dst.GetPhyAddr();
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(span / 32);
    prm.srcRepStride = span > 32 ? pitch : 0;
    prm.dstRepStride = span > 32 ? 1 : 0;
    for (uint32_t c = 0; c < active; c += 32) {
        for (uint32_t h = 0; h < 2; ++h) {
            prm.dstHighHalf = h != 0;
            for (uint32_t i = 0; i < 16; ++i) from[i] = a + (16 * h + i) * pitch + c;
            for (uint32_t v = 0; v < 2; ++v) {
                prm.srcHighHalf = v != 0;
                for (uint32_t i = 0; i < 16; ++i) to[i] = b + (c + 16 * v + i) * span;
                TransDataTo5HD<uint8_t>(to, from, prm);
            }
            PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void HalfGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    const uint64_t a = (uint64_t)src.GetPhyAddr(), b = (uint64_t)dst.GetPhyAddr();
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(span / 16);
    prm.srcRepStride = span > 16 ? static_cast<uint16_t>(pitch / 2) : 0;
    prm.dstRepStride = span > 16 ? 1 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t activeBytes = active * 2;
    for (uint32_t c = 0; c < activeBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) from[i] = a + i * pitch + c;
        for (uint32_t i = 0; i < 16; ++i) to[i] = b + (c / 2 + i) * (span * 2);
        TransDataTo5HD<uint16_t>(to, from, prm);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void WordGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    const uint64_t a = (uint64_t)src.GetPhyAddr(), b = (uint64_t)dst.GetPhyAddr();
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(span / 16);
    prm.srcRepStride = span > 16 ? static_cast<uint16_t>(pitch / 2) : 0;
    prm.dstRepStride = span > 16 ? 2 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t activeBytes = active * 4;
    const uint32_t colStride = span * 4;
    for (uint32_t c = 0; c < activeBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) from[i] = a + i * pitch + c;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t colBase = b + (c / 4 + i) * colStride;
            to[2 * i] = colBase;
            to[2 * i + 1] = colBase + 32;
        }
        TransDataTo5HD<uint32_t>(to, from, prm);
    }
    PipeBarrier<PIPE_V>();
}"""

    new_5hd = """// A byte transpose uses four 16-by-16 quadrants per 32-by-32 block on the A2.
__aicore__ inline void ByteGridAddr(uint64_t b, uint64_t a,
                                    uint32_t span, uint32_t pitch, uint32_t active)
{
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(span / 32);
    prm.srcRepStride = span > 32 ? pitch : 0;
    prm.dstRepStride = span > 32 ? 1 : 0;
    for (uint32_t c = 0; c < active; c += 32) {
        for (uint32_t h = 0; h < 2; ++h) {
            prm.dstHighHalf = h != 0;
            for (uint32_t i = 0; i < 16; ++i) from[i] = a + (16 * h + i) * pitch + c;
            for (uint32_t v = 0; v < 2; ++v) {
                prm.srcHighHalf = v != 0;
                for (uint32_t i = 0; i < 16; ++i) to[i] = b + (c + 16 * v + i) * span;
                TransDataTo5HD<uint8_t>(to, from, prm);
            }
            PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void HalfGridAddr(uint64_t b, uint64_t a,
                                    uint32_t span, uint32_t pitch, uint32_t active)
{
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(span / 16);
    prm.srcRepStride = span > 16 ? static_cast<uint16_t>(pitch / 2) : 0;
    prm.dstRepStride = span > 16 ? 1 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t activeBytes = active * 2;
    for (uint32_t c = 0; c < activeBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) from[i] = a + i * pitch + c;
        for (uint32_t i = 0; i < 16; ++i) to[i] = b + (c / 2 + i) * (span * 2);
        TransDataTo5HD<uint16_t>(to, from, prm);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void WordGridAddr(uint64_t b, uint64_t a,
                                    uint32_t span, uint32_t pitch, uint32_t active)
{
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(span / 16);
    prm.srcRepStride = span > 16 ? static_cast<uint16_t>(pitch / 2) : 0;
    prm.dstRepStride = span > 16 ? 2 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t activeBytes = active * 4;
    const uint32_t colStride = span * 4;
    for (uint32_t c = 0; c < activeBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) from[i] = a + i * pitch + c;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t colBase = b + (c / 4 + i) * colStride;
            to[2 * i] = colBase;
            to[2 * i + 1] = colBase + 32;
        }
        TransDataTo5HD<uint32_t>(to, from, prm);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ByteGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    ByteGridAddr((uint64_t)dst.GetPhyAddr(), (uint64_t)src.GetPhyAddr(), span, pitch, active);
}

__aicore__ inline void HalfGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    HalfGridAddr((uint64_t)dst.GetPhyAddr(), (uint64_t)src.GetPhyAddr(), span, pitch, active);
}

__aicore__ inline void WordGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    WordGridAddr((uint64_t)dst.GetPhyAddr(), (uint64_t)src.GetPhyAddr(), span, pitch, active);
}"""

    replace_exact(kcpp, old_5hd, new_5hd, "I1 refactor 5HD addr helpers")

    # 2. Add RawGrid5HD right before #endif of the Raw* section
    raw_grid_code = """
template<event_t ev>
__aicore__ inline void RawGridStep(
    GM_ADDR x, GM_ADDR y, const CTDCompact& p, const Grid& g,
    uint32_t job, uint32_t part, uint32_t groupsBelow, uint32_t run,
    uint32_t pitch, uint32_t block, bool dense,
    uint32_t calls, uint32_t blocks, uint32_t gmStep, uint32_t gmNext,
    uint32_t ubStep, uint32_t ubNext, uint64_t inAddr, uint64_t outAddr)
{
    const uint32_t above = job / groupsBelow;
    const uint32_t r = (above % g.planes) * g.width;
    const uint32_t active = static_cast<uint32_t>(Minimum(g.width, g.rows - r));
    const uint32_t base = (above / g.planes * g.rows + r) * g.step + (job % groupsBelow) * g.pack * block;
    const uint32_t dstAt = base + part * block;
    uint32_t linear = dstAt / run, srcAt = 0;
    for (uint32_t i = p.axisCount; i && linear; --i) {
        const uint32_t dim = static_cast<uint32_t>(p.extent[i - 1]);
        srcAt += (linear % dim) * static_cast<uint32_t>(p.srcStride[i - 1]);
        linear /= dim;
    }
    const uint32_t line = active * run;
    const uint32_t srcGap = blocks == 1 ? 0U : gmStep - line;
    const uint32_t dstGap = (ubStep - Align32(line)) / 32;
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    for (uint32_t k = 0; k < calls; ++k) {
        copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)(inAddr + k * ubNext),
                                 (__gm__ uint8_t*)(x + srcAt + k * gmNext),
                                 0, static_cast<uint16_t>(blocks), line, 0, 0, srcGap, dstGap);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
    if (IsByteRun(run)) {
        ByteGridAddr(outAddr, inAddr, g.span, pitch, active);
    } else if (run == 2) {
        HalfGridAddr(outAddr, inAddr, g.span, pitch, active);
    } else {
        WordGridAddr(outAddr, inAddr, g.span, pitch, active);
    }
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + dstAt), (__ubuf__ uint8_t*)outAddr,
                             0, static_cast<uint16_t>(dense ? 1U : active),
                             dense ? active * block : block, 0, 0, 0, dense ? 0U : (g.step - block));
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

__aicore__ inline void RawGrid5HD(GM_ADDR x, GM_ADDR y, const CTDCompact& p, const Grid& g)
{
    const uint32_t id = GetBlockIdx();
    if (id >= g.jobs) return;
    const uint32_t run = static_cast<uint32_t>(p.runBytes);
    const uint32_t pitch = g.width * run, block = g.span * run, size = g.width * block;
    const uint32_t groupsBelow = g.step / (block * g.pack);
    const uint32_t last = p.axisCount - 1;
    const uint32_t n1 = g.span / g.inner, s2 = static_cast<uint32_t>(p.srcStride[last]);
    const uint32_t s1 = n1 > 1 ? static_cast<uint32_t>(p.srcStride[last - 1]) : 0;
    const bool sweepLast = n1 <= g.inner;
    const uint32_t calls = sweepLast ? n1 : g.inner, blocks = sweepLast ? g.inner : n1;
    const uint32_t gmStep = sweepLast ? s2 : s1, gmNext = sweepLast ? s1 : s2;
    const uint32_t ubStep = sweepLast ? pitch : g.inner * pitch;
    const uint32_t ubNext = sweepLast ? g.inner * pitch : pitch;
    const bool dense = g.step == block;
    const bool pp = g.depth >= 2 && (256U + 4U * size <= 192768U);
    if (pp) {
        const uint64_t in0 = 256U, in1 = 256U + size;
        const uint64_t out0 = 256U + 2U * size, out1 = 256U + 3U * size;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        uint32_t slot = 0;
        for (uint64_t j = id; j < g.jobs; j += p.blockCount) {
            for (uint32_t part = 0; part < g.pack; ++part) {
                if (slot == 0) {
                    RawGridStep<EVENT_ID0>(x, y, p, g, static_cast<uint32_t>(j), part,
                                           groupsBelow, run, pitch, block, dense,
                                           calls, blocks, gmStep, gmNext, ubStep, ubNext, in0, out0);
                } else {
                    RawGridStep<EVENT_ID1>(x, y, p, g, static_cast<uint32_t>(j), part,
                                           groupsBelow, run, pitch, block, dense,
                                           calls, blocks, gmStep, gmNext, ubStep, ubNext, in1, out1);
                }
                slot ^= 1U;
            }
        }
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    } else {
        const uint64_t in0 = 256U, out0 = 256U + size;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        for (uint64_t j = id; j < g.jobs; j += p.blockCount) {
            for (uint32_t part = 0; part < g.pack; ++part) {
                RawGridStep<EVENT_ID0>(x, y, p, g, static_cast<uint32_t>(j), part,
                                       groupsBelow, run, pitch, block, dense,
                                       calls, blocks, gmStep, gmNext, ubStep, ubNext, in0, out0);
            }
        }
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}
#endif"""

    replace_exact(
        kcpp,
        """        RawReorderWord(out,in,index,word,active*word,total);RawWrite(y+first*word,out,1,active*word);
        // RawWrite waits MTE3->S, after its V->MTE3 dependency: no live LUT reads remain.
    }
}
#endif""",
        """        RawReorderWord(out,in,index,word,active*word,total);RawWrite(y+first*word,out,1,active*word);
        // RawWrite waits MTE3->S, after its V->MTE3 dependency: no live LUT reads remain.
    }
}""" + raw_grid_code,
        "I2 add RawGrid5HD",
    )

    # 3. Dispatch CTD_GRID to RawGrid5HD on device when use5hd
    old_grid_dispatch = """    } else if constexpr (schMode == CTD_GRID) {
        GET_TILING_DATA_WITH_STRUCT(CTDGrid, data, tiling);
        if (data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 511U) != 0U) {
            RunCompactFallback(x, y, data.plan);
        } else {
            GridTranspose(x, y, data.plan, data.grid);
        }"""

    new_grid_dispatch = """    } else if constexpr (schMode == CTD_GRID) {
        GET_TILING_DATA_WITH_STRUCT(CTDGrid, data, tiling);
        if (data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 511U) != 0U) {
            RunCompactFallback(x, y, data.plan);
        } else {
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
            const uint32_t run = static_cast<uint32_t>(data.plan.runBytes);
            if (IsByteRun(run) || run == 2 || (run == 4 && data.grid.span >= 16)) {
                RawGrid5HD(x, y, data.plan, data.grid);
            } else {
                GridTranspose(x, y, data.plan, data.grid);
            }
#else
            GridTranspose(x, y, data.plan, data.grid);
#endif
        }"""

    replace_exact(kcpp, old_grid_dispatch, new_grid_dispatch, "I3 dispatch CTD_GRID to RawGrid5HD")
    print("Built V716_I_RAWGRID")


if __name__ == "__main__":
    main()
