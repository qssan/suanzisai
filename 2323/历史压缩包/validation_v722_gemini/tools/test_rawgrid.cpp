#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Standalone bit-exact simulator for RawGrid5HD + RawGridStep + ByteGridAddr/HalfGridAddr/WordGridAddr
// Verifies:
//   1. Exact bit-for-bit output against ground-truth transpose
//   2. Strict UB bounds [0, 192768) and 32B alignment on all DMA and TransDataTo5HD addresses
//   3. Strict hardware event-flag balance (no deadlock, no double-set, 0 pending flags on exit)

namespace sim {

static constexpr uint32_t kUbSize = 196608;
static constexpr uint32_t kUbSafe = 192768;
alignas(64) static uint8_t g_ub[kUbSize];
static uint32_t g_block_idx = 0;
static uint32_t g_max_ub = 0;

enum Pipe { PIPE_S = 0, PIPE_V = 1, PIPE_MTE2 = 2, PIPE_MTE3 = 3, PIPE_NUM = 4 };
enum event_t { EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_NUM = 2 };

static int g_flags[PIPE_NUM][PIPE_NUM][EVENT_NUM];
static uint64_t g_dma_reads = 0, g_dma_writes = 0, g_5hd_calls = 0;

static void reset_core(uint32_t idx) {
    g_block_idx = idx;
    std::memset(g_ub, 0xCC, sizeof(g_ub));
    std::memset(g_flags, 0, sizeof(g_flags));
}

static void check_flags_clean(const char* name) {
    for (int s = 0; s < PIPE_NUM; ++s)
        for (int d = 0; d < PIPE_NUM; ++d)
            for (int e = 0; e < EVENT_NUM; ++e)
                if (g_flags[s][d][e] != 0) {
                    std::fprintf(stderr, "FLAG LEAK in %s: pipe %d->%d ev=%d count=%d\n",
                                 name, s, d, e, g_flags[s][d][e]);
                    std::abort();
                }
}

static inline uint32_t GetBlockIdx() { return g_block_idx; }
static inline uint64_t Minimum(uint64_t a, uint64_t b) { return a < b ? a : b; }
static inline uint32_t Align32(uint32_t x) { return (x + 31U) & ~31U; }
static inline bool IsByteRun(uint32_t run) { return run == 1; }

static inline void set_flag(Pipe src, Pipe dst, event_t ev) {
    g_flags[src][dst][ev]++;
    if (g_flags[src][dst][ev] > 1) {
        std::fprintf(stderr, "DOUBLE SET FLAG: %d->%d ev=%d\n", src, dst, ev);
        std::abort();
    }
}

static inline void wait_flag(Pipe src, Pipe dst, event_t ev) {
    if (g_flags[src][dst][ev] <= 0) {
        std::fprintf(stderr, "WAIT WITHOUT SET (DEADLOCK): %d->%d ev=%d\n", src, dst, ev);
        std::abort();
    }
    g_flags[src][dst][ev]--;
}

template<Pipe P>
static inline void PipeBarrier() {}

struct TransDataTo5HDParams {
    bool dstHighHalf = false;
    bool srcHighHalf = false;
    uint8_t repeatTimes = 1;
    uint16_t dstRepStride = 0;
    uint16_t srcRepStride = 0;
};

static inline void touch_ub(uint64_t addr, uint64_t len) {
    if (addr + len > kUbSafe) {
        std::fprintf(stderr, "UB OVERFLOW: addr=%llu len=%llu end=%llu > %u\n",
                     (unsigned long long)addr, (unsigned long long)len,
                     (unsigned long long)(addr + len), kUbSafe);
        std::abort();
    }
    if (addr + len > g_max_ub) g_max_ub = static_cast<uint32_t>(addr + len);
}

static inline void copy_gm_to_ubuf_align_b8(uint64_t ub_addr, const uint8_t* gm_src,
                                            uint8_t sid, uint16_t nBurst, uint32_t lenBurst,
                                            uint8_t leftPad, uint8_t rightPad,
                                            uint32_t srcGap, uint32_t dstGap) {
    assert(sid == 0 && leftPad == 0 && rightPad == 0);
    assert((ub_addr % 32) == 0);
    assert(nBurst >= 1 && nBurst <= 4095);
    assert(lenBurst >= 1);
    const uint32_t alignedLen = Align32(lenBurst);
    for (uint32_t b = 0; b < nBurst; ++b) {
        uint64_t dst_off = ub_addr + uint64_t(b) * (alignedLen + uint64_t(dstGap) * 32ULL);
        touch_ub(dst_off, alignedLen);
        const uint8_t* s = gm_src + uint64_t(b) * (uint64_t(lenBurst) + srcGap);
        std::memcpy(g_ub + dst_off, s, lenBurst);
    }
    g_dma_reads++;
}

static inline void copy_ubuf_to_gm_align_b8(uint8_t* gm_dst, uint64_t ub_addr,
                                            uint8_t sid, uint16_t nBurst, uint32_t lenBurst,
                                            uint8_t leftPad, uint8_t rightPad,
                                            uint32_t srcGap, uint32_t dstGap) {
    assert(sid == 0 && leftPad == 0 && rightPad == 0);
    assert((ub_addr % 32) == 0);
    assert(nBurst >= 1 && nBurst <= 4095);
    assert(lenBurst >= 1);
    const uint32_t alignedLen = Align32(lenBurst);
    for (uint32_t b = 0; b < nBurst; ++b) {
        uint64_t src_off = ub_addr + uint64_t(b) * (alignedLen + uint64_t(srcGap) * 32ULL);
        touch_ub(src_off, lenBurst);
        uint8_t* d = gm_dst + uint64_t(b) * (uint64_t(lenBurst) + dstGap);
        std::memcpy(d, g_ub + src_off, lenBurst);
    }
    g_dma_writes++;
}

template<typename T>
static inline void TransDataTo5HD(uint64_t dstList[16], uint64_t srcList[16], const TransDataTo5HDParams& p) {
    g_5hd_calls++;
    assert(p.repeatTimes >= 1);
    for (uint32_t rep = 0; rep < p.repeatTimes; ++rep) {
        if constexpr (sizeof(T) == 1) {
            for (int r = 0; r < 16; ++r) {
                uint64_t saddr = srcList[r] + uint64_t(rep) * p.srcRepStride * 32ULL;
                assert((saddr % 32) == 0);
                touch_ub(saddr, 32);
                const uint8_t* srow = g_ub + saddr + (p.srcHighHalf ? 16 : 0);
                for (int c = 0; c < 16; ++c) {
                    uint64_t daddr = dstList[c] + uint64_t(rep) * p.dstRepStride * 32ULL;
                    assert((daddr % 32) == 0);
                    touch_ub(daddr, 32);
                    g_ub[daddr + (p.dstHighHalf ? 16 : 0) + r] = srow[c];
                }
            }
        } else if constexpr (sizeof(T) == 2) {
            for (int r = 0; r < 16; ++r) {
                uint64_t saddr = srcList[r] + uint64_t(rep) * p.srcRepStride * 32ULL;
                assert((saddr % 32) == 0);
                touch_ub(saddr, 32);
                const uint16_t* srow = reinterpret_cast<const uint16_t*>(g_ub + saddr);
                for (int c = 0; c < 16; ++c) {
                    uint64_t daddr = dstList[c] + uint64_t(rep) * p.dstRepStride * 32ULL;
                    assert((daddr % 32) == 0);
                    touch_ub(daddr, 32);
                    reinterpret_cast<uint16_t*>(g_ub + daddr)[r] = srow[c];
                }
            }
        } else if constexpr (sizeof(T) == 4) {
            for (int r = 0; r < 16; ++r) {
                uint64_t saddr = srcList[r] + uint64_t(rep) * p.srcRepStride * 32ULL;
                assert((saddr % 32) == 0);
                touch_ub(saddr, 32);
                const uint32_t* srow = reinterpret_cast<const uint32_t*>(g_ub + saddr);
                for (int c = 0; c < 8; ++c) {
                    uint64_t d0 = dstList[2 * c] + uint64_t(rep) * p.dstRepStride * 32ULL;
                    uint64_t d1 = dstList[2 * c + 1] + uint64_t(rep) * p.dstRepStride * 32ULL;
                    assert((d0 % 32) == 0 && (d1 % 32) == 0);
                    touch_ub(d0, 32);
                    touch_ub(d1, 32);
                    if (r < 8) reinterpret_cast<uint32_t*>(g_ub + d0)[r] = srow[c];
                    else reinterpret_cast<uint32_t*>(g_ub + d1)[r - 8] = srow[c];
                }
            }
        }
    }
}

struct CTDCompact {
    uint32_t blockCount;
    uint32_t axisCount;
    uint32_t runBytes;
    uint32_t totalBytes;
    uint32_t extent[8];
    uint32_t srcStride[8];
};

struct Grid {
    uint32_t rows;
    uint32_t step;
    uint32_t span;
    uint32_t inner;
    uint32_t width;
    uint32_t pack;
    uint32_t depth;
    uint32_t tableRows;
    uint32_t planes;
    uint32_t jobs;
};

// EXACT COPY OF ByteGridAddr / HalfGridAddr / WordGridAddr / RawGridStep / RawGrid5HD from V716_I_RAWGRID
static inline void ByteGridAddr(uint64_t b, uint64_t a,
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

static inline void HalfGridAddr(uint64_t b, uint64_t a,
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

static inline void WordGridAddr(uint64_t b, uint64_t a,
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

template<event_t ev>
static inline void RawGridStep(
    const uint8_t* x, uint8_t* y, const CTDCompact& p, const Grid& g,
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
        copy_gm_to_ubuf_align_b8(inAddr + k * ubNext,
                                 x + srcAt + k * gmNext,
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
    copy_ubuf_to_gm_align_b8(y + dstAt, outAddr,
                             0, static_cast<uint16_t>(dense ? 1U : active),
                             dense ? active * block : block, 0, 0, 0, dense ? 0U : (g.step - block));
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

static inline void RawGrid5HD(const uint8_t* x, uint8_t* y, const CTDCompact& p, const Grid& g)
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

} // namespace sim

// Reference transpose for arbitrary [B, R, C1, C2] -> [B, C1, C2, R] (or [B, R, C] -> [B, C, R])
static void run_case(const char* name, uint32_t run, uint32_t B, uint32_t R, uint32_t C1, uint32_t C2,
                     uint32_t width, uint32_t span, uint32_t pack, uint32_t depth, uint32_t blockCount) {
    // Output layout: [B, R_out=C_out? Wait: Grid transposes input [B, C1, C2, R] -> output [B, R, C1, C2]!]
    // Check: in CTDCompact, p.extent is OUTPUT extents, p.srcStride is stride in INPUT!
    // Output axes: (B, R, C1, C2), where innermost is C2 (stride s2), next is C1 (stride s1), rows=R has srcStride=run!
    // Input layout: [B, C1, C2, R] with contiguous R (runBytes = run).
    uint32_t total = B * R * C1 * C2 * run;
    std::vector<uint8_t> src(total), dst(total, 0xEE), ref(total, 0);
    for (uint32_t i = 0; i < total; ++i) src[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);

    // Reference: dst[b, r, c1, c2] = src[b, c1, c2, r]
    for (uint32_t b = 0; b < B; ++b)
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t c1 = 0; c1 < C1; ++c1)
                for (uint32_t c2 = 0; c2 < C2; ++c2) {
                    uint32_t so = (((b * C1 + c1) * C2 + c2) * R + r) * run;
                    uint32_t doff = (((b * R + r) * C1 + c1) * C2 + c2) * run;
                    std::memcpy(&ref[doff], &src[so], run);
                }

    sim::CTDCompact p{};
    p.blockCount = blockCount;
    p.runBytes = run;
    p.totalBytes = total;
    if (C1 == 1) {
        p.axisCount = (B > 1) ? 3 : 2;
        if (B > 1) {
            p.extent[0] = B; p.srcStride[0] = R * C2 * run;
            p.extent[1] = R; p.srcStride[1] = run;
            p.extent[2] = C2; p.srcStride[2] = R * run;
        } else {
            p.extent[0] = R; p.srcStride[0] = run;
            p.extent[1] = C2; p.srcStride[1] = R * run;
        }
    } else {
        p.axisCount = (B > 1) ? 4 : 3;
        int idx = 0;
        if (B > 1) { p.extent[idx] = B; p.srcStride[idx] = R * C1 * C2 * run; idx++; }
        p.extent[idx] = R; p.srcStride[idx] = run; idx++;
        p.extent[idx] = C1; p.srcStride[idx] = C2 * R * run; idx++;
        p.extent[idx] = C2; p.srcStride[idx] = R * run; idx++;
    }

    sim::Grid g{};
    g.rows = R;
    g.step = C1 * C2 * run;
    g.span = span;
    g.inner = (span <= C2) ? span : C2;
    g.width = width;
    g.pack = pack;
    g.depth = depth;
    g.tableRows = 0;
    g.planes = (R + width - 1) / width;
    uint32_t block = span * run;
    assert(g.step % (block * pack) == 0);
    uint32_t groupsBelow = g.step / (block * pack);
    g.jobs = B * g.planes * groupsBelow;

    for (uint32_t core = 0; core < blockCount; ++core) {
        sim::reset_core(core);
        sim::RawGrid5HD(src.data(), dst.data(), p, g);
        sim::check_flags_clean(name);
    }
    if (dst != ref) {
        std::fprintf(stderr, "MISMATCH on %s (run=%u B=%u R=%u C1=%u C2=%u w=%u span=%u pack=%u d=%u)\n",
                     name, run, B, R, C1, C2, width, span, pack, depth);
        for (uint32_t i = 0; i < total; ++i) {
            if (dst[i] != ref[i]) {
                std::fprintf(stderr, "  first diff at byte %u: got=%u exp=%u\n", i, dst[i], ref[i]);
                break;
            }
        }
        std::abort();
    }
}

int main() {
    // 1. UINT8 (run=1): dense & strided, depth=1 & 2, pack=1 & 2, width=32/64/128/256, non-multiple R, n1>1
    run_case("u8_dense_32x32_d2", 1, 1, 32, 1, 32, 32, 32, 1, 2, 40);
    run_case("u8_tailR_45x64_d2", 1, 1, 45, 1, 64, 32, 64, 1, 2, 40);
    run_case("u8_wide256_513x128_d2", 1, 1, 513, 1, 128, 256, 128, 1, 2, 40);
    run_case("u8_pack2_128x256_d2", 1, 2, 128, 1, 256, 64, 64, 2, 2, 40);
    run_case("u8_2dspan_n1_4_c2_16_d2", 1, 2, 77, 4, 16, 64, 64, 1, 2, 40);
    run_case("u8_2dspan_n1_8_c2_4_d1", 1, 3, 95, 8, 4, 32, 32, 1, 1, 40);
    run_case("u8_single_tile_pp", 1, 1, 31, 1, 32, 32, 32, 1, 2, 40);
    run_case("u8_max_ub_256x128_d2", 1, 1, 256, 1, 128, 256, 128, 1, 2, 40);

    // 2. FP16 (run=2): dense & strided, depth=1 & 2, pack=1/2/4, width=16/32/64/128/256, non-multiple R, n1>1
    run_case("f16_dense_16x16_d2", 2, 1, 16, 1, 16, 16, 16, 1, 2, 40);
    run_case("f16_tailR_255x256_d2", 2, 1, 255, 1, 256, 128, 64, 2, 2, 40);
    run_case("f16_wide256_512x128_d2", 2, 1, 512, 1, 128, 256, 64, 2, 2, 40);
    run_case("f16_wide256_257x64_d1", 2, 2, 257, 1, 64, 256, 64, 1, 1, 40);
    run_case("f16_2dspan_n1_4_c2_8_d2", 2, 4, 100, 4, 8, 64, 32, 1, 2, 40);
    run_case("f16_2dspan_n1_16_c2_2_d2", 2, 2, 63, 16, 2, 64, 32, 1, 2, 40);
    run_case("f16_single_tile_pp", 2, 1, 15, 1, 16, 16, 16, 1, 2, 40);
    run_case("f16_ub176_256x80_d2", 2, 1, 300, 1, 160, 256, 80, 1, 2, 40);

    // 3. FP32 (run=4, span>=16): dense & strided, depth=1 & 2, pack=1/2, width=16/32/64/128/256, non-multiple R, n1>1
    run_case("f32_dense_16x16_d2", 4, 1, 16, 1, 16, 16, 16, 1, 2, 40);
    run_case("f32_tailR_199x64_d2", 4, 2, 199, 1, 64, 64, 32, 2, 2, 40);
    run_case("f32_wide256_260x32_d2", 4, 1, 260, 1, 64, 256, 32, 1, 2, 40);
    run_case("f32_wide128_512x64_d2", 4, 1, 512, 1, 64, 128, 64, 1, 2, 40);
    run_case("f32_2dspan_n1_8_c2_4_d2", 4, 3, 73, 8, 4, 64, 32, 1, 2, 40);
    run_case("f32_2dspan_n1_2_c2_8_d1", 4, 2, 50, 2, 8, 32, 16, 1, 1, 40);
    run_case("f32_single_tile_pp", 4, 1, 7, 1, 16, 16, 16, 1, 2, 40);
    run_case("f32_strided_pack4", 4, 2, 65, 1, 128, 64, 16, 4, 2, 40);

    std::printf("ALL 24 RawGrid5HD BIT-EXACT + FLAG-BALANCE + UB-BOUNDS TESTS PASSED!\n");
    std::printf("  max_ub=%u (safe=%u), dma_reads=%llu, dma_writes=%llu, 5hd_calls=%llu\n",
                sim::g_max_ub, sim::kUbSafe,
                (unsigned long long)sim::g_dma_reads,
                (unsigned long long)sim::g_dma_writes,
                (unsigned long long)sim::g_5hd_calls);
    return 0;
}
