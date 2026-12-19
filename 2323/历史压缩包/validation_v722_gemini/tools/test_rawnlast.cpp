#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace sim {

static constexpr uint32_t kUbSize = 196608;
static constexpr uint32_t kUbSafe = 192768;
alignas(64) static uint8_t g_ub[kUbSize];
static uint32_t g_block_idx = 0;
static uint32_t g_max_ub = 0;

enum Pipe { PIPE_S = 0, PIPE_V = 1, PIPE_MTE2 = 2, PIPE_MTE3 = 3, PIPE_NUM = 4 };
enum event_t { EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_NUM = 2 };

static int g_flags[PIPE_NUM][PIPE_NUM][EVENT_NUM];
static uint64_t g_dma_reads = 0, g_dma_writes = 0;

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
    assert(lenBurst >= 1 && lenBurst < (1U << 21));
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
    assert(lenBurst >= 1 && lenBurst < (1U << 21));
    const uint32_t alignedLen = Align32(lenBurst);
    for (uint32_t b = 0; b < nBurst; ++b) {
        uint64_t src_off = ub_addr + uint64_t(b) * (alignedLen + uint64_t(srcGap) * 32ULL);
        touch_ub(src_off, lenBurst);
        uint8_t* d = gm_dst + uint64_t(b) * (uint64_t(lenBurst) + dstGap);
        std::memcpy(d, g_ub + src_off, lenBurst);
    }
    g_dma_writes++;
}

struct Plan {
    uint32_t blockCount;
    uint32_t axisCount;
    uint32_t tileBytes;
    uint32_t batchRuns;
    uint64_t runBytes;
    uint64_t totalBytes;
    uint64_t extent[16];
    uint64_t srcStride[16];
};

// EXACT COPY OF RawNLastLocate / RawNLastAdvance / RawNLastSpanStep / RawNLastPackStep / RawNLast
template<class P>
static inline void RawNLastLocate(const P& p, uint64_t index, uint64_t coord[16], uint64_t& src) {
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

template<class P>
static inline void RawNLastAdvance(const P& p, uint64_t coord[16], uint64_t& src, uint32_t d, uint32_t n) {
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
static inline void RawNLastSpanStep(const uint8_t* x, uint8_t* y, uint64_t srcOff, uint64_t dstOff,
                                    uint32_t n, uint64_t bufAddr) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
    copy_gm_to_ubuf_align_b8(bufAddr, x + srcOff, 0, 1, n, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, ev);
    wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8(y + dstOff, bufAddr, 0, 1, n, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
}

template<event_t ev, class P>
static inline void RawNLastPackStep(const uint8_t* x, uint8_t* y, const P& p,
                                    uint64_t coord[16], uint64_t& src, uint64_t dstOff,
                                    uint32_t count, uint32_t run, uint32_t pitch, uint64_t bufAddr) {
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
                    copy_gm_to_ubuf_align_b8(bufAddr + uint64_t(used + j) * pitch,
                                             x + src + uint64_t(j) * p.srcStride[d],
                                             0, static_cast<uint16_t>(cols), run, 0, 0, cGap, uGap);
                }
                RawNLastAdvance(p, coord, src, d - 1, cols);
                used += r * cols;
                continue;
            }
        }
        const uint32_t n = static_cast<uint32_t>(Minimum(count - used, rows - coord[d]));
        copy_gm_to_ubuf_align_b8(bufAddr + uint64_t(used) * pitch,
                                 x + src,
                                 0, static_cast<uint16_t>(n), run, 0, 0, gap, 0);
        RawNLastAdvance(p, coord, src, d, n);
        used += n;
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, ev);
    wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
    const bool dense = (run == pitch);
    copy_ubuf_to_gm_align_b8(y + dstOff, bufAddr,
                             0, static_cast<uint16_t>(dense ? 1U : count),
                             dense ? count * run : run, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
}

template<bool isSpans, class P>
static inline void RawNLast(const uint8_t* x, uint8_t* y, const P& p) {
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

} // namespace sim

// Test [B, N, S, D_bytes] -> [B, S, N, D_bytes]
template<bool isSpans>
static void run_bnsd(const char* name, uint32_t B, uint32_t N, uint32_t S, uint32_t run,
                     uint32_t y_bias, uint32_t cores, uint32_t tileBytes = 65536) {
    uint64_t total = uint64_t(B) * N * S * run;
    std::vector<uint8_t> src(total), dst_buf(total + 512, 0xEE), ref(total, 0);
    for (uint64_t i = 0; i < total; ++i) src[i] = static_cast<uint8_t>((i * 73 + 29) & 0xFF);
    uint8_t* dst = dst_buf.data() + y_bias;

    for (uint32_t b = 0; b < B; ++b)
        for (uint32_t s = 0; s < S; ++s)
            for (uint32_t n = 0; n < N; ++n) {
                uint64_t so = (((uint64_t(b) * N + n) * S + s) * run);
                uint64_t doff = (((uint64_t(b) * S + s) * N + n) * run);
                std::memcpy(&ref[doff], &src[so], run);
            }

    sim::Plan p{};
    p.blockCount = cores;
    p.axisCount = 3;
    p.tileBytes = tileBytes;
    p.batchRuns = 2;
    p.runBytes = run;
    p.totalBytes = total;
    p.extent[0] = B; p.srcStride[0] = uint64_t(N) * S * run;
    p.extent[1] = S; p.srcStride[1] = run;
    p.extent[2] = N; p.srcStride[2] = uint64_t(S) * run;

    for (uint32_t c = 0; c < cores; ++c) {
        sim::reset_core(c);
        sim::RawNLast<isSpans>(src.data(), dst, p);
        sim::check_flags_clean(name);
    }
    if (std::memcmp(dst, ref.data(), total) != 0) {
        std::fprintf(stderr, "MISMATCH on %s!\n", name);
        std::abort();
    }
}

static void run_identity(const char* name, uint64_t total, uint32_t y_bias, uint32_t cores) {
    std::vector<uint8_t> src(total), dst_buf(total + 512, 0xEE);
    for (uint64_t i = 0; i < total; ++i) src[i] = static_cast<uint8_t>((i * 41 + 7) & 0xFF);
    uint8_t* dst = dst_buf.data() + y_bias;
    sim::Plan p{};
    p.blockCount = cores;
    p.axisCount = 0;
    p.tileBytes = 65536;
    p.batchRuns = 1;
    p.runBytes = total;
    p.totalBytes = total;
    for (uint32_t c = 0; c < cores; ++c) {
        sim::reset_core(c);
        sim::RawNLast<true>(src.data(), dst, p);
        sim::check_flags_clean(name);
    }
    if (std::memcmp(dst, src.data(), total) != 0) {
        std::fprintf(stderr, "MISMATCH on identity %s!\n", name);
        std::abort();
    }
}

int main() {
    run_bnsd<false>("bnsd_8x16x64x256_off0", 8, 16, 64, 256, 0, 40);
    run_bnsd<false>("bnsd_8x16x64x256_off32", 8, 16, 64, 256, 32, 40);
    run_bnsd<false>("bnsd_8x16x64x256_off33", 8, 16, 64, 256, 33, 40);
    run_bnsd<false>("bnsd_8x16x64x512_off0", 8, 16, 64, 512, 0, 40);
    run_bnsd<false>("bnsd_8x16x64x512_off32", 8, 16, 64, 512, 32, 40);
    run_bnsd<false>("bnsd_large_pp_4x32x256x256_off0", 4, 32, 256, 256, 0, 40);
    run_bnsd<false>("bnsd_large_pp_4x32x256x256_off32", 4, 32, 256, 256, 32, 40);
    run_bnsd<false>("bnsd_unaligned_run_4x16x64x36_off0", 4, 16, 64, 36, 0, 40);
    run_bnsd<false>("bnsd_unaligned_run_4x16x64x36_off33", 4, 16, 64, 36, 33, 40);
    run_bnsd<false>("bnsd_canBatchCols_4x8x64x128_off0", 4, 8, 64, 128, 0, 40);
    run_bnsd<false>("bnsd_canBatchCols_4x8x64x128_off32", 4, 8, 64, 128, 32, 40);
    run_bnsd<false>("bnsd_tiny_idle_cores_1x4x4x32_off0", 1, 4, 4, 32, 0, 40);
    run_bnsd<false>("bnsd_low_ub_tile8k_2x8x32x64", 2, 8, 32, 64, 0, 4, 8192);
    run_bnsd<true>("spans_huge_run_2x3x2x262144_off0", 2, 3, 2, 262144, 0, 40);
    run_bnsd<true>("spans_huge_run_2x3x2x262144_off32", 2, 3, 2, 262144, 32, 40);
    run_identity("id_small_64k_off0", 65536, 0, 40);
    run_identity("id_large_pp_12M_off32", 12 * 1024 * 1024, 32, 40);
    run_identity("id_tiny_123B_off17", 123, 17, 40);

    std::printf("ALL 18 RawNLast/RawSpans BIT-EXACT + FLAG-BALANCE + UB-BOUNDS TESTS PASSED!\n");
    std::printf("  max_ub=%u (safe=%u), dma_reads=%llu, dma_writes=%llu\n",
                sim::g_max_ub, sim::kUbSafe,
                (unsigned long long)sim::g_dma_reads,
                (unsigned long long)sim::g_dma_writes);
    return 0;
}
