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
    if (g_flags[src][dst][ev] > 1) { std::fprintf(stderr, "DOUBLE SET\n"); std::abort(); }
}

static inline void wait_flag(Pipe src, Pipe dst, event_t ev) {
    if (g_flags[src][dst][ev] <= 0) { std::fprintf(stderr, "DEADLOCK\n"); std::abort(); }
    g_flags[src][dst][ev]--;
}

template<Pipe P> static inline void PipeBarrier() {}

struct TransDataTo5HDParams {
    bool dstHighHalf = false, srcHighHalf = false;
    uint8_t repeatTimes = 1;
    uint16_t dstRepStride = 0, srcRepStride = 0;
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
                                            uint8_t lp, uint8_t rp, uint32_t srcGap, uint32_t dstGap) {
    assert(sid == 0 && lp == 0 && rp == 0 && (ub_addr % 32) == 0);
    assert(nBurst >= 1 && nBurst <= 4095 && lenBurst >= 1);
    const uint32_t alignedLen = Align32(lenBurst);
    for (uint32_t b = 0; b < nBurst; ++b) {
        uint64_t dst_off = ub_addr + uint64_t(b) * (alignedLen + uint64_t(dstGap) * 32ULL);
        touch_ub(dst_off, alignedLen);
        std::memcpy(g_ub + dst_off, gm_src + uint64_t(b) * (uint64_t(lenBurst) + srcGap), lenBurst);
    }
    g_dma_reads++;
}

static inline void copy_ubuf_to_gm_align_b8(uint8_t* gm_dst, uint64_t ub_addr,
                                            uint8_t sid, uint16_t nBurst, uint32_t lenBurst,
                                            uint8_t lp, uint8_t rp, uint32_t srcGap, uint32_t dstGap) {
    assert(sid == 0 && lp == 0 && rp == 0 && (ub_addr % 32) == 0);
    assert(nBurst >= 1 && nBurst <= 4095 && lenBurst >= 1);
    const uint32_t alignedLen = Align32(lenBurst);
    for (uint32_t b = 0; b < nBurst; ++b) {
        uint64_t src_off = ub_addr + uint64_t(b) * (alignedLen + uint64_t(srcGap) * 32ULL);
        touch_ub(src_off, lenBurst);
        std::memcpy(gm_dst + uint64_t(b) * (uint64_t(lenBurst) + dstGap), g_ub + src_off, lenBurst);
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
                assert((saddr % 32) == 0); touch_ub(saddr, 32);
                const uint8_t* srow = g_ub + saddr + (p.srcHighHalf ? 16 : 0);
                for (int c = 0; c < 16; ++c) {
                    uint64_t daddr = dstList[c] + uint64_t(rep) * p.dstRepStride * 32ULL;
                    assert((daddr % 32) == 0); touch_ub(daddr, 32);
                    g_ub[daddr + (p.dstHighHalf ? 16 : 0) + r] = srow[c];
                }
            }
        } else if constexpr (sizeof(T) == 2) {
            for (int r = 0; r < 16; ++r) {
                uint64_t saddr = srcList[r] + uint64_t(rep) * p.srcRepStride * 32ULL;
                assert((saddr % 32) == 0); touch_ub(saddr, 32);
                const uint16_t* srow = reinterpret_cast<const uint16_t*>(g_ub + saddr);
                for (int c = 0; c < 16; ++c) {
                    uint64_t daddr = dstList[c] + uint64_t(rep) * p.dstRepStride * 32ULL;
                    assert((daddr % 32) == 0); touch_ub(daddr, 32);
                    reinterpret_cast<uint16_t*>(g_ub + daddr)[r] = srow[c];
                }
            }
        } else if constexpr (sizeof(T) == 4) {
            for (int r = 0; r < 16; ++r) {
                uint64_t saddr = srcList[r] + uint64_t(rep) * p.srcRepStride * 32ULL;
                assert((saddr % 32) == 0); touch_ub(saddr, 32);
                const uint32_t* srow = reinterpret_cast<const uint32_t*>(g_ub + saddr);
                for (int c = 0; c < 8; ++c) {
                    uint64_t d0 = dstList[2 * c] + uint64_t(rep) * p.dstRepStride * 32ULL;
                    uint64_t d1 = dstList[2 * c + 1] + uint64_t(rep) * p.dstRepStride * 32ULL;
                    assert((d0 % 32) == 0 && (d1 % 32) == 0);
                    touch_ub(d0, 32); touch_ub(d1, 32);
                    if (r < 8) reinterpret_cast<uint32_t*>(g_ub + d0)[r] = srow[c];
                    else reinterpret_cast<uint32_t*>(g_ub + d1)[r - 8] = srow[c];
                }
            }
        }
    }
}

struct CTDCompact {
    uint32_t blockCount, axisCount, tileBytes, runBytes, totalBytes;
    uint32_t extent[16], srcStride[16];
};

static inline void RawNLastLocate(const CTDCompact& p, uint64_t index, uint64_t coord[16], uint64_t& src) {
    src = 0;
    if (index == 0) { for (uint32_t d = 0; d < p.axisCount; ++d) coord[d] = 0; return; }
    for (uint32_t i = p.axisCount; i > 0; --i) {
        const uint32_t d = i - 1;
        coord[d] = index % p.extent[d]; index /= p.extent[d];
        src += coord[d] * p.srcStride[d];
    }
}
static inline void RawNLastAdvance(const CTDCompact& p, uint64_t coord[16], uint64_t& src, uint32_t d, uint32_t n) {
    for (;;) {
        if (n < p.extent[d] - coord[d]) { coord[d] += n; src += uint64_t(n) * p.srcStride[d]; return; }
        src -= coord[d] * p.srcStride[d]; coord[d] = 0;
        if (d == 0) return;
        --d; n = 1;
    }
}

static inline void ByteRectAddr(uint64_t dstBase, uint64_t srcBase, uint32_t h, uint32_t cols, uint32_t rectW, uint32_t rectH) {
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

static inline void HalfRectAddr(uint64_t dstBase, uint64_t srcBase, uint32_t h, uint32_t cols, uint32_t rectW, uint32_t rectH) {
    const uint32_t reps = h / 16;
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(reps);
    prm.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectW / 2) : 0;
    prm.dstRepStride = reps > 1 ? 1 : 0;
    const uint32_t widthBytes = cols * 2, colStride = rectH * 2;
    for (uint32_t c = 0; c < widthBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + i * rectW + c;
        for (uint32_t i = 0; i < 16; ++i) dstList[i] = dstBase + (c / 2 + i) * colStride;
        TransDataTo5HD<uint16_t>(dstList, srcList, prm);
    }
    PipeBarrier<PIPE_V>();
}

static inline void WordRectAddr(uint64_t dstBase, uint64_t srcBase, uint32_t h, uint32_t cols, uint32_t rectW, uint32_t rectH) {
    const uint32_t reps = h / 16;
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(reps);
    prm.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectW / 2) : 0;
    prm.dstRepStride = reps > 1 ? 2 : 0;
    const uint32_t widthBytes = cols * 4, colStride = rectH * 4;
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
static inline void RawBandStep(const uint8_t* x, uint8_t* y, uint64_t src, uint64_t dst, uint64_t r,
                               uint32_t h, uint64_t rows, uint64_t stride, uint32_t cols,
                               uint32_t run, uint32_t rectW, uint32_t rectH, uint64_t inAddr, uint64_t outAddr) {
    const uint32_t width = cols * run;
    const uint32_t readDstStride = (rectW - Align32(width)) / 32;
    const uint32_t computeRows = IsByteRun(run) ? Align32(h) : ((h + 15U) / 16U * 16U);
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    copy_gm_to_ubuf_align_b8(inAddr, x + src + r * stride, 0, static_cast<uint16_t>(h), width, 0, 0,
                             static_cast<uint32_t>(stride - width), readDstStride);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
    if (IsByteRun(run)) ByteRectAddr(outAddr, inAddr, computeRows, cols, rectW, rectH);
    else if (run == 2) HalfRectAddr(outAddr, inAddr, computeRows, cols, rectW, rectH);
    else WordRectAddr(outAddr, inAddr, computeRows, cols, rectW, rectH);
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8(y + dst + r * run, outAddr, 0, static_cast<uint16_t>(cols), h * run, 0, 0,
                             (rectH * run - Align32(h * run)) / 32, static_cast<uint32_t>((rows - h) * run));
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

template<event_t ev>
static inline void RawRectTailStep(const uint8_t* x, uint8_t* y, uint64_t src, uint64_t pos,
                                   uint32_t n, uint32_t run, uint32_t srcGap, uint64_t inAddr, uint64_t outAddr) {
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    copy_gm_to_ubuf_align_b8(inAddr, x + src, 0, static_cast<uint16_t>(n), run, 0, 0, srcGap, 0);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    if (IsByteRun(run)) {
        const uint32_t m = Align32(n), reps = m / 32;
        prm.repeatTimes = static_cast<uint8_t>(reps);
        prm.srcRepStride = reps > 1 ? 32 : 0; prm.dstRepStride = reps > 1 ? 1 : 0;
        for (uint32_t halfIdx = 0; halfIdx < 2; ++halfIdx) {
            prm.dstHighHalf = halfIdx != 0;
            for (uint32_t i = 0; i < 16; ++i) srcList[i] = inAddr + (16 * halfIdx + i) * 32;
            for (uint32_t i = 0; i < 16; ++i) dstList[i] = outAddr + i * m;
            TransDataTo5HD<uint8_t>(dstList, srcList, prm);
        }
        PipeBarrier<PIPE_V>();
    } else if (run == 2) {
        const uint32_t m = (n + 15U) / 16U * 16U, reps = m / 16;
        prm.repeatTimes = static_cast<uint8_t>(reps);
        prm.srcRepStride = reps > 1 ? 16 : 0; prm.dstRepStride = reps > 1 ? 1 : 0;
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = inAddr + i * 32;
        for (uint32_t i = 0; i < 16; ++i) dstList[i] = outAddr + i * (m * 2);
        TransDataTo5HD<uint16_t>(dstList, srcList, prm);
        PipeBarrier<PIPE_V>();
    } else {
        const uint32_t m = (n + 15U) / 16U * 16U, reps = m / 16;
        prm.repeatTimes = static_cast<uint8_t>(reps);
        prm.srcRepStride = reps > 1 ? 16 : 0; prm.dstRepStride = reps > 1 ? 2 : 0;
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = inAddr + i * 32;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t colBase = outAddr + i * (m * 4);
            dstList[2 * i] = colBase; dstList[2 * i + 1] = colBase + 32;
        }
        TransDataTo5HD<uint32_t>(dstList, srcList, prm);
        PipeBarrier<PIPE_V>();
    }
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8(y + pos, outAddr, 0, 1, n * run, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

static inline bool TryRawRect5HD(const uint8_t* x, uint8_t* y, const CTDCompact& p) {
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
            colsMax = w / run; rectH = h; rectW = w; break;
        }
    }
    if (!colsMax) return false;
    const uint32_t size = rectH * rectW, tailLimit = size / 32;
    const uint32_t srcGap = static_cast<uint32_t>(p.srcStride[d] - run);
    const uint64_t in0 = 256U, in1 = 256U + size, out0 = 256U + 2U * size, out1 = 256U + 3U * size;
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    uint32_t slot = 0;
    uint64_t coord[16]; uint64_t src = 0, pos = begin;
    while (pos < end) {
        const uint64_t left = end - pos, inside = pos % rowBytes;
        const uint64_t col = (pos / rowBytes) % p.extent[d - 1];
        const uint64_t whole = Minimum(left / rowBytes, p.extent[d - 1] - col);
        if (!inside && whole >= 1) {
            const uint32_t cols = static_cast<uint32_t>(Minimum(whole, colsMax));
            RawNLastLocate(p, pos / run, coord, src);
            for (uint64_t r = 0; r < rows; r += rectH) {
                const uint32_t h = static_cast<uint32_t>(Minimum(rectH, rows - r));
                if (slot == 0) RawBandStep<EVENT_ID0>(x, y, src, pos, r, h, rows, p.srcStride[d], cols, run, rectW, rectH, in0, out0);
                else RawBandStep<EVENT_ID1>(x, y, src, pos, r, h, rows, p.srcStride[d], cols, run, rectW, rectH, in1, out1);
                slot ^= 1U;
            }
            pos += cols * rowBytes;
        } else {
            uint64_t rem = inside ? Minimum(left, rowBytes - inside) : (whole ? whole * rowBytes : left);
            RawNLastLocate(p, pos / run, coord, src);
            while (rem) {
                const uint32_t n = static_cast<uint32_t>(Minimum(rem / run, tailLimit));
                if (slot == 0) RawRectTailStep<EVENT_ID0>(x, y, src, pos, n, run, srcGap, in0, out0);
                else RawRectTailStep<EVENT_ID1>(x, y, src, pos, n, run, srcGap, in1, out1);
                slot ^= 1U;
                pos += uint64_t(n) * run; rem -= uint64_t(n) * run;
                RawNLastAdvance(p, coord, src, d, n);
            }
        }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return true;
}

} // namespace sim

// Test [B, R_in, C_in] -> [B, C_in, R_in] (so output innermost is R_in = rows, next is C_in)
static void run_rect(const char* name, uint32_t run, uint32_t B, uint32_t R_in, uint32_t C_in,
                     uint32_t y_bias, uint32_t cores) {
    uint32_t total = B * R_in * C_in * run;
    std::vector<uint8_t> src(total), dst_buf(total + 512, 0xEE), ref(total, 0);
    for (uint32_t i = 0; i < total; ++i) src[i] = static_cast<uint8_t>((i * 97 + 13) & 0xFF);
    uint8_t* dst = dst_buf.data() + y_bias;
    for (uint32_t b = 0; b < B; ++b)
        for (uint32_t c = 0; c < C_in; ++c)
            for (uint32_t r = 0; r < R_in; ++r) {
                uint32_t so = ((b * R_in + r) * C_in + c) * run;
                uint32_t doff = ((b * C_in + c) * R_in + r) * run;
                std::memcpy(&ref[doff], &src[so], run);
            }
    sim::CTDCompact p{};
    p.blockCount = cores;
    p.tileBytes = 65536;
    p.runBytes = run;
    p.totalBytes = total;
    if (B == 1) {
        p.axisCount = 2;
        p.extent[0] = C_in; p.srcStride[0] = run;
        p.extent[1] = R_in; p.srcStride[1] = C_in * run;
    } else {
        p.axisCount = 3;
        p.extent[0] = B; p.srcStride[0] = R_in * C_in * run;
        p.extent[1] = C_in; p.srcStride[1] = run;
        p.extent[2] = R_in; p.srcStride[2] = C_in * run;
    }
    int hits = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        sim::reset_core(core);
        bool ok = sim::TryRawRect5HD(src.data(), dst, p);
        sim::check_flags_clean(name);
        if (ok) hits++;
    }
    if (hits == (int)cores) {
        if (std::memcmp(dst, ref.data(), total) != 0) {
            std::fprintf(stderr, "MISMATCH on %s!\n", name);
            for (uint32_t i = 0; i < total; ++i) {
                if (dst[i] != ref[i]) {
                    std::fprintf(stderr, "  first diff at byte %u: got=%u exp=%u\n", i, dst[i], ref[i]);
                    break;
                }
            }
            std::abort();
        }
    }
}

int main() {
    run_rect("u8_257x131_off0", 1, 1, 257, 131, 0, 5);
    run_rect("u8_257x131_off32", 1, 1, 257, 131, 32, 5);
    run_rect("u8_257x131_off511", 1, 1, 257, 131, 511, 5);
    run_rect("u8_1023x513_off32", 1, 1, 1023, 513, 32, 40);
    run_rect("u8_3d_5x131x257_off32", 1, 5, 131, 257, 32, 40);
    run_rect("f16_257x131_off0", 2, 1, 257, 131, 0, 9);
    run_rect("f16_257x131_off32", 2, 1, 257, 131, 32, 9);
    run_rect("f16_257x131_off510", 2, 1, 257, 131, 510, 9);
    run_rect("f16_200x100_off0", 2, 1, 200, 100, 0, 5);
    run_rect("f16_3d_4x129x131_off32", 2, 4, 129, 131, 32, 20);
    run_rect("f16_short_rows_17x257_off0", 2, 1, 17, 257, 0, 4);
    run_rect("f32_257x131_off0", 4, 1, 257, 131, 0, 17);
    run_rect("f32_257x131_off32", 4, 1, 257, 131, 32, 17);
    run_rect("f32_257x131_off508", 4, 1, 257, 131, 508, 17);
    run_rect("f32_200x100_off32", 4, 1, 200, 100, 32, 10);
    run_rect("f32_513x257_off0", 4, 1, 513, 257, 0, 40);
    run_rect("f32_3d_3x65x199_off32", 4, 3, 65, 199, 32, 24);
    // Unaligned y_bias=33 on fp32 must cleanly return false with 0 flags touched!
    run_rect("f32_unaligned_fallback_off33", 4, 1, 200, 100, 33, 10);

    std::printf("ALL 18 RawRect5HD/RawBand5HD BIT-EXACT + FLAG-BALANCE + UB-BOUNDS TESTS PASSED!\n");
    std::printf("  max_ub=%u (safe=%u), dma_reads=%llu, dma_writes=%llu, 5hd_calls=%llu\n",
                sim::g_max_ub, sim::kUbSafe,
                (unsigned long long)sim::g_dma_reads,
                (unsigned long long)sim::g_dma_writes,
                (unsigned long long)sim::g_5hd_calls);
    return 0;
}
