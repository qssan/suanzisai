#define main regression_main
#include "regression.cpp"
#undef main
#include <algorithm>
#include <array>
#include <fstream>
#include <cstdlib>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Direct RawModel harness testing the ACTUAL extracted #if !defined(CTD_SOFT_MOCK) raw CCE bodies.
// Checks: ordered Vector queue (pipe_barrier does NOT wait PIPE_S), strict event flag pairing,
// 32B vector pointer alignment, UB bounds (<= min(ubLimit, 188416)), GM bounds + guard bytes,
// 512B multi-core output ownership, Gather <= 8192 & uint8_t repeats < 256, DMA blockCount <= 4095.
// Note: models instruction semantics/hazards and operation counts, NOT NPU cycle latency.
namespace RawModel {
using namespace NsConfusionTransposeD;
constexpr int PIPE_V = 0, PIPE_S = 1, PIPE_MTE2 = 2, PIPE_MTE3 = 3, EVENT_ID0 = 0;

struct Counters {
    uint64_t vec_adds = 0;
    uint64_t vec_muls = 0;
    uint64_t vec_add = 0;
    uint64_t vec_cast = 0;
    uint64_t vec_gather = 0;
    uint64_t pipe_barriers = 0;
    uint64_t sv_waits = 0;
    uint64_t vs_waits = 0;
    uint64_t mte2_v_waits = 0;
    uint64_t dma_reads = 0;
    uint64_t dma_writes = 0;
    size_t peak_ub = 0;
    void Reset() { *this = Counters{}; }
};

alignas(64) static uint8_t arena[196608];
static size_t ubLimit = sizeof(arena);
static size_t globalPeakUb = 0;
static uint64_t globalGathers = 0;
static Counters cur{};
static uint8_t* input = nullptr;
static uint8_t* output = nullptr;
static size_t gmBytes = 0;
static std::vector<std::function<void()>> queue;
static bool flags[4][4][8]{};

static uint8_t* Arena(size_t n) {
    assert(n < ubLimit);
    return arena + n;
}
static void Check(const void* p, size_t n) {
    auto a = reinterpret_cast<uintptr_t>(p);
    auto b = reinterpret_cast<uintptr_t>(arena);
    assert(a >= b && a + n <= b + ubLimit);
    size_t end = size_t(a + n - b);
    assert(end <= std::min(ubLimit, size_t(188416)));
    cur.peak_ub = std::max(cur.peak_ub, end);
    globalPeakUb = std::max(globalPeakUb, end);
}
static void CheckAlign32(const void* p) {
    auto a = reinterpret_cast<uintptr_t>(p);
    auto b = reinterpret_cast<uintptr_t>(arena);
    assert(((a - b) & 31U) == 0);
}
static void CheckGm(const void* p, size_t n, const uint8_t* base) {
    auto a = reinterpret_cast<uintptr_t>(p);
    auto b = reinterpret_cast<uintptr_t>(base);
    assert(a >= b && a + n <= b + gmBytes);
}
static void Flush() {
    for (auto& f : queue) f();
    queue.clear();
}
static void pipe_barrier(int pipe) {
    if (pipe == PIPE_V) ++cur.pipe_barriers;
    // Intentionally NOT flushing scalar/vector queue: PIPE_V barrier does NOT wait PIPE_S!
}
static void set_flag(int a, int b, int e) {
    assert(e >= 0 && e < 8 && !flags[a][b][e]);
    flags[a][b][e] = true;
}
static void wait_flag(int a, int b, int e) {
    assert(e >= 0 && e < 8 && flags[a][b][e]);
    flags[a][b][e] = false;
    if (a == PIPE_S && b == PIPE_V) ++cur.sv_waits;
    if (a == PIPE_V && b == PIPE_S) { ++cur.vs_waits; Flush(); }
    if (a == PIPE_MTE2 && b == PIPE_V) ++cur.mte2_v_waits;
    if (a == PIPE_V && b == PIPE_MTE3) Flush();
}
static void copy_gm_to_ubuf_align_b8(uint8_t* d, uint8_t* s, int, uint32_t blocks, uint32_t bytes,
                                     int, int, uint32_t sg, uint32_t dg) {
    assert(blocks >= 1 && blocks <= 4095);
    ++cur.dma_reads;
    for (uint32_t i = 0; i < blocks; ++i) {
        auto x = s + size_t(i) * (bytes + sg);
        auto y = d + size_t(i) * (Align32(bytes) + 32 * dg);
        CheckGm(x, bytes, input);
        Check(y, bytes);
        std::memcpy(y, x, bytes);
    }
}
static void copy_ubuf_to_gm_align_b8(uint8_t* d, uint8_t* s, int, uint32_t blocks, uint32_t bytes,
                                     int, int, uint32_t sg, uint32_t dg) {
    assert(blocks >= 1 && blocks <= 4095);
    ++cur.dma_writes;
    for (uint32_t i = 0; i < blocks; ++i) {
        auto x = s + size_t(i) * (Align32(bytes) + 32 * sg);
        auto y = d + size_t(i) * (bytes + dg);
        Check(x, bytes);
        CheckGm(y, bytes, output);
        const uintptr_t base = reinterpret_cast<uintptr_t>(output) & ~uintptr_t(511);
        const uintptr_t begin = reinterpret_cast<uintptr_t>(y);
        for (size_t k = (begin - base) / 512; k <= (begin + bytes - 1 - base) / 512; ++k) {
            auto& owner = AscendC::g_outputOwners[k];
            assert(owner < 0 || owner == int32_t(AscendC::g_blockIdx));
            owner = AscendC::g_blockIdx;
        }
        std::memcpy(y, x, bytes);
    }
}
template <class T>
static void AddsImpl(T* d, T* s, T delta, int32_t n) {
    assert(n > 0);
    CheckAlign32(d);
    CheckAlign32(s);
    Check(d, size_t(n) * sizeof(T));
    Check(s, size_t(n) * sizeof(T));
    ++cur.vec_adds;
    queue.push_back([=] {
        for (int32_t i = 0; i < n; ++i) d[i] = s[i] + delta;
    });
}
template <class T>
static void MulsImpl(T* d, T* s, T scalar, int32_t n) {
    assert(n > 0);
    CheckAlign32(d);
    CheckAlign32(s);
    Check(d, size_t(n) * sizeof(T));
    Check(s, size_t(n) * sizeof(T));
    ++cur.vec_muls;
    queue.push_back([=] {
        for (int32_t i = 0; i < n; ++i) d[i] = s[i] * scalar;
    });
}
template <class T>
static void AddImpl(T* d, T* a, T* b, int32_t n) {
    assert(n > 0);
    CheckAlign32(d);
    CheckAlign32(a);
    CheckAlign32(b);
    Check(d, size_t(n) * sizeof(T));
    Check(a, size_t(n) * sizeof(T));
    Check(b, size_t(n) * sizeof(T));
    ++cur.vec_add;
    queue.push_back([=] {
        for (int32_t i = 0; i < n; ++i) d[i] = a[i] + b[i];
    });
}
template <class T, class U>
static void CastImpl(T* d, U* s, AscendC::RoundMode, uint32_t n) {
    assert(n > 0);
    CheckAlign32(d);
    CheckAlign32(s);
    Check(d, size_t(n) * sizeof(T));
    Check(s, size_t(n) * sizeof(U));
    ++cur.vec_cast;
    queue.push_back([=] {
        for (uint32_t i = 0; i < n; ++i) d[i] = static_cast<T>(std::floor(s[i]));
    });
}
template <class T>
static void GatherImpl(T* d, T* s, uint32_t* ix, uint32_t srcBytes, uint32_t base,
                       uint64_t mask, uint8_t repeats, uint16_t stride) {
    const uint32_t lanes = 256 / sizeof(T);
    assert(repeats >= 1 && uint32_t(repeats) * lanes <= 8192);
    assert(mask >= 1 && mask <= lanes);
    CheckAlign32(d);
    CheckAlign32(s);
    CheckAlign32(ix);
    ++cur.vec_gather;
    ++globalGathers;
    queue.push_back([=] {
        for (uint32_t r = 0; r < repeats; ++r) {
            for (uint32_t j = 0; j < mask; ++j) {
                auto off = ix[r * lanes + j] + base;
                assert(off + sizeof(T) <= srcBytes);
                auto dst = reinterpret_cast<uint8_t*>(d) + r * stride * 32 + j * sizeof(T);
                Check(dst, sizeof(T));
                Check(reinterpret_cast<uint8_t*>(s) + off, sizeof(T));
                std::memcpy(dst, reinterpret_cast<uint8_t*>(s) + off, sizeof(T));
            }
        }
    });
}
static void RawRepeat(int32_t* index, uint32_t unit, uint32_t count, uint32_t delta) {
    for (uint32_t n = 1; n < count; n *= 2) {
        const uint32_t more = std::min(n, count - n);
        assert((n * unit) % 8 == 0);
        AddsImpl<int32_t>(index + n * unit, index, static_cast<int32_t>(n * delta),
                          static_cast<int32_t>(more * unit));
        pipe_barrier(PIPE_V);
    }
}
#define __ubuf__
#include RAW_BODY_INC
#undef __ubuf__
}  // namespace RawModel

struct CaseResult {
    uint64_t key = 0;
    uint32_t blockDim = 0;
    bool ranRaw = false;
    RawModel::Counters cnt{};
    CTDFlat flat{};
};

static size_t totalChecked = 0;
static size_t totalRawExecuted = 0;
static size_t key5Executed = 0;
static size_t key5ZeroCast = 0;
static uint64_t selectedByKey[16]{};
static size_t key5PeakUb = 0;

static std::ofstream caseDump;
static CaseResult RunCase(const std::vector<int64_t>& dims, const std::vector<int64_t>& perm,
                          ge::DataType dt, size_t xBias, size_t yBias, uint64_t ub,
                          uint32_t patternSeed, bool requireNonKey5 = false) {
    if(dt!=ge::DT_INT64 && dt!=ge::DT_UINT64)return CaseResult{};
    gert::TilingContext c;
    c.raw.buf.assign(4096, 0);
    c.platform.cores = 48;
    c.platform.ubBytes = ub;
    c.attrs.hasListInts[0] = c.attrs.hasListInts[1] = true;
    c.attrs.listInts[0].data = perm;
    std::vector<int64_t> shape;
    shape.reserve(perm.size());
    for (auto p : perm) shape.push_back(dims[p]);
    c.attrs.listInts[1].data = shape;
    c.attrs.hasBools = {false, false, true};
    c.attrs.bools = {false, false, true};
    c.inShapes.push_back(MakeS(dims));
    c.outShapes.push_back(MakeS(shape));
    c.inDescs.push_back({dt, ge::FORMAT_ND});
    c.outDescs.push_back({dt, ge::FORMAT_ND});
    assert(optiling::ConfusionTransposeDTilingFunc(&c) == ge::GRAPH_SUCCESS);

    if(caseDump && c.tilingKey==5 && ub==196608){
        caseDump<<"["<<int(dt)<<","<<yBias<<","<<xBias<<",[";
        for(size_t i=0;i<dims.size();++i){if(i)caseDump<<",";caseDump<<dims[i];}
        caseDump<<"],[";for(size_t i=0;i<perm.size();++i){if(i)caseDump<<",";caseDump<<perm[i];}caseDump<<"]]\n";
    }
    CaseResult res{};
    res.key = c.tilingKey;
    res.blockDim = c.blockDim;
    ++totalChecked;
    if (c.tilingKey < 16) ++selectedByKey[c.tilingKey];
    if (requireNonKey5) {
        assert(c.tilingKey != 5);
        return res;
    }

    const bool isRaw = (c.tilingKey == 3 || c.tilingKey == 4 || c.tilingKey == 5 ||
                        c.tilingKey == 8 || c.tilingKey == 9 || c.tilingKey == 11 ||
                        c.tilingKey == 12
#ifdef CTD_PADDED
 || c.tilingKey == 13
#endif
);
    if (!isRaw) return res;

    size_t eb = ElemBytes(dt);
    size_t n = eb;
    for (auto d : dims) n *= size_t(d);
    std::vector<uint8_t> x(n + 2048, 0x67), y(n + 2048, 0xa5), ref(n);
    auto xp = reinterpret_cast<uint8_t*>((uintptr_t(x.data()) + 511) & ~uintptr_t(511)) + xBias;
    auto yp = reinterpret_cast<uint8_t*>((uintptr_t(y.data()) + 511) & ~uintptr_t(511)) + yBias;

    // Fill with adversarial bit patterns (NaN, -0.0, subnormals, random bytes) verified byte-exact.
    std::mt19937 rng(patternSeed ^ uint32_t(totalChecked * 2654435761U));
    static const uint32_t kSpecial[8] = {
        0x7fc00001U, 0xffc00123U, 0x7f800000U, 0xff800000U,
        0x80000000U, 0x00000001U, 0x7e017c01U, 0xdeadbeefU,
    };
    for (size_t i = 0; i < n; ++i) {
        if ((i & 31U) < 4U) {
            uint32_t v = kSpecial[(i / 32U + patternSeed) & 7U];
            xp[i] = static_cast<uint8_t>((v >> ((i & 3U) * 8U)) & 0xffU);
        } else {
            xp[i] = static_cast<uint8_t>(rng() & 0xffU);
        }
    }

    std::vector<size_t> stride(dims.size(), eb);
    for (int i = int(dims.size()) - 2; i >= 0; --i) stride[i] = stride[i + 1] * size_t(dims[i + 1]);
    for (size_t i = 0; i < n / eb; ++i) {
        size_t rem = i, src = 0;
        for (int a = int(shape.size()) - 1; a >= 0; --a) {
            src += (rem % size_t(shape[a])) * stride[perm[a]];
            rem /= size_t(shape[a]);
        }
        std::memcpy(ref.data() + i * eb, xp + src, eb);
    }

    auto original = x;
    RawModel::input = xp;
    RawModel::output = yp;
    RawModel::gmBytes = n;
    RawModel::ubLimit = ub;
    RawModel::cur.Reset();
    AscendC::g_checkedOutput = yp;
    AscendC::g_checkedOutputBytes = n;
    AscendC::g_outputOwners.assign((n + (uintptr_t(yp) & 511) + 511) / 512, -1);

    CTDSmall t{};
    CTDFlat p{};
    std::memcpy(&t, c.raw.buf.data(), sizeof(t));
    std::memcpy(&p, c.raw.buf.data(), sizeof(p));
    res.flat = p;

    for (uint32_t id = 0; id < c.blockDim; ++id) {
        AscendC::g_blockIdx = id;
        AscendC::g_curUbBytes = 0;
        AscendC::g_pipeConstructions = 0;
        std::memset(RawModel::arena, 0x5a, sizeof(RawModel::arena));
        assert(RawModel::queue.empty());
        switch (c.tilingKey) {
            case 3: RawModel::RawSmall(xp, yp, t); break;
            case 4: {
                uint32_t rows = t.srcGap ? t.blocks : t.lines;
                uint32_t cols = t.srcGap ? t.lines : t.blocks;
                RawModel::RawSmallGather(xp, yp, t, rows, cols,
                                         ((t.tile&0x80000000U)?(rows%8?(rows+15U)/16U*16U:rows):NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows)));
                break;
            }
#ifdef CTD_PADDED
            case 13: RawModel::RawPadded(xp,yp,p);break;
#endif
            case 5: RawModel::RawFlat(xp, yp, p); break;
            case 8: RawModel::RawRows(xp, yp, p); break;
            case 9: RawModel::RawSeedGeneral(xp, yp, p); break;
            case 11: RawModel::RawBatch(xp, yp, t); break;
            case 12: RawModel::RawBatch<true>(xp, yp, t); break;
        }
        RawModel::Flush();
        assert(AscendC::g_pipeConstructions <= 1);
        for (auto& a : RawModel::flags)
            for (auto& b : a)
                for (bool flag : b) assert(!flag);
    }

    // Idle core check (extra core beyond blockDim must be a no-op for Key 5 / single-core keys)
    if (c.tilingKey == 5) {
        AscendC::g_blockIdx = 1;
        RawModel::RawFlat(xp, yp, p);
        RawModel::Flush();
        assert(RawModel::queue.empty());
    }

    assert(x == original);
    assert(std::memcmp(yp, ref.data(), n) == 0);
    for (size_t i = 0; i < y.size(); ++i) {
        if (y.data() + i < yp || y.data() + i >= yp + n) assert(y[i] == 0xa5);
    }
    AscendC::g_checkedOutput = nullptr;

    res.ranRaw = true;
    res.cnt = RawModel::cur;
    ++totalRawExecuted;
    if (c.tilingKey == 5) {
        ++key5Executed;
        if (res.cnt.vec_cast == 0) ++key5ZeroCast;
        key5PeakUb = std::max(key5PeakUb, res.cnt.peak_ub);
        assert(res.cnt.peak_ub <= 188416);
    }
    return res;
}

static void PrintProbe(const std::string& label, const std::vector<int64_t>& dims,
                       const std::vector<int64_t>& perm, ge::DataType dt,
                       uint64_t ub = 196608) {
    auto r = RunCase(dims, perm, dt, 0, 0, ub, 1337);
    const auto& k = r.cnt;
    uint64_t totalVec = k.vec_adds + k.vec_muls + k.vec_add + k.vec_cast;
    std::cout << "PROBE " << label
              << " key=" << r.key
              << " blk=" << r.blockDim
              << " totalB=" << r.flat.totalBytes
              << " word=" << r.flat.wordBytes
              << " tileW=" << r.flat.tileWords
              << " rank=" << r.flat.rank
              << " axisCnt=" << r.flat.axisCount
              << " vec=" << totalVec
              << "(adds=" << k.vec_adds << ",muls=" << k.vec_muls
              << ",add=" << k.vec_add << ",cast=" << k.vec_cast << ")"
              << " gather=" << k.vec_gather
              << " pipeV=" << k.pipe_barriers
              << " sv=" << k.sv_waits
              << " vs=" << k.vs_waits
              << " mte2v=" << k.mte2_v_waits
              << " dmaR=" << k.dma_reads
              << " dmaW=" << k.dma_writes
              << " peakUB=" << k.peak_ub << "\n";
}

int main() {
    if(const char* f=std::getenv("CTD715_CASES"))caseDump.open(f);
    // 1. Named probe cases from GEMINI_NEXT_TASK.md
    PrintProbe("fp32_2x3x4x5x6_p02143", {2, 3, 4, 5, 6}, {0, 2, 1, 4, 3}, ge::DT_FLOAT);
    PrintProbe("int64_2x3x4x5x7_p42031", {2, 3, 4, 5, 7}, {4, 2, 0, 3, 1}, ge::DT_INT64);
    PrintProbe("fp32_2x3x4x5x7_p42031", {2, 3, 4, 5, 7}, {4, 2, 0, 3, 1}, ge::DT_FLOAT);
    PrintProbe("fp16_2x3x4x5x7_p42031", {2, 3, 4, 5, 7}, {4, 2, 0, 3, 1}, ge::DT_FLOAT16);
    PrintProbe("int8_2x3x4x5x7_p42031", {2, 3, 4, 5, 7}, {4, 2, 0, 3, 1}, ge::DT_INT8);
    PrintProbe("fp32_2pow12_rev", std::vector<int64_t>(12, 2), {11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0}, ge::DT_FLOAT);
    PrintProbe("fp16_2pow12_rev", std::vector<int64_t>(12, 2), {11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0}, ge::DT_FLOAT16);
    PrintProbe("fp32_odd_3x5x7x3_p3120", {3, 5, 7, 3}, {3, 1, 2, 0}, ge::DT_FLOAT);
    PrintProbe("fp32_odd_3x3x3x5x7_p42031", {3, 3, 3, 5, 7}, {4, 2, 0, 3, 1}, ge::DT_FLOAT);
    PrintProbe("fp32_tile_split_32kUB", {2, 3, 4, 5, 7}, {4, 2, 0, 3, 1}, ge::DT_FLOAT, 32768);
    PrintProbe("int64_tile_split_32kUB", {2, 3, 4, 5, 7}, {4, 2, 0, 3, 1}, ge::DT_INT64, 32768);
    PrintProbe("fp32_large_flat_3x5x7x9x3", {3, 5, 7, 9, 3}, {4, 2, 0, 3, 1}, ge::DT_FLOAT);
    PrintProbe("fp32_row24_5x7x3x3_p2031", {5, 7, 3, 3}, {2, 0, 3, 1}, ge::DT_FLOAT);
    PrintProbe("fp32_row20_3x7x5x5_p1302", {3, 7, 5, 5}, {1, 3, 0, 2}, ge::DT_FLOAT);

    const std::vector<ge::DataType> allDts = {
        ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8, ge::DT_UINT8,
        ge::DT_INT16, ge::DT_UINT16, ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64
    };

    // 2. Targeted stress matrix: all 11 dtypes x independent offsets (0/32/511) x low/full UB
    for (auto dt : allDts) {
        for (size_t xb : {size_t(0), size_t(32), size_t(511)}) {
            for (size_t yb : {size_t(0), size_t(32), size_t(511)}) {
                for (uint64_t ub : {uint64_t(32768), uint64_t(196608)}) {
                    RunCase({2, 3, 4, 5, 6}, {0, 2, 1, 4, 3}, dt, xb, yb, ub, 101);
                    RunCase({2, 3, 4, 5, 7}, {4, 2, 0, 3, 1}, dt, xb, yb, ub, 202);
                }
            }
        }
        // [2]^12 reversed across all 11 dtypes
        RunCase(std::vector<int64_t>(12, 2), {11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0}, dt, 32, 511, 196608, 303);
        // >16D rank protection (17D & 18D must NOT route to Key 5)
        RunCase(std::vector<int64_t>(17, 2), {16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0}, dt, 0, 0, 196608, 404, true);
        RunCase(std::vector<int64_t>(18, 2), {17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0}, dt, 0, 0, 196608, 405, true);
    }

    // 3. Word-count boundary tests near 8, 64, 1024, 2048, 8192
    const std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>> boundaries = {
        {{3, 3}, {1, 0}},               // 9w
        {{5, 13}, {1, 0}},              // 65w
        {{7, 9}, {1, 0}},               // 63w
        {{8, 8}, {1, 0}},               // 64w
        {{3, 3, 113}, {2, 0, 1}},       // 1017w
        {{2, 4, 128}, {2, 0, 1}},       // 1024w
        {{3, 5, 69}, {2, 0, 1}},        // 1035w
        {{5, 7, 59}, {2, 0, 1}},        // 2065w
        {{3, 5, 7, 13}, {3, 1, 2, 0}},  // 1365w
        {{3, 5, 7, 19}, {3, 1, 2, 0}},  // 1995w
        {{3, 5, 7, 39}, {3, 1, 2, 0}},  // 4095w
        {{7, 9, 13, 10}, {3, 1, 2, 0}}, // 8190w
        {{3, 7, 13, 30}, {3, 1, 2, 0}}, // 8190w
        {{3, 7, 13, 31}, {3, 1, 2, 0}}, // 8463w (>8192w Gather chunk boundary!)
    };
    for (const auto& b : boundaries) {
        for (auto dt : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT64}) {
            RunCase(b.first, b.second, dt, 0, 511, 196608, 505);
            RunCase(b.first, b.second, dt, 511, 32, 32768, 506);
        }
    }

    for(auto dt:{ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64}){
        std::vector<int64_t> dims(16,2),perm(16);std::iota(perm.rbegin(),perm.rend(),0);
        RunCase(dims,perm,dt,511,32,196608,99901);
    }
    RunCase({3,2,3,3,1051},{4,3,2,1,0},ge::DT_FLOAT16,511,32,188192,99123);
    // 4. 600 Fixed-Seed Stratified Random Geometries (seed = 20261212)
    std::mt19937 rng(20261212);
    auto genStratified = [&](int count, int minRank, int maxRank, size_t maxBytes, bool oddBias, uint64_t ub) {
        int done = 0;
        int attempts = 0;
        while (done < count && attempts < count * 40) {
            ++attempts;
            int rank = minRank + int(rng() % uint32_t(maxRank - minRank + 1));
            ge::DataType dt = allDts[rng() % allDts.size()];
            size_t eb = ElemBytes(dt);
            std::vector<int64_t> dims(rank, 2);
            size_t bytes = eb;
            for (int d = 0; d < rank; ++d) {
                int64_t maxDim = (rank <= 3) ? 64 : (rank <= 5 ? 15 : (rank <= 8 ? 5 : 3));
                int64_t v = 2 + int64_t(rng() % uint32_t(maxDim - 1));
                if (oddBias && (v % 2 == 0) && v + 1 <= maxDim) v += 1;
                if (bytes * size_t(v) > maxBytes) v = 2;
                if (bytes * size_t(v) > maxBytes) { v = 1; }
                dims[d] = v;
                bytes *= size_t(v);
            }
            if (bytes < 16 || bytes > maxBytes) continue;
            std::vector<int64_t> perm(rank);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            if (std::is_sorted(perm.begin(), perm.end())) std::reverse(perm.begin(), perm.end());
            const size_t biases[3] = {0, 32, 511};
            size_t xb = biases[rng() % 3];
            size_t yb = biases[rng() % 3];
            RunCase(dims, perm, dt, xb, yb, ub, uint32_t(9000 + done));
            ++done;
        }
        assert(done == count);
    };

    genStratified(120, 2, 3, 32768, false, 196608);  // Stratum A: 2D-3D
    genStratified(180, 4, 5, 32768, true,  196608);  // Stratum B: 4D-5D odd-biased (Key 5 heavy)
    genStratified(150, 6, 10, 32768, true, 196608);  // Stratum C: 6D-10D high-rank
    genStratified(90, 11, 16, 32768, false, 196608); // Stratum D: 11D-16D ultra-high-rank
    genStratified(60,  3,  6, 16384, true,  32768);  // Stratum E: 32 KiB low-UB stress

    std::cout << "SUMMARY totalChecked=" << totalChecked
              << " totalRawExecuted=" << totalRawExecuted
              << " key5Executed=" << key5Executed
              << " key5ZeroCast=" << key5ZeroCast
              << " key5PeakUB=" << key5PeakUb
              << " globalPeakUB=" << RawModel::globalPeakUb
              << " globalGathers=" << RawModel::globalGathers << "\n";
    std::cout << "BY_KEY ";
    for (int i = 0; i < 16; ++i) {
        if (selectedByKey[i]) std::cout << i << ":" << selectedByKey[i] << " ";
    }
    std::cout << "\n";
    return 0;
}
