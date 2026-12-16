#define main regression_main
#include "regression.cpp"
#undef main
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Direct RawModel + Real Key 10 ByteGather Execution Harness for V7.16 candidates.
// - Keys 3/4/5/8/9/11/12: executes the ACTUAL extracted #if !defined(CTD_SOFT_MOCK) raw CCE body.
// - Key 10 (ByteGather): executes the ACTUAL NsConfusionTransposeD::ByteGather body byte-exact!
// - Reports routed vs actually-executed counts separately.
// - Models instruction semantics/hazards/counts and UB peaks, NOT NPU cycle latency.
namespace RawModel {
using namespace NsConfusionTransposeD;
constexpr int PIPE_V = 0, PIPE_S = 1, PIPE_MTE2 = 2, PIPE_MTE3 = 3, EVENT_ID0 = 0;

struct Counters {
    uint64_t vec_adds = 0;
    uint64_t vec_muls = 0;
    uint64_t vec_add = 0;
    uint64_t vec_cast = 0;
    uint64_t vec_gather_calls = 0;
    uint64_t vec_gather_elems = 0;
    uint64_t pipe_barriers = 0;
    uint64_t sv_waits = 0;
    uint64_t vs_waits = 0;
    uint64_t dma_reads = 0;
    uint64_t dma_writes = 0;
    uint64_t dma_write_blocks = 0;
    size_t peak_ub = 0;
    void Reset() { *this = Counters{}; }
};

alignas(64) static uint8_t arena[196608];
static size_t ubLimit = sizeof(arena);
static size_t globalPeakUb = 0;
static Counters cur{};
static uint8_t* input = nullptr;
static uint8_t* output = nullptr;
static size_t gmBytes = 0;
static std::vector<std::function<void()>> queue;
static bool flags[4][4][8]{};

static uint8_t* Arena(size_t n) { assert(n < ubLimit); return arena + n; }
static void Check(const void* p, size_t n) {
    auto a = reinterpret_cast<uintptr_t>(p);
    auto b = reinterpret_cast<uintptr_t>(arena);
    assert(a >= b && a + n <= b + ubLimit);
    size_t end = size_t(a + n - b);
    assert(end <= 188416);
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
static void Flush() { for (auto& f : queue) f(); queue.clear(); }
static void pipe_barrier(int pipe) { if (pipe == PIPE_V) ++cur.pipe_barriers; }
static void set_flag(int a, int b, int e) { assert(e >= 0 && e < 8 && !flags[a][b][e]); flags[a][b][e] = true; }
static void wait_flag(int a, int b, int e) {
    assert(e >= 0 && e < 8 && flags[a][b][e]);
    flags[a][b][e] = false;
    if (a == PIPE_S && b == PIPE_V) ++cur.sv_waits;
    if (a == PIPE_V && b == PIPE_S) { ++cur.vs_waits; Flush(); }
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
    cur.dma_write_blocks += blocks;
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
    assert(n > 0); CheckAlign32(d); CheckAlign32(s);
    Check(d, size_t(n) * sizeof(T)); Check(s, size_t(n) * sizeof(T));
    ++cur.vec_adds;
    queue.push_back([=] { for (int32_t i = 0; i < n; ++i) d[i] = s[i] + delta; });
}
template <class T>
static void MulsImpl(T* d, T* s, T scalar, int32_t n) {
    assert(n > 0); CheckAlign32(d); CheckAlign32(s);
    Check(d, size_t(n) * sizeof(T)); Check(s, size_t(n) * sizeof(T));
    ++cur.vec_muls;
    queue.push_back([=] { for (int32_t i = 0; i < n; ++i) d[i] = s[i] * scalar; });
}
template <class T>
static void AddImpl(T* d, T* a, T* b, int32_t n) {
    assert(n > 0); CheckAlign32(d); CheckAlign32(a); CheckAlign32(b);
    Check(d, size_t(n) * sizeof(T)); Check(a, size_t(n) * sizeof(T)); Check(b, size_t(n) * sizeof(T));
    ++cur.vec_add;
    queue.push_back([=] { for (int32_t i = 0; i < n; ++i) d[i] = a[i] + b[i]; });
}
template <class T, class U>
static void CastImpl(T* d, U* s, AscendC::RoundMode, uint32_t n) {
    assert(n > 0); CheckAlign32(d); CheckAlign32(s);
    Check(d, size_t(n) * sizeof(T)); Check(s, size_t(n) * sizeof(U));
    ++cur.vec_cast;
    queue.push_back([=] { for (uint32_t i = 0; i < n; ++i) d[i] = static_cast<T>(std::floor(s[i])); });
}
template <class T>
static void GatherImpl(T* d, T* s, uint32_t* ix, uint32_t srcBytes, uint32_t base,
                       uint64_t mask, uint8_t repeats, uint16_t stride) {
    const uint32_t lanes = 256 / sizeof(T);
    assert(repeats >= 1 && uint32_t(repeats) * lanes <= 8192);
    assert(mask >= 1 && mask <= lanes);
    CheckAlign32(d); CheckAlign32(s); CheckAlign32(ix);
    ++cur.vec_gather_calls;
    cur.vec_gather_elems += uint64_t(repeats) * mask;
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

static uint64_t routedByKey[16]{};
static uint64_t executedByKey[16]{};
static uint64_t key8CompactHits = 0;
static uint64_t key9IncHits = 0;
static uint64_t key10Kind0Exec = 0;
static uint64_t key10Kind2Exec = 0;
static size_t key8PeakUb = 0, key9PeakUb = 0, key10PeakUb = 0;

struct ExecReport {
    uint64_t key = 0;
    bool executed = false;
    CTDFlat flat{};
    RawModel::Counters cnt{};
    size_t k10Ub = 0;
};

static ExecReport RunCase(const std::vector<int64_t>& dims, const std::vector<int64_t>& perm,
                          const std::vector<int64_t>& shapeAttr, bool transposeFirst,
                          ge::DataType dt, size_t xBias, size_t yBias, uint64_t ub,
                          uint32_t seed) {
    gert::TilingContext c;
    c.raw.buf.assign(4096, 0);
    c.platform.cores = 48;
    c.platform.ubBytes = ub;
    c.attrs.hasListInts[0] = c.attrs.hasListInts[1] = true;
    c.attrs.listInts[0].data = perm;
    c.attrs.listInts[1].data = shapeAttr;
    c.attrs.hasBools = {false, false, true};
    c.attrs.bools = {false, false, transposeFirst};
    c.inShapes.push_back(MakeS(dims));
    std::vector<int64_t> outDims;
    if (transposeFirst) outDims = shapeAttr;
    else { for (auto p : perm) outDims.push_back(shapeAttr[p]); }
    c.outShapes.push_back(MakeS(outDims));
    c.inDescs.push_back({dt, ge::FORMAT_ND});
    c.outDescs.push_back({dt, ge::FORMAT_ND});
    assert(optiling::ConfusionTransposeDTilingFunc(&c) == ge::GRAPH_SUCCESS);

    ExecReport rep{};
    rep.key = c.tilingKey;
    if (c.tilingKey < 16) ++routedByKey[c.tilingKey];

    const bool isRaw = (c.tilingKey == 3 || c.tilingKey == 4 || c.tilingKey == 5 ||
                        c.tilingKey == 8 || c.tilingKey == 9 || c.tilingKey == 11 ||
                        c.tilingKey == 12 || c.tilingKey == 13);
    const bool isK10 = (c.tilingKey == 10);
    if (!isRaw && !isK10) return rep;

    size_t eb = ElemBytes(dt);
    size_t n = eb;
    for (auto d : dims) n *= size_t(d);
    std::vector<uint8_t> x(n + 2048, 0x67), y(n + 2048, 0xa5), ref(n);
    auto xp = reinterpret_cast<uint8_t*>((uintptr_t(x.data()) + 511) & ~uintptr_t(511)) + xBias;
    auto yp = reinterpret_cast<uint8_t*>((uintptr_t(y.data()) + 511) & ~uintptr_t(511)) + yBias;

    // Adversarial patterns including 0x80, 0xff, 0x00, 0x7f, NaN, and random bytes.
    std::mt19937 rng(seed);
    static const uint8_t kSpec[8] = {0x00, 0x7f, 0x80, 0xff, 0x01, 0xfe, 0xc0, 0x5a};
    for (size_t i = 0; i < n; ++i) {
        xp[i] = ((i & 7U) < 2U) ? kSpec[(i / 8U + seed) & 7U] : static_cast<uint8_t>(rng() & 0xffU);
    }

    // Reference: transposeFirst -> transpose(dims, perm) then reshape(shapeAttr);
    //            !transposeFirst -> reshape(shapeAttr) then transpose(shapeAttr, perm).
    std::vector<int64_t> srcShape = transposeFirst ? dims : shapeAttr;
    std::vector<int64_t> trShape;
    for (auto p : perm) trShape.push_back(srcShape[p]);
    std::vector<size_t> stride(srcShape.size(), eb);
    for (int i = int(srcShape.size()) - 2; i >= 0; --i) stride[i] = stride[i + 1] * size_t(srcShape[i + 1]);
    for (size_t i = 0; i < n / eb; ++i) {
        size_t rem = i, src = 0;
        for (int a = int(trShape.size()) - 1; a >= 0; --a) {
            src += (rem % size_t(trShape[a])) * stride[perm[a]];
            rem /= size_t(trShape[a]);
        }
        std::memcpy(ref.data() + i * eb, xp + src, eb);
    }

    auto original = x;
    AscendC::g_checkedOutput = yp;
    AscendC::g_checkedOutputBytes = n;
    AscendC::g_outputOwners.assign((n + (uintptr_t(yp) & 511) + 511) / 512, -1);

    CTDSmall t{};
    CTDFlat p{};
    std::memcpy(&t, c.raw.buf.data(), sizeof(t));
    std::memcpy(&p, c.raw.buf.data(), sizeof(p));
    rep.flat = p;

    if (isRaw) {
        RawModel::input = xp;
        RawModel::output = yp;
        RawModel::gmBytes = n;
        RawModel::ubLimit = ub;
        RawModel::cur.Reset();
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
                case 5: RawModel::RawFlat(xp, yp, p); break;
                case 13: RawModel::RawMergedRows(xp,yp,p);break;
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
        // Idle core check
        if (c.tilingKey == 8 || c.tilingKey == 9 || c.tilingKey == 13) {
            AscendC::g_blockIdx = 1;
            if (c.tilingKey == 13) RawModel::RawMergedRows(xp,yp,p);else if (c.tilingKey == 8) RawModel::RawRows(xp, yp, p);
            else RawModel::RawSeedGeneral(xp, yp, p);
            RawModel::Flush();
            assert(RawModel::queue.empty());
        }
        rep.cnt = RawModel::cur;
        if (c.tilingKey == 8 || c.tilingKey == 13) {
            key8PeakUb = std::max(key8PeakUb, rep.cnt.peak_ub);
            if (rep.cnt.dma_write_blocks == 1) ++key8CompactHits;
        }
        if (c.tilingKey == 9) {
            key9PeakUb = std::max(key9PeakUb, rep.cnt.peak_ub);
            uint32_t lanes = p.runBytes / p.wordBytes;
            if (p.seedWords != lanes) ++key9IncHits;
        }
    } else {
        // Real Key 10 ByteGather execution via AscendC mock!
        AscendC::g_blockIdx = 0;
        AscendC::g_curUbBytes = 0;
        AscendC::g_stats.peakUbBytes = 0;
        AscendC::g_pipeConstructions = 0;
        NsConfusionTransposeD::ByteGather(xp, yp, p);
        assert(AscendC::g_pipeConstructions <= 1);
        assert(AscendC::g_stats.peakUbBytes > 0 && AscendC::g_stats.peakUbBytes <= ub && AscendC::g_stats.peakUbBytes <= 192512);
        rep.k10Ub = AscendC::g_stats.peakUbBytes;
        key10PeakUb = std::max(key10PeakUb, rep.k10Ub);
        if (p.kind == 2) ++key10Kind2Exec;
        else ++key10Kind0Exec;
        // Idle core guard
        AscendC::g_blockIdx = 1;
        NsConfusionTransposeD::ByteGather(xp, yp, p);
    }

    assert(x == original);
    assert(std::memcmp(yp, ref.data(), n) == 0);
    for (size_t i = 0; i < y.size(); ++i) {
        if (y.data() + i < yp || y.data() + i >= yp + n) assert(y[i] == 0xa5);
    }
    AscendC::g_checkedOutput = nullptr;

    rep.executed = true;
    ++executedByKey[c.tilingKey];
    return rep;
}

int main(int argc, char** argv) {
    assert(argc >= 2);
    std::ifstream fin(argv[1]);
    assert(fin);
    std::string name;
    int dt_id, tf;
    size_t y_bias, n_in, n_p, n_s;
    double med;
    uint32_t idx = 0;
    // 1. Run ALL 210 real benchmark configs from gemini-training-210.json
    while (fin >> name >> dt_id >> y_bias >> tf >> med >> n_in) {
        std::vector<int64_t> dims(n_in);
        for (auto& v : dims) fin >> v;
        fin >> n_p;
        std::vector<int64_t> perm(n_p);
        for (auto& v : perm) fin >> v;
        fin >> n_s;
        std::vector<int64_t> shape(n_s);
        for (auto& v : shape) fin >> v;
        auto r = RunCase(dims, perm, shape, tf != 0, static_cast<ge::DataType>(dt_id),
                         0, y_bias, 196608, 10000 + idx++);
        if (r.key == 8 || r.key == 13) {
            std::cout << "BENCH_K8 " << name << " med=" << med
                      << " totalB=" << r.flat.totalBytes
                      << " gatherCalls=" << r.cnt.vec_gather_calls
                      << " gatherElems=" << r.cnt.vec_gather_elems
                      << " adds=" << r.cnt.vec_adds
                      << " pipeV=" << r.cnt.pipe_barriers
                      << " dmaWBlocks=" << r.cnt.dma_write_blocks
                      << " peakUB=" << r.cnt.peak_ub << "\n";
        } else if (r.key == 9) {
            std::cout << "BENCH_K9 " << name << " med=" << med
                      << " seedW=" << r.flat.seedWords
                      << " lanes=" << (r.flat.runBytes / r.flat.wordBytes)
                      << " adds=" << r.cnt.vec_adds
                      << " pipeV=" << r.cnt.pipe_barriers
                      << " peakUB=" << r.cnt.peak_ub << "\n";
        } else if (r.key == 10) {
            std::cout << "BENCH_K10 " << name << " med=" << med
                      << " totalB=" << r.flat.totalBytes
                      << " kind=" << r.flat.kind
                      << " axisCnt=" << r.flat.axisCount
                      << " peakUB=" << r.k10Ub << "\n";
        }
    }

    // 2. Targeted stress tests for Key 8, Key 9, Key 10 across all 11 dtypes, 0/32/511 offsets, 32 KiB UB
    const std::vector<ge::DataType> allDts = {
        ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8, ge::DT_UINT8,
        ge::DT_INT16, ge::DT_UINT16, ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64
    };
    for (auto dt : allDts) {
        for (size_t xb : {size_t(0), size_t(32), size_t(511)}) {
            for (size_t yb : {size_t(0), size_t(32), size_t(511)}) {
                // Key 8 2D & 3D (remRows!=0 and remRows==0)
                RunCase({5, 819}, {1, 0}, {819, 5}, true, dt, xb, yb, 196608, 20001);
                RunCase({17, 241}, {1, 0}, {241, 17}, true, dt, xb, yb, 196608, 20002);
                RunCase({2, 7, 12, 3}, {0, 2, 1, 3}, {2, 12, 7, 3}, true, dt, xb, yb, 196608, 20003);
                // Key 9 seedWords 8..64, multi-axis carry
                RunCase({5, 820}, {1, 0}, {820, 5}, true, dt, xb, yb, 196608, 20004);
                RunCase({2, 3, 4, 5}, {0, 2, 1, 3}, {2, 4, 3, 5}, true, dt, xb, yb, 196608, 20005);
            }
        }
        // Low UB (32 KiB)
        RunCase({5, 119}, {1, 0}, {119, 5}, true, dt, 32, 511, 32768, 20006);
        RunCase({5, 120}, {1, 0}, {120, 5}, true, dt, 511, 32, 32768, 20007);
        RunCase({2, 3, 4, 5}, {0, 2, 1, 3}, {2, 4, 3, 5}, true, dt, 511, 511, 32768, 20008);
    }

    // 3. Dedicated Key 10 ByteGather stress: 128 B to 16 KiB, odd runs, kind=0 & kind=2, near 8192 & odd tails
    const std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>> k10Cases = {
        {{8, 16}, {1, 0}},               // 128 B (kind=2!)
        {{16, 16}, {1, 0}},              // 256 B (kind=2!)
        {{16, 32}, {1, 0}},              // 512 B (kind=2!)
        {{32, 32}, {1, 0}},              // 1024 B (kind=2!)
        {{16, 64}, {1, 0}},              // 1024 B (kind=2!)
        {{64, 64}, {1, 0}},              // 4096 B (kind=2!)
        {{8, 1024}, {1, 0}},             // 8192 B (kind=2!)
        {{16, 1024}, {1, 0}},            // 16384 B (kind=2!)
        {{15, 17}, {1, 0}},              // 255 B (kind=0, odd)
        {{5, 819}, {1, 0}},              // 4095 B (kind=0)
        {{5, 820}, {1, 0}},              // 4100 B (kind=0)
        {{7, 1170}, {1, 0}},             // 8190 B (near 8192!)
        {{7, 1171}, {1, 0}},             // 8197 B (>8192 Gather chunk boundary!)
        {{9, 911}, {1, 0}},              // 8199 B (>8192, odd tail)
        {{13, 1259}, {1, 0}},            // 16367 B (near 16 KiB, odd!)
        {{3, 5, 7, 3}, {0, 2, 1, 3}},    // odd run=3
        {{2, 11, 13, 5}, {0, 2, 1, 3}},  // odd run=5
        {{2, 7, 17, 7}, {0, 2, 1, 3}},   // odd run=7
        {{2, 4, 8, 16}, {0, 2, 1, 3}},   // 1024 B multi-D kind=2
        {{4, 8, 8, 8}, {2, 0, 3, 1}},    // 2048 B multi-D kind=2
        {{2, 3, 4, 5, 7}, {4, 2, 0, 3, 1}}, // 840 B 5D kind=0
    };
    for (auto dt : {ge::DT_UINT8, ge::DT_INT8}) {
        for (const auto& kc : k10Cases) {
            std::vector<int64_t> shp;
            for (auto p : kc.second) shp.push_back(kc.first[p]);
            for (size_t xb : {size_t(0), size_t(511)}) {
                for (size_t yb : {size_t(0), size_t(32), size_t(511)}) {
                    RunCase(kc.first, kc.second, shp, true, dt, xb, yb, 196608, 30001);
                }
            }
            RunCase(kc.first, kc.second, shp, true, dt, 32, 511, 32768, 30002);
        }
    }

    std::cout << "ROUTED_BY_KEY ";
    for (int i = 0; i < 16; ++i) if (routedByKey[i]) std::cout << i << ":" << routedByKey[i] << " ";
    std::cout << "\nEXECUTED_BY_KEY ";
    for (int i = 0; i < 16; ++i) if (executedByKey[i]) std::cout << i << ":" << executedByKey[i] << " ";
    std::cout << "\nMETRICS key8CompactHits=" << key8CompactHits
              << " key9IncHits=" << key9IncHits
              << " key10Kind0Exec=" << key10Kind0Exec
              << " key10Kind2Exec=" << key10Kind2Exec
              << " key8PeakUB=" << key8PeakUb
              << " key9PeakUB=" << key9PeakUb
              << " key10PeakUB=" << key10PeakUb
              << " globalRawPeakUB=" << RawModel::globalPeakUb << "\n";
    return 0;
}
