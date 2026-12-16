#pragma once
#include <cassert>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

// Extended C++17 host/device AscendC & GERT mock harness for offline UT,
// bitwise/ULP correctness, multi-core SyncAll, TransDataTo5HD, WholeReduceSum,
// Brcb, BinaryRepeatParams, and hardware-counter / latency profiling.

namespace ge {
enum DataType {
    DT_FLOAT = 0,
    DT_FLOAT16 = 1,
    DT_INT8 = 2,
    DT_INT32 = 3,
    DT_UINT8 = 4,
    DT_INT16 = 6,
    DT_UINT16 = 7,
    DT_UINT32 = 8,
    DT_INT64 = 9,
    DT_UINT64 = 10,
    DT_BF16 = 27
};
enum Format {
    FORMAT_NCHW = 0,
    FORMAT_NC1HWC0 = 3,
    FORMAT_ND = 2
};
using graphStatus = int;
constexpr graphStatus GRAPH_SUCCESS = 0;
constexpr graphStatus GRAPH_FAILED = 1;
}  // namespace ge

namespace gert {
struct Shape {
    std::vector<int64_t> dims;
    size_t GetDimNum() const { return dims.size(); }
    int64_t GetDim(size_t i) const { return dims[i]; }
    void SetDimNum(size_t n) { dims.assign(n, 0); }
    void SetDim(size_t i, int64_t v) { dims[i] = v; }
    int64_t GetShapeSize() const {
        int64_t p = 1;
        for (auto v : dims) p *= v;
        return p;
    }
    bool operator==(const Shape& o) const { return dims == o.dims; }
};

struct StorageShape {
    Shape origin, storage;
    const Shape& GetOriginShape() const { return origin; }
    const Shape& GetStorageShape() const { return storage; }
    Shape& MutableOriginShape() { return origin; }
    Shape& MutableStorageShape() { return storage; }
};

struct CompileTimeTensorDesc {
    ge::DataType dtype = ge::DT_FLOAT;
    ge::Format format = ge::FORMAT_ND;
    ge::DataType GetDataType() const { return dtype; }
    ge::Format GetStorageFormat() const { return format; }
};

struct RuntimeAttrs {
    std::vector<int64_t> ints;
    std::vector<bool> hasInts;
    std::vector<float> floats;
    std::vector<bool> hasFloats;
    std::vector<std::string> strs;
    std::vector<bool> hasStrs;
    std::vector<bool> bools;
    std::vector<bool> hasBools;
    struct ListInt {
        std::vector<int64_t> data;
        size_t GetSize() const { return data.size(); }
        const int64_t* GetData() const { return data.data(); }
    };
    ListInt listInts[2];
    bool hasListInts[2]{false, false};

    const int64_t* GetInt(size_t i) const { return (i < hasInts.size() && hasInts[i]) ? &ints[i] : nullptr; }
    const float* GetFloat(size_t i) const { return (i < hasFloats.size() && hasFloats[i]) ? &floats[i] : nullptr; }
    const char* GetStr(size_t i) const { return (i < hasStrs.size() && hasStrs[i]) ? strs[i].c_str() : nullptr; }
    const bool* GetBool(size_t i) const {
        if (i < hasBools.size() && hasBools[i]) {
            static const bool t = true, f = false;
            return bools[i] ? &t : &f;
        }
        return nullptr;
    }
    const ListInt* GetListInt(size_t i) const { return (i < 2 && hasListInts[i]) ? &listInts[i] : nullptr; }
    template<typename T> const T* GetAttrPointer(size_t) const { return nullptr; }
};

struct AnchorInstanceInfo {
    size_t num = 0;
    size_t GetInstanceNum() const { return num; }
};

struct RawTilingBuffer {
    std::vector<uint8_t> buf;
    size_t dataSize = 0;
    void* GetData() { return buf.data(); }
    size_t GetCapacity() const { return buf.size(); }
    size_t GetDataSize() const { return dataSize; }
    void SetDataSize(size_t s) { dataSize = s; }
};

struct PlatformInfo {
    uint32_t cores = 48;
    uint64_t ubBytes = 196608;
    uint64_t libWsBytes = 1024;
};

struct TilingContext {
    std::vector<StorageShape> inShapes;
    std::vector<CompileTimeTensorDesc> inDescs;
    std::vector<StorageShape> outShapes;
    std::vector<CompileTimeTensorDesc> outDescs;
    RuntimeAttrs attrs;
    AnchorInstanceInfo port0;
    PlatformInfo platform;
    RawTilingBuffer raw;
    std::vector<size_t> workspaces{0};
    uint32_t blockDim = 1;
    uint64_t tilingKey = 0;

    const StorageShape* GetInputShape(size_t i) const { return i < inShapes.size() ? &inShapes[i] : nullptr; }
    const CompileTimeTensorDesc* GetInputDesc(size_t i) const { return i < inDescs.size() ? &inDescs[i] : nullptr; }
    const StorageShape* GetOutputShape(size_t i) const { return i < outShapes.size() ? &outShapes[i] : nullptr; }
    const CompileTimeTensorDesc* GetOutputDesc(size_t i) const { return i < outDescs.size() ? &outDescs[i] : nullptr; }
    const StorageShape* GetDynamicInputShape(size_t ir, size_t idx) const {
        return (ir == 0 && idx < inShapes.size()) ? &inShapes[idx] : nullptr;
    }
    const CompileTimeTensorDesc* GetDynamicInputDesc(size_t ir, size_t idx) const {
        return (ir == 0 && idx < inDescs.size()) ? &inDescs[idx] : nullptr;
    }
    const RuntimeAttrs* GetAttrs() const { return &attrs; }
    const AnchorInstanceInfo* GetIrInputInstanceInfo(size_t ir) const { return ir == 0 ? &port0 : nullptr; }
    PlatformInfo* GetPlatformInfo() { return &platform; }
    RawTilingBuffer* GetRawTilingData() { return &raw; }
    template<typename T> T* GetTilingData() {
        raw.dataSize = sizeof(T);
        return reinterpret_cast<T*>(raw.buf.data());
    }
    size_t* GetWorkspaceSizes(size_t n) {
        workspaces.resize(n);
        return workspaces.data();
    }
    void SetBlockDim(uint32_t d) { blockDim = d; }
    void SetTilingKey(uint64_t k) { tilingKey = k; }
};

struct TilingParseContext {};
struct InferShapeContext {};
struct InferDataTypeContext {};
}  // namespace gert

namespace platform_ascendc {
enum class CoreMemType { UB = 0 };
struct PlatformAscendC {
    gert::PlatformInfo* p;
    PlatformAscendC(gert::PlatformInfo* info) : p(info) {}
    uint32_t GetCoreNumAiv() const { return p->cores; }
    void GetCoreMemSize(CoreMemType, uint64_t& out) const { out = p->ubBytes; }
    uint64_t GetLibApiWorkSpaceSize() const { return p->libWsBytes; }
};
}  // namespace platform_ascendc

#define GET_TPL_TILING_KEY(x) (static_cast<uint64_t>(x))
#define ASCENDC_TPL_ARGS_DECL(...)
#define ASCENDC_TPL_SEL(...)
#define REGISTER_TILING_FOR_TILINGKEY(...)
#define IMPL_OP_OPTILING(op) struct RegTiling_##op { template<class F> RegTiling_##op& Tiling(F) { return *this; } template<class C, class P> RegTiling_##op& TilingParse(P) { return *this; } }; static RegTiling_##op g_reg_tiling_##op##_inst = RegTiling_##op{}
#define IMPL_OP_INFERSHAPE(op) struct RegInfer_##op { template<class F> RegInfer_##op& InferShape(F) { return *this; } template<class F> RegInfer_##op& InferDataType(F) { return *this; } }; static RegInfer_##op g_reg_infer_##op##_inst = RegInfer_##op{}

#ifndef __aicore__
#define __aicore__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __gm__
#define __gm__
#endif
#define KERNEL_TASK_TYPE_DEFAULT(...)
#define REGISTER_TILING_DEFAULT(...)
#define GET_TILING_DATA_WITH_STRUCT(S, var, arg) S var; std::memcpy(&var, arg, sizeof(S))

using GM_ADDR = uint8_t*;
namespace AscendC {
using ::GM_ADDR;

struct half {
    uint16_t raw;
    half() = default;
    half(int v) : half(static_cast<float>(v)) {}
    half(float f) {
        uint32_t b; std::memcpy(&b, &f, 4);
        uint32_t s = (b >> 16) & 0x8000;
        int32_t e = ((b >> 23) & 0xff) - 127 + 15;
        uint32_t m = b & 0x7fffff;
        if ((b & 0x7fffffffU) > 0x7f800000U) { raw = static_cast<uint16_t>(s | 0x7e00 | (m >> 13)); return; }
        if ((b & 0x7fffffffU) == 0x7f800000U) { raw = static_cast<uint16_t>(s | 0x7c00); return; }
        if (e <= 0) {
            if (e < -10) { raw = static_cast<uint16_t>(s); return; }
            uint32_t full = m | 0x800000U;
            int shift = 14 - e;
            uint32_t mant = full >> shift;
            uint32_t remMask = (1U << shift) - 1U;
            uint32_t halfWay = 1U << (shift - 1);
            uint32_t rem = full & remMask;
            if (rem > halfWay || (rem == halfWay && (mant & 1U))) ++mant;
            raw = static_cast<uint16_t>(s | mant);
            return;
        }
        if (e >= 31) { raw = static_cast<uint16_t>(s | 0x7c00); return; }
        uint32_t round_bit = (m >> 12) & 1;
        uint32_t sticky = (m & 0xfff) ? 1 : 0;
        uint32_t mant = m >> 13;
        if (round_bit && (sticky || (mant & 1))) ++mant;
        raw = static_cast<uint16_t>(s | ((e + (mant >> 10)) << 10) | (mant & 0x3ff));
    }
    explicit operator float() const {
        uint32_t s = (uint32_t(raw & 0x8000)) << 16;
        uint32_t e = (raw >> 10) & 0x1f;
        uint32_t m = raw & 0x3ff;
        uint32_t f;
        if (e == 0) {
            if (m == 0) f = s;
            else {
                int exp = -14;
                while ((m & 0x400) == 0) { m <<= 1; --exp; }
                m &= 0x3ff;
                f = s | (uint32_t(exp + 127) << 23) | (m << 13);
            }
        } else if (e == 31) {
            f = s | 0x7f800000 | (m << 13);
        } else {
            f = s | ((e + 112) << 23) | (m << 13);
        }
        float out; std::memcpy(&out, &f, 4); return out;
    }
};

struct bfloat16_t {
    uint16_t raw;
    bfloat16_t() = default;
    bfloat16_t(int v) : bfloat16_t(static_cast<float>(v)) {}
    bfloat16_t(float f) {
        uint32_t b; std::memcpy(&b, &f, 4);
        if ((b & 0x7fffffffU) > 0x7f800000U) { raw = static_cast<uint16_t>((b >> 16) | 0x40); return; }
        uint32_t round = b + 0x7fffU + ((b >> 16) & 1U);
        raw = static_cast<uint16_t>(round >> 16);
    }
    explicit operator float() const {
        uint32_t b = static_cast<uint32_t>(raw) << 16;
        float out; std::memcpy(&out, &b, 4); return out;
    }
};

struct SimStats {
    uint64_t dayRead=0, dayWrite=0, dayShortRead=0, dayShortWrite=0, dayActive=0, dayMax=0;
    uint64_t dmaReadCalls = 0;
    uint64_t dmaReadBytes = 0;
    uint64_t dmaWriteCalls = 0;
    uint64_t dmaWriteBytes = 0;
    uint64_t scalarGmReads = 0;
    uint64_t vecOps = 0;
    uint64_t divOps = 0;
    uint64_t trans5hdOps = 0;
    uint64_t wholeReduceOps = 0;
    uint64_t brcbOps = 0;
    uint64_t gatherOps = 0;
    uint64_t svBarrierOps = 0;
    uint64_t mteBarrierOps = 0;
    uint64_t syncAllOps = 0;
    uint64_t queueDepthObserved = 1;
    uint64_t peakUbBytes = 0;
};

struct MultiCoreBarrier {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t total = 1;
    uint32_t count = 0;
    uint32_t generation = 0;
    void Reset(uint32_t n) { total = std::max(1U, n); count = 0; generation = 0; }
    void ArriveAndWait() {
        if (total <= 1) return;
        std::unique_lock<std::mutex> lk(mu);
        uint32_t gen = generation;
        if (++count == total) {
            count = 0;
            ++generation;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return generation != gen; });
        }
    }
};

inline MultiCoreBarrier g_barrier;
inline thread_local uint32_t g_blockIdx = 0;
inline thread_local SimStats g_stats;
inline thread_local uint64_t g_curUbBytes = 0;
inline uint8_t* g_checkedOutput=nullptr;
inline uint64_t g_checkedOutputBytes=0;
inline std::vector<int32_t> g_outputOwners;
inline uint64_t g_maxPeakUb=0,g_maxDmaBlocks=0;


inline uint32_t g_pipeConstructions=0;
inline bool g_strictPipe=true;
inline uint32_t GetBlockIdx() { return g_blockIdx; }
template<bool IsAIVOnly = true>
inline void SyncAll() {
    ++g_stats.syncAllOps;
    g_barrier.ArriveAndWait();
}

enum class TPosition { VECCALC = 0, VECIN = 1, VECOUT = 2 };
enum class QuePosition { VECIN = 0, VECOUT = 1 };
enum class HardEvent { V_MTE2, V_MTE3, MTE2_V, MTE2_S, S_V, V_S, MTE3_MTE2, MTE3_V, MTE3_S, S_MTE2, S_MTE3, MTE2_MTE3 };
enum PIPE_TYPE { PIPE_V = 0 };
enum class CMPMODE { GT = 0 };
enum class SELMODE { VSEL_TENSOR_TENSOR_MODE = 0 };
enum class RoundMode { CAST_FLOOR = 2, CAST_NONE = 0, CAST_RINT = 1 };

template<typename T>
struct LocalTensor {
    uint8_t* ptr = nullptr;
    size_t byteCap = 0;
    uint32_t qDepth = 1;
    LocalTensor() = default;
    LocalTensor(uint8_t* p, size_t c, uint32_t d = 1) : ptr(p), byteCap(c), qDepth(d) {}
    uint64_t GetPhyAddr() const { return reinterpret_cast<uint64_t>(ptr); }
    T GetValue(size_t idx) const { if((idx+1)*sizeof(T)>byteCap)throw std::runtime_error("UB read OOB"); T v{}; std::memcpy(&v, ptr + idx * sizeof(T), sizeof(T)); return v; }
    void SetValue(size_t idx, const T& v) const { if((idx+1)*sizeof(T)>byteCap)throw std::runtime_error("UB write OOB"); std::memcpy(ptr + idx * sizeof(T), &v, sizeof(T)); }
    LocalTensor<T> operator[](size_t idx) const {
        return LocalTensor<T>(ptr + idx * sizeof(T), byteCap > idx * sizeof(T) ? byteCap - idx * sizeof(T) : 0, qDepth);
    }
    template<typename U>
    LocalTensor<U> ReinterpretCast() const { return LocalTensor<U>(ptr, byteCap, qDepth); }
};

template<typename T>
struct GlobalTensor {
    uint8_t* ptr = nullptr;
    uint64_t size = 0;
    void SetGlobalBuffer(__gm__ T* p, uint64_t s = 0) { ptr = reinterpret_cast<uint8_t*>(p); size = s; }
    template<typename U = T, typename std::enable_if<!std::is_same<U, uint8_t>::value, int>::type = 0>
    void SetGlobalBuffer(GM_ADDR p, uint64_t s = 0) { ptr = p; size = s; }
    T GetValue(int64_t idx) const {
        ++g_stats.scalarGmReads;
        T v{}; std::memcpy(&v, ptr + idx * sizeof(T), sizeof(T)); return v;
    }
    GlobalTensor<T> operator[](int64_t idx) const {
        if(idx<0||uint64_t(idx)>size)throw std::runtime_error("GM offset OOB"); GlobalTensor<T> r; r.ptr=ptr+idx*sizeof(T); r.size=size-idx; return r;
    }
};

struct DataCopyExtParams {
    uint16_t blockCount = 1;
    uint32_t blockLen = 0;
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    uint32_t rsv = 0;
};
template<typename T>
struct DataCopyPadExtParams {
    bool isPad = false;
    uint8_t leftPadding = 0;
    uint8_t rightPadding = 0;
    T paddingValue{};
};

inline void AssertUb32(const void* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 31ULL) != 0) {
        throw std::runtime_error("UB 32-byte alignment violation!");
    }
}

template<typename T>
inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                        const DataCopyExtParams& p, const DataCopyPadExtParams<T>& pad) {
    if(p.blockCount&&uint64_t(p.blockCount-1)*(uint64_t(p.blockLen)+p.srcStride)+p.blockLen>src.size*sizeof(T))throw std::runtime_error("GM read OOB");
    AssertUb32(dst.ptr);
    g_maxDmaBlocks=std::max(g_maxDmaBlocks,uint64_t(p.blockCount)); if (p.blockCount > 4095) throw std::runtime_error("DataCopyPad blockCount > 4095!");
    ++g_stats.dmaReadCalls;
    g_stats.dayRead += p.blockCount;
    if (p.blockLen<32) g_stats.dayShortRead += p.blockCount;
    g_stats.dmaReadBytes += uint64_t(p.blockCount) * p.blockLen;
    if (dst.qDepth >= 2) g_stats.queueDepthObserved = std::max<uint64_t>(g_stats.queueDepthObserved, dst.qDepth);
    uint32_t dstStepBytes = ((p.blockLen + 31) / 32) * 32 + p.dstStride * 32;
    uint32_t srcStepBytes = p.blockLen + p.srcStride;
    for (uint16_t b = 0; b < p.blockCount; ++b) {
        uint8_t* dstRow = dst.ptr + uint64_t(b) * dstStepBytes;
        if (dstRow + p.blockLen > dst.ptr + dst.byteCap) throw std::runtime_error("DataCopyPad Read UB OOB!");
        std::memcpy(dstRow, src.ptr + uint64_t(b) * srcStepBytes, p.blockLen);
        if (pad.isPad && pad.rightPadding > 0) {
            for (uint8_t r = 0; r < pad.rightPadding; ++r) {
                std::memcpy(dstRow + p.blockLen + size_t(r) * sizeof(T), &pad.paddingValue, sizeof(T));
            }
        }
    }
}

template<typename T>
inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyExtParams& p) {
    if(p.blockCount&&uint64_t(p.blockCount-1)*(uint64_t(p.blockLen)+p.dstStride)+p.blockLen>dst.size*sizeof(T))throw std::runtime_error("GM write OOB");
    AssertUb32(src.ptr);
    g_maxDmaBlocks=std::max(g_maxDmaBlocks,uint64_t(p.blockCount)); if (p.blockCount > 4095) throw std::runtime_error("DataCopyPad blockCount > 4095!");
    ++g_stats.dmaWriteCalls;
    g_stats.dayWrite += p.blockCount;
    if (p.blockLen<32) g_stats.dayShortWrite += p.blockCount;
    g_stats.dmaWriteBytes += uint64_t(p.blockCount) * p.blockLen;
    if (src.qDepth >= 2) g_stats.queueDepthObserved = std::max<uint64_t>(g_stats.queueDepthObserved, src.qDepth);
    uint32_t srcStepBytes = ((p.blockLen + 31) / 32) * 32 + p.srcStride * 32;
    uint32_t dstStepBytes = p.blockLen + p.dstStride;
    for (uint16_t b = 0; b < p.blockCount; ++b) {
        const uint8_t* srcRow = src.ptr + uint64_t(b) * srcStepBytes;
        if (srcRow + p.blockLen > src.ptr + src.byteCap) throw std::runtime_error("DataCopyPad Write UB OOB!");
        if(g_checkedOutput&&p.blockLen){
            uintptr_t origin=reinterpret_cast<uintptr_t>(g_checkedOutput);
            uintptr_t begin=reinterpret_cast<uintptr_t>(dst.ptr+uint64_t(b)*dstStepBytes);
            if(begin<origin||begin+p.blockLen>origin+g_checkedOutputBytes)throw std::runtime_error("output OOB");
            for(uint64_t k=(begin-(origin&~uintptr_t(511)))/512;k<=(begin+p.blockLen-1-(origin&~uintptr_t(511)))/512;++k){
                if(g_outputOwners[k]>=0&&g_outputOwners[k]!=int32_t(g_blockIdx))throw std::runtime_error("cross-core shared 512B writes");
                g_outputOwners[k]=g_blockIdx;
            }
        }
        std::memcpy(dst.ptr + uint64_t(b) * dstStepBytes, srcRow, p.blockLen);
    }
}

template<TPosition P>
struct TBuf {
    std::vector<uint8_t> data;
    size_t reqBytes = 0;
    uint8_t* alignedPtr() {
        return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(data.data()) + 31ULL) & ~31ULL);
    }
    template<typename T>
    LocalTensor<T> Get() { return LocalTensor<T>(alignedPtr(), reqBytes, 1); }
};

template<QuePosition P, int D>
struct TQue {
    uint32_t depth = 1;
    uint32_t bufBytes = 0;
    uint32_t head = 0, tail = 0;
    std::vector<std::vector<uint8_t>> slots;
    uint8_t* alignedPtr(uint32_t idx) {
        return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(slots[idx].data()) + 31ULL) & ~31ULL);
    }
    template<typename T>
    LocalTensor<T> AllocTensor() {
        uint32_t idx = (head++) % depth;
        return LocalTensor<T>(alignedPtr(idx), bufBytes, depth);
    }
    template<typename T> void EnQue(const LocalTensor<T>&) {}
    template<typename T>
    LocalTensor<T> DeQue() {
        uint32_t idx = (tail++) % depth;
        return LocalTensor<T>(alignedPtr(idx), bufBytes, depth);
    }
    template<typename T> void FreeTensor(const LocalTensor<T>&) {}
};

template<QuePosition IN, QuePosition OUT, int D>
using TQueBind = TQue<IN, D>;

struct TPipe {
    uint64_t beginUb = g_curUbBytes;
    TPipe() { if (++g_pipeConstructions > 1 && g_strictPipe) throw std::runtime_error("multiple TPipe constructions in one kernel"); }
    ~TPipe() { g_curUbBytes = beginUb; }
    template<TPosition P>
    void InitBuffer(TBuf<P>& b, uint32_t bytes) {
        b.reqBytes = bytes;
        b.data.assign(bytes + 64, 0);
        g_curUbBytes += bytes;
        if (g_curUbBytes > g_stats.peakUbBytes) g_stats.peakUbBytes = g_curUbBytes;
    }
    template<QuePosition P, int D>
    void InitBuffer(TQue<P, D>& q, uint32_t count, uint32_t bytes) {
        q.depth = std::max(1U, count);
        q.bufBytes = bytes;
        q.head = q.tail = 0;
        q.slots.assign(q.depth, std::vector<uint8_t>(bytes + 64, 0));
        g_curUbBytes += uint64_t(q.depth) * bytes;
        if (g_curUbBytes > g_stats.peakUbBytes) g_stats.peakUbBytes = g_curUbBytes;
        if (q.depth > g_stats.queueDepthObserved) g_stats.queueDepthObserved = q.depth;
    }
    int FetchEventID(HardEvent) { return 0; }
};

template<HardEvent E> inline void SetFlag(int) {
    if (E == HardEvent::V_S || E == HardEvent::S_V) ++g_stats.svBarrierOps;
    else ++g_stats.mteBarrierOps;
}
template<HardEvent E> inline void WaitFlag(int) {}
template<int P> inline void PipeBarrier() {}

struct TransDataTo5HDParams {
    bool dstHighHalf = false;
    bool srcHighHalf = false;
    uint8_t repeatTimes = 1;
    uint16_t dstRepStride = 0;
    uint16_t srcRepStride = 0;
};

template<typename T>
inline void TransDataTo5HD(uint64_t dstList[16], uint64_t srcList[16], const TransDataTo5HDParams& p) {
    for (int i = 0; i < 16; ++i) {
        if ((dstList[i] & 31ULL) != 0 || (srcList[i] & 31ULL) != 0) {
            throw std::runtime_error("TransDataTo5HD 32-byte alignment violation!");
        }
    }
    ++g_stats.trans5hdOps;
    ++g_stats.vecOps;
    constexpr uint32_t elemBytes = sizeof(T);
    constexpr uint32_t blockElems = 32 / elemBytes;
    for (uint8_t rep = 0; rep < p.repeatTimes; ++rep) {
        if constexpr (elemBytes == 1) {
            uint8_t tmp[16][16];
            for (int r = 0; r < 16; ++r) {
                const uint8_t* sp = reinterpret_cast<const uint8_t*>(srcList[r]) + size_t(rep) * p.srcRepStride * 32;
                std::memcpy(tmp[r], sp + (p.srcHighHalf ? 16 : 0), 16);
            }
            for (int c = 0; c < 16; ++c) {
                uint8_t* dp = reinterpret_cast<uint8_t*>(dstList[c]) + size_t(rep) * p.dstRepStride * 32 + (p.dstHighHalf ? 16 : 0);
                for (int r = 0; r < 16; ++r) dp[r] = tmp[r][c];
            }
        } else {
            T tmp[16][blockElems];
            for (int r = 0; r < 16; ++r) {
                const T* sp = reinterpret_cast<const T*>(srcList[r] + size_t(rep) * p.srcRepStride * 32);
                for (uint32_t k = 0; k < blockElems; ++k) tmp[r][k] = sp[k];
            }
            for (int i = 0; i < 16; ++i) {
                T* dp = reinterpret_cast<T*>(dstList[i] + size_t(rep) * p.dstRepStride * 32);
                uint32_t c = i / (16 / blockElems);
                if constexpr (elemBytes == 2) {
                    (void)c;
                    for (int r = 0; r < 16; ++r) dp[r] = tmp[r][i];
                } else {
                    uint32_t halfOff = (i % 2) * 8;
                    for (int r = 0; r < 8; ++r) dp[r] = tmp[halfOff + r][c];
                }
            }
        }
    }
}

struct BrcbRepeatParams {
    uint16_t dstBlkStride = 1;
    uint16_t dstRepStride = 8;
};

struct BinaryRepeatParams {
    uint16_t dstBlkStride = 1;
    uint16_t src0BlkStride = 1;
    uint16_t src1BlkStride = 1;
    uint16_t dstRepStride = 8;
    uint16_t src0RepStride = 8;
    uint16_t src1RepStride = 8;
};

template<typename T> inline void CreateVecIndex(LocalTensor<T> dst, T first, uint32_t count) {
    AssertUb32(dst.ptr); ++g_stats.vecOps;
    for(uint32_t i=0;i<count;++i) dst.SetValue(i,first+static_cast<T>(i));
}
inline void Muls(LocalTensor<int32_t> dst,LocalTensor<int32_t> src,int32_t scale,int32_t count) {
    AssertUb32(dst.ptr);AssertUb32(src.ptr);++g_stats.vecOps;
    for(int32_t i=0;i<count;++i) {int64_t v=int64_t(src.GetValue(i))*scale;
        if(v<INT32_MIN||v>INT32_MAX)throw std::runtime_error("index overflow");dst.SetValue(i,int32_t(v));}
}
inline void Add(LocalTensor<int32_t> dst,LocalTensor<int32_t> a,LocalTensor<int32_t> b,int32_t count) {
    AssertUb32(dst.ptr);AssertUb32(a.ptr);AssertUb32(b.ptr);++g_stats.vecOps;
    for(int32_t i=0;i<count;++i) {int64_t v=int64_t(a.GetValue(i))+b.GetValue(i);
        if(v<INT32_MIN||v>INT32_MAX)throw std::runtime_error("index overflow");dst.SetValue(i,int32_t(v));}
}
template<typename T>
inline void Duplicate(const LocalTensor<T>& dst, const T& val, int32_t count) {
    ++g_stats.vecOps;
    for (int32_t i = 0; i < count; ++i) dst.SetValue(i, val);
}
template<typename T>
inline void Cast(const LocalTensor<float>& dst, const LocalTensor<T>& src, RoundMode, uint32_t count) {
    ++g_stats.vecOps;
    for (uint32_t i = 0; i < count; ++i) dst.SetValue(i, static_cast<float>(src.GetValue(i)));
}
template<typename T>
inline void Cast(const LocalTensor<T>& dst, const LocalTensor<float>& src, RoundMode, uint32_t count) {
    ++g_stats.vecOps;
    for (uint32_t i = 0; i < count; ++i) dst.SetValue(i, static_cast<T>(src.GetValue(i)));
}
inline void Cast(const LocalTensor<half>& dst, const LocalTensor<uint8_t>& src, RoundMode mode, uint32_t count) {
    AssertUb32(dst.ptr); AssertUb32(src.ptr);
    if (mode != RoundMode::CAST_NONE) throw std::runtime_error("unsupported u8->half mode");
    if (count > 32640 || count * 2 > dst.byteCap || count > src.byteCap) throw std::runtime_error("byte cast bounds");
    ++g_stats.vecOps;
    for(uint32_t i=0;i<count;++i) dst.SetValue(i,half(int(src.GetValue(i))));
}
inline void Cast(const LocalTensor<uint8_t>& dst, const LocalTensor<half>& src, RoundMode mode, uint32_t count) {
    AssertUb32(dst.ptr); AssertUb32(src.ptr);
    if (mode != RoundMode::CAST_NONE) throw std::runtime_error("unsupported half->u8 mode");
    if (count > 32640 || count > dst.byteCap || count * 2 > src.byteCap) throw std::runtime_error("byte cast bounds");
    ++g_stats.vecOps;
    for(uint32_t i=0;i<count;++i) {
        float value=static_cast<float>(src.GetValue(i));
        if(value<0 || value>255 || value!=std::floor(value)) throw std::runtime_error("byte payload changed");
        dst.SetValue(i,static_cast<uint8_t>(value));
    }
}
inline void Adds(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& a, int32_t s, int32_t count) {
    ++g_stats.vecOps;
    for (int32_t i = 0; i < count; ++i) dst.SetValue(i, a.GetValue(i) + s);
}
inline void Adds(const LocalTensor<float>& dst, const LocalTensor<float>& a, float s, int32_t count) {
    ++g_stats.vecOps;
    for (int32_t i = 0; i < count; ++i) dst.SetValue(i, a.GetValue(i) + s);
}
inline void Muls(const LocalTensor<float>& dst, const LocalTensor<float>& a, float s, int32_t count) {
    ++g_stats.vecOps;
    for (int32_t i = 0; i < count; ++i) dst.SetValue(i, a.GetValue(i) * s);
}
inline void Maxs(const LocalTensor<float>& dst, const LocalTensor<float>& a, float s, int32_t count) {
    ++g_stats.vecOps;
    for (int32_t i = 0; i < count; ++i) {
        float v = a.GetValue(i);
        dst.SetValue(i, (v < s) ? s : v);
    }
}
inline void Add(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, int32_t count) {
    ++g_stats.vecOps;
    for (int32_t i = 0; i < count; ++i) dst.SetValue(i, a.GetValue(i) + b.GetValue(i));
}
inline void Sub(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, int32_t count) {
    ++g_stats.vecOps;
    for (int32_t i = 0; i < count; ++i) dst.SetValue(i, a.GetValue(i) - b.GetValue(i));
}
inline void Mul(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, int32_t count) {
    ++g_stats.vecOps;
    for (int32_t i = 0; i < count; ++i) dst.SetValue(i, a.GetValue(i) * b.GetValue(i));
}
inline void Div(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, int32_t count) {
    ++g_stats.vecOps;
    ++g_stats.divOps;
    for (int32_t i = 0; i < count; ++i) dst.SetValue(i, a.GetValue(i) / b.GetValue(i));
}
inline void Sqrt(const LocalTensor<float>& dst, const LocalTensor<float>& a, int32_t count) {
    ++g_stats.vecOps;
    for (int32_t i = 0; i < count; ++i) dst.SetValue(i, std::sqrt(a.GetValue(i)));
}
inline void Add(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b,
                uint64_t mask, uint8_t repeatTimes, const BinaryRepeatParams& rep) {
    AssertUb32(dst.ptr); AssertUb32(a.ptr); AssertUb32(b.ptr);
    ++g_stats.vecOps;
    for (uint8_t r = 0; r < repeatTimes; ++r) {
        for (uint64_t k = 0; k < mask; ++k) {
            uint64_t blk = k >> 3, sub = k & 7ULL;
            size_t offD = size_t(r) * rep.dstRepStride * 8 + blk * rep.dstBlkStride * 8 + sub;
            size_t off0 = size_t(r) * rep.src0RepStride * 8 + blk * rep.src0BlkStride * 8 + sub;
            size_t off1 = size_t(r) * rep.src1RepStride * 8 + blk * rep.src1BlkStride * 8 + sub;
            dst.SetValue(offD, a.GetValue(off0) + b.GetValue(off1));
        }
    }
}
inline void Sub(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b,
                uint64_t mask, uint8_t repeatTimes, const BinaryRepeatParams& rep) {
    AssertUb32(dst.ptr); AssertUb32(a.ptr); AssertUb32(b.ptr);
    ++g_stats.vecOps;
    for (uint8_t r = 0; r < repeatTimes; ++r) {
        for (uint64_t k = 0; k < mask; ++k) {
            uint64_t blk = k >> 3, sub = k & 7ULL;
            size_t offD = size_t(r) * rep.dstRepStride * 8 + blk * rep.dstBlkStride * 8 + sub;
            size_t off0 = size_t(r) * rep.src0RepStride * 8 + blk * rep.src0BlkStride * 8 + sub;
            size_t off1 = size_t(r) * rep.src1RepStride * 8 + blk * rep.src1BlkStride * 8 + sub;
            dst.SetValue(offD, a.GetValue(off0) - b.GetValue(off1));
        }
    }
}
inline void Mul(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b,
                uint64_t mask, uint8_t repeatTimes, const BinaryRepeatParams& rep) {
    AssertUb32(dst.ptr); AssertUb32(a.ptr); AssertUb32(b.ptr);
    ++g_stats.vecOps;
    for (uint8_t r = 0; r < repeatTimes; ++r) {
        for (uint64_t k = 0; k < mask; ++k) {
            uint64_t blk = k >> 3, sub = k & 7ULL;
            size_t offD = size_t(r) * rep.dstRepStride * 8 + blk * rep.dstBlkStride * 8 + sub;
            size_t off0 = size_t(r) * rep.src0RepStride * 8 + blk * rep.src0BlkStride * 8 + sub;
            size_t off1 = size_t(r) * rep.src1RepStride * 8 + blk * rep.src1BlkStride * 8 + sub;
            dst.SetValue(offD, a.GetValue(off0) * b.GetValue(off1));
        }
    }
}
inline void Brcb(const LocalTensor<float>& dst, const LocalTensor<float>& src, uint8_t repeatTimes,
                 const BrcbRepeatParams& rep) {
    AssertUb32(dst.ptr); AssertUb32(src.ptr);
    ++g_stats.vecOps;
    ++g_stats.brcbOps;
    for (uint8_t r = 0; r < repeatTimes; ++r) {
        for (uint32_t lane = 0; lane < 8; ++lane) {
            float v = src.GetValue(size_t(r) * 8 + lane);
            size_t blkOff = size_t(r) * rep.dstRepStride * 8 + size_t(lane) * rep.dstBlkStride * 8;
            for (uint32_t k = 0; k < 8; ++k) dst.SetValue(blkOff + k, v);
        }
    }
}
inline void WholeReduceSum(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                           int32_t mask, int32_t repeatTimes, int32_t dstRepStride,
                           int32_t srcBlkStride, int32_t srcRepStride) {
    AssertUb32(dst.ptr);
    AssertUb32(src.ptr);
    if (repeatTimes > 255) throw std::runtime_error("WholeReduceSum repeatTimes > 255!");
    ++g_stats.vecOps;
    ++g_stats.wholeReduceOps;
    float tmp[64];
    for (int32_t r = 0; r < repeatTimes; ++r) {
        for (int32_t k = 0; k < mask; ++k) {
            int32_t blk = k / 8;
            int32_t sub = k % 8;
            size_t idx = size_t(r) * srcRepStride * 8 + size_t(blk) * srcBlkStride * 8 + sub;
            tmp[k] = src.GetValue(idx);
        }
        int32_t len = mask;
        while (len > 1) {
            int32_t nxt = 0;
            for (int32_t i = 0; i < len; i += 2) {
                tmp[nxt++] = (i + 1 < len) ? (tmp[i] + tmp[i + 1]) : tmp[i];
            }
            len = nxt;
        }
        dst.SetValue(size_t(r) * dstRepStride, mask > 0 ? tmp[0] : 0.0f);
    }
}
inline void ReduceMin(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                      const LocalTensor<float>&, uint32_t count, bool) {
    AssertUb32(dst.ptr); AssertUb32(src.ptr);
    ++g_stats.vecOps;
    float mv = src.GetValue(0);
    for (uint32_t i = 1; i < count; ++i) {
        float v = src.GetValue(i);
        if (v < mv) mv = v;
    }
    dst.SetValue(0, mv);
}
template<typename T>
inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src, const LocalTensor<uint32_t>& idx,
                   uint32_t base, uint32_t count) {
    AssertUb32(dst.ptr); AssertUb32(src.ptr); AssertUb32(idx.ptr);
    if(count>16320)throw std::runtime_error("native Gather repeat overflow");
    ++g_stats.vecOps;
    ++g_stats.gatherOps;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t byteOff = idx.GetValue(i) + base;
        if(byteOff % sizeof(T) || uint64_t(byteOff)+sizeof(T)>src.byteCap)throw std::runtime_error("Gather source OOB");
        T v{};
        std::memcpy(&v, src.ptr + byteOff, sizeof(T));
        dst.SetValue(i, v);
    }
}
}  // namespace AscendC
using AscendC::half;
using AscendC::bfloat16_t;
