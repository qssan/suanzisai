#pragma once
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "layer_norm_v3_tiling_data.h"
#include "layer_norm_v3_tiling_key.h"

namespace NsLayerNormV3 {
using namespace AscendC;

union FloatBits { float value; uint32_t bits; };

template<class T> struct Number {
    __aicore__ static inline float Read(T x) { return static_cast<float>(x); }
    __aicore__ static inline T Write(float x) { return static_cast<T>(x); }
};
template<> struct Number<uint16_t> {
    __aicore__ static inline float Read(uint16_t x) {
        FloatBits f;
        f.bits = static_cast<uint32_t>(x) << 16;
        return f.value;
    }
    __aicore__ static inline uint16_t Write(float x) {
        FloatBits f;
        f.value = x;
        if ((f.bits & 0x7fffffffU) > 0x7f800000U) return (f.bits >> 16) | 0x40;
        return (f.bits + 0x7fffU + ((f.bits >> 16) & 1)) >> 16;
    }
};


__aicore__ static inline float FastRneFinite(float x) {
    FloatBits f;
    f.value = x;
    f.bits = (f.bits + 0x7FFFU + ((f.bits >> 16) & 1U)) & 0xFFFF0000U;
    return f.value;
}

__aicore__ static inline bool IsNonFinite(float x) {
    FloatBits f;
    f.value = x;
    return (f.bits & 0x7F800000U) == 0x7F800000U;
}

static __aicore__ __attribute__((noinline)) float ExactFoldRowBf16(
    LocalTensor<float> src, uint32_t base, uint32_t width, float init) {
    float s = init;
    for (uint32_t c = 0; c < width; ++c) {
        s = Number<uint16_t>::Read(Number<uint16_t>::Write(s + src.GetValue(base + c)));
    }
    return s;
}

__aicore__ static inline void FastFoldRowsBf16(
    LocalTensor<float> dst, LocalTensor<float> src,
    uint32_t rows, uint32_t width, uint32_t rowStride) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
    auto sp = reinterpret_cast<const __ubuf__ float*>(src.GetPhyAddr());
    auto dp = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
#endif
    uint32_t r = 0U;
    for (; r + 4U <= rows; r += 4U) {
        const uint32_t b0 = r * rowStride;
        const uint32_t b1 = b0 + rowStride;
        const uint32_t b2 = b1 + rowStride;
        const uint32_t b3 = b2 + rowStride;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t c = 0; c < width; ++c) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            s0 = FastRneFinite(s0 + sp[b0 + c]);
            s1 = FastRneFinite(s1 + sp[b1 + c]);
            s2 = FastRneFinite(s2 + sp[b2 + c]);
            s3 = FastRneFinite(s3 + sp[b3 + c]);
#else
            s0 = FastRneFinite(s0 + src.GetValue(b0 + c));
            s1 = FastRneFinite(s1 + src.GetValue(b1 + c));
            s2 = FastRneFinite(s2 + src.GetValue(b2 + c));
            s3 = FastRneFinite(s3 + src.GetValue(b3 + c));
#endif
        }
        if (IsNonFinite(s0)) s0 = ExactFoldRowBf16(src, b0, width, 0.0f);
        if (IsNonFinite(s1)) s1 = ExactFoldRowBf16(src, b1, width, 0.0f);
        if (IsNonFinite(s2)) s2 = ExactFoldRowBf16(src, b2, width, 0.0f);
        if (IsNonFinite(s3)) s3 = ExactFoldRowBf16(src, b3, width, 0.0f);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        dp[r + 0U] = s0;
        dp[r + 1U] = s1;
        dp[r + 2U] = s2;
        dp[r + 3U] = s3;
#else
        dst.SetValue(r + 0U, s0);
        dst.SetValue(r + 1U, s1);
        dst.SetValue(r + 2U, s2);
        dst.SetValue(r + 3U, s3);
#endif
    }
    for (; r < rows; ++r) {
        const uint32_t b = r * rowStride;
        float s = 0.0f;
        uint32_t c = 0U;
        for (; c + 4U <= width; c += 4U) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            const float v0 = sp[b + c + 0U];
            const float v1 = sp[b + c + 1U];
            const float v2 = sp[b + c + 2U];
            const float v3 = sp[b + c + 3U];
#else
            const float v0 = src.GetValue(b + c + 0U);
            const float v1 = src.GetValue(b + c + 1U);
            const float v2 = src.GetValue(b + c + 2U);
            const float v3 = src.GetValue(b + c + 3U);
#endif
            s = FastRneFinite(s + v0);
            s = FastRneFinite(s + v1);
            s = FastRneFinite(s + v2);
            s = FastRneFinite(s + v3);
        }
        for (; c < width; ++c) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            s = FastRneFinite(s + sp[b + c]);
#else
            s = FastRneFinite(s + src.GetValue(b + c));
#endif
        }
        if (IsNonFinite(s)) s = ExactFoldRowBf16(src, b, width, 0.0f);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        dp[r] = s;
#else
        dst.SetValue(r, s);
#endif
    }
}

__aicore__ static inline float FastFoldTileBf16(float init, LocalTensor<float> src, uint32_t n) {
    if (IsNonFinite(init)) return ExactFoldRowBf16(src, 0U, n, init);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
    auto sp = reinterpret_cast<const __ubuf__ float*>(src.GetPhyAddr());
#endif
    float s = init;
    uint32_t i = 0U;
    for (; i + 4U <= n; i += 4U) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        const float v0 = sp[i + 0U];
        const float v1 = sp[i + 1U];
        const float v2 = sp[i + 2U];
        const float v3 = sp[i + 3U];
#else
        const float v0 = src.GetValue(i + 0U);
        const float v1 = src.GetValue(i + 1U);
        const float v2 = src.GetValue(i + 2U);
        const float v3 = src.GetValue(i + 3U);
#endif
        s = FastRneFinite(s + v0);
        s = FastRneFinite(s + v1);
        s = FastRneFinite(s + v2);
        s = FastRneFinite(s + v3);
    }
    for (; i < n; ++i) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        s = FastRneFinite(s + sp[i]);
#else
        s = FastRneFinite(s + src.GetValue(i));
#endif
    }
    if (IsNonFinite(s)) return ExactFoldRowBf16(src, 0U, n, init);
    return s;
}

// One dependent left fold across columns. Each lane belongs to a different row.
__aicore__ inline void OrderedStep(LocalTensor<float> sum, LocalTensor<float> col,
                                   LocalTensor<bfloat16_t> tmp, uint32_t rows) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
    auto a = (__ubuf__ float*)sum.GetPhyAddr();
    auto b = (__ubuf__ float*)col.GetPhyAddr();
    auto q = (__ubuf__ bfloat16_t*)tmp.GetPhyAddr();
    AddImpl<float>(a, a, b, static_cast<int32_t>(rows));
    pipe_barrier(PIPE_V);
    CastImpl<bfloat16_t, float>(q, a, RoundMode::CAST_RINT, rows);
    pipe_barrier(PIPE_V);
    CastImpl<float, bfloat16_t>(a, q, RoundMode::CAST_NONE, rows);
    pipe_barrier(PIPE_V);
#else
    Add(sum, sum, col, rows);
    PipeBarrier<PIPE_V>();
    Cast(tmp, sum, RoundMode::CAST_RINT, rows);
    PipeBarrier<PIPE_V>();
    Cast(sum, tmp, RoundMode::CAST_NONE, rows);
    PipeBarrier<PIPE_V>();
#endif
}

// Ultra-light standalone kernel class for tiny single-core FP32/FP16 tensors (SCH_MODE_5 / SCH_MODE_6)
template<class T>
class LayerNormV3Tiny {
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    GlobalTensor<T> x, gamma, beta, y, mean, rstd;

    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline void Load1D(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void LoadRows(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(T) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(T) > natBytes) ? ((rowStride * sizeof(T) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    __aicore__ inline void Write1D(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline void WriteRows(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

public:
    __aicore__ inline void RunTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        const uint32_t id = GetBlockIdx();
        if (id >= p->cores) return;
        uint64_t rowStart = 0ULL, rowEnd = p->rows;
        if (p->cores > 1U) {
            const uint64_t unit = p->rowUnit ? static_cast<uint64_t>(p->rowUnit) : 1ULL;
            const uint64_t groups = (p->rows + unit - 1ULL) / unit;
            const uint64_t base = groups / p->cores;
            const uint64_t extra = groups % p->cores;
            const uint64_t gStart = id * base + (id < extra ? id : extra);
            const uint64_t gCount = base + (id < extra ? 1ULL : 0ULL);
            rowStart = gStart * unit;
            rowEnd = (gStart + gCount) * unit;
            if (rowStart > p->rows) rowStart = p->rows;
            if (rowEnd > p->rows) rowEnd = p->rows;
            if (rowStart >= rowEnd) return;
        }
        const uint32_t rows = static_cast<uint32_t>(rowEnd - rowStart);
        const uint32_t width = static_cast<uint32_t>(p->width);
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
        const uint32_t elems = rows * rowStride;
        const bool gScalar = (p->gammaPeriod == 1ULL);
        const bool bScalar = (p->betaPeriod == 1ULL);
        const bool wantM = (meanAddr != nullptr);
        const bool wantR = (rstdAddr != nullptr);
        const bool pow2W = (width & (width - 1U)) == 0U;

        const uint64_t rowElemOff = rowStart * width;
        const bool xAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(xAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool yAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(yAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool gAl = !gScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(gammaAddr) & 31ULL) == 0ULL);
        const bool bAl = !bScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(betaAddr) & 31ULL) == 0ULL);

        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xAddr));
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gammaAddr));
        beta.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr));
        if (wantM) mean.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(meanAddr));
        if (wantR) rstd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstdAddr));

        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        const uint32_t chunks = full + (tail ? 1U : 0U);
        const bool useBrs = (width >= 128U && width <= 512U && tail == 0U && width == rowStride);
        const uint32_t blkCols = width / 8U;
        const uint32_t swElems = (width <= 64U) ? rowsPad : (useBrs ? (rows * blkCols) : (chunks * rowsPad));
        const uint32_t bSw = swElems * sizeof(float);
        const uint32_t bStat32 = rowsPad * sizeof(float);
        const uint32_t bBrc = rowsPad * 8U * sizeof(float);
        const uint32_t bData = elems * sizeof(T);
        const uint32_t bF32 = elems * sizeof(float);
        const uint32_t bParam = rowStride * sizeof(T);
        const uint32_t bParam32 = rowStride * sizeof(float);
        const uint32_t bStat16 = ((rowsPad * sizeof(T) + 31U) / 32U) * 32U;

        uint32_t off = 0U;
        const uint32_t oSw = off; off += bSw;
        const uint32_t oMean = off; off += bStat32;
        const uint32_t oRstd = off; off += bStat32;
        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oWVec = off; if constexpr (sizeof(T) == 4) { if (!pow2W) off += bStat32; }
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oY32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oOut = (sizeof(T) == 2) ? oX32 : off;
        if constexpr (sizeof(T) == 4) off += bData;
        const uint32_t oG = off; off += bParam;
        const uint32_t oB = off; off += bParam;
        const uint32_t oG32 = off; if constexpr (sizeof(T) == 2) { if (!gScalar) off += bParam32; }
        const uint32_t oB32 = off; if constexpr (sizeof(T) == 2) { if (!bScalar) off += bParam32; }
        const uint32_t oM16 = off; if constexpr (sizeof(T) == 2) off += bStat16;
        const uint32_t oR16 = off; if constexpr (sizeof(T) == 2) off += bStat16;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto input = slab[oIn].template ReinterpretCast<T>();
        auto output = slab[oOut].template ReinterpretCast<T>();
        auto scales = slab[oG].template ReinterpretCast<T>();
        auto biases = slab[oB].template ReinterpretCast<T>();

        LocalTensor<float> x32, y32, g32, b32, widthVec;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
            g32 = scales.template ReinterpretCast<float>();
            b32 = biases.template ReinterpretCast<float>();
        } else {
            x32 = slab[oX32].template ReinterpretCast<float>();
            y32 = slab[oY32].template ReinterpretCast<float>();
            if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();
            means16 = slab[oM16].template ReinterpretCast<T>();
            invs16 = slab[oR16].template ReinterpretCast<T>();
        }

        if (gAl) DataCopy(scales, gamma, width);
        else Load1D(scales, gamma, gScalar ? 1U : width);
        if (bAl) DataCopy(biases, beta, width);
        else Load1D(biases, beta, bScalar ? 1U : width);
        if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        Duplicate(ones, p->sqrtWidth, rows);
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) Duplicate(widthVec, p->widthAsFloat, rows);
        }
        Sync<HardEvent::MTE2_V>();
        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar || bScalar) {
            Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = Number<T>::Read(scales.GetValue(0));
            if (bScalar) b0 = Number<T>::Read(biases.GetValue(0));
        }

        if constexpr (sizeof(T) == 2) {
            Cast(x32, input.template ReinterpretCast<half>(), RoundMode::CAST_NONE, elems);
            if (!gScalar) Cast(g32, scales.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowStride);
            if (!bScalar) Cast(b32, biases.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowStride);
            PipeBarrier<PIPE_V>();
        }

        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        const BinaryRepeatParams repBrc{1, 1, 0, repStride, repStride, 1};
        const BinaryRepeatParams repParam{1, 1, 1, repStride, repStride, 0};

        if (width <= 64U) {
            WholeReduceSum(mean32, x32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], x32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(mean32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], x32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], x32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(mean32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
        if (pow2W || sizeof(T) == 2) Muls(mean32, mean32, p->invWidth, rows);
        else Div(mean32, mean32, widthVec, rows);
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(means16.template ReinterpretCast<half>(), mean32, RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(mean32, means16.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowsPad);
        }
        PipeBarrier<PIPE_V>();
        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (width <= 64U) {
            Sub(x32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Sub(x32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Sub(x32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, x32, elems);
        PipeBarrier<PIPE_V>();
        if (width <= 64U) {
            WholeReduceSum(rstd32, y32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], y32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(rstd32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], y32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], y32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(rstd32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        if (gScalar) {
            Muls(x32, x32, g0, elems);
        } else if (width <= 64U) {
            Mul(x32, x32, g32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(x32[c * 64U], x32[c * 64U], g32[c * 64U], 64, rCnt, repParam);
            if (tail) Mul(x32[full * 64U], x32[full * 64U], g32[full * 64U], tail, rCnt, repParam);
        }
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->wEps, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
        }
        Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (width <= 64U) {
            Mul(y32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(y32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Mul(y32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        if (bScalar) {
            Adds(y32, y32, b0, elems);
        } else if (width <= 64U) {
            Add(y32, y32, b32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Add(y32[c * 64U], y32[c * 64U], b32[c * 64U], 64, rCnt, repParam);
            if (tail) Add(y32[full * 64U], y32[full * 64U], b32[full * 64U], tail, rCnt, repParam);
        }
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(output.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, elems);
        }
        Sync<HardEvent::V_MTE3>();
        if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);
        if (wantM) {
            if constexpr (sizeof(T) == 4) Write1D(mean[rowStart], mean32.template ReinterpretCast<T>(), rows);
            else Write1D(mean[rowStart], means16, rows);
        }
        if (wantR) {
            if constexpr (sizeof(T) == 4) Write1D(rstd[rowStart], rstd32.template ReinterpretCast<T>(), rows);
            else Write1D(rstd[rowStart], invs16, rows);
        }
    }
};

// Ultra-light standalone kernel class for narrow BF16 tensors (SCH_MODE_7, e.g. T3/T5 & narrow BF16)
class LayerNormV3TinyBf16 {
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    GlobalTensor<uint16_t> x, gamma, beta, y, mean, rstd;

    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline void Load1D(LocalTensor<uint16_t> dst, GlobalTensor<uint16_t> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(uint16_t)), 0, 0, 0};
        const DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void LoadRows(LocalTensor<uint16_t> dst, GlobalTensor<uint16_t> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(uint16_t) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(uint16_t) > natBytes) ? ((rowStride * sizeof(uint16_t) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(uint16_t)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    __aicore__ inline void Write1D(GlobalTensor<uint16_t> dst, LocalTensor<uint16_t> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(uint16_t)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline void WriteRows(GlobalTensor<uint16_t> dst, LocalTensor<uint16_t> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(uint16_t)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

public:
    __aicore__ inline void RunTinyBf16(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                       GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        const uint32_t id = GetBlockIdx();
        if (id >= p->cores) return;
        uint64_t rowStart = 0ULL, rowEnd = p->rows;
        if (p->cores > 1U) {
            const uint64_t unit = p->rowUnit ? static_cast<uint64_t>(p->rowUnit) : 1ULL;
            const uint64_t groups = (p->rows + unit - 1ULL) / unit;
            const uint64_t base = groups / p->cores;
            const uint64_t extra = groups % p->cores;
            const uint64_t gStart = id * base + (id < extra ? id : extra);
            const uint64_t gCount = base + (id < extra ? 1ULL : 0ULL);
            rowStart = gStart * unit;
            rowEnd = (gStart + gCount) * unit;
            if (rowStart > p->rows) rowStart = p->rows;
            if (rowEnd > p->rows) rowEnd = p->rows;
            if (rowStart >= rowEnd) return;
        }
        const uint32_t rows = static_cast<uint32_t>(rowEnd - rowStart);
        const uint32_t width = static_cast<uint32_t>(p->width);
        constexpr uint32_t blockElems = 16U;
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
        const uint32_t elems = rows * rowStride;
        const bool gScalar = (p->gammaPeriod == 1ULL);
        const bool bScalar = (p->betaPeriod == 1ULL);
        const bool wantM = (meanAddr != nullptr);
        const bool wantR = (rstdAddr != nullptr);

        const uint64_t rowElemOff = rowStart * width;
        const bool xAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(xAddr) + rowElemOff * 2ULL) & 31ULL) == 0ULL);
        const bool yAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(yAddr) + rowElemOff * 2ULL) & 31ULL) == 0ULL);
        const bool gAl = !gScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(gammaAddr) & 31ULL) == 0ULL);
        const bool bAl = !bScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(betaAddr) & 31ULL) == 0ULL);

        x.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(xAddr));
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(gammaAddr));
        beta.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(betaAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(yAddr));
        if (wantM) mean.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(meanAddr));
        if (wantR) rstd.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(rstdAddr));

        const uint32_t bStat32 = rowsPad * sizeof(float);
        const uint32_t bBrc = rowsPad * 8U * sizeof(float);
        const uint32_t bData = elems * sizeof(uint16_t);
        const uint32_t bF32 = elems * sizeof(float);
        const uint32_t bParam = rowStride * sizeof(uint16_t);
        const uint32_t bParam32 = rowStride * sizeof(float);
        const uint32_t bStat16 = ((rowsPad * sizeof(uint16_t) + 31U) / 32U) * 32U;
        const bool useRegFold = (rows <= 16U);
        const uint32_t bTrans = useRegFold ? 0U : (rowsPad * width * sizeof(float));

        uint32_t off = 0U;
        const uint32_t oSw = off; off += bStat32;
        const uint32_t oMean = off; off += bStat32;
        const uint32_t oRstd = off; off += bStat32;
        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; off += bF32;
        const uint32_t oY32 = off; off += bF32;
        const uint32_t oG = off; off += gScalar ? 32U : bParam;
        const uint32_t oB = off; off += bScalar ? 32U : bParam;
        const uint32_t oG32 = off; if (!gScalar) off += bParam32;
        const uint32_t oB32 = off; if (!bScalar) off += bParam32;
        const uint32_t oM16 = off; off += bStat16;
        const uint32_t oR16 = off; off += bStat16;
        const uint32_t oTrans = off; off += bTrans;
        const uint32_t oIdx = off; off += bTrans;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto input = slab[oIn].template ReinterpretCast<uint16_t>();
        auto output = input; // single-batch: safe to alias output onto input after CastToFp32!
        auto x32 = slab[oX32].template ReinterpretCast<float>();
        auto y32 = slab[oY32].template ReinterpretCast<float>();
        auto means16 = slab[oM16].template ReinterpretCast<uint16_t>();
        auto invs16 = slab[oR16].template ReinterpretCast<uint16_t>();
        auto transF32 = slab[oTrans].template ReinterpretCast<float>();
        auto transU32 = slab[oTrans].template ReinterpretCast<uint32_t>();
        auto idxI32 = slab[oIdx].template ReinterpretCast<int32_t>();
        auto idxU32 = slab[oIdx].template ReinterpretCast<uint32_t>();
        auto scales = slab[oG].template ReinterpretCast<uint16_t>();
        auto biases = slab[oB].template ReinterpretCast<uint16_t>();
        LocalTensor<float> g32, b32;
        if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
        if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();

        if (gAl) DataCopy(scales, gamma, width);
        else Load1D(scales, gamma, gScalar ? 1U : width);
        if (bAl) DataCopy(biases, beta, width);
        else Load1D(biases, beta, bScalar ? 1U : width);
        if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        Duplicate(ones, 1.0f, rows);
        if (!useRegFold) {
            for (uint32_t r = 0; r < rowsPad; ++r) {
                idxI32.SetValue(r, static_cast<int32_t>(((r < rows ? r : 0U) * rowStride) * 4U));
            }
            Sync<HardEvent::S_V>();
            for (uint32_t c = 1U; c < width; c *= 2U) {
                const uint32_t more = (width - c < c) ? (width - c) : c;
                Adds(idxI32[c * rowsPad], idxI32, static_cast<int32_t>(c * 4U), static_cast<int32_t>(more * rowsPad));
                if (c * 2U < width) PipeBarrier<PIPE_V>();
            }
        }
        Sync<HardEvent::MTE2_V>();
        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar || bScalar) {
            Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = Number<uint16_t>::Read(scales.GetValue(0));
            if (bScalar) b0 = Number<uint16_t>::Read(biases.GetValue(0));
        }

        Cast(x32, input.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elems);
        if (!gScalar) Cast(g32, scales.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowStride);
        if (!bScalar) Cast(b32, biases.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowStride);
        PipeBarrier<PIPE_V>();

        if (useRegFold) {
            Sync<HardEvent::V_S>();
            FastFoldRowsBf16(mean32, x32, rows, width, rowStride);
            Sync<HardEvent::S_V>();
        } else {
        Gather(transU32, x32.template ReinterpretCast<uint32_t>(), idxU32, 0U, width * rowsPad);
        PipeBarrier<PIPE_V>();
        uint32_t cStart = 0U;
        if (width >= 2U) {
            Add(mean32, transF32, transF32[rowsPad], rows);
            PipeBarrier<PIPE_V>();
            Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
            cStart = 2U;
        } else {
            Adds(mean32, transF32, 0.0f, rowsPad);
            PipeBarrier<PIPE_V>();
            cStart = 1U;
        }
        for (uint32_t c = cStart; c < width; ++c) {
            Add(mean32, mean32, transF32[c * rowsPad], rows);
            PipeBarrier<PIPE_V>();
            Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
        }
        }
        Muls(mean32, mean32, p->invWidth, rows);
        PipeBarrier<PIPE_V>();
        Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
        PipeBarrier<PIPE_V>();
        Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
        PipeBarrier<PIPE_V>();

        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        const BinaryRepeatParams repBrc{1, 1, 0, repStride, repStride, 1};
        const BinaryRepeatParams repParam{1, 1, 1, repStride, repStride, 0};

        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        Sub(x32, x32, brc, width, rCnt, repBrc);
        PipeBarrier<PIPE_V>();
        Cast(output.template ReinterpretCast<bfloat16_t>(), x32, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        Cast(x32, output.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, x32, elems);
        PipeBarrier<PIPE_V>();
        Cast(output.template ReinterpretCast<bfloat16_t>(), y32, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        Cast(y32, output.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();

        if (useRegFold) {
            Sync<HardEvent::V_S>();
            FastFoldRowsBf16(rstd32, y32, rows, width, rowStride);
            Sync<HardEvent::S_V>();
        } else {
            uint32_t cStart = 0U;
        Gather(transU32, y32.template ReinterpretCast<uint32_t>(), idxU32, 0U, width * rowsPad);
        PipeBarrier<PIPE_V>();
        if (width >= 2U) {
            Add(rstd32, transF32, transF32[rowsPad], rows);
            PipeBarrier<PIPE_V>();
            Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
            cStart = 2U;
        } else {
            Adds(rstd32, transF32, 0.0f, rowsPad);
            PipeBarrier<PIPE_V>();
            cStart = 1U;
        }
        for (uint32_t c = cStart; c < width; ++c) {
            Add(rstd32, rstd32, transF32[c * rowsPad], rows);
            PipeBarrier<PIPE_V>();
            Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
        }
        }
        Muls(rstd32, rstd32, p->invWidth, rows);
        PipeBarrier<PIPE_V>();
        Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
        PipeBarrier<PIPE_V>();
        Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->epsilon, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if (wantR) Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
        if (gScalar) {
            Muls(sumWork, rstd32, g0, rows);
            PipeBarrier<PIPE_V>();
            Brcb(brc, sumWork, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        } else {
            Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        }
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, brc, width, rCnt, repBrc);
        if (!gScalar) {
            PipeBarrier<PIPE_V>();
            Mul(y32, y32, g32, width, rCnt, repParam);
        }
        PipeBarrier<PIPE_V>();
        if (bScalar) Adds(y32, y32, b0, elems);
        else Add(y32, y32, b32, width, rCnt, repParam);
        PipeBarrier<PIPE_V>();
        Cast(output.template ReinterpretCast<bfloat16_t>(), y32, RoundMode::CAST_RINT, elems);
        Sync<HardEvent::V_MTE3>();
        if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);
        if (wantM) Write1D(mean[rowStart], means16, rows);
        if (wantR) Write1D(rstd[rowStart], invs16, rows);
    }
};

template<class T>
class MixedTiny {
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    GlobalTensor<T> x, gamma, beta, y, mean, rstd;
    GlobalTensor<float> fg, fb;
    __aicore__ __attribute__((noinline)) void Weight(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n) {
        const DataCopyExtParams copy{1, n * 4U, 0, 0, 0};
        const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }

    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline void Load1D(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void LoadRows(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(T) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(T) > natBytes) ? ((rowStride * sizeof(T) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    __aicore__ inline void Write1D(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline void WriteRows(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

public:
    __aicore__ inline void RunTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        const uint32_t id = GetBlockIdx();
        if (id >= p->cores) return;
        uint64_t rowStart = 0ULL, rowEnd = p->rows;
        if (p->cores > 1U) {
            const uint64_t unit = p->rowUnit ? static_cast<uint64_t>(p->rowUnit) : 1ULL;
            const uint64_t groups = (p->rows + unit - 1ULL) / unit;
            const uint64_t base = groups / p->cores;
            const uint64_t extra = groups % p->cores;
            const uint64_t gStart = id * base + (id < extra ? id : extra);
            const uint64_t gCount = base + (id < extra ? 1ULL : 0ULL);
            rowStart = gStart * unit;
            rowEnd = (gStart + gCount) * unit;
            if (rowStart > p->rows) rowStart = p->rows;
            if (rowEnd > p->rows) rowEnd = p->rows;
            if (rowStart >= rowEnd) return;
        }
        const uint32_t rows = static_cast<uint32_t>(rowEnd - rowStart);
        const uint32_t width = static_cast<uint32_t>(p->width);
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
        const uint32_t elems = rows * rowStride;
        const bool gScalar = (p->gammaPeriod == 1ULL);
        const bool bScalar = (p->betaPeriod == 1ULL);
        constexpr bool mixed = true;
        if constexpr (mixed) {
            fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gammaAddr));
            fb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(betaAddr));
        }
        const bool wantM = (meanAddr != nullptr);
        const bool wantR = (rstdAddr != nullptr);
        const bool pow2W = (width & (width - 1U)) == 0U;

        const uint64_t rowElemOff = rowStart * width;
        const bool xAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(xAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool yAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(yAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool gAl = !gScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(gammaAddr) & 31ULL) == 0ULL);
        const bool bAl = !bScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(betaAddr) & 31ULL) == 0ULL);

        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xAddr));
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gammaAddr));
        beta.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr));
        if (wantM) mean.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(meanAddr));
        if (wantR) rstd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstdAddr));

        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        const uint32_t chunks = full + (tail ? 1U : 0U);
        const bool useBrs = (width >= 128U && width <= 512U && tail == 0U && width == rowStride);
        const uint32_t blkCols = width / 8U;
        const uint32_t swElems = (width <= 64U) ? rowsPad : (useBrs ? (rows * blkCols) : (chunks * rowsPad));
        const uint32_t bSw = swElems * sizeof(float);
        const uint32_t bStat32 = rowsPad * sizeof(float);
        const uint32_t bBrc = rowsPad * 8U * sizeof(float);
        const uint32_t bData = elems * sizeof(T);
        const uint32_t bF32 = elems * sizeof(float);
        const uint32_t bParam = rowStride * sizeof(T);
        const uint32_t bParam32 = rowStride * sizeof(float);
        const uint32_t bStat16 = ((rowsPad * sizeof(T) + 31U) / 32U) * 32U;

        uint32_t off = 0U;
        const uint32_t oSw = off; off += bSw;
        const uint32_t oMean = off; off += bStat32;
        const uint32_t oRstd = off; off += bStat32;
        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oWVec = off; if constexpr (sizeof(T) == 4) { if (!pow2W) off += bStat32; }
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oY32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oOut = (sizeof(T) == 2) ? oX32 : off;
        if constexpr (sizeof(T) == 4) off += bData;
        const uint32_t oG = off; off += bParam;
        const uint32_t oB = off; off += bParam;
        const uint32_t oG32 = off; if constexpr (sizeof(T) == 2) { if (!gScalar) off += bParam32; }
        const uint32_t oB32 = off; if constexpr (sizeof(T) == 2) { if (!bScalar) off += bParam32; }
        const uint32_t oM16 = off; if constexpr (sizeof(T) == 2) off += bStat16;
        const uint32_t oR16 = off; if constexpr (sizeof(T) == 2) off += bStat16;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto input = slab[oIn].template ReinterpretCast<T>();
        auto output = slab[oOut].template ReinterpretCast<T>();
        auto scales = slab[oG].template ReinterpretCast<T>();
        auto biases = slab[oB].template ReinterpretCast<T>();

        LocalTensor<float> x32, y32, g32, b32, widthVec;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
            g32 = scales.template ReinterpretCast<float>();
            b32 = biases.template ReinterpretCast<float>();
        } else {
            x32 = slab[oX32].template ReinterpretCast<float>();
            y32 = slab[oY32].template ReinterpretCast<float>();
            if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();
            means16 = slab[oM16].template ReinterpretCast<T>();
            invs16 = slab[oR16].template ReinterpretCast<T>();
        }

        if constexpr (mixed) {
            if (!gScalar) Weight(g32, fg, width);
            if (!bScalar) Weight(b32, fb, width);
        } else {
        if (gAl) DataCopy(scales, gamma, width);
        else Load1D(scales, gamma, gScalar ? 1U : width);
        if (bAl) DataCopy(biases, beta, width);
        else Load1D(biases, beta, bScalar ? 1U : width);
        }
        if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        Duplicate(ones, p->sqrtWidth, rows);
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) Duplicate(widthVec, p->widthAsFloat, rows);
        }
        Sync<HardEvent::MTE2_V>();
        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar || bScalar) {
            Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = mixed ? fg.GetValue(0) : Number<T>::Read(scales.GetValue(0));
            if (bScalar) b0 = mixed ? fb.GetValue(0) : Number<T>::Read(biases.GetValue(0));
        }

        if constexpr (sizeof(T) == 2) {
            Cast(x32, input.template ReinterpretCast<half>(), RoundMode::CAST_NONE, elems);
            if (!mixed && !gScalar) Cast(g32, scales.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowStride);
            if (!mixed && !bScalar) Cast(b32, biases.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowStride);
            PipeBarrier<PIPE_V>();
        }

        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        const BinaryRepeatParams repBrc{1, 1, 0, repStride, repStride, 1};
        const BinaryRepeatParams repParam{1, 1, 1, repStride, repStride, 0};

        if (width <= 64U) {
            WholeReduceSum(mean32, x32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], x32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(mean32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], x32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], x32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(mean32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
        if (pow2W || sizeof(T) == 2) Muls(mean32, mean32, p->invWidth, rows);
        else Div(mean32, mean32, widthVec, rows);
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(means16.template ReinterpretCast<half>(), mean32, RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(mean32, means16.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowsPad);
        }
        PipeBarrier<PIPE_V>();
        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (width <= 64U) {
            Sub(x32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Sub(x32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Sub(x32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, x32, elems);
        PipeBarrier<PIPE_V>();
        if (width <= 64U) {
            WholeReduceSum(rstd32, y32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], y32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(rstd32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], y32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], y32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(rstd32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        if (gScalar) {
            Muls(x32, x32, g0, elems);
        } else if (width <= 64U) {
            Mul(x32, x32, g32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(x32[c * 64U], x32[c * 64U], g32[c * 64U], 64, rCnt, repParam);
            if (tail) Mul(x32[full * 64U], x32[full * 64U], g32[full * 64U], tail, rCnt, repParam);
        }
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->wEps, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
        }
        Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (width <= 64U) {
            Mul(y32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(y32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Mul(y32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        if (bScalar) {
            Adds(y32, y32, b0, elems);
        } else if (width <= 64U) {
            Add(y32, y32, b32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Add(y32[c * 64U], y32[c * 64U], b32[c * 64U], 64, rCnt, repParam);
            if (tail) Add(y32[full * 64U], y32[full * 64U], b32[full * 64U], tail, rCnt, repParam);
        }
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(output.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, elems);
        }
        Sync<HardEvent::V_MTE3>();
        if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);
        if (wantM) {
            if constexpr (sizeof(T) == 4) Write1D(mean[rowStart], mean32.template ReinterpretCast<T>(), rows);
            else Write1D(mean[rowStart], means16, rows);
        }
        if (wantR) {
            if constexpr (sizeof(T) == 4) Write1D(rstd[rowStart], rstd32.template ReinterpretCast<T>(), rows);
            else Write1D(rstd[rowStart], invs16, rows);
        }
    }
};

// Ultra-light standalone kernel class for narrow BF16 tensors (SCH_MODE_7, e.g. T3/T5 & narrow BF16)
class MixedTinyBf16 {
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    GlobalTensor<uint16_t> x, gamma, beta, y, mean, rstd;
    GlobalTensor<float> fg, fb;
    __aicore__ __attribute__((noinline)) void Weight(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n) {
        const DataCopyExtParams copy{1, n * 4U, 0, 0, 0};
        const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }

    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline void Load1D(LocalTensor<uint16_t> dst, GlobalTensor<uint16_t> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(uint16_t)), 0, 0, 0};
        const DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void LoadRows(LocalTensor<uint16_t> dst, GlobalTensor<uint16_t> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(uint16_t) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(uint16_t) > natBytes) ? ((rowStride * sizeof(uint16_t) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(uint16_t)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    __aicore__ inline void Write1D(GlobalTensor<uint16_t> dst, LocalTensor<uint16_t> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(uint16_t)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline void WriteRows(GlobalTensor<uint16_t> dst, LocalTensor<uint16_t> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(uint16_t)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

public:
    __aicore__ inline void RunTinyBf16(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                       GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        const uint32_t id = GetBlockIdx();
        if (id >= p->cores) return;
        uint64_t rowStart = 0ULL, rowEnd = p->rows;
        if (p->cores > 1U) {
            const uint64_t unit = p->rowUnit ? static_cast<uint64_t>(p->rowUnit) : 1ULL;
            const uint64_t groups = (p->rows + unit - 1ULL) / unit;
            const uint64_t base = groups / p->cores;
            const uint64_t extra = groups % p->cores;
            const uint64_t gStart = id * base + (id < extra ? id : extra);
            const uint64_t gCount = base + (id < extra ? 1ULL : 0ULL);
            rowStart = gStart * unit;
            rowEnd = (gStart + gCount) * unit;
            if (rowStart > p->rows) rowStart = p->rows;
            if (rowEnd > p->rows) rowEnd = p->rows;
            if (rowStart >= rowEnd) return;
        }
        const uint32_t rows = static_cast<uint32_t>(rowEnd - rowStart);
        const uint32_t width = static_cast<uint32_t>(p->width);
        constexpr uint32_t blockElems = 16U;
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
        const uint32_t elems = rows * rowStride;
        const bool gScalar = (p->gammaPeriod == 1ULL);
        const bool bScalar = (p->betaPeriod == 1ULL);
        constexpr bool mixed = true;
        if constexpr (mixed) {
            fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gammaAddr));
            fb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(betaAddr));
        }
        const bool wantM = (meanAddr != nullptr);
        const bool wantR = (rstdAddr != nullptr);

        const uint64_t rowElemOff = rowStart * width;
        const bool xAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(xAddr) + rowElemOff * 2ULL) & 31ULL) == 0ULL);
        const bool yAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(yAddr) + rowElemOff * 2ULL) & 31ULL) == 0ULL);
        const bool gAl = !gScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(gammaAddr) & 31ULL) == 0ULL);
        const bool bAl = !bScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(betaAddr) & 31ULL) == 0ULL);

        x.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(xAddr));
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(gammaAddr));
        beta.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(betaAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(yAddr));
        if (wantM) mean.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(meanAddr));
        if (wantR) rstd.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(rstdAddr));

        const uint32_t bStat32 = rowsPad * sizeof(float);
        const uint32_t bBrc = rowsPad * 8U * sizeof(float);
        const uint32_t bData = elems * sizeof(uint16_t);
        const uint32_t bF32 = elems * sizeof(float);
        const uint32_t bParam = rowStride * sizeof(uint16_t);
        const uint32_t bParam32 = rowStride * sizeof(float);
        const uint32_t bStat16 = ((rowsPad * sizeof(uint16_t) + 31U) / 32U) * 32U;
        const bool useRegFold = (rows <= 16U);
        const uint32_t bTrans = useRegFold ? 0U : (rowsPad * width * sizeof(float));

        uint32_t off = 0U;
        const uint32_t oSw = off; off += bStat32;
        const uint32_t oMean = off; off += bStat32;
        const uint32_t oRstd = off; off += bStat32;
        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; off += bF32;
        const uint32_t oY32 = off; off += bF32;
        const uint32_t oG = off; if (!gScalar) off += bParam;
        const uint32_t oB = off; if (!bScalar) off += bParam;
        const uint32_t oG32 = off; if (!gScalar) off += bParam32;
        const uint32_t oB32 = off; if (!bScalar) off += bParam32;
        const uint32_t oM16 = off; off += bStat16;
        const uint32_t oR16 = off; off += bStat16;
        const uint32_t oTrans = off; off += bTrans;
        const uint32_t oIdx = off; off += bTrans;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto input = slab[oIn].template ReinterpretCast<uint16_t>();
        auto output = input; // single-batch: safe to alias output onto input after CastToFp32!
        auto x32 = slab[oX32].template ReinterpretCast<float>();
        auto y32 = slab[oY32].template ReinterpretCast<float>();
        auto means16 = slab[oM16].template ReinterpretCast<uint16_t>();
        auto invs16 = slab[oR16].template ReinterpretCast<uint16_t>();
        auto transF32 = slab[oTrans].template ReinterpretCast<float>();
        auto transU32 = slab[oTrans].template ReinterpretCast<uint32_t>();
        auto idxI32 = slab[oIdx].template ReinterpretCast<int32_t>();
        auto idxU32 = slab[oIdx].template ReinterpretCast<uint32_t>();
        LocalTensor<uint16_t> scales, biases;
        LocalTensor<float> g32, b32;
        if (!gScalar) {
            scales = slab[oG].template ReinterpretCast<uint16_t>();
            g32 = slab[oG32].template ReinterpretCast<float>();
        }
        if (!bScalar) {
            biases = slab[oB].template ReinterpretCast<uint16_t>();
            b32 = slab[oB32].template ReinterpretCast<float>();
        }

        if constexpr (mixed) {
            if (!gScalar) Weight(g32, fg, width);
            if (!bScalar) Weight(b32, fb, width);
        } else {
        if (!gScalar) {
            if (gAl) DataCopy(scales, gamma, width);
            else Load1D(scales, gamma, width);
        }
        if (!bScalar) {
            if (bAl) DataCopy(biases, beta, width);
            else Load1D(biases, beta, width);
        }
        }
        if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        Duplicate(ones, 1.0f, rows);
        const float g0 = gScalar ? (mixed ? fg.GetValue(0) : Number<uint16_t>::Read(gamma.GetValue(0))) : 1.0f;
        const float b0 = bScalar ? (mixed ? fb.GetValue(0) : Number<uint16_t>::Read(beta.GetValue(0))) : 0.0f;
        if (!useRegFold) {
        for (uint32_t r = 0; r < rowsPad; ++r) {
            idxI32.SetValue(r, static_cast<int32_t>(((r < rows ? r : 0U) * rowStride) * 4U));
        }
        Sync<HardEvent::S_V>();
        for (uint32_t c = 1U; c < width; c *= 2U) {
            const uint32_t more = (width - c < c) ? (width - c) : c;
            Adds(idxI32[c * rowsPad], idxI32, static_cast<int32_t>(c * 4U), static_cast<int32_t>(more * rowsPad));
            if (c * 2U < width) PipeBarrier<PIPE_V>();
        }
        }
        Sync<HardEvent::MTE2_V>();

        Cast(x32, input.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elems);
        if (!mixed && !gScalar) Cast(g32, scales.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, width);
        if (!mixed && !bScalar) Cast(b32, biases.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();

        if (useRegFold) {
            Sync<HardEvent::V_S>();
            FastFoldRowsBf16(mean32, x32, rows, width, rowStride);
            Sync<HardEvent::S_V>();
        } else {
        Gather(transU32, x32.template ReinterpretCast<uint32_t>(), idxU32, 0U, width * rowsPad);
        PipeBarrier<PIPE_V>();
        uint32_t cStart = 0U;
        if (width >= 2U) {
            Add(mean32, transF32, transF32[rowsPad], rows);
            PipeBarrier<PIPE_V>();
            Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
            cStart = 2U;
        } else {
            Adds(mean32, transF32, 0.0f, rowsPad);
            PipeBarrier<PIPE_V>();
            cStart = 1U;
        }
        for (uint32_t c = cStart; c < width; ++c) {
            OrderedStep(mean32, transF32[c * rowsPad], means16.template ReinterpretCast<bfloat16_t>(), rows);
        }
        }
        Muls(mean32, mean32, p->invWidth, rows);
        PipeBarrier<PIPE_V>();
        Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
        PipeBarrier<PIPE_V>();
        Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
        PipeBarrier<PIPE_V>();

        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        const BinaryRepeatParams repBrc{1, 1, 0, repStride, repStride, 1};
        const BinaryRepeatParams repParam{1, 1, 1, repStride, repStride, 0};

        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        Sub(x32, x32, brc, width, rCnt, repBrc);
        PipeBarrier<PIPE_V>();
        Cast(output.template ReinterpretCast<bfloat16_t>(), x32, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        Cast(x32, output.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, x32, elems);
        PipeBarrier<PIPE_V>();
        Cast(output.template ReinterpretCast<bfloat16_t>(), y32, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        Cast(y32, output.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();

        if (useRegFold) {
            Sync<HardEvent::V_S>();
            FastFoldRowsBf16(rstd32, y32, rows, width, rowStride);
            Sync<HardEvent::S_V>();
        } else {
            uint32_t cStart = 0U;
        Gather(transU32, y32.template ReinterpretCast<uint32_t>(), idxU32, 0U, width * rowsPad);
        PipeBarrier<PIPE_V>();
        if (width >= 2U) {
            Add(rstd32, transF32, transF32[rowsPad], rows);
            PipeBarrier<PIPE_V>();
            Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
            cStart = 2U;
        } else {
            Adds(rstd32, transF32, 0.0f, rowsPad);
            PipeBarrier<PIPE_V>();
            cStart = 1U;
        }
        for (uint32_t c = cStart; c < width; ++c) {
            OrderedStep(rstd32, transF32[c * rowsPad], invs16.template ReinterpretCast<bfloat16_t>(), rows);
        }
        }
        Muls(rstd32, rstd32, p->invWidth, rows);
        PipeBarrier<PIPE_V>();
        Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
        PipeBarrier<PIPE_V>();
        Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->epsilon, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if (wantR) Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
        if (gScalar) {
            Muls(sumWork, rstd32, g0, rows);
            PipeBarrier<PIPE_V>();
            Brcb(brc, sumWork, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        } else {
            Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        }
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, brc, width, rCnt, repBrc);
        if (!gScalar) {
            PipeBarrier<PIPE_V>();
            Mul(y32, y32, g32, width, rCnt, repParam);
        }
        PipeBarrier<PIPE_V>();
        if (bScalar) Adds(y32, y32, b0, elems);
        else Add(y32, y32, b32, width, rCnt, repParam);
        PipeBarrier<PIPE_V>();
        Cast(output.template ReinterpretCast<bfloat16_t>(), y32, RoundMode::CAST_RINT, elems);
        Sync<HardEvent::V_MTE3>();
        if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);
        if (wantM) Write1D(mean[rowStart], means16, rows);
        if (wantR) Write1D(rstd[rowStart], invs16, rows);
    }
};

template<class T>
class LayerNormV3 {
    static constexpr uint32_t chunk = 256;
    static constexpr uint32_t batchCapFp32 = 19456;
    static constexpr uint32_t batchCap16 = 14848;
    static constexpr uint32_t batchCapBf16 = 9216;
    static constexpr uint32_t wideTile = 4096;
    static constexpr uint32_t sumWorkElems = 1024;
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    TBuf<TPosition::VECOUT> stage;
    TBuf<TPosition::VECCALC> root;
    GlobalTensor<T> x, gamma, beta, y, mean, rstd;
    GlobalTensor<T> wsMean, wsRstd;
    GlobalTensor<float> gamma32, beta32;
    const LayerNormV3FastTilingData* plan;
    const LayerNormV3TilingData* fullPlan;
    bool wantMean, wantRstd, useWs;
    bool xAl32, yAl32, gAl32, bAl32;
    uint32_t workers, slotElems;

    __aicore__ inline float Round(float f) {
        if constexpr (sizeof(T) == 2) {
            if (plan->bf16) {
                FloatBits fb;
                fb.value = f;
                fb.bits = (fb.bits + 0x7fffU + ((fb.bits >> 16) & 1U)) & 0xffff0000U;
                return fb.value;
            }
        }
        return Number<T>::Read(Number<T>::Write(f));
    }
    __aicore__ inline float Read(GlobalTensor<T>& a, uint64_t idx) {
        return Number<T>::Read(a[idx].GetValue(0));
    }
    __aicore__ inline uint64_t ParamIndex(uint64_t i, uint64_t period, const uint64_t* strides) {
        if (period) return i % period;
        uint64_t offset = 0;
        for (uint32_t d = fullPlan->rank; d > 0 && i; --d) {
            offset += (i % fullPlan->shape[d - 1]) * strides[d - 1];
            i /= fullPlan->shape[d - 1];
        }
        return offset;
    }
    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline float Root(float f) {
        auto v = root.Get<float>();
        v.SetValue(0, f);
        Sync<HardEvent::S_V>();
        Sqrt(v, v, 1);
        Sync<HardEvent::V_S>();
        return v.GetValue(0);
    }
    __aicore__ inline void Store(GlobalTensor<T>& dst, uint64_t offset, uint32_t count) {
        Sync<HardEvent::S_MTE3>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst[offset], stage.Get<T>(), copy);
        Sync<HardEvent::MTE3_S>();
    }
    __aicore__ inline void Stat(GlobalTensor<T>& dst, uint64_t row, float value) {
        stage.Get<T>().SetValue(0, Number<T>::Write(value));
        Store(dst, row, 1);
    }
    template<bool squares>
    __aicore__ inline float Term(uint64_t idx, float center) {
        const float v = Read(x, idx);
        if constexpr (squares) {
            float delta = Round(v - center);
            return Round(delta * delta);
        }
        return v;
    }
    template<bool squares>
    __aicore__ inline float Sum(uint64_t offset, uint64_t n, float center) {
        float total = 0;
        if (plan->bf16) {
            for (uint64_t i = 0; i < n; ++i) total = Round(total + Term<squares>(offset + i, center));
            return total;
        }
        const uint32_t blockWidth = sizeof(T) == 4 && n <= 65536 ? 65536 : 8192;
        while (n) {
            uint32_t size = n > blockWidth ? blockWidth : static_cast<uint32_t>(n);
            uint32_t pending[10], depth = 0;
            float left[10];
            bool visited[10];
            uint32_t len = size;
            for (;;) {
                while (len > 128) {
                    uint32_t halfLen = (len / 2) & ~7U;
                    pending[depth] = len - halfLen;
                    visited[depth++] = false;
                    len = halfLen;
                }
                uint32_t k = 0;
                float sum = 0;
                if (len >= 8) {
                    float lane[8];
                    for (; k < 8; ++k) lane[k] = Term<squares>(offset + k, center);
                    for (; k + 8 <= len; k += 8)
                        for (uint32_t j = 0; j < 8; ++j) lane[j] += Term<squares>(offset + k + j, center);
                    sum = ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
                }
                for (; k < len; ++k) sum += Term<squares>(offset + k, center);
                offset += len;
                while (depth && visited[depth - 1]) sum = left[--depth] + sum;
                if (!depth) { total += sum; break; }
                left[depth - 1] = sum;
                visited[depth - 1] = true;
                len = pending[depth - 1];
            }
            n -= size;
        }
        return total;
    }
    __aicore__ inline float InverseStd(float sd) {
        return plan->bf16 ? 1.0f / sd : Round(1.0f / Round(sd));
    }
    __aicore__ inline void Stats(uint64_t row, float& avg, float& inv) {
        if (plan->width == 0) {
            FloatBits nan;
            nan.bits = 0x7fc00000U;
            avg = inv = nan.value;
            return;
        }
        const uint64_t n = plan->width, base = row * n;
        const float sum = Sum<false>(base, n, 0);
        avg = Round(sum / plan->widthAsFloat);
        const float center = Round(Round(sum) / plan->widthAsFloat);
        const float variance = Round(Round(Sum<true>(base, n, center)) / plan->widthAsFloat);
        const float ve = plan->bf16 ? variance + plan->epsilon : Round(variance + Round(plan->epsilon));
        inv = InverseStd(Root(ve));
    }
    __aicore__ inline T Scale(float centered, float inv, float g, float b) {
        if (plan->bf16 || plan->floatParams) {
            float normalized = centered * inv;
            if (!plan->bf16) normalized = Round(normalized);
            volatile float scaled = normalized * g;
            return Number<T>::Write(scaled + b);
        }
        float norm = Round(centered * inv);
        return Number<T>::Write(Round(norm * g) + b);
    }
    __aicore__ inline T Affine(uint64_t outputIndex, uint64_t xIndex, float avg, float inv) {
        float centered = Round(Read(x, xIndex) - avg);
        uint64_t gi = ParamIndex(outputIndex, fullPlan->gammaPeriod, fullPlan->gammaStride);
        uint64_t bi = ParamIndex(outputIndex, fullPlan->betaPeriod, fullPlan->betaStride);
        if (plan->floatParams)
            return Scale(centered, inv, gamma32[gi].GetValue(0), beta32[bi].GetValue(0));
        return Scale(centered, inv, Read(gamma, gi), Read(beta, bi));
    }
    __aicore__ inline void Row(uint64_t row) {
        float avg, inv;
        Stats(row, avg, inv);
        uint64_t n = plan->width, base = row * n;
        if (wantMean) Stat(mean, row, avg);
        if (wantRstd) Stat(rstd, row, inv);
        if (plan->expanded) return;
        auto out = stage.Get<T>();
        for (uint64_t start = 0; start < n; start += chunk) {
            uint32_t count = n - start < chunk ? static_cast<uint32_t>(n - start) : chunk;
            for (uint32_t i = 0; i < count; ++i) {
                uint64_t idx = base + start + i;
                out.SetValue(i, Affine(idx, idx, avg, inv));
            }
            Store(y, base + start, count);
        }
    }
    __aicore__ inline void Expanded(uint32_t id) {
        uint64_t lastRow = UINT64_MAX;
        float avg = 0, inv = 0;
        auto out = stage.Get<T>();
        for (uint64_t start = uint64_t(id) * chunk; start < plan->outputSize; start += uint64_t(workers) * chunk) {
            uint32_t count = plan->outputSize - start < chunk ? plan->outputSize - start : chunk;
            for (uint32_t i = 0; i < count; ++i) {
                uint64_t xi = ParamIndex(start + i, 0, fullPlan->xStride);
                uint64_t row = xi / plan->width;
                if (row != lastRow) { Stats(row, avg, inv); lastRow = row; }
                out.SetValue(i, Affine(start + i, xi, avg, inv));
            }
            Store(y, start, count);
        }
    }

    template<class U>
    __aicore__ inline void Load1D(LocalTensor<U> dst, GlobalTensor<U> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(U)), 0, 0, 0};
        const DataCopyPadExtParams<U> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    template<class U>
    __aicore__ inline void LoadRows(LocalTensor<U> dst, GlobalTensor<U> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(U) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(U) > natBytes) ? ((rowStride * sizeof(U) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(U)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<U> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    template<class U>
    __aicore__ inline void Write1D(GlobalTensor<U> dst, LocalTensor<U> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(U)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    template<class U>
    __aicore__ inline void WriteRows(GlobalTensor<U> dst, LocalTensor<U> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(U)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

    template<class U>
    __aicore__ inline void Load1DAl(LocalTensor<U> dst, GlobalTensor<U> src, uint64_t off, uint32_t n, bool baseAl32) {
        if (baseAl32 && (((off * sizeof(U)) & 31ULL) == 0ULL) && (((n * sizeof(U)) & 31U) == 0U)) {
            DataCopy(dst, src[off], n);
        } else {
            Load1D(dst, src[off], n);
        }
    }
    template<class U>
    __aicore__ inline void Write1DAl(GlobalTensor<U> dst, uint64_t off, LocalTensor<U> src, uint32_t n, bool baseAl32) {
        if (baseAl32 && (((off * sizeof(U)) & 31ULL) == 0ULL) && (((n * sizeof(U)) & 31U) == 0U)) {
            DataCopy(dst[off], src, n);
        } else {
            Write1D(dst[off], src, n);
        }
    }
    template<class U>
    __aicore__ inline void LoadRowsAl(LocalTensor<U> dst, GlobalTensor<U> src, uint64_t off,
                                      uint32_t rows, uint32_t width, uint32_t rowStride, bool baseAl32) {
        if (width == rowStride || rows == 1U) {
            Load1DAl(dst, src, off, rows * width, baseAl32);
        } else {
            LoadRows(dst, src[off], rows, width, rowStride);
        }
    }
    template<class U>
    __aicore__ inline void WriteRowsAl(GlobalTensor<U> dst, uint64_t off, LocalTensor<U> src,
                                       uint32_t rows, uint32_t width, uint32_t rowStride, bool baseAl32) {
        if (width == rowStride || rows == 1U) {
            Write1DAl(dst, off, src, rows * width, baseAl32);
        } else {
            WriteRows(dst[off], src, rows, width, rowStride);
        }
    }

    __aicore__ inline void WorkerRange(uint32_t id, uint64_t& rowStart, uint64_t& rowEnd) const {
        if (workers <= 1U) {
            rowStart = 0ULL;
            rowEnd = plan->rows;
            return;
        }
        const uint64_t unit = plan->rowUnit ? static_cast<uint64_t>(plan->rowUnit) : 256ULL;
        const uint64_t totalGroups = (plan->rows + unit - 1) / unit;
        const uint64_t baseG = totalGroups / workers;
        const uint64_t extraG = totalGroups % workers;
        const uint64_t gStart = id * baseG + (id < extraG ? id : extraG);
        const uint64_t gCount = baseG + (id < extraG ? 1 : 0);
        rowStart = gStart * unit;
        rowEnd = (gStart + gCount) * unit;
        if (rowStart > plan->rows) rowStart = plan->rows;
        if (rowEnd > plan->rows) rowEnd = plan->rows;
    }

    __aicore__ inline void CastToFp32(LocalTensor<float> dst, LocalTensor<T> src, uint32_t count) {
        if constexpr (sizeof(T) == 2) {
            if (plan->bf16) {
                Cast(dst, src.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, count);
            } else {
                Cast(dst, src.template ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
            }
        }
    }
    __aicore__ inline void CastFromFp32(LocalTensor<T> dst, LocalTensor<float> src, uint32_t count) {
        if constexpr (sizeof(T) == 2) {
            if (plan->bf16) {
                Cast(dst.template ReinterpretCast<bfloat16_t>(), src, RoundMode::CAST_RINT, count);
            } else {
                Cast(dst.template ReinterpretCast<half>(), src, RoundMode::CAST_NONE, count);
            }
        }
    }

    // Hardware WholeReduceSum across `rows` rows (rows <= 255), ANY width 1..8192, rowStride % 8 == 0.
    // When uniformLw != 0 (uniform NumPy leaves), folds stride-8 leaves via vector Add to match NumPy bit-for-bit.
    __aicore__ inline void VecRowSum(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> work,
                                     uint32_t rows, uint32_t width, uint32_t rowStride) {
        const int32_t rCnt = static_cast<int32_t>(rows);
        const int32_t srcRep = static_cast<int32_t>(rowStride / 8U);
        if (width <= 64U) {
            WholeReduceSum(dst, src, static_cast<int32_t>(width), rCnt, 1, 1, srcRep);
            return;
        }
        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        if (width >= 128U && width <= 512U && tail == 0U && width == rowStride && rows * (width / 8U) <= 1024U) {
            const uint32_t blkCols = width / 8U;
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(work[r0 * blkCols], src[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, work, static_cast<int32_t>(blkCols), rCnt, 1, 1, static_cast<int32_t>(full));
            return;
        }
        if (width >= 512U && width <= 4096U && (width & 511U) == 0 && width == rowStride && rows * full <= 1024U) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                WholeReduceSum(work[r0 * full], src[r0 * rowStride], 64, static_cast<int32_t>(rn * full), 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, work, static_cast<int32_t>(full), rCnt, 1, 1, static_cast<int32_t>(full / 8U));
            return;
        }
        if (width <= 512U) {
            const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
            const uint32_t chunks = full + (tail ? 1U : 0U);
            const bool oneBarWrs = (tail == 0U) &&
                                   ((full >= 5U && rows <= 12U) || (full >= 3U && rows <= 6U)) &&
                                   (rows * 8U <= 1024U);
            if (oneBarWrs || (chunks >= 5U && rows <= 8U && (rows * 8U + rowsPad) <= 1024U)) {
                for (uint32_t r = 0; r < rows; ++r) {
                    WholeReduceSum(work[r * 8U], src[r * rowStride], 64, static_cast<int32_t>(full), 1, 1, 8);
                }
                if (tail) {
                    WholeReduceSum(work[rows * 8U], src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
                }
                PipeBarrier<PIPE_V>();
                WholeReduceSum(dst, work, static_cast<int32_t>(full), rCnt, 1, 1, 1);
                if (tail) {
                    PipeBarrier<PIPE_V>();
                    Add(dst, dst, work[rows * 8U], rows);
                }
                return;
            }
            if (chunks * rowsPad <= 1024U) {
                for (uint32_t c = 0; c < full; ++c) {
                    WholeReduceSum(work[c * rowsPad], src[c * 64U], 64, rCnt, 1, 1, srcRep);
                }
                if (tail) {
                    WholeReduceSum(work[full * rowsPad], src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
                }
                PipeBarrier<PIPE_V>();
                uint32_t active = chunks;
                while (active > 1U) {
                    const uint32_t stride = (active + 1U) / 2U;
                    for (uint32_t k = 0; k + stride < active; ++k) {
                        if (active == 2U) {
                            Add(dst, work, work[rowsPad], rows);
                        } else {
                            Add(work[k * rowsPad], work[k * rowsPad], work[(k + stride) * rowsPad], rows);
                        }
                    }
                    active = stride;
                    if (active > 1U) PipeBarrier<PIPE_V>();
                }
                return;
            }
            WholeReduceSum(dst, src, 64, rCnt, 1, 1, srcRep);
            for (uint32_t c = 1; c < full; ++c) {
                WholeReduceSum(work, src[c * 64U], 64, rCnt, 1, 1, srcRep);
                PipeBarrier<PIPE_V>();
                Add(dst, dst, work, rows);
                if (c + 1 < full || tail) PipeBarrier<PIPE_V>();
            }
            if (tail) {
                WholeReduceSum(work, src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
                PipeBarrier<PIPE_V>();
                Add(dst, dst, work, rows);
            }
            return;
        }
        if (full <= 64U) {
            const uint32_t wStride = (full + 7U) / 8U * 8U;
            const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
            const bool overlapTail = (tail != 0U) && (rows * wStride + rowsPad <= 1024U);
            for (uint32_t r = 0; r < rows; ++r) {
                WholeReduceSum(work[r * wStride], src[r * rowStride], 64, static_cast<int32_t>(full), 1, 1, 8);
            }
            if (overlapTail) {
                WholeReduceSum(work[rows * wStride], src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, work, static_cast<int32_t>(full), rCnt, 1, 1, static_cast<int32_t>(wStride / 8U));
            if (tail) {
                if (overlapTail) {
                    PipeBarrier<PIPE_V>();
                    Add(dst, dst, work[rows * wStride], rows);
                } else {
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(work, src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
                    PipeBarrier<PIPE_V>();
                    Add(dst, dst, work, rows);
                }
            }
            return;
        }
        WholeReduceSum(work, src, 64, static_cast<int32_t>(full), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        if (full > 128U) {
            Add(work, work, work[128], full - 128U);
            PipeBarrier<PIPE_V>();
            Add(work, work, work[64], 64);
        } else {
            Add(work, work, work[64], full - 64U);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, work, 64, 1, 1, 1, 0);
        if (tail) {
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work[256], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            Add(dst, dst, work[256], 1);
        }
    }

    __aicore__ inline void VecDivWidth(LocalTensor<float> dst, LocalTensor<float> widthVec, uint32_t rows, bool pow2Width, float invWidth) {
        if (pow2Width || sizeof(T) == 2) {
            Muls(dst, dst, invWidth, rows);
        } else {
            Div(dst, dst, widthVec, rows);
        }
    }

    // Broadcast-column binary op across all `rows` (rowStride <= 2040 -> repStride <= 255):
    // opMode 0: dst = src0 - brc[r], opMode 1: dst = src0 * brc[r]
    // opMode 2: dst = src0 * param,  opMode 3: dst = src0 + param
    __aicore__ inline void VecBrcOp(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> src1,
                                    uint32_t rows, uint32_t width, uint32_t rowStride, uint32_t opMode) {
        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        if (rows == 1U && full <= 255U) {
            if (opMode <= 1U) {
                const BinaryRepeatParams rep1{1, 1, 0, 8, 8, 0};
                if (full) {
                    if (opMode == 0U) Sub(dst, src0, src1, 64, static_cast<uint8_t>(full), rep1);
                    else Mul(dst, src0, src1, 64, static_cast<uint8_t>(full), rep1);
                }
                if (tail) {
                    const uint32_t off = full * 64U;
                    if (opMode == 0U) Sub(dst[off], src0[off], src1, tail, 1, rep1);
                    else Mul(dst[off], src0[off], src1, tail, 1, rep1);
                }
            } else if (opMode == 2U) {
                Mul(dst, src0, src1, width);
            } else {
                Add(dst, src0, src1, width);
            }
            return;
        }
        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        if (opMode <= 1U) {
            const BinaryRepeatParams rep{1, 1, 0, repStride, repStride, 1};
            for (uint32_t c = 0; c < full; ++c) {
                const uint32_t off = c * 64U;
                if (opMode == 0U) Sub(dst[off], src0[off], src1, 64, rCnt, rep);
                else Mul(dst[off], src0[off], src1, 64, rCnt, rep);
            }
            if (tail) {
                const uint32_t off = full * 64U;
                if (opMode == 0U) Sub(dst[off], src0[off], src1, tail, rCnt, rep);
                else Mul(dst[off], src0[off], src1, tail, rCnt, rep);
            }
        } else {
            const BinaryRepeatParams rep{1, 1, 1, repStride, repStride, 0};
            for (uint32_t c = 0; c < full; ++c) {
                const uint32_t off = c * 64U;
                if (opMode == 2U) Mul(dst[off], src0[off], src1[off], 64, rCnt, rep);
                else Add(dst[off], src0[off], src1[off], 64, rCnt, rep);
            }
            if (tail) {
                const uint32_t off = full * 64U;
                if (opMode == 2U) Mul(dst[off], src0[off], src1[off], tail, rCnt, rep);
                else Add(dst[off], src0[off], src1[off], tail, rCnt, rep);
            }
        }
    }

    __aicore__ inline void GatherOneStat(GlobalTensor<T>& dstGm, GlobalTensor<T>& srcWs,
                                         LocalTensor<T> gatherBuf, LocalTensor<T> packBuf,
                                         uint32_t gatherCap, uint32_t packCap, bool needWait) {
        const uint32_t totalRows = static_cast<uint32_t>(plan->rows);
        if (totalRows <= packCap && slotElems <= gatherCap) {
            const uint32_t batchWorkers = gatherCap / slotElems;
            for (uint32_t w0 = 0; w0 < workers; w0 += batchWorkers) {
                const uint32_t wn = (workers - w0 < batchWorkers) ? (workers - w0) : batchWorkers;
                Load1D(gatherBuf, srcWs[uint64_t(w0) * slotElems], wn * slotElems);
                Sync<HardEvent::MTE2_S>();
                for (uint32_t dw = 0; dw < wn; ++dw) {
                    const uint32_t w = w0 + dw;
                    uint64_t rs = 0, re = 0;
                    WorkerRange(w, rs, re);
                    if (re <= rs) continue;
                    const uint32_t cnt = static_cast<uint32_t>(re - rs);
                    const uint32_t srcOff = dw * slotElems;
                    for (uint32_t k = 0; k < cnt; ++k) {
                        packBuf.SetValue(static_cast<uint32_t>(rs) + k, gatherBuf.GetValue(srcOff + k));
                    }
                }
                if (w0 + wn < workers) Sync<HardEvent::S_MTE2>();
            }
            Sync<HardEvent::S_MTE3>();
            Write1D(dstGm, packBuf, totalRows);
            Sync<HardEvent::MTE3_S>();
        } else {
            for (uint32_t w = 0; w < workers; ++w) {
                uint64_t rs = 0, re = 0;
                WorkerRange(w, rs, re);
                for (uint64_t off = 0; off < re - rs; off += gatherCap) {
                    const uint32_t cnt = (re - rs - off < gatherCap) ? static_cast<uint32_t>(re - rs - off) : gatherCap;
                    Load1D(gatherBuf, srcWs[uint64_t(w) * slotElems + off], cnt);
                    Sync<HardEvent::MTE2_MTE3>();
                    Write1D(dstGm[rs + off], gatherBuf, cnt);
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
    }

    __aicore__ inline void FinishWorkspaceStats(uint32_t id, LocalTensor<T> gatherBuf, LocalTensor<T> packBuf,
                                                uint32_t gatherCap, uint32_t packCap) {
        Sync<HardEvent::MTE3_S>();
        SyncAll<true>();
        if (id != 0) return;
        if (!wantMean && !wantRstd) return;
        if (wantMean) GatherOneStat(mean, wsMean, gatherBuf, packBuf, gatherCap, packCap, wantRstd);
        if (wantRstd) GatherOneStat(rstd, wsRstd, gatherBuf, packBuf, gatherCap, packCap, false);
    }

    // Batched PIPE_V Gather path for wide BF16 rows (width > 2048): 100% bit-exact, zero PIPE_S GetValue!
    template<class P>
    __aicore__ __attribute__((noinline)) void WideTiledBf16(uint32_t id, GlobalTensor<P> gGm, GlobalTensor<P> bGm) {
        const uint64_t width = plan->width;
        const uint64_t ng = plan->gammaPeriod;
        const uint64_t nb = plan->betaPeriod;
        const bool gScalar = (ng == 1ULL);
        const bool bScalar = (nb == 1ULL);
        const bool rowVaryG = (ng > width);
        const bool rowVaryB = (nb > width);

        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        const uint64_t myRows = (rowEnd > rowStart) ? (rowEnd - rowStart) : 0ULL;

        uint32_t rowsPerBatch = (myRows > 16ULL) ? 16U : (myRows > 0ULL ? static_cast<uint32_t>(myRows) : 1U);
        if (rowsPerBatch > 16U) rowsPerBatch = 16U;
        const uint32_t tileC = (rowsPerBatch > 8U) ? 256U : 512U;
        const uint32_t rowsPad = (rowsPerBatch + 7U) / 8U * 8U;
        const uint32_t batchElems = rowsPerBatch * tileC;

        const uint32_t bIo = batchElems * sizeof(T);
        const uint32_t bF32 = batchElems * sizeof(float);
        const uint32_t bTrans = rowsPad * tileC * sizeof(float);
        const uint32_t bIdx = rowsPad * tileC * sizeof(uint32_t);
        const uint32_t bG = gScalar ? 32U : (tileC * sizeof(P));
        const uint32_t bB = bScalar ? 32U : (tileC * sizeof(P));
        const uint32_t bParam32 = tileC * sizeof(float);
        const uint32_t bVecStat = rowsPad * sizeof(float);
        const uint32_t bBrc = rowsPad * 8U * sizeof(float);
        const uint32_t bStat16 = ((rowsPad * sizeof(T) + 31U) / 32U) * 32U;

        uint32_t off = 0U;
        const uint32_t oSw = off; off += bVecStat;
        const uint32_t oMean = off; off += bVecStat;
        const uint32_t oRstd = off; off += bVecStat;
        const uint32_t oOnes = off; off += bVecStat;
        const uint32_t oBrcM = off; off += bBrc;
        const uint32_t oBrcR = off; off += bBrc;
        const uint32_t oMean16 = off; off += bStat16;
        const uint32_t oRstd16 = off; off += bStat16;
        const uint32_t oIn = off; off += bIo;
        const uint32_t oOut = off; off += bIo;
        const uint32_t oX32 = off; off += bF32;
        const uint32_t oY32 = off; off += bF32;
        const uint32_t oTrans = off; off += bTrans;
        const uint32_t oIdx = off; off += bIdx;
        const uint32_t oG = off; off += bG;
        const uint32_t oB = off; off += bB;
        const uint32_t oG32 = off; if constexpr (sizeof(P) == 2) { if (!gScalar) off += bParam32; }
        const uint32_t oB32 = off; if constexpr (sizeof(P) == 2) { if (!bScalar) off += bParam32; }

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brcM = slab[oBrcM].template ReinterpretCast<float>();
        auto brcR = slab[oBrcR].template ReinterpretCast<float>();
        auto means16 = slab[oMean16].template ReinterpretCast<T>();
        auto invs16 = slab[oRstd16].template ReinterpretCast<T>();
        auto rawIn = slab[oIn].template ReinterpretCast<T>();
        auto rawOut = slab[oOut].template ReinterpretCast<T>();
        auto x32 = slab[oX32].template ReinterpretCast<float>();
        auto y32 = slab[oY32].template ReinterpretCast<float>();
        auto transF32 = slab[oTrans].template ReinterpretCast<float>();
        auto transU32 = slab[oTrans].template ReinterpretCast<uint32_t>();
        auto idxU32 = slab[oIdx].template ReinterpretCast<uint32_t>();
        auto idxI32 = slab[oIdx].template ReinterpretCast<int32_t>();
        auto rawG = slab[oG].template ReinterpretCast<P>();
        auto rawB = slab[oB].template ReinterpretCast<P>();
        LocalTensor<float> g32, b32;
        if constexpr (sizeof(P) == 4) {
            g32 = rawG.template ReinterpretCast<float>();
            b32 = rawB.template ReinterpretCast<float>();
        } else {
            if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();
        }

        float g0 = 1.0f, b0 = 0.0f;
        if (myRows > 0ULL) {
            if (gScalar) Load1D(rawG, gGm, 1);
            if (bScalar) Load1D(rawB, bGm, 1);
            Duplicate(ones, 1.0f, rowsPerBatch);
            for (uint32_t r = 0; r < rowsPad; ++r) {
                idxI32.SetValue(r, static_cast<int32_t>(((r < rowsPerBatch ? r : 0U) * tileC) * 4U));
            }
            Sync<HardEvent::S_V>();
            for (uint32_t c = 1; c < tileC; c *= 2U) {
                const uint32_t more = (tileC - c < c) ? (tileC - c) : c;
                Adds(idxI32[c * rowsPad], idxI32, static_cast<int32_t>(c * 4U),
                     static_cast<int32_t>(more * rowsPad));
                if (c * 2U < tileC) PipeBarrier<PIPE_V>();
            }
            if (gScalar || bScalar) {
                Sync<HardEvent::MTE2_S>();
                if (gScalar) g0 = Number<P>::Read(rawG.GetValue(0));
                if (bScalar) b0 = Number<P>::Read(rawB.GetValue(0));
            }
        }

        const float invWidth = plan->invWidth;
        for (uint64_t row = rowStart; row < rowEnd; row += rowsPerBatch) {
            const uint32_t rows = (rowEnd - row < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - row) : rowsPerBatch;
            const uint32_t rPad = (rows + 7U) / 8U * 8U;

            // Pass 1: Mean via batched PIPE_V Gather + bit-exact sequential BF16 rounding
            for (uint64_t pos = 0; pos < width; pos += tileC) {
                const uint32_t n = (width - pos < tileC) ? static_cast<uint32_t>(width - pos) : tileC;
                for (uint32_t r = 0; r < rows; ++r) {
                    Load1DAl(rawIn[r * tileC], x, (row + r) * width + pos, n, xAl32);
                }
                Sync<HardEvent::MTE2_V>();
                CastToFp32(x32, rawIn, rows * tileC);
                PipeBarrier<PIPE_V>();
                Gather(transU32, x32.template ReinterpretCast<uint32_t>(), idxU32, 0U, n * rowsPad);
                PipeBarrier<PIPE_V>();
                uint32_t cStart = 0U;
                if (pos == 0ULL) {
                    if (n >= 2U) {
                        Add(mean32, transF32, transF32[rowsPad], rows);
                        PipeBarrier<PIPE_V>();
                        Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rPad);
                        PipeBarrier<PIPE_V>();
                        Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rPad);
                        PipeBarrier<PIPE_V>();
                        cStart = 2U;
                    } else {
                        Adds(mean32, transF32, 0.0f, rPad);
                        PipeBarrier<PIPE_V>();
                        cStart = 1U;
                    }
                }
                for (uint32_t c = cStart; c < n; ++c) {
                    OrderedStep(mean32, transF32[c * rowsPad], means16.template ReinterpretCast<bfloat16_t>(), rows);
                }
                Sync<HardEvent::V_MTE2>();
            }
            Muls(mean32, mean32, invWidth, rows);
            PipeBarrier<PIPE_V>();
            Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rPad);
            PipeBarrier<PIPE_V>();
            Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rPad);
            PipeBarrier<PIPE_V>();
            Brcb(brcM, mean32, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();

            // Pass 2: Variance via batched PIPE_V Gather + bit-exact sequential BF16 rounding
            for (uint64_t pos = 0; pos < width; pos += tileC) {
                const uint32_t n = (width - pos < tileC) ? static_cast<uint32_t>(width - pos) : tileC;
                for (uint32_t r = 0; r < rows; ++r) {
                    Load1DAl(rawIn[r * tileC], x, (row + r) * width + pos, n, xAl32);
                }
                Sync<HardEvent::MTE2_V>();
                CastToFp32(x32, rawIn, rows * tileC);
                PipeBarrier<PIPE_V>();
                VecBrcOp(x32, x32, brcM, rows, n, tileC, 0U);
                PipeBarrier<PIPE_V>();
                Cast(rawOut.template ReinterpretCast<bfloat16_t>(), x32, RoundMode::CAST_RINT, rows * tileC);
                PipeBarrier<PIPE_V>();
                Cast(x32, rawOut.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rows * tileC);
                PipeBarrier<PIPE_V>();
                Mul(y32, x32, x32, rows * tileC);
                PipeBarrier<PIPE_V>();
                Cast(rawOut.template ReinterpretCast<bfloat16_t>(), y32, RoundMode::CAST_RINT, rows * tileC);
                PipeBarrier<PIPE_V>();
                Cast(y32, rawOut.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rows * tileC);
                PipeBarrier<PIPE_V>();
                Gather(transU32, y32.template ReinterpretCast<uint32_t>(), idxU32, 0U, n * rowsPad);
                PipeBarrier<PIPE_V>();
                uint32_t cStart = 0U;
                if (pos == 0ULL) {
                    if (n >= 2U) {
                        Add(rstd32, transF32, transF32[rowsPad], rows);
                        PipeBarrier<PIPE_V>();
                        Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rPad);
                        PipeBarrier<PIPE_V>();
                        Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rPad);
                        PipeBarrier<PIPE_V>();
                        cStart = 2U;
                    } else {
                        Adds(rstd32, transF32, 0.0f, rPad);
                        PipeBarrier<PIPE_V>();
                        cStart = 1U;
                    }
                }
                for (uint32_t c = cStart; c < n; ++c) {
                    OrderedStep(rstd32, transF32[c * rowsPad], invs16.template ReinterpretCast<bfloat16_t>(), rows);
                }
                Sync<HardEvent::V_MTE2>();
            }
            Muls(rstd32, rstd32, invWidth, rows);
            PipeBarrier<PIPE_V>();
            Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rPad);
            PipeBarrier<PIPE_V>();
            Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rPad);
            PipeBarrier<PIPE_V>();
            Adds(rstd32, rstd32, plan->epsilon, rows);
            PipeBarrier<PIPE_V>();
            Sqrt(sumWork, rstd32, rows);
            PipeBarrier<PIPE_V>();
            Div(rstd32, ones, sumWork, rows);
            if (wantRstd) {
                PipeBarrier<PIPE_V>();
                Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rPad);
            }
            if (wantMean || wantRstd) {
                Sync<HardEvent::V_MTE3>();
                if (wantMean) {
                    if (useWs) Write1D(wsMean[uint64_t(id) * slotElems + (row - rowStart)], means16, rows);
                    else Write1D(mean[row], means16, rows);
                }
                if (wantRstd) {
                    if (useWs) Write1D(wsRstd[uint64_t(id) * slotElems + (row - rowStart)], invs16, rows);
                    else Write1D(rstd[row], invs16, rows);
                }
            }
            PipeBarrier<PIPE_V>();
            if (gScalar) {
                Muls(sumWork, rstd32, g0, rows);
                PipeBarrier<PIPE_V>();
                Brcb(brcR, sumWork, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
            } else {
                Brcb(brcR, rstd32, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
            }
            PipeBarrier<PIPE_V>();

            // Pass 3: Normalize, Affine & Store y
            for (uint64_t pos = 0; pos < width; pos += tileC) {
                const uint32_t n = (width - pos < tileC) ? static_cast<uint32_t>(width - pos) : tileC;
                const uint32_t nPad = (n + 7U) / 8U * 8U;
                for (uint32_t r = 0; r < rows; ++r) {
                    Load1DAl(rawIn[r * tileC], x, (row + r) * width + pos, n, xAl32);
                }
                if (!gScalar && !rowVaryG) Load1DAl(rawG, gGm, pos, n, gAl32);
                if (!bScalar && !rowVaryB) Load1DAl(rawB, bGm, pos, n, bAl32);
                Sync<HardEvent::MTE2_V>();
                CastToFp32(x32, rawIn, rows * tileC);
                if constexpr (sizeof(P) == 2) {
                    if (!gScalar && !rowVaryG) Cast(g32, rawG.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, nPad);
                    if (!bScalar && !rowVaryB) Cast(b32, rawB.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, nPad);
                }
                PipeBarrier<PIPE_V>();
                VecBrcOp(x32, x32, brcM, rows, n, tileC, 0U);
                PipeBarrier<PIPE_V>();
                Cast(rawOut.template ReinterpretCast<bfloat16_t>(), x32, RoundMode::CAST_RINT, rows * tileC);
                PipeBarrier<PIPE_V>();
                Cast(x32, rawOut.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rows * tileC);
                PipeBarrier<PIPE_V>();
                VecBrcOp(y32, x32, brcR, rows, n, tileC, 1U);
                if (!gScalar) {
                    if (!rowVaryG) {
                        PipeBarrier<PIPE_V>();
                        VecBrcOp(y32, y32, g32, rows, n, tileC, 2U);
                    } else {
                        for (uint32_t r = 0; r < rows; ++r) {
                            Load1DAl(rawG, gGm, ((row + r) * width + pos) % ng, n, gAl32);
                            Sync<HardEvent::MTE2_V>();
                            if constexpr (sizeof(P) == 2) {
                                Cast(g32, rawG.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, nPad);
                                PipeBarrier<PIPE_V>();
                            }
                            Mul(y32[r * tileC], y32[r * tileC], g32, n);
                            Sync<HardEvent::V_MTE2>();
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                if (bScalar) {
                    Adds(y32, y32, b0, rows * tileC);
                } else if (!rowVaryB) {
                    VecBrcOp(y32, y32, b32, rows, n, tileC, 3U);
                } else {
                    for (uint32_t r = 0; r < rows; ++r) {
                        Load1DAl(rawB, bGm, ((row + r) * width + pos) % nb, n, bAl32);
                        Sync<HardEvent::MTE2_V>();
                        if constexpr (sizeof(P) == 2) {
                            Cast(b32, rawB.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, nPad);
                            PipeBarrier<PIPE_V>();
                        }
                        Add(y32[r * tileC], y32[r * tileC], b32, n);
                        Sync<HardEvent::V_MTE2>();
                    }
                }
                PipeBarrier<PIPE_V>();
                CastFromFp32(rawOut, y32, rows * tileC);
                Sync<HardEvent::V_MTE3>();
                for (uint32_t r = 0; r < rows; ++r) {
                    Write1DAl(y, (row + r) * width + pos, rawOut[r * tileC], n, yAl32);
                }
                if (pos + tileC < width || row + rows < rowEnd || useWs) {
                    Sync<HardEvent::V_MTE2>();
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
        if (useWs) {
            FinishWorkspaceStats(id, rawIn, rawOut, batchElems, batchElems);
        }
    }

    // Fast tiled vectorized path for ultra-wide rows (width > 2048, ALL dtypes: FP32, FP16, BF16).
    template<class P>
    __aicore__ __attribute__((noinline)) void WideTiled(uint32_t id, GlobalTensor<P> gGm, GlobalTensor<P> bGm) {
        if constexpr (sizeof(T) == 2) {
            if (plan->bf16) {
                uint64_t rsChk = 0, reChk = 0;
                WorkerRange(id, rsChk, reChk);
                if (reChk >= rsChk + 3ULL) {
                    WideTiledBf16<P>(id, gGm, bGm);
                    return;
                }
            }
        }
        const uint64_t width = plan->width;
        const uint64_t ng = plan->gammaPeriod;
        const uint64_t nb = plan->betaPeriod;
        const bool rowVaryG = (ng > width);
        const bool rowVaryB = (nb > width);
        const uint64_t widthPad8 = (width + 7ULL) / 8ULL * 8ULL;
        const uint64_t maxCacheW = plan->bf16 ? 24576ULL : 32768ULL;
        bool cacheX = width <= maxCacheW && plan->ubBytes >= 163840U;
        if constexpr (sizeof(T) == sizeof(float)) {
            // Keep the row in UB for all three passes only when total TPipe UB stays <= 150 KB.
            const uint32_t maxUb = (plan->ubBytes < 153600U) ? plan->ubBytes : 153600U;
            const uint32_t fixedBytes = wideTile * sizeof(T) +
                ((ng == 1 ? 8U : wideTile) + (nb == 1 ? 8U : wideTile)) * sizeof(P) +
                1024U * sizeof(float) + 160U;
            cacheX = maxUb >= fixedBytes &&
                     widthPad8 <= (maxUb - fixedBytes) / sizeof(T);
        }
        const bool wtAliasOut = (sizeof(T) == 2) && !plan->bf16;
        const bool wtAliasFp16 = wtAliasOut && (sizeof(P) == 2);
        const uint32_t wtTile = cacheX
            ? ((wtAliasOut && width <= 8192ULL) ? 8192U : wideTile)
            : ((sizeof(T) == 4) ? 8192U : (plan->bf16 ? 4096U : 8192U));
        const uint32_t inElems = cacheX ? static_cast<uint32_t>(widthPad8) : wtTile;
        const uint32_t bIn = ((inElems * sizeof(T) + 31U) / 32U) * 32U;
        const uint32_t bOut = ((wtTile * sizeof(T) + 31U) / 32U) * 32U;
        const uint32_t bG = (((ng == 1 ? 8U : wtTile) * sizeof(P) + 31U) / 32U) * 32U;
        const uint32_t bB = (((nb == 1 ? 8U : wtTile) * sizeof(P) + 31U) / 32U) * 32U;
        const uint32_t bF32Tile = wtTile * sizeof(float);
        const uint32_t bF32G = (ng == 1 ? 8U : wtTile) * sizeof(float);
        const uint32_t bF32B = (nb == 1 ? 8U : wtTile) * sizeof(float);
        uint32_t wtOff = 0U;
        const uint32_t oSw = wtOff; wtOff += 1024U * sizeof(float);
        const uint32_t oSDst = wtOff; wtOff += 32U;
        const uint32_t oRoot = wtOff; wtOff += 64U;
        const uint32_t oStat = wtOff; wtOff += 64U;
        const uint32_t oIn = wtOff; wtOff += bIn;
        const uint32_t oX32 = wtOff; if constexpr (sizeof(T) == 2) wtOff += bF32Tile;
        const uint32_t oY32 = wtOff; if constexpr (sizeof(T) == 2) wtOff += bF32Tile;
        const uint32_t oOut = wtAliasOut ? oX32 : wtOff; if (!wtAliasOut) wtOff += bOut;
        const uint32_t oG = (wtAliasFp16 && ng != 1) ? oY32 : wtOff; if (!(wtAliasFp16 && ng != 1)) wtOff += bG;
        const uint32_t oB = (wtAliasFp16 && nb != 1) ? (oY32 + (wtTile / 2U) * sizeof(float)) : wtOff;
        if (!(wtAliasFp16 && nb != 1)) wtOff += bB;
        const uint32_t oG32 = wtOff; if constexpr (sizeof(T) == 2 && sizeof(P) == 2) wtOff += bF32G;
        const uint32_t oB32 = wtOff; if constexpr (sizeof(T) == 2 && sizeof(P) == 2) wtOff += bF32B;
        pipe.InitBuffer(sumWorkBuf, wtOff);
        auto wtSlab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = wtSlab[oSw].template ReinterpretCast<float>();
        auto sDst = wtSlab[oSDst].template ReinterpretCast<float>();
        auto roots = wtSlab[oRoot].template ReinterpretCast<float>();
        auto statBuf = wtSlab[oStat].template ReinterpretCast<T>();
        auto rawIn = wtSlab[oIn].template ReinterpretCast<T>();
        auto rawOut = wtSlab[oOut].template ReinterpretCast<T>();
        auto rawG = wtSlab[oG].template ReinterpretCast<P>();
        auto rawB = wtSlab[oB].template ReinterpretCast<P>();

        LocalTensor<float> x32, y32, g32, b32;
        if constexpr (sizeof(T) == 4) {
            y32 = rawOut.template ReinterpretCast<float>();
            g32 = rawG.template ReinterpretCast<float>();
            b32 = rawB.template ReinterpretCast<float>();
        } else {
            x32 = wtSlab[oX32].template ReinterpretCast<float>();
            y32 = wtSlab[oY32].template ReinterpretCast<float>();
            if constexpr (sizeof(P) == 4) {
                g32 = rawG.template ReinterpretCast<float>();
                b32 = rawB.template ReinterpretCast<float>();
            } else {
                g32 = wtSlab[oG32].template ReinterpretCast<float>();
                b32 = wtSlab[oB32].template ReinterpretCast<float>();
            }
        }

        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        float g0 = 1.0f, b0 = 0.0f;
        const bool cacheB = (nb != 1) && !rowVaryB && (width <= wtTile) && !wtAliasFp16 && (rowEnd > rowStart + 1ULL);
        if (ng == 1) Load1D(rawG, gGm, 1);
        if (nb == 1) Load1D(rawB, bGm, 1);
        else if (cacheB) Load1D(rawB, bGm[0], static_cast<uint32_t>(width));
        if (ng == 1 || nb == 1) {
            Sync<HardEvent::MTE2_S>();
            if (ng == 1) g0 = Number<P>::Read(rawG.GetValue(0));
            if (nb == 1) b0 = Number<P>::Read(rawB.GetValue(0));
        }
        if (cacheB) {
            Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2 && sizeof(P) == 2) {
                CastToFp32(b32, rawB, static_cast<uint32_t>(widthPad8));
            }
        }
        for (uint64_t r = rowStart; r < rowEnd; ++r) {
            const uint64_t rowBase = r * width;
            if (cacheX) {
                Load1DAl(rawIn, x, rowBase, static_cast<uint32_t>(width), xAl32);
                Sync<HardEvent::MTE2_V>();
            }
            float avg = 0.0f;
            float var = 0.0f;
            if (plan->bf16) {
                float totalSum = 0.0f;
                for (uint64_t pos = 0; pos < width; pos += wtTile) {
                    const uint32_t n = (width - pos < wtTile) ? static_cast<uint32_t>(width - pos) : wtTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1D(rawIn, x[rowBase + pos], n);
                        Sync<HardEvent::MTE2_V>();
                    }
                    CastToFp32(x32, inSlice, nPad);
                    Sync<HardEvent::V_S>();
                    totalSum = FastFoldTileBf16(totalSum, x32, n);
                    if (!cacheX) Sync<HardEvent::S_MTE2>();
                }
                avg = Round(totalSum / plan->widthAsFloat);
                float varSum = 0.0f;
                for (uint64_t pos = 0; pos < width; pos += wtTile) {
                    const uint32_t n = (width - pos < wtTile) ? static_cast<uint32_t>(width - pos) : wtTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1D(rawIn, x[rowBase + pos], n);
                        Sync<HardEvent::MTE2_V>();
                    }
                    if (!(cacheX && width <= wtTile)) {
                        CastToFp32(x32, inSlice, nPad);
                        PipeBarrier<PIPE_V>();
                    }
                    Adds(y32, x32, -avg, n);
                    PipeBarrier<PIPE_V>();
                    CastFromFp32(rawOut, y32, nPad);
                    PipeBarrier<PIPE_V>();
                    CastToFp32(y32, rawOut, nPad);
                    PipeBarrier<PIPE_V>();
                    Mul(y32, y32, y32, n);
                    PipeBarrier<PIPE_V>();
                    CastFromFp32(rawOut, y32, nPad);
                    PipeBarrier<PIPE_V>();
                    CastToFp32(y32, rawOut, nPad);
                    Sync<HardEvent::V_S>();
                    varSum = FastFoldTileBf16(varSum, y32, n);
                    if (!cacheX) Sync<HardEvent::S_MTE2>();
                }
                var = Round(varSum / plan->widthAsFloat);
            } else {
                // Shifted One-Pass Moments: cuts GM reads of X from 3 -> 2 for uncached wide rows!
                float shift = 0.0f;
                for (uint64_t pos = 0; pos < width; pos += wtTile) {
                    const uint32_t n = (width - pos < wtTile) ? static_cast<uint32_t>(width - pos) : wtTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1DAl(rawIn, x, rowBase + pos, n, xAl32);
                        Sync<HardEvent::MTE2_V>();
                    }
                    if constexpr (sizeof(T) == 4) {
                        x32 = inSlice.template ReinterpretCast<float>();
                    } else {
                        CastToFp32(x32, inSlice, nPad);
                        PipeBarrier<PIPE_V>();
                    }
                    if (pos == 0ULL) {
                        Sync<HardEvent::V_S>();
                        const float x0Raw = x32.GetValue(0);
                        shift = x0Raw;
                    }
                    if (shift != 0.0f) {
                        Adds(y32, x32, -shift, n);
                        PipeBarrier<PIPE_V>();
                        if (pos == 0ULL) {
                            VecRowSum(roots, y32, sumWork, 1, n, nPad);
                            Mul(y32, y32, y32, n);
                            PipeBarrier<PIPE_V>();
                            VecRowSum(roots[8], y32, sumWork, 1, n, nPad);
                        } else {
                            VecRowSum(sDst, y32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            Add(roots, roots, sDst, 1);
                            Mul(y32, y32, y32, n);
                            PipeBarrier<PIPE_V>();
                            VecRowSum(sDst, y32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            Add(roots[8], roots[8], sDst, 1);
                        }
                    } else {
                        Mul(y32, x32, x32, n);
                        if (pos == 0ULL) {
                            VecRowSum(roots, x32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            VecRowSum(roots[8], y32, sumWork, 1, n, nPad);
                        } else {
                            VecRowSum(sDst, x32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            Add(roots, roots, sDst, 1);
                            VecRowSum(sDst, y32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            Add(roots[8], roots[8], sDst, 1);
                        }
                    }
                    if (!cacheX) Sync<HardEvent::V_MTE2>();
                }
                Sync<HardEvent::V_S>();
                const float meanD = roots.GetValue(0) * plan->invWidth;
                avg = shift + meanD;
                if constexpr (sizeof(T) == 2) avg = Round(avg);
                var = roots.GetValue(8) * plan->invWidth - meanD * meanD;
                if (var < 0.0f) var = 0.0f;
                if constexpr (sizeof(T) == 2) var = Round(var);
            }
            // Prefetch Phase-2 tile-0 (x/gamma/beta) overlapped with Sqrt + mean/rstd MTE3 stores!
            const bool loadB = (nb != 1) && !cacheB;
            const bool loadAny = !cacheX || ng != 1 || loadB;
            const uint32_t n0 = (width < wtTile) ? static_cast<uint32_t>(width) : wtTile;
            if (cacheX && wtAliasFp16 && (ng != 1 || loadB)) Sync<HardEvent::V_MTE2>();
            if (!cacheX) Load1DAl(rawIn, x, rowBase, n0, xAl32);
            if (ng != 1) Load1DAl(rawG, gGm, rowVaryG ? (rowBase % ng) : 0ULL, n0, gAl32);
            if (loadB) Load1DAl(rawB, bGm, rowVaryB ? (rowBase % nb) : 0ULL, n0, bAl32);

            roots.SetValue(0, var + plan->epsilon);
            Sync<HardEvent::S_V>();
            Sqrt(roots, roots, 1);
            Sync<HardEvent::V_S>();
            const float inv = 1.0f / roots.GetValue(0);

            if (wantMean || wantRstd) {
                constexpr uint32_t statOff = 32U / sizeof(T);
                if (wantMean) statBuf.SetValue(0, Number<T>::Write(avg));
                if (wantRstd) statBuf.SetValue(statOff, Number<T>::Write(inv));
                Sync<HardEvent::S_MTE3>();
                if (wantMean) {
                    if (useWs) Write1D(wsMean[uint64_t(id) * slotElems + (r - rowStart)], statBuf, 1);
                    else Write1D(mean[r], statBuf, 1);
                }
                if (wantRstd) {
                    if (useWs) Write1D(wsRstd[uint64_t(id) * slotElems + (r - rowStart)], statBuf[statOff], 1);
                    else Write1D(rstd[r], statBuf[statOff], 1);
                }
                if (r + 1 < rowEnd) Sync<HardEvent::MTE3_S>();
            }

            for (uint64_t pos = 0; pos < width; pos += wtTile) {
                const uint32_t n = (width - pos < wtTile) ? static_cast<uint32_t>(width - pos) : wtTile;
                const uint32_t nPad = (n + 7U) / 8U * 8U;
                auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                if (loadAny) Sync<HardEvent::MTE2_V>();
                const bool x32Hot = cacheX && (width <= wtTile);
                if constexpr (sizeof(T) == 4) {
                    x32 = inSlice.template ReinterpretCast<float>();
                } else {
                    if (!x32Hot) CastToFp32(x32, inSlice, nPad);
                }
                if constexpr (sizeof(T) == 2 && sizeof(P) == 2) {
                    if (ng != 1) CastToFp32(g32, rawG, nPad);
                    if (loadB) CastToFp32(b32, rawB, nPad);
                }
                if constexpr (sizeof(T) == 2) {
                    if (!x32Hot || (sizeof(P) == 2 && (ng != 1 || loadB))) PipeBarrier<PIPE_V>();
                }
                const bool wtMixedHalf = (sizeof(T) == 2 && sizeof(P) == 4 && !plan->bf16);
                Adds(y32, x32, -avg, n);
                if (!wtMixedHalf && !plan->bf16 && ng != 1) Muls(g32, g32, inv, n);
                if constexpr (sizeof(T) == 2) {
                    if (plan->bf16) {
                        PipeBarrier<PIPE_V>();
                        CastFromFp32(rawOut, y32, nPad);
                        PipeBarrier<PIPE_V>();
                        CastToFp32(y32, rawOut, nPad);
                    }
                }
                PipeBarrier<PIPE_V>();
                if (wtMixedHalf) {
                    Muls(y32, y32, inv, n);
                    PipeBarrier<PIPE_V>();
                    Cast(rawOut.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, nPad);
                    PipeBarrier<PIPE_V>();
                    Cast(y32, rawOut.template ReinterpretCast<half>(), RoundMode::CAST_NONE, nPad);
                    PipeBarrier<PIPE_V>();
                    if (ng == 1) Muls(y32, y32, g0, n);
                    else Mul(y32, y32, g32, n);
                } else if (plan->bf16) {
                    Muls(y32, y32, inv, n);
                    PipeBarrier<PIPE_V>();
                    if (ng == 1) Muls(y32, y32, g0, n);
                    else Mul(y32, y32, g32, n);
                } else {
                    if (ng == 1) Muls(y32, y32, inv * g0, n);
                    else Mul(y32, y32, g32, n);
                }
                PipeBarrier<PIPE_V>();
                if (nb == 1) Adds(y32, y32, b0, n);
                else Add(y32, y32, b32, n);
                if constexpr (sizeof(T) == 2) {
                    PipeBarrier<PIPE_V>();
                    CastFromFp32(rawOut, y32, nPad);
                }
                Sync<HardEvent::V_MTE3>();
                Write1DAl(y, rowBase + pos, rawOut, n, yAl32);
                const bool moreChunks = (pos + wtTile < width);
                if (moreChunks) {
                    const uint64_t nextPos = pos + wtTile;
                    const uint32_t nextN = (width - nextPos < wtTile) ? static_cast<uint32_t>(width - nextPos) : wtTile;
                    if (loadAny) {
                        Sync<HardEvent::V_MTE2>();
                        if (!cacheX) Load1DAl(rawIn, x, rowBase + nextPos, nextN, xAl32);
                        if (ng != 1) Load1DAl(rawG, gGm, rowVaryG ? ((rowBase + nextPos) % ng) : nextPos, nextN, gAl32);
                        if (loadB) Load1DAl(rawB, bGm, rowVaryB ? ((rowBase + nextPos) % nb) : nextPos, nextN, bAl32);
                    }
                    Sync<HardEvent::MTE3_V>();
                } else if (r + 1 < rowEnd || useWs) {
                    Sync<HardEvent::V_MTE2>();
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
        if (useWs) {
            FinishWorkspaceStats(id, rawIn, rawOut, inElems, wtTile);
        }
    }

    // Unified zero-stall vectorized Batches path for ALL dtypes (FP32, FP16, BF16, mixed),
    // ANY width 1..8192, scalar/vector/row-broadcast gamma & beta!
    template<class P, int Bf16Mode = -1, bool FastMode = false>
    __aicore__ inline void Batches(uint32_t id, GlobalTensor<P> g, GlobalTensor<P> b) {
        const bool isBf16 = (Bf16Mode == 1) ? true : ((Bf16Mode == 0) ? false : (plan->bf16 != 0));
        const uint32_t width = static_cast<uint32_t>(plan->width);
        const uint32_t gPeriod = static_cast<uint32_t>(plan->gammaPeriod);
        const uint32_t bPeriod = static_cast<uint32_t>(plan->betaPeriod);
        const bool gScalar = (gPeriod == 1);
        const bool bScalar = (bPeriod == 1);
        const bool gExpand = FastMode ? false : ((plan->rowBroadcastParams != 0) && !gScalar && (gPeriod != width));
        const bool bExpand = FastMode ? false : ((plan->rowBroadcastParams != 0) && !bScalar && (bPeriod != width));
        const uint32_t gLoadElems = gScalar ? 1U : (gExpand ? plan->gammaElems : width);
        const uint32_t bLoadElems = bScalar ? 1U : (bExpand ? plan->betaElems : width);

        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        // Zero-stall Brcb + BinaryRepeatParams applies whenever rowStride/8 <= 255 (width <= 2040).
        const bool useBrcb = (rowStride <= 2040U) || (plan->wideRow && width <= 16320U);

        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        const uint64_t myTotalRows = rowEnd - rowStart;

        const uint32_t bf16CapDyn = (width <= 1024U) ? 12288U : batchCapBf16;
        const uint32_t cap = plan->wideRow ? rowStride : ((sizeof(T) == 4) ? batchCapFp32 : (isBf16 ? bf16CapDyn : batchCap16));
        uint32_t rowsPerBatch = plan->wideRow ? 1U : (cap / rowStride);
        if (rowsPerBatch == 0) rowsPerBatch = 1;
        const uint32_t maxBatchRows = isBf16 ? 64U : 255U;
        if (rowsPerBatch > maxBatchRows) rowsPerBatch = maxBatchRows;
        if (myTotalRows > 0 && myTotalRows < rowsPerBatch && !useWs) {
            rowsPerBatch = static_cast<uint32_t>(myTotalRows);
        }

        const uint32_t elemPerBatch = rowsPerBatch * rowStride;
        const uint32_t batchBytes = (elemPerBatch * sizeof(T) + 31U) / 32U * 32U;
        const uint32_t statsBytes = (rowsPerBatch * sizeof(T) + 31U) / 32U * 32U;
        const uint32_t rowsPadElems = (rowsPerBatch + 7U) / 8U * 8U;
        const uint32_t rowsPad32 = rowsPadElems * sizeof(float);
        const uint32_t widthPad32 = ((width + 7U) / 8U * 8U) * sizeof(float);
        const bool useDoubleBuf = false;
        const uint32_t bf16ColCap = (rowsPadElems <= 8U) ? 256U : (2048U / rowsPadElems);
        const uint32_t bf16MaxCols = (width <= bf16ColCap) ? width : bf16ColCap;
        const uint32_t bf16TransElems = rowsPadElems * bf16MaxCols;
        const uint32_t swElems = (width <= 64U) ? rowsPadElems : ((sizeof(T) == 4) ? 1024U : sumWorkElems);
        const uint32_t packedWorkElems = swElems + 4U * rowsPadElems + (useBrcb ? (rowsPadElems * 8U) : 0U);

        const bool needFp32G = (!gScalar) && (sizeof(P) == 2 || gExpand);
        const bool needFp32B = (!bScalar) && (sizeof(P) == 2 || bExpand);
        const uint32_t wPadElems = (width + 7U) / 8U * 8U;
        const uint32_t ePadElems = (elemPerBatch + 7U) / 8U * 8U;
        const uint32_t workPadElems = (packedWorkElems + 7U) / 8U * 8U;
        const uint32_t gBytes = (gLoadElems * sizeof(P) + 31U) / 32U * 32U;
        const uint32_t bBytes = (bLoadElems * sizeof(P) + 31U) / 32U * 32U;
        uint32_t totalCalcElems = workPadElems;
        const uint32_t offFp32In = totalCalcElems;
        if constexpr (sizeof(T) == 2) totalCalcElems += 2U * ePadElems;
        const uint32_t offFp32Out = offFp32In + ePadElems;
        const uint32_t offFp32G = totalCalcElems;
        if (needFp32G) totalCalcElems += wPadElems;
        const uint32_t offFp32B = totalCalcElems;
        if (needFp32B) totalCalcElems += wPadElems;
        const bool aliasOutToX32 = (sizeof(T) == 2) && !isBf16 && !useDoubleBuf;
        uint32_t ubOff = totalCalcElems * sizeof(float);
        const uint32_t oIn = ubOff; ubOff += batchBytes;
        const uint32_t oOut = aliasOutToX32 ? (offFp32In * sizeof(float)) : ubOff;
        if (!aliasOutToX32) ubOff += batchBytes;
        const uint32_t oG = ubOff; ubOff += gBytes;
        const uint32_t oB = ubOff; ubOff += bBytes;
        const uint32_t oStats = ubOff;
        if constexpr (sizeof(T) == 2) ubOff += 2U * statsBytes;
        const uint32_t oBfTrans = ubOff;
        if constexpr (sizeof(T) == 2) { if (isBf16) ubOff += bf16TransElems * sizeof(float); }
        const uint32_t oBfIdx = ubOff;
        if constexpr (sizeof(T) == 2) { if (isBf16) ubOff += bf16TransElems * sizeof(uint32_t); }
        pipe.InitBuffer(sumWorkBuf, ubOff);
        auto bSlab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = bSlab.template ReinterpretCast<float>();
        auto input = bSlab[oIn].template ReinterpretCast<T>();
        auto output = bSlab[oOut].template ReinterpretCast<T>();
        auto scales = bSlab[oG].template ReinterpretCast<P>();
        auto biases = bSlab[oB].template ReinterpretCast<P>();
        auto mean32 = sumWork[swElems];
        auto rstd32 = mean32[rowsPadElems];
        auto ones = rstd32[rowsPadElems];
        auto widthVec = ones[rowsPadElems];
        auto brcPacked = widthVec[rowsPadElems];

        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 2) {
            means16 = bSlab[oStats].template ReinterpretCast<T>();
            invs16 = means16[statsBytes / sizeof(T)];
        }

        const bool pow2Width = (width & (width - 1U)) == 0U;
        const float invWidth = plan->invWidth;
        const float wEps = plan->wEps;

        LocalTensor<float> x32, y32, g32, b32;
        if constexpr (sizeof(T) == 4) {
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
        } else {
            x32 = sumWork[offFp32In];
            y32 = sumWork[offFp32Out];
        }
        if (needFp32G) g32 = sumWork[offFp32G];
        else if constexpr (sizeof(P) == 4) g32 = scales.template ReinterpretCast<float>();
        if (needFp32B) b32 = sumWork[offFp32B];
        else if constexpr (sizeof(P) == 4) b32 = biases.template ReinterpretCast<float>();

        float g0 = 1.0f, b0 = 0.0f;
        float avgArr[16], invArr[16];


        if (myTotalRows > 0) {
            const uint32_t firstRows = (myTotalRows < rowsPerBatch) ? static_cast<uint32_t>(myTotalRows) : rowsPerBatch;
            if (!gScalar) Load1DAl(scales, g, 0ULL, gLoadElems, gAl32);
            if (!bScalar) Load1DAl(biases, b, 0ULL, bLoadElems, bAl32);
            LoadRowsAl(input, x, rowStart * width, firstRows, width, rowStride, xAl32);
            Duplicate(ones, isBf16 ? 1.0f : plan->sqrtWidth, rowsPerBatch);
            if (!pow2Width && sizeof(T) == 4) Duplicate(widthVec, plan->widthAsFloat, rowsPerBatch);
            if (gScalar) g0 = Number<P>::Read(g.GetValue(0));
            if (bScalar) b0 = Number<P>::Read(b.GetValue(0));
            if constexpr (Bf16Mode != 0 && sizeof(T) == 2) {
              if (isBf16) {
                auto idxI32 = bSlab[oBfIdx].template ReinterpretCast<int32_t>();
                for (uint32_t r = 0; r < rowsPadElems; ++r) {
                    idxI32.SetValue(r, static_cast<int32_t>(((r < rowsPerBatch ? r : 0U) * rowStride) * 4U));
                }
                Sync<HardEvent::S_V>();
                for (uint32_t c = 1; c < bf16MaxCols; c *= 2) {
                    const uint32_t more = (bf16MaxCols - c < c) ? (bf16MaxCols - c) : c;
                    Adds(idxI32[c * rowsPadElems], idxI32, static_cast<int32_t>(c * 4U),
                         static_cast<int32_t>(more * rowsPadElems));
                    if (c * 2 < bf16MaxCols) PipeBarrier<PIPE_V>();
                }
              }
            }
            Sync<HardEvent::MTE2_V>();
            if (gExpand || bExpand) Sync<HardEvent::MTE2_S>();

            if constexpr (!FastMode) {
                if (gExpand) {
                    for (uint32_t i = 0; i < width; ++i) {
                        const uint64_t idx = ParamIndex(i, fullPlan->gammaPeriod, fullPlan->gammaStride);
                        g32.SetValue(i, Number<P>::Read(scales.GetValue(static_cast<uint32_t>(idx))));
                    }
                }
                if (bExpand) {
                    for (uint32_t i = 0; i < width; ++i) {
                        const uint64_t idx = ParamIndex(i, fullPlan->betaPeriod, fullPlan->betaStride);
                        b32.SetValue(i, Number<P>::Read(biases.GetValue(static_cast<uint32_t>(idx))));
                    }
                }
                if (gExpand || bExpand) Sync<HardEvent::S_V>();
            }

            if constexpr (sizeof(P) == 2) {
                const uint32_t wPad = (width + 7U) / 8U * 8U;
                bool didParamCast = false;
                if (!gScalar && !gExpand) {
                    if (isBf16) Cast(g32, scales.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, wPad);
                    else Cast(g32, scales.template ReinterpretCast<half>(), RoundMode::CAST_NONE, wPad);
                    didParamCast = true;
                }
                if (!bScalar && !bExpand) {
                    if (isBf16) Cast(b32, biases.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, wPad);
                    else Cast(b32, biases.template ReinterpretCast<half>(), RoundMode::CAST_NONE, wPad);
                    didParamCast = true;
                }
                if constexpr (sizeof(T) == 4) { if (didParamCast) PipeBarrier<PIPE_V>(); }
            }

        }

        for (uint64_t row = rowStart; row < rowEnd; row += rowsPerBatch) {
            const uint32_t rows = (rowEnd - row < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - row) : rowsPerBatch;
            const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
            if (row > rowStart) {
                Sync<HardEvent::MTE2_V>();
            }

            if constexpr (sizeof(T) == 2) {
                CastToFp32(x32, input, rows * rowStride);
                PipeBarrier<PIPE_V>();
            }

            if (isBf16) {
                // Bit-exact sequential BF16-rounded vector reduction via [widthChunk, rowsPadElems] column transpose!
                auto transF32 = bSlab[oBfTrans].template ReinterpretCast<float>();
                auto transU32 = bSlab[oBfTrans].template ReinterpretCast<uint32_t>();
                auto idxU32 = bSlab[oBfIdx].template ReinterpretCast<uint32_t>();
                for (uint32_t c0 = 0; c0 < width; c0 += bf16MaxCols) {
                    const uint32_t nCol = (width - c0 < bf16MaxCols) ? (width - c0) : bf16MaxCols;
                    Gather(transU32, x32.template ReinterpretCast<uint32_t>(), idxU32, c0 * 4U, nCol * rowsPadElems);
                    PipeBarrier<PIPE_V>();
                    uint32_t cStart = 0U;
                    if (c0 == 0U) {
                        if (nCol >= 2U) {
                            Add(mean32, transF32, transF32[rowsPadElems], rows);
                            PipeBarrier<PIPE_V>();
                            Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
                            PipeBarrier<PIPE_V>();
                            Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
                            PipeBarrier<PIPE_V>();
                            cStart = 2U;
                        } else {
                            Adds(mean32, transF32, 0.0f, rowsPad);
                            PipeBarrier<PIPE_V>();
                            cStart = 1U;
                        }
                    }
                    for (uint32_t c = cStart; c < nCol; ++c) {
                        OrderedStep(mean32, transF32[c * rowsPadElems], means16.template ReinterpretCast<bfloat16_t>(), rows);
                    }
                }
                VecDivWidth(mean32, widthVec, rows, pow2Width, invWidth);
                PipeBarrier<PIPE_V>();
                Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
                PipeBarrier<PIPE_V>();
                Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);

                if (useBrcb) {
                    auto brc = brcPacked;
                    PipeBarrier<PIPE_V>();
                    Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                    PipeBarrier<PIPE_V>();
                    VecBrcOp(x32, x32, brc, rows, width, rowStride, 0U);
                } else {
                    Sync<HardEvent::V_S>();
                    for (uint32_t r = 0; r < rows; ++r) avgArr[r] = mean32.GetValue(r);
                    Sync<HardEvent::S_V>();
                    for (uint32_t r = 0; r < rows; ++r) {
                        Adds(x32[r * rowStride], x32[r * rowStride], -avgArr[r], width);
                    }
                }
                PipeBarrier<PIPE_V>();
                Cast(output.template ReinterpretCast<bfloat16_t>(), x32, RoundMode::CAST_RINT, rows * rowStride);
                PipeBarrier<PIPE_V>();
                Cast(x32, output.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rows * rowStride);
                PipeBarrier<PIPE_V>();
                Mul(y32, x32, x32, rows * rowStride);
                PipeBarrier<PIPE_V>();
                Cast(output.template ReinterpretCast<bfloat16_t>(), y32, RoundMode::CAST_RINT, rows * rowStride);
                PipeBarrier<PIPE_V>();
                Cast(y32, output.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rows * rowStride);
                PipeBarrier<PIPE_V>();

                for (uint32_t c0 = 0; c0 < width; c0 += bf16MaxCols) {
                    const uint32_t nCol = (width - c0 < bf16MaxCols) ? (width - c0) : bf16MaxCols;
                    Gather(transU32, y32.template ReinterpretCast<uint32_t>(), idxU32, c0 * 4U, nCol * rowsPadElems);
                    PipeBarrier<PIPE_V>();
                    uint32_t cStart = 0U;
                    if (c0 == 0U) {
                        if (nCol >= 2U) {
                            Add(rstd32, transF32, transF32[rowsPadElems], rows);
                            PipeBarrier<PIPE_V>();
                            Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
                            PipeBarrier<PIPE_V>();
                            Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
                            PipeBarrier<PIPE_V>();
                            cStart = 2U;
                        } else {
                            Adds(rstd32, transF32, 0.0f, rowsPad);
                            PipeBarrier<PIPE_V>();
                            cStart = 1U;
                        }
                    }
                    for (uint32_t c = cStart; c < nCol; ++c) {
                        OrderedStep(rstd32, transF32[c * rowsPadElems], invs16.template ReinterpretCast<bfloat16_t>(), rows);
                    }
                }
                Muls(rstd32, rstd32, invWidth, rows);
                PipeBarrier<PIPE_V>();
                Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
                PipeBarrier<PIPE_V>();
                Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
                PipeBarrier<PIPE_V>();
                Adds(rstd32, rstd32, plan->epsilon, rows);
                PipeBarrier<PIPE_V>();
                Sqrt(sumWork, rstd32, rows);
                PipeBarrier<PIPE_V>();
                Div(rstd32, ones, sumWork, rows);
                if (wantRstd) {
                    PipeBarrier<PIPE_V>();
                    Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
                }
            } else {
            // --- Pass 1: Mean via exact NumPy pairwise FP32 / WholeReduceSum + exact Div ---
            VecRowSum(mean32, x32, sumWork, rows, width, rowStride);
            PipeBarrier<PIPE_V>();
            VecDivWidth(mean32, widthVec, rows, pow2Width, invWidth);
            if constexpr (sizeof(T) == 2) {
                if (!isBf16) {
                    PipeBarrier<PIPE_V>();
                    Cast(means16.template ReinterpretCast<half>(), mean32, RoundMode::CAST_NONE, rowsPad);
                    PipeBarrier<PIPE_V>();
                    Cast(mean32, means16.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowsPad);
                } else if (wantMean) {
                    PipeBarrier<PIPE_V>();
                    Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
                }
            }

            // --- Pass 2: Center x32 in-place, Variance & exact Rstd ---
            if (useBrcb) {
                auto brc = brcPacked;
                PipeBarrier<PIPE_V>();
                Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                VecBrcOp(x32, x32, brc, rows, width, rowStride, 0U);
            } else {
                Sync<HardEvent::V_S>();
                for (uint32_t r = 0; r < rows; ++r) avgArr[r] = mean32.GetValue(r);
                Sync<HardEvent::S_V>();
                for (uint32_t r = 0; r < rows; ++r) {
                    Adds(x32[r * rowStride], x32[r * rowStride], -avgArr[r], width);
                }
            }

            const bool overlapG = !(sizeof(T) == 2 && sizeof(P) == 4);
            PipeBarrier<PIPE_V>();
            Mul(y32, x32, x32, rows * rowStride);
            PipeBarrier<PIPE_V>();
            VecRowSum(rstd32, y32, sumWork, rows, width, rowStride);
            if (overlapG) {
                if (gScalar) {
                    Muls(x32, x32, g0, rows * rowStride);
                } else if (useBrcb) {
                    VecBrcOp(x32, x32, g32, rows, width, rowStride, 2U);
                } else {
                    for (uint32_t r = 0; r < rows; ++r) {
                        Mul(x32[r * rowStride], x32[r * rowStride], g32, width);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            Adds(rstd32, rstd32, wEps, rows);
            PipeBarrier<PIPE_V>();
            Sqrt(sumWork, rstd32, rows);
                PipeBarrier<PIPE_V>();
                Div(rstd32, ones, sumWork, rows);
            if constexpr (sizeof(T) == 2) {
                if (!isBf16) {
                    if (wantRstd) {
                        PipeBarrier<PIPE_V>();
                        Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
                    }
                }
            }
            }

            const bool didOverlapG = (!isBf16) && !(sizeof(T) == 2 && sizeof(P) == 4);
            const bool fuseGScalar = (!didOverlapG) && gScalar && !(sizeof(T) == 2 && sizeof(P) == 4 && !isBf16);
            if (useBrcb) {
                auto brc = brcPacked;
                if constexpr (sizeof(T) == 4) {
                    PipeBarrier<PIPE_V>();
                } else if (!wantRstd) {
                    PipeBarrier<PIPE_V>();
                }
                if (fuseGScalar) {
                    Muls(sumWork, rstd32, g0, rows);
                    PipeBarrier<PIPE_V>();
                    Brcb(brc, sumWork, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                } else {
                    Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                }
                PipeBarrier<PIPE_V>();
                VecBrcOp(y32, x32, brc, rows, width, rowStride, 1U);
            } else {
                Sync<HardEvent::V_S>();
                for (uint32_t r = 0; r < rows; ++r) invArr[r] = fuseGScalar ? (rstd32.GetValue(r) * g0) : rstd32.GetValue(r);
                Sync<HardEvent::S_V>();
                for (uint32_t r = 0; r < rows; ++r) {
                    Muls(y32[r * rowStride], x32[r * rowStride], invArr[r], width);
                }
            }

            if constexpr (sizeof(T) == 2 && sizeof(P) == 4) {
                if (!isBf16) {
                    PipeBarrier<PIPE_V>();
                    Cast(output.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, rows * rowStride);
                    PipeBarrier<PIPE_V>();
                    Cast(y32, output.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rows * rowStride);
                }
            }
            if (!didOverlapG && !fuseGScalar) {
                PipeBarrier<PIPE_V>();
                if (gScalar) {
                    Muls(y32, y32, g0, rows * rowStride);
                } else if (useBrcb) {
                    VecBrcOp(y32, y32, g32, rows, width, rowStride, 2U);
                } else {
                    for (uint32_t r = 0; r < rows; ++r) {
                        Mul(y32[r * rowStride], y32[r * rowStride], g32, width);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            if (bScalar) {
                Adds(y32, y32, b0, rows * rowStride);
            } else if (useBrcb) {
                VecBrcOp(y32, y32, b32, rows, width, rowStride, 3U);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    Add(y32[r * rowStride], y32[r * rowStride], b32, width);
                }
            }
            if constexpr (sizeof(T) == 2) {
                PipeBarrier<PIPE_V>();
                CastFromFp32(output, y32, rows * rowStride);
            }
            Sync<HardEvent::V_MTE3>();

            // Issue y, mean, rstd MTE3 stores back-to-back!
            WriteRowsAl(y, row * width, output, rows, width, rowStride, yAl32);
            if (wantMean) {
                if constexpr (sizeof(T) == 4) {
                    auto mOut = mean32.template ReinterpretCast<T>();
                    if (useWs) Write1D(wsMean[uint64_t(id) * slotElems + (row - rowStart)], mOut, rows);
                    else Write1D(mean[row], mOut, rows);
                } else {
                    if (useWs) Write1D(wsMean[uint64_t(id) * slotElems + (row - rowStart)], means16, rows);
                    else Write1D(mean[row], means16, rows);
                }
            }
            if (wantRstd) {
                if constexpr (sizeof(T) == 4) {
                    auto rOut = rstd32.template ReinterpretCast<T>();
                    if (useWs) Write1D(wsRstd[uint64_t(id) * slotElems + (row - rowStart)], rOut, rows);
                    else Write1D(rstd[row], rOut, rows);
                } else {
                    if (useWs) Write1D(wsRstd[uint64_t(id) * slotElems + (row - rowStart)], invs16, rows);
                    else Write1D(rstd[row], invs16, rows);
                }
            }

            // Overlap next batch MTE2 prefetch with current batch MTE3 stores!
            const bool hasNextBatch = (row + rows < rowEnd);
            if (hasNextBatch) {
                const uint64_t nextRow = row + rows;
                const uint32_t nextRows = (rowEnd - nextRow < rowsPerBatch)
                                              ? static_cast<uint32_t>(rowEnd - nextRow)
                                              : rowsPerBatch;
                Sync<HardEvent::V_MTE2>();
                LoadRowsAl(input, x, nextRow * width, nextRows, width, rowStride, xAl32);
            }

            if (hasNextBatch) {
                if (!useBrcb) Sync<HardEvent::S_V>();
                Sync<HardEvent::MTE3_V>();
            } else if (useWs) {
                if (!useBrcb) Sync<HardEvent::S_V>();
                Sync<HardEvent::V_MTE2>();
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_MTE2>();
            }
        }

        if (useWs) {
            FinishWorkspaceStats(id, input, output, elemPerBatch, elemPerBatch);
        }
    }


    // 48-core 512B-aligned Split-Reduction along D for few-row wide tensors (N <= 16, D >= 4096, !bf16)
    template<class P>
    __aicore__ __attribute__((noinline)) void SplitReductionD(uint32_t id, GlobalTensor<P> gGm, GlobalTensor<P> bGm, GM_ADDR wp) {
        const uint32_t splitK = plan->rowUnit;
        const uint32_t myRow = id / splitK;
        const uint32_t myK = id % splitK;
        const uint64_t width = plan->width;
        const uint64_t rowBase = uint64_t(myRow) * width;
        const uint64_t colAlign = 512ULL / sizeof(T);  // 128 for FP32, 256 for FP16
        const uint64_t totalChunks = (width + colAlign - 1ULL) / colAlign;
        const uint64_t chunksPerCore = totalChunks / splitK;
        const uint64_t extraChunks = totalChunks % splitK;
        const uint64_t cStartChunk = myK * chunksPerCore + (myK < extraChunks ? myK : extraChunks);
        const uint64_t cEndChunk = cStartChunk + chunksPerCore + (myK < extraChunks ? 1ULL : 0ULL);
        const uint64_t colStart = cStartChunk * colAlign;
        const uint64_t colEnd = (cEndChunk * colAlign > width) ? width : (cEndChunk * colAlign);
        const uint64_t myCols = (colEnd > colStart) ? (colEnd - colStart) : 0ULL;

        const bool gScalar = (plan->gammaPeriod == 1);
        const bool bScalar = (plan->betaPeriod == 1);
        // UB budget: tile up to 8192 (FP32) / 6144 (FP16 with rawOut->x32 aliasing, <= 145 KB)
        const uint32_t tileMax = (sizeof(T) == 4) ? 10240U : 7680U;
        const bool keepXInUb = (myCols > 0ULL) && (myCols <= tileMax);
        constexpr uint32_t srBlk = 32U / sizeof(T);
        const uint32_t tileCap = keepXInUb ? static_cast<uint32_t>((myCols + srBlk - 1ULL) / srBlk * srBlk) : tileMax;
        const uint32_t rawCap = (tileCap * sizeof(T) + 31U) / 32U * 32U;

        const uint32_t bG = gScalar ? 32U : ((tileCap * sizeof(P) + 31U) / 32U) * 32U;
        const uint32_t bB = bScalar ? 32U : ((tileCap * sizeof(P) + 31U) / 32U) * 32U;
        const uint32_t bF32 = tileCap * sizeof(float);
        const bool srAliasOut = (sizeof(T) == 2);
        uint32_t srOff = 0U;
        const uint32_t oSw = srOff; srOff += 1024U * sizeof(float);
        const uint32_t oSDst = srOff; srOff += 64U;
        const uint32_t oSqDst = srOff; srOff += 64U;
        const uint32_t oWs = srOff; srOff += 512U;
        const uint32_t oStat = srOff; srOff += 192U;
        const uint32_t oIn = srOff; srOff += rawCap;
        const uint32_t oX32 = srOff; if constexpr (sizeof(T) == 2) srOff += bF32;
        const uint32_t oOut = srAliasOut ? oX32 : srOff; if (!srAliasOut) srOff += rawCap;
        const uint32_t oG = srOff; srOff += bG;
        const uint32_t oB = srOff; srOff += bB;
        const uint32_t oY32 = srOff; if constexpr (sizeof(T) == 2) srOff += bF32;
        const uint32_t oG32 = srOff; if constexpr (sizeof(T) == 2 && sizeof(P) == 2) { if (!gScalar) srOff += bF32; }
        const uint32_t oB32 = srOff; if constexpr (sizeof(T) == 2 && sizeof(P) == 2) { if (!bScalar) srOff += bF32; }
        pipe.InitBuffer(sumWorkBuf, srOff);
        auto srSlab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = srSlab[oSw].template ReinterpretCast<float>();
        auto sDst = srSlab[oSDst].template ReinterpretCast<float>();
        auto sqDst = srSlab[oSqDst].template ReinterpretCast<float>();
        auto wsBuf = srSlab[oWs].template ReinterpretCast<float>();
        auto statBuf = srSlab[oStat].template ReinterpretCast<T>();
        auto rawIn = srSlab[oIn].template ReinterpretCast<T>();
        auto rawOut = srSlab[oOut].template ReinterpretCast<T>();
        auto rawG = srSlab[oG].template ReinterpretCast<P>();
        auto rawB = srSlab[oB].template ReinterpretCast<P>();
        LocalTensor<float> x32, y32, g32, b32;
        if constexpr (sizeof(T) == 4) {
            x32 = rawIn.template ReinterpretCast<float>();
            y32 = rawOut.template ReinterpretCast<float>();
            g32 = rawG.template ReinterpretCast<float>();
            b32 = rawB.template ReinterpretCast<float>();
        } else {
            x32 = srSlab[oX32].template ReinterpretCast<float>();
            y32 = srSlab[oY32].template ReinterpretCast<float>();
            if constexpr (sizeof(P) == 4) {
                g32 = rawG.template ReinterpretCast<float>();
                b32 = rawB.template ReinterpretCast<float>();
            } else {
                if (!gScalar) g32 = srSlab[oG32].template ReinterpretCast<float>();
                if (!bScalar) b32 = srSlab[oB32].template ReinterpretCast<float>();
            }
        }

        // Read row anchor x0 (1 element L2-broadcast across splitK cores) for shift-invariant one-pass moments!
        Load1D(statBuf, x[rowBase], 1);
        if (myCols > 0ULL) {
            const uint32_t firstN = (myCols < tileCap) ? static_cast<uint32_t>(myCols) : tileCap;
            Load1DAl(rawIn, x, rowBase + colStart, firstN, xAl32);
        }
        Sync<HardEvent::MTE2_S>();
        const float x0Raw = Number<T>::Read(statBuf.GetValue(0));
        const float shift = x0Raw;

        // Phase 1: Shifted One-Pass Moments (sum(x-shift) & sum((x-shift)^2)) across 512B-aligned column slice!
        if (!keepXInUb || myCols == 0ULL) Duplicate(wsBuf, 0.0f, 16);
        for (uint64_t pos = 0; pos < myCols; pos += tileCap) {
            const uint32_t n = (myCols - pos < tileCap) ? static_cast<uint32_t>(myCols - pos) : tileCap;
            const uint32_t nPad = (n + 7U) / 8U * 8U;
            if (pos > 0ULL) Load1DAl(rawIn, x, rowBase + colStart + pos, n, xAl32);
            Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                CastToFp32(x32, rawIn, nPad);
                PipeBarrier<PIPE_V>();
            }
            if (shift != 0.0f) {
                Adds(y32, x32, -shift, n);
                PipeBarrier<PIPE_V>();
                if (keepXInUb) {
                    VecRowSum(wsBuf, y32, sumWork, 1, n, nPad);
                    PipeBarrier<PIPE_V>();
                    Mul(y32, y32, y32, n);
                    PipeBarrier<PIPE_V>();
                    VecRowSum(wsBuf[8], y32, sumWork, 1, n, nPad);
                } else {
                    VecRowSum(sDst, y32, sumWork, 1, n, nPad);
                    PipeBarrier<PIPE_V>();
                    Add(wsBuf, wsBuf, sDst, 1);
                    Mul(y32, y32, y32, n);
                    PipeBarrier<PIPE_V>();
                    VecRowSum(sqDst, y32, sumWork, 1, n, nPad);
                    PipeBarrier<PIPE_V>();
                    Add(wsBuf[8], wsBuf[8], sqDst, 1);
                }
            } else {
                Mul(y32, x32, x32, n);
                if (keepXInUb) {
                    VecRowSum(wsBuf, x32, sumWork, 1, n, nPad);
                    PipeBarrier<PIPE_V>();
                    VecRowSum(wsBuf[8], y32, sumWork, 1, n, nPad);
                } else {
                    VecRowSum(sDst, x32, sumWork, 1, n, nPad);
                    PipeBarrier<PIPE_V>();
                    Add(wsBuf, wsBuf, sDst, 1);
                    VecRowSum(sqDst, y32, sumWork, 1, n, nPad);
                    PipeBarrier<PIPE_V>();
                    Add(wsBuf[8], wsBuf[8], sqDst, 1);
                }
            }
            if (!keepXInUb) Sync<HardEvent::V_MTE2>();
        }
        wsBuf.SetValue(2, shift);
        Sync<HardEvent::S_MTE3>();

        GlobalTensor<float> wsGm;
        wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wp));
        Sync<HardEvent::V_MTE3>();
        Write1D(wsGm[uint64_t(id) * 16ULL], wsBuf, 9);
        Sync<HardEvent::MTE3_S>();
        SyncAll<true>();

        // Phase 2: Post-SyncAll tile-0 prefetch overlapped with wsGm reduction + Sqrt (zero SyncAll straggler!)
        const uint32_t firstP2N = (myCols < tileCap) ? static_cast<uint32_t>(myCols) : tileCap;
        if (gScalar) Load1D(rawG, gGm, 1);
        else if (myCols > 0ULL) Load1DAl(rawG, gGm, colStart, firstP2N, gAl32);
        if (bScalar) Load1D(rawB, bGm, 1);
        else if (myCols > 0ULL) Load1DAl(rawB, bGm, colStart, firstP2N, bAl32);
        if (!keepXInUb && myCols > 0ULL) Load1DAl(rawIn, x, rowBase + colStart, firstP2N, xAl32);
        const bool overlapCastP2 = false;
        const bool prefetchX0 = false;
        const uint32_t firstP2Pad = 8U;
        float dAvg = 0.0f, avg = 0.0f, inv = 0.0f;
        if (id == 0U && plan->rows > 1ULL && (wantMean || wantRstd)) {
            const uint32_t nRows = static_cast<uint32_t>(plan->rows);
            Load1D(sumWork, wsGm[0], static_cast<uint32_t>(plan->cores) * 16U);
            Sync<HardEvent::MTE2_S>();
            for (uint32_t r = 0; r < nRows; ++r) {
                const uint32_t rBase = r * splitK * 16U;
                const float rShift = sumWork.GetValue(rBase + 2U);
                float rs = 0.0f, rsq = 0.0f;
                for (uint32_t k = 0; k < splitK; ++k) {
                    rs += sumWork.GetValue(rBase + k * 16U);
                    rsq += sumWork.GetValue(rBase + k * 16U + 8U);
                }
                const float rDAvg = rs * plan->invWidth;
                float rAvg = rShift + rDAvg;
                if constexpr (sizeof(T) == 2) rAvg = Round(rAvg);
                float rVar = rsq * plan->invWidth - rDAvg * rDAvg;
                if (rVar < 0.0f) rVar = 0.0f;
                if constexpr (sizeof(T) == 2) rVar = Round(rVar);
                if (r == 0U) { dAvg = rDAvg; avg = rAvg; }
                if (wantMean) statBuf.SetValue(r, Number<T>::Write(rAvg));
                wsBuf.SetValue(r, rVar + plan->epsilon);
            }
            if (overlapCastP2) Sync<HardEvent::MTE2_V>();
            Sync<HardEvent::S_V>();
            Sqrt(wsBuf, wsBuf, wantRstd ? nRows : 1U);
            if constexpr (sizeof(T) == 2) {
                if (overlapCastP2) {
                    if (prefetchX0) CastToFp32(x32, rawIn, firstP2Pad);
                    if constexpr (sizeof(P) == 2) {
                        if (!gScalar) CastToFp32(g32, rawG, firstP2Pad);
                        if (!bScalar) CastToFp32(b32, rawB, firstP2Pad);
                    }
                }
            }
            Sync<HardEvent::V_S>();
            inv = 1.0f / wsBuf.GetValue(0);
            if (wantRstd) {
                statBuf.SetValue(16U, Number<T>::Write(inv));
                for (uint32_t r = 1; r < nRows; ++r) {
                    statBuf.SetValue(16U + r, Number<T>::Write(1.0f / wsBuf.GetValue(r)));
                }
            }
            Sync<HardEvent::S_MTE3>();
            if (wantMean) Write1D(mean[0], statBuf, nRows);
            if (wantRstd) Write1D(rstd[0], statBuf[16], nRows);
            Sync<HardEvent::MTE3_S>();
        } else {
            const uint64_t rowWsBase = uint64_t(myRow * splitK) * 16ULL;
            if ((reinterpret_cast<uint64_t>(wp) & 31ULL) == 0ULL) {
                DataCopy(sumWork, wsGm[rowWsBase], splitK * 16U);
            } else {
                Load1D(sumWork, wsGm[rowWsBase], splitK * 16U);
            }
            Sync<HardEvent::MTE2_V>();
            uint32_t active = splitK;
            while (active > 1U) {
                const uint32_t half = active / 2U;
                Add(sumWork, sumWork, sumWork[(active - half) * 16U], half * 16U);
                PipeBarrier<PIPE_V>();
                active -= half;
            }
            Sync<HardEvent::V_S>();
            const float totalSum = sumWork.GetValue(0);
            const float totalSumSq = sumWork.GetValue(8);
            dAvg = totalSum * plan->invWidth;
            avg = shift + dAvg;
            if constexpr (sizeof(T) == 2) avg = Round(avg);
            float var = totalSumSq * plan->invWidth - dAvg * dAvg;
            if (var < 0.0f) var = 0.0f;
            if constexpr (sizeof(T) == 2) var = Round(var);
            wsBuf.SetValue(0, var + plan->epsilon);
            if (overlapCastP2) Sync<HardEvent::MTE2_V>();
            Sync<HardEvent::S_V>();
            Sqrt(wsBuf, wsBuf, 1);
            if constexpr (sizeof(T) == 2) {
                if (overlapCastP2) {
                    if (prefetchX0) CastToFp32(x32, rawIn, firstP2Pad);
                    if constexpr (sizeof(P) == 2) {
                        if (!gScalar) CastToFp32(g32, rawG, firstP2Pad);
                        if (!bScalar) CastToFp32(b32, rawB, firstP2Pad);
                    }
                }
            }
            Sync<HardEvent::V_S>();
            inv = 1.0f / wsBuf.GetValue(0);

            if (id == 0U && (wantMean || wantRstd)) {
                constexpr uint32_t statOff = 32U / sizeof(T);
                if (wantMean) statBuf.SetValue(0, Number<T>::Write(avg));
                if (wantRstd) statBuf.SetValue(statOff, Number<T>::Write(inv));
                Sync<HardEvent::S_MTE3>();
                if (wantMean) Write1D(mean[0], statBuf, 1);
                if (wantRstd) Write1D(rstd[0], statBuf[statOff], 1);
                Sync<HardEvent::MTE3_S>();
            }
        }

        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar || bScalar) {
            Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = Number<P>::Read(rawG.GetValue(0));
            if (bScalar) b0 = Number<P>::Read(rawB.GetValue(0));
        }

        // Phase 2 Normalize & Affine on our 512B-aligned slice (tile-0 already prefetched post-SyncAll!)
        for (uint64_t pos = 0; pos < myCols; pos += tileCap) {
            const uint32_t n = (myCols - pos < tileCap) ? static_cast<uint32_t>(myCols - pos) : tileCap;
            const uint32_t nPad = (n + 7U) / 8U * 8U;
            const bool tile0Done = false;
            if (pos > 0ULL) {
                if (!keepXInUb) Load1DAl(rawIn, x, rowBase + colStart + pos, n, xAl32);
                if (!gScalar) Load1DAl(rawG, gGm, colStart + pos, n, gAl32);
                if (!bScalar) Load1DAl(rawB, bGm, colStart + pos, n, bAl32);
            }
            if (!keepXInUb || !gScalar || !bScalar) Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                if (!tile0Done) {
                    if (!keepXInUb) CastToFp32(x32, rawIn, nPad);
                    if constexpr (sizeof(P) == 2) {
                        if (!gScalar) CastToFp32(g32, rawG, nPad);
                        if (!bScalar) CastToFp32(b32, rawB, nPad);
                    }
                    if (!keepXInUb || (sizeof(P) == 2 && (!gScalar || !bScalar))) PipeBarrier<PIPE_V>();
                }
            }
            const bool srMixedHalf = (sizeof(T) == 2 && sizeof(P) == 4 && !plan->bf16);
            if (sizeof(T) == 4 && (shift > 16.0f || shift < -16.0f)) {
                Adds(y32, x32, -shift, n);
                if (!srMixedHalf && !gScalar) Muls(g32, g32, inv, n);
                PipeBarrier<PIPE_V>();
                Adds(y32, y32, -dAvg, n);
            } else {
                Adds(y32, x32, -avg, n);
                if (!srMixedHalf && !gScalar) Muls(g32, g32, inv, n);
            }
            PipeBarrier<PIPE_V>();
            if (srMixedHalf) {
                Muls(y32, y32, inv, n);
                PipeBarrier<PIPE_V>();
                Cast(rawOut.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, nPad);
                PipeBarrier<PIPE_V>();
                Cast(y32, rawOut.template ReinterpretCast<half>(), RoundMode::CAST_NONE, nPad);
                PipeBarrier<PIPE_V>();
                if (gScalar) Muls(y32, y32, g0, n);
                else Mul(y32, y32, g32, n);
            } else {
                if (gScalar) Muls(y32, y32, inv * g0, n);
                else Mul(y32, y32, g32, n);
            }
            PipeBarrier<PIPE_V>();
            if (bScalar) {
                Adds(y32, y32, b0, n);
            } else {
                Add(y32, y32, b32, n);
            }
            if constexpr (sizeof(T) == 2) {
                PipeBarrier<PIPE_V>();
                CastFromFp32(rawOut, y32, nPad);
            }
            Sync<HardEvent::V_MTE3>();
            Write1DAl(y, rowBase + colStart + pos, rawOut, n, yAl32);
            if (pos + tileCap < myCols) {
                Sync<HardEvent::V_MTE2>();
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_MTE2>();
            }
        }
    }

    template<class P>
    __aicore__ inline void LoadRvBatch(LocalTensor<T> input, LocalTensor<P> rawG, LocalTensor<P> rawB,
                                       GlobalTensor<P> gGm, GlobalTensor<P> bGm, uint64_t base,
                                       uint32_t rows, uint32_t width, uint32_t rowStride, uint32_t pRowStride,
                                       bool gScalar, bool bScalar) {
        LoadRows(input, x[base], rows, width, rowStride);
        if (!gScalar) {
            const uint64_t gOff = base % plan->gammaPeriod;
            if (gOff + uint64_t(rows) * width <= plan->gammaPeriod) {
                LoadRows(rawG, gGm[gOff], rows, width, pRowStride);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    Load1D(rawG[r * pRowStride], gGm[(base + uint64_t(r) * width) % plan->gammaPeriod], width);
                }
            }
        }
        if (!bScalar) {
            const uint64_t bOff = base % plan->betaPeriod;
            if (bOff + uint64_t(rows) * width <= plan->betaPeriod) {
                LoadRows(rawB, bGm[bOff], rows, width, pRowStride);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    Load1D(rawB[r * pRowStride], bGm[(base + uint64_t(r) * width) % plan->betaPeriod], width);
                }
            }
        }
    }

    // Batched vectorized path for dense row-varying gamma/beta (begin_params_axis < begin_norm_axis)
    template<class P>
    __aicore__ __attribute__((noinline)) void RowVaryingVec(uint32_t id, GlobalTensor<P> gGm, GlobalTensor<P> bGm) {
        const uint32_t width = static_cast<uint32_t>(plan->width);
        const bool gScalar = (plan->gammaPeriod == 1);
        const bool bScalar = (plan->betaPeriod == 1);
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t pRowStride = rowStride;
        const uint32_t cap = (sizeof(T) == 4) ? 8192U : (plan->bf16 ? 2048U : 6144U);
        uint32_t rowsPerBatch = cap / rowStride;
        if (rowsPerBatch < 1U) rowsPerBatch = 1U;
        const uint32_t maxRvRows = plan->bf16 ? 32U : 64U;
        if (rowsPerBatch > maxRvRows) rowsPerBatch = maxRvRows;

        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        if (rowEnd <= rowStart) return;
        const uint64_t myRows = rowEnd - rowStart;
        if (myRows == 0ULL) return;
        if (myRows < rowsPerBatch) rowsPerBatch = static_cast<uint32_t>(myRows);

        const uint32_t rowsPad = (rowsPerBatch + 7U) / 8U * 8U;
        const uint32_t batchElems = rowsPerBatch * rowStride;
        const uint32_t pBatchElems = rowsPerBatch * pRowStride;
        const uint32_t swElems = 1024U;
        const bool useBrcb = (rowStride <= 2040U) || (rowsPerBatch == 1U);
        const uint32_t packedWorkElems = swElems + 4U * rowsPad + (useBrcb ? (rowsPad * 8U) : 0U);

        const uint32_t rvBf16MaxCols = (width <= 512U) ? width : 512U;
        const uint32_t rvBf16TransElems = rowsPad * rvBf16MaxCols;
        const uint32_t bIo = ((batchElems * sizeof(T) + 31U) / 32U) * 32U;
        const uint32_t bG = gScalar ? 32U : ((pBatchElems * sizeof(P) + 31U) / 32U * 32U);
        const uint32_t bB = bScalar ? 32U : ((pBatchElems * sizeof(P) + 31U) / 32U * 32U);
        const uint32_t bF32 = ((batchElems * sizeof(float) + 31U) / 32U) * 32U;
        const uint32_t bWork = ((packedWorkElems * sizeof(float) + 31U) / 32U) * 32U;
        const uint32_t bStats = ((2U * rowsPad * sizeof(T) + 31U) / 32U) * 32U;
        const bool rvAliasOut = (sizeof(T) == 2) && !plan->bf16;
        uint32_t rvOff = 0U;
        const uint32_t oWork = rvOff; rvOff += bWork;
        const uint32_t oIn = rvOff; rvOff += bIo;
        const uint32_t oX32 = rvOff; if constexpr (sizeof(T) == 2) rvOff += bF32;
        const uint32_t oOut = rvAliasOut ? oX32 : rvOff; if (!rvAliasOut) rvOff += bIo;
        const uint32_t oG = rvOff; rvOff += bG;
        const uint32_t oB = rvOff; rvOff += bB;
        const uint32_t oY32 = rvOff; if constexpr (sizeof(T) == 2) rvOff += bF32;
        const uint32_t oStats = rvOff; if constexpr (sizeof(T) == 2) rvOff += bStats;
        const uint32_t oBfTrans = rvOff; if constexpr (sizeof(T) == 2) { if (plan->bf16) rvOff += rvBf16TransElems * sizeof(float); }
        const uint32_t oBfIdx = rvOff; if constexpr (sizeof(T) == 2) { if (plan->bf16) rvOff += rvBf16TransElems * sizeof(uint32_t); }
        const uint32_t oG32 = rvOff; if constexpr (sizeof(P) == 2) { if (!gScalar) rvOff += bF32; }
        const uint32_t oB32 = rvOff; if constexpr (sizeof(P) == 2) { if (!bScalar) rvOff += bF32; }
        pipe.InitBuffer(sumWorkBuf, rvOff);
        auto rvSlab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = rvSlab[oWork].template ReinterpretCast<float>();
        auto input = rvSlab[oIn].template ReinterpretCast<T>();
        auto output = rvSlab[oOut].template ReinterpretCast<T>();
        auto rawG = rvSlab[oG].template ReinterpretCast<P>();
        auto rawB = rvSlab[oB].template ReinterpretCast<P>();
        auto mean32 = sumWork[swElems];
        auto rstd32 = mean32[rowsPad];
        auto ones = rstd32[rowsPad];
        auto widthVec = ones[rowsPad];
        auto brc = widthVec[rowsPad];

        LocalTensor<float> x32, y32, g32, b32;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
        } else {
            x32 = rvSlab[oX32].template ReinterpretCast<float>();
            y32 = rvSlab[oY32].template ReinterpretCast<float>();
            auto s16 = rvSlab[oStats].template ReinterpretCast<T>();
            means16 = s16;
            invs16 = s16[rowsPad];
        }
        if constexpr (sizeof(P) == 4) {
            if (!gScalar) g32 = rawG.template ReinterpretCast<float>();
            if (!bScalar) b32 = rawB.template ReinterpretCast<float>();
        } else {
            if (!gScalar) g32 = rvSlab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = rvSlab[oB32].template ReinterpretCast<float>();
        }

        const bool pow2Width = (width & (width - 1U)) == 0U;
        const float invWidth = plan->invWidth;
        const float wEps = plan->wEps;
        Duplicate(ones, plan->bf16 ? 1.0f : plan->sqrtWidth, rowsPerBatch);
        if (!pow2Width && sizeof(T) == 4) Duplicate(widthVec, plan->widthAsFloat, rowsPerBatch);

        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar) Load1D(rawG, gGm, 1);
        if (bScalar) Load1D(rawB, bGm, 1);
        if (gScalar || bScalar) {
            Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = Number<P>::Read(rawG.GetValue(0));
            if (bScalar) b0 = Number<P>::Read(rawB.GetValue(0));
        }
        const uint32_t firstRows = (rowEnd - rowStart < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - rowStart) : rowsPerBatch;
        LoadRvBatch(input, rawG, rawB, gGm, bGm, rowStart * width, firstRows, width, rowStride, pRowStride, gScalar, bScalar);

        if (plan->bf16) {
            auto idxI32 = rvSlab[oBfIdx].template ReinterpretCast<int32_t>();
            for (uint32_t r = 0; r < rowsPad; ++r) {
                idxI32.SetValue(r, static_cast<int32_t>(((r < rowsPerBatch ? r : 0U) * rowStride) * 4U));
            }
            Sync<HardEvent::S_V>();
            for (uint32_t c = 1; c < rvBf16MaxCols; c *= 2) {
                const uint32_t more = (rvBf16MaxCols - c < c) ? (rvBf16MaxCols - c) : c;
                Adds(idxI32[c * rowsPad], idxI32, static_cast<int32_t>(c * 4U),
                     static_cast<int32_t>(more * rowsPad));
                if (c * 2 < rvBf16MaxCols) PipeBarrier<PIPE_V>();
            }
        }

        for (uint64_t row = rowStart; row < rowEnd; row += rowsPerBatch) {
            const uint32_t rows = (rowEnd - row < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - row) : rowsPerBatch;
            const uint32_t rPad = (rows + 7U) / 8U * 8U;
            const uint64_t base = row * width;

            Sync<HardEvent::MTE2_V>();

            if constexpr (sizeof(P) == 2) {
                const uint32_t pElems = rows * rowStride;
                if (!gScalar) {
                    if (plan->bf16) Cast(g32, rawG.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, pElems);
                    else Cast(g32, rawG.template ReinterpretCast<half>(), RoundMode::CAST_NONE, pElems);
                }
                if (!bScalar) {
                    if (plan->bf16) Cast(b32, rawB.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, pElems);
                    else Cast(b32, rawB.template ReinterpretCast<half>(), RoundMode::CAST_NONE, pElems);
                }
                if constexpr (sizeof(T) == 4) { if (!gScalar || !bScalar) PipeBarrier<PIPE_V>(); }
            }

            if (plan->bf16) {
                CastToFp32(x32, input, rows * rowStride);
                PipeBarrier<PIPE_V>();
                auto transF32 = rvSlab[oBfTrans].template ReinterpretCast<float>();
                auto transU32 = rvSlab[oBfTrans].template ReinterpretCast<uint32_t>();
                auto idxU32 = rvSlab[oBfIdx].template ReinterpretCast<uint32_t>();
                for (uint32_t c0 = 0; c0 < width; c0 += rvBf16MaxCols) {
                    const uint32_t nCol = (width - c0 < rvBf16MaxCols) ? (width - c0) : rvBf16MaxCols;
                    Gather(transU32, x32.template ReinterpretCast<uint32_t>(), idxU32, c0 * 4U, nCol * rowsPad);
                    PipeBarrier<PIPE_V>();
                    uint32_t cStart = 0U;
                    if (c0 == 0U) {
                        if (nCol >= 2U) {
                            Add(mean32, transF32, transF32[rowsPad], rows);
                            PipeBarrier<PIPE_V>();
                            Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rPad);
                            PipeBarrier<PIPE_V>();
                            Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rPad);
                            PipeBarrier<PIPE_V>();
                            cStart = 2U;
                        } else {
                            Adds(mean32, transF32, 0.0f, rPad);
                            PipeBarrier<PIPE_V>();
                            cStart = 1U;
                        }
                    }
                    for (uint32_t c = cStart; c < nCol; ++c) {
                        OrderedStep(mean32, transF32[c * rowsPad], means16.template ReinterpretCast<bfloat16_t>(), rows);
                    }
                }
                Muls(mean32, mean32, invWidth, rows);
                PipeBarrier<PIPE_V>();
                Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rPad);
                PipeBarrier<PIPE_V>();
                Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rPad);
                PipeBarrier<PIPE_V>();
                Brcb(brc, mean32, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                VecBrcOp(x32, x32, brc, rows, width, rowStride, 0U);
                PipeBarrier<PIPE_V>();
                Cast(output.template ReinterpretCast<bfloat16_t>(), x32, RoundMode::CAST_RINT, rows * rowStride);
                PipeBarrier<PIPE_V>();
                Cast(x32, output.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rows * rowStride);
                PipeBarrier<PIPE_V>();
                Mul(y32, x32, x32, rows * rowStride);
                PipeBarrier<PIPE_V>();
                Cast(output.template ReinterpretCast<bfloat16_t>(), y32, RoundMode::CAST_RINT, rows * rowStride);
                PipeBarrier<PIPE_V>();
                Cast(y32, output.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rows * rowStride);
                PipeBarrier<PIPE_V>();
                for (uint32_t c0 = 0; c0 < width; c0 += rvBf16MaxCols) {
                    const uint32_t nCol = (width - c0 < rvBf16MaxCols) ? (width - c0) : rvBf16MaxCols;
                    Gather(transU32, y32.template ReinterpretCast<uint32_t>(), idxU32, c0 * 4U, nCol * rowsPad);
                    PipeBarrier<PIPE_V>();
                    uint32_t cStart = 0U;
                    if (c0 == 0U) {
                        if (nCol >= 2U) {
                            Add(rstd32, transF32, transF32[rowsPad], rows);
                            PipeBarrier<PIPE_V>();
                            Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rPad);
                            PipeBarrier<PIPE_V>();
                            Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rPad);
                            PipeBarrier<PIPE_V>();
                            cStart = 2U;
                        } else {
                            Adds(rstd32, transF32, 0.0f, rPad);
                            PipeBarrier<PIPE_V>();
                            cStart = 1U;
                        }
                    }
                    for (uint32_t c = cStart; c < nCol; ++c) {
                        OrderedStep(rstd32, transF32[c * rowsPad], invs16.template ReinterpretCast<bfloat16_t>(), rows);
                    }
                }
                Muls(rstd32, rstd32, invWidth, rows);
                PipeBarrier<PIPE_V>();
                Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rPad);
                PipeBarrier<PIPE_V>();
                Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rPad);
                PipeBarrier<PIPE_V>();
                Adds(rstd32, rstd32, plan->epsilon, rows);
                PipeBarrier<PIPE_V>();
                Sqrt(sumWork, rstd32, rows);
                PipeBarrier<PIPE_V>();
                Div(rstd32, ones, sumWork, rows);
                if (wantRstd) {
                    PipeBarrier<PIPE_V>();
                    Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rPad);
                }
            } else {
                if constexpr (sizeof(T) == 2) {
                    CastToFp32(x32, input, rows * rowStride);
                    PipeBarrier<PIPE_V>();
                }
                VecRowSum(mean32, x32, sumWork, rows, width, rowStride);
                PipeBarrier<PIPE_V>();
                VecDivWidth(mean32, widthVec, rows, pow2Width, invWidth);
                if constexpr (sizeof(T) == 2) {
                    PipeBarrier<PIPE_V>();
                    Cast(means16.template ReinterpretCast<half>(), mean32, RoundMode::CAST_NONE, rPad);
                    PipeBarrier<PIPE_V>();
                    Cast(mean32, means16.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rPad);
                }
                PipeBarrier<PIPE_V>();
                Brcb(brc, mean32, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                VecBrcOp(x32, x32, brc, rows, width, rowStride, 0U);
                PipeBarrier<PIPE_V>();
                Mul(y32, x32, x32, rows * rowStride);
                PipeBarrier<PIPE_V>();
                VecRowSum(rstd32, y32, sumWork, rows, width, rowStride);
                if constexpr (!(sizeof(T) == 2 && sizeof(P) == 4)) {
                    if (gScalar) Muls(x32, x32, g0, rows * rowStride);
                    else Mul(x32, x32, g32, rows * rowStride);
                }
                PipeBarrier<PIPE_V>();
                Adds(rstd32, rstd32, wEps, rows);
                PipeBarrier<PIPE_V>();
                Sqrt(sumWork, rstd32, rows);
                PipeBarrier<PIPE_V>();
                Div(rstd32, ones, sumWork, rows);
                if constexpr (sizeof(T) == 2) {
                    if (wantRstd) {
                        PipeBarrier<PIPE_V>();
                        Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rPad);
                    }
                }
            }

            if constexpr (sizeof(T) == 4) {
                PipeBarrier<PIPE_V>();
            } else if (!wantRstd) {
                PipeBarrier<PIPE_V>();
            }
            const bool rvFuseG = plan->bf16 && gScalar;
            if (rvFuseG) {
                Muls(sumWork, rstd32, g0, rows);
                PipeBarrier<PIPE_V>();
                Brcb(brc, sumWork, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
            } else {
                Brcb(brc, rstd32, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
            }
            PipeBarrier<PIPE_V>();
            VecBrcOp(y32, x32, brc, rows, width, rowStride, 1U);
            if constexpr (sizeof(T) == 2 && sizeof(P) == 4) {
                if (!plan->bf16) {
                    PipeBarrier<PIPE_V>();
                    Cast(output.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, rows * rowStride);
                    PipeBarrier<PIPE_V>();
                    Cast(y32, output.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rows * rowStride);
                }
            }
            if (!rvFuseG && (plan->bf16 || (sizeof(T) == 2 && sizeof(P) == 4))) {
                PipeBarrier<PIPE_V>();
                if (gScalar) Muls(y32, y32, g0, rows * rowStride);
                else Mul(y32, y32, g32, rows * rowStride);
            }
            PipeBarrier<PIPE_V>();
            if (bScalar) Adds(y32, y32, b0, rows * rowStride);
            else Add(y32, y32, b32, rows * rowStride);
            if constexpr (sizeof(T) == 2) {
                PipeBarrier<PIPE_V>();
                CastFromFp32(output, y32, rows * rowStride);
            }
            Sync<HardEvent::V_MTE3>();
            WriteRows(y[base], output, rows, width, rowStride);
            if constexpr (sizeof(T) == 4) {
                if (wantMean) Write1D(mean[row], mean32.template ReinterpretCast<T>(), rows);
                if (wantRstd) Write1D(rstd[row], rstd32.template ReinterpretCast<T>(), rows);
            } else {
                if (wantMean) Write1D(mean[row], means16, rows);
                if (wantRstd) Write1D(rstd[row], invs16, rows);
            }
            if (row + rows < rowEnd) {
                const uint64_t nextRow = row + rows;
                const uint32_t nextRows = (rowEnd - nextRow < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - nextRow) : rowsPerBatch;
                Sync<HardEvent::V_MTE2>();
                LoadRvBatch(input, rawG, rawB, gGm, bGm, nextRow * width, nextRows, width, rowStride, pRowStride, gScalar, bScalar);
                Sync<HardEvent::MTE3_V>();
            }
        }
    }

public:
    template<int Bf16Mode = -1>
    __aicore__ inline void RunFast(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, GM_ADDR wsAddr, const LayerNormV3FastTilingData* p) {
        plan = p;
        fullPlan = nullptr;
        const uint32_t id = GetBlockIdx();
        workers = p->cores;
        if (id >= workers) return;
        wantMean = (meanAddr != nullptr);
        wantRstd = (rstdAddr != nullptr);
        useWs = (p->useWorkspace == 1U) && (wsAddr != nullptr);
        xAl32 = (reinterpret_cast<uint64_t>(xAddr) & 31ULL) == 0ULL;
        yAl32 = (reinterpret_cast<uint64_t>(yAddr) & 31ULL) == 0ULL;
        gAl32 = (reinterpret_cast<uint64_t>(gammaAddr) & 31ULL) == 0ULL;
        bAl32 = (reinterpret_cast<uint64_t>(betaAddr) & 31ULL) == 0ULL;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr));
        if (wantMean) mean.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(meanAddr));
        if (wantRstd) rstd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstdAddr));
        if (useWs) {
            slotElems = p->statSlotBytes / sizeof(T);
            wsMean.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr));
            wsRstd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr) + uint64_t(workers) * slotElems);
        }
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gammaAddr));
        beta.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaAddr));
        Batches<T, Bf16Mode, true>(id, gamma, beta);
    }

    __aicore__ inline void RunHalfSplit(GM_ADDR xp, GM_ADDR gp, GM_ADDR bp, GM_ADDR yp,
                               GM_ADDR mp, GM_ADDR rp, GM_ADDR wp, const LayerNormV3TilingData* p) {
        plan = p;
        fullPlan = p;
        workers = p->cores;
        useWs = p->useWorkspace != 0 && workers > 1 && wp != nullptr;
        const uint64_t alignMask = useWs ? reinterpret_cast<uint64_t>(yp)
                                         : (reinterpret_cast<uint64_t>(yp) |
                                            reinterpret_cast<uint64_t>(mp) |
                                            reinterpret_cast<uint64_t>(rp));
        if (alignMask & 31U) {
            workers = 1;
            useWs = false;
        }
        uint32_t id = GetBlockIdx();
        if (id >= workers || !p->rows) return;

        xAl32 = (reinterpret_cast<uint64_t>(xp) & 31ULL) == 0ULL;
        yAl32 = (reinterpret_cast<uint64_t>(yp) & 31ULL) == 0ULL;
        gAl32 = (reinterpret_cast<uint64_t>(gp) & 31ULL) == 0ULL;
        bAl32 = (reinterpret_cast<uint64_t>(bp) & 31ULL) == 0ULL;
        x.SetGlobalBuffer((__gm__ T*)xp);
        gamma.SetGlobalBuffer((__gm__ T*)gp);
        beta.SetGlobalBuffer((__gm__ T*)bp);
        y.SetGlobalBuffer((__gm__ T*)yp);
        wantMean = mp != nullptr;
        wantRstd = rp != nullptr;
        if (wantMean) mean.SetGlobalBuffer((__gm__ T*)mp);
        if (wantRstd) rstd.SetGlobalBuffer((__gm__ T*)rp);
        if (useWs && workers == p->cores) {
            SplitReductionD<T>(id, gamma, beta, wp);
        } else {
            WideTiled<T>(id, gamma, beta);
        }
    }

    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR gp, GM_ADDR bp, GM_ADDR yp,
                               GM_ADDR mp, GM_ADDR rp, GM_ADDR wp, const LayerNormV3TilingData* p) {
        plan = p;
        fullPlan = p;
        workers = p->cores;
        useWs = p->useWorkspace != 0 && workers > 1 && wp != nullptr;
        const uint64_t alignMask = useWs ? reinterpret_cast<uint64_t>(yp)
                                         : (reinterpret_cast<uint64_t>(yp) |
                                            reinterpret_cast<uint64_t>(mp) |
                                            reinterpret_cast<uint64_t>(rp));
        if (alignMask & 31U) {
            workers = 1;
            useWs = false;
        }
        uint32_t id = GetBlockIdx();
        if (id >= workers || !p->rows) return;

        xAl32 = (reinterpret_cast<uint64_t>(xp) & 31ULL) == 0ULL;
        yAl32 = (reinterpret_cast<uint64_t>(yp) & 31ULL) == 0ULL;
        gAl32 = (reinterpret_cast<uint64_t>(gp) & 31ULL) == 0ULL;
        bAl32 = (reinterpret_cast<uint64_t>(bp) & 31ULL) == 0ULL;
        x.SetGlobalBuffer((__gm__ T*)xp);
        if (p->floatParams) {
            gamma32.SetGlobalBuffer((__gm__ float*)gp);
            beta32.SetGlobalBuffer((__gm__ float*)bp);
        } else {
            gamma.SetGlobalBuffer((__gm__ T*)gp);
            beta.SetGlobalBuffer((__gm__ T*)bp);
        }
        y.SetGlobalBuffer((__gm__ T*)yp);
        wantMean = mp != nullptr;
        wantRstd = rp != nullptr;
        if (wantMean) mean.SetGlobalBuffer((__gm__ T*)mp);
        if (wantRstd) rstd.SetGlobalBuffer((__gm__ T*)rp);
        slotElems = p->statSlotBytes / sizeof(T);
        if (useWs) {
            wsMean.SetGlobalBuffer((__gm__ T*)wp);
            wsRstd.SetGlobalBuffer((__gm__ T*)(wp + uint64_t(workers) * p->statSlotBytes));
        }

        const bool simpleParams = !p->expanded && p->width &&
                                  (p->gammaPeriod == 1 || p->gammaPeriod == p->width) &&
                                  (p->betaPeriod == 1 || p->betaPeriod == p->width);
        const bool vecParams = simpleParams || (p->rowBroadcastParams == 1 && !p->expanded && p->width);
        if (p->useWorkspace == 2U && useWs && workers == p->cores) {
            if (p->floatParams) SplitReductionD<float>(id, gamma32, beta32, wp);
            else SplitReductionD<T>(id, gamma, beta, wp);
            return;
        }
        if (vecParams && (p->width <= 2048 || p->wideRow)) {
            if (p->floatParams) Batches<float>(id, gamma32, beta32);
            else Batches<T>(id, gamma, beta);
            return;
        }
        if (p->rowBroadcastParams == 2 && p->width <= 2048 && !useWs) {
            if (p->floatParams) RowVaryingVec<float>(id, gamma32, beta32);
            else RowVaryingVec<T>(id, gamma, beta);
            return;
        }
        if ((simpleParams || p->rowBroadcastParams == 2) && p->width > 2048 && !p->wideRow) {
            if (p->floatParams) WideTiled<float>(id, gamma32, beta32);
            else WideTiled<T>(id, gamma, beta);
            return;
        }
        pipe.InitBuffer(root, 32);
        pipe.InitBuffer(stage, chunk * sizeof(T));
        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        for (uint64_t row = rowStart; row < rowEnd; ++row) Row(row);
        if (p->expanded) Expanded(id);
    }
};
}
