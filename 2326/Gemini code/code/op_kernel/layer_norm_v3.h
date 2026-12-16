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

template<class T>
class LayerNormV3 {
    static constexpr uint32_t chunk = 256;
    static constexpr uint32_t batchCapFp32 = 12288;
    static constexpr uint32_t batchCap16 = 9216;
    static constexpr uint32_t batchCapBf16 = 9216;
    static constexpr uint32_t wideTile = 4096;
    static constexpr uint32_t sumWorkElems = 1024;
    TPipe pipe;
    TBuf<TPosition::VECIN> batchInput, batchGamma, batchBeta;
    TBuf<TPosition::VECOUT> batchOutput, batchStats;
    TBuf<TPosition::VECCALC> fp32InBuf, fp32OutBuf, fp32GammaBuf, fp32BetaBuf;
    TBuf<TPosition::VECCALC> sumWorkBuf, mean32Buf, rstd32Buf, onesBuf, widthVecBuf, brcBuf;
    TBuf<TPosition::VECCALC> bf16TransBuf, bf16IdxBuf;
    TBuf<TPosition::VECOUT> stage;
    TBuf<TPosition::VECCALC> root;
    GlobalTensor<T> x, gamma, beta, y, mean, rstd;
    GlobalTensor<T> wsMean, wsRstd;
    GlobalTensor<float> gamma32, beta32;
    const LayerNormV3TilingData* plan;
    bool wantMean, wantRstd, useWs;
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
        for (uint32_t d = plan->rank; d > 0 && i; --d) {
            offset += (i % plan->shape[d - 1]) * strides[d - 1];
            i /= plan->shape[d - 1];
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
        uint64_t gi = ParamIndex(outputIndex, plan->gammaPeriod, plan->gammaStride);
        uint64_t bi = ParamIndex(outputIndex, plan->betaPeriod, plan->betaStride);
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
                uint64_t xi = ParamIndex(start + i, 0, plan->xStride);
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
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(U)), 0, 0, 0};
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

    __aicore__ inline void WorkerRange(uint32_t id, uint64_t& rowStart, uint64_t& rowEnd) const {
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

    struct NpTree {
        uint16_t numLeaves;
        uint16_t leafOff[128];
        uint16_t leafLen[128];
    };

    __aicore__ static inline uint32_t UniformNpLeafWidth(uint32_t width) {
        if (width < 8U || (width & 7U) != 0U) return 0U;
        uint32_t lw = width;
        while (lw > 128U && (lw & 15U) == 0U) lw >>= 1U;
        return (lw <= 128U) ? lw : 0U;
    }

    __aicore__ static inline void BuildNpTree(uint32_t width, NpTree& tree) {
        tree.numLeaves = 0;
        if (!width) return;
        uint32_t pending[10], depth = 0, pos = 0, len = width;
        bool visited[10];
        for (;;) {
            while (len > 128U) {
                const uint32_t halfLen = (len / 2U) & ~7U;
                pending[depth] = len - halfLen;
                visited[depth++] = false;
                len = halfLen;
            }
            const uint16_t idx = tree.numLeaves++;
            tree.leafOff[idx] = static_cast<uint16_t>(pos);
            tree.leafLen[idx] = static_cast<uint16_t>(len);
            pos += len;
            while (depth && visited[depth - 1U]) --depth;
            if (!depth) break;
            visited[depth - 1U] = true;
            len = pending[depth - 1U];
        }
    }

    __aicore__ static inline float MergeNpTree(uint32_t width, const float* leafSums) {
        if (!width) return 0.0f;
        uint32_t pending[10], depth = 0, lIdx = 0, len = width;
        float left[10];
        bool visited[10];
        for (;;) {
            while (len > 128U) {
                const uint32_t halfLen = (len / 2U) & ~7U;
                pending[depth] = len - halfLen;
                visited[depth++] = false;
                len = halfLen;
            }
            float sum = leafSums[lIdx++];
            while (depth && visited[depth - 1U]) sum = left[--depth] + sum;
            if (!depth) return sum;
            left[depth - 1U] = sum;
            visited[depth - 1U] = true;
            len = pending[depth - 1U];
        }
    }

    // Hardware WholeReduceSum across `rows` rows (rows <= 255), ANY width 1..8192, rowStride % 8 == 0.
    // When uniformLw != 0 (uniform NumPy leaves), folds stride-8 leaves via vector Add to match NumPy bit-for-bit.
    __aicore__ inline void VecRowSum(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> work,
                                     uint32_t rows, uint32_t width, uint32_t rowStride, uint32_t uniformLw = 0U) {
        const int32_t rCnt = static_cast<int32_t>(rows);
        const int32_t srcRep = static_cast<int32_t>(rowStride / 8U);
        if (uniformLw != 0U) {
            if (width == 8U) {
                WholeReduceSum(dst, src, 8, rCnt, 1, 1, 1);
                return;
            }
            const uint32_t lw = uniformLw;
            const uint32_t leaves = width / lw;
            const uint32_t totalLeaves = rows * leaves;
            const uint8_t repStride = static_cast<uint8_t>(lw / 8U);
            const BinaryRepeatParams repFirst{1, 1, 1, 1, repStride, repStride};
            const BinaryRepeatParams repNext{1, 1, 1, 1, 1, repStride};
            uint32_t done = 0;
            while (done < totalLeaves) {
                const uint8_t reps = static_cast<uint8_t>((totalLeaves - done > 255U) ? 255U : (totalLeaves - done));
                const uint32_t wOff = done * 8U;
                const uint32_t sOff = done * lw;
                Add(work[wOff], src[sOff], src[sOff + 8U], 8, reps, repFirst);
                for (uint32_t i = 16U; i < lw; i += 8U) {
                    PipeBarrier<PIPE_V>();
                    Add(work[wOff], work[wOff], src[sOff + i], 8, reps, repNext);
                }
                done += reps;
                if (done < totalLeaves) PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_V>();
            if (leaves == 1U) {
                WholeReduceSum(dst, work, 8, rCnt, 1, 1, 1);
                return;
            }
            auto leafOut = work[totalLeaves * 8U];
            if (leaves >= 8U) {
                uint32_t lDone = 0;
                while (lDone < totalLeaves) {
                    const int32_t reps = static_cast<int32_t>((totalLeaves - lDone > 255U) ? 255U : (totalLeaves - lDone));
                    WholeReduceSum(leafOut[lDone], work[lDone * 8U], 8, reps, 1, 1, 1);
                    lDone += static_cast<uint32_t>(reps);
                }
                PipeBarrier<PIPE_V>();
                WholeReduceSum(dst, leafOut, static_cast<int32_t>(leaves), rCnt, 1, 1, static_cast<int32_t>(leaves / 8U));
                return;
            }
            const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
            for (uint32_t c = 0; c < leaves; ++c) {
                WholeReduceSum(leafOut[c * rowsPad], work[c * 8U], 8, rCnt, 1, 1, static_cast<int32_t>(leaves));
            }
            PipeBarrier<PIPE_V>();
            if (leaves == 2U) {
                Add(dst, leafOut, leafOut[rowsPad], rows);
            } else {
                Add(leafOut, leafOut, leafOut[rowsPad], rows);
                Add(leafOut[2U * rowsPad], leafOut[2U * rowsPad], leafOut[3U * rowsPad], rows);
                PipeBarrier<PIPE_V>();
                Add(dst, leafOut, leafOut[2U * rowsPad], rows);
            }
            return;
        }
        if (width <= 64U) {
            WholeReduceSum(dst, src, static_cast<int32_t>(width), rCnt, 1, 1, srcRep);
            return;
        }
        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        if (width <= 512U) {
            const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
            const uint32_t chunks = full + (tail ? 1U : 0U);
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
        if (width <= 4096U && (width & 511U) == 0 && width == rowStride && rows * full <= 255U) {
            WholeReduceSum(work, src, 64, static_cast<int32_t>(rows * full), 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, work, static_cast<int32_t>(full), rCnt, 1, 1, static_cast<int32_t>(full / 8U));
            return;
        }
        if (full <= 64U) {
            const uint32_t wStride = (full + 7U) / 8U * 8U;
            for (uint32_t r = 0; r < rows; ++r) {
                WholeReduceSum(work[r * wStride], src[r * rowStride], 64, static_cast<int32_t>(full), 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, work, static_cast<int32_t>(full), rCnt, 1, 1, static_cast<int32_t>(wStride / 8U));
            if (tail) {
                PipeBarrier<PIPE_V>();
                WholeReduceSum(work, src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
                PipeBarrier<PIPE_V>();
                Add(dst, dst, work, rows);
            }
            return;
        }
        WholeReduceSum(work, src, 64, static_cast<int32_t>(full), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, work, 64, 1, 1, 1, 0);
        WholeReduceSum(work[136], work[64], static_cast<int32_t>(full - 64U), 1, 1, 1, 0);
        PipeBarrier<PIPE_V>();
        Add(dst, dst, work[136], 1);
        if (tail) {
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work[136], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            Add(dst, dst, work[136], 1);
        }
    }

    __aicore__ inline void VecRowSumGeneralFp32(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> work,
                                                uint32_t rows, uint32_t width, uint32_t rowStride, const NpTree& tree) {
        if (width < 8U) {
            Adds(work, src, 0.0f, rows * rowStride);
            Sync<HardEvent::V_S>();
            for (uint32_t r = 0; r < rows; ++r) {
                float s = 0.0f;
                const uint32_t base = r * rowStride;
                for (uint32_t k = 0; k < width; ++k) s += src.GetValue(base + k);
                dst.SetValue(r, s);
            }
            Sync<HardEvent::S_V>();
            return;
        }
        if (width < 16U) {
            const uint32_t tail = width & 7U;
            if (tail == 0U) {
                WholeReduceSum(dst, src, 8, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(rowStride / 8U));
                return;
            }
            WholeReduceSum(work, src, 8, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(rowStride / 8U));
            Sync<HardEvent::V_S>();
            for (uint32_t r = 0; r < rows; ++r) {
                float s = work.GetValue(r);
                const uint32_t base = r * rowStride + 8U;
                for (uint32_t k = 0; k < tail; ++k) s += src.GetValue(base + k);
                dst.SetValue(r, s);
            }
            Sync<HardEvent::S_V>();
            return;
        }
        const uint32_t numLeaves = tree.numLeaves;
        const uint32_t totalLeaves = rows * numLeaves;
        if (rows > 1U && rowStride <= 2040U) {
            const uint8_t dRep = static_cast<uint8_t>(numLeaves);
            const uint8_t sRep = static_cast<uint8_t>(rowStride / 8U);
            const uint8_t rCnt = static_cast<uint8_t>(rows);
            const BinaryRepeatParams repFirst{1, 1, 1, dRep, sRep, sRep};
            const BinaryRepeatParams repNext{1, 1, 1, dRep, dRep, sRep};
            for (uint32_t l = 0; l < numLeaves; ++l) {
                const uint32_t vlen = static_cast<uint32_t>(tree.leafLen[l]) & ~7U;
                const uint32_t wOff = l * 8U;
                const uint32_t sOff = tree.leafOff[l];
                Add(work[wOff], src[sOff], src[sOff + 8U], 8, rCnt, repFirst);
                for (uint32_t i = 16U; i < vlen; i += 8U) {
                    PipeBarrier<PIPE_V>();
                    Add(work[wOff], work[wOff], src[sOff + i], 8, rCnt, repNext);
                }
                if (l + 1U < numLeaves) PipeBarrier<PIPE_V>();
            }
        } else {
            for (uint32_t r = 0; r < rows; ++r) {
                uint32_t l = 0;
                while (l < numLeaves) {
                    const uint32_t vlen = static_cast<uint32_t>(tree.leafLen[l]) & ~7U;
                    uint32_t run = 1;
                    while (l + run < numLeaves && (static_cast<uint32_t>(tree.leafLen[l + run]) & ~7U) == vlen) {
                        ++run;
                    }
                    const uint32_t wOff = (r * numLeaves + l) * 8U;
                    const uint32_t sOff = r * rowStride + tree.leafOff[l];
                    const uint8_t repStride = static_cast<uint8_t>(vlen / 8U);
                    const BinaryRepeatParams repFirst{1, 1, 1, 1, repStride, repStride};
                    const BinaryRepeatParams repNext{1, 1, 1, 1, 1, repStride};
                    Add(work[wOff], src[sOff], src[sOff + 8U], 8, static_cast<uint8_t>(run), repFirst);
                    for (uint32_t i = 16U; i < vlen; i += 8U) {
                        PipeBarrier<PIPE_V>();
                        Add(work[wOff], work[wOff], src[sOff + i], 8, static_cast<uint8_t>(run), repNext);
                    }
                    if (l + run < numLeaves || r + 1U < rows) PipeBarrier<PIPE_V>();
                    l += run;
                }
            }
        }
        PipeBarrier<PIPE_V>();
        const uint32_t tail = width & 7U;
        if (numLeaves == 1U && tail == 0U) {
            WholeReduceSum(dst, work, 8, static_cast<int32_t>(rows), 1, 1, 1);
            return;
        }
        auto leafOut = work[totalLeaves * 8U];
        WholeReduceSum(leafOut, work, 8, static_cast<int32_t>(totalLeaves), 1, 1, 1);
        Sync<HardEvent::V_S>();
        const uint32_t lastIdx = numLeaves - 1U;
        const uint32_t tailBase = tree.leafOff[lastIdx] + (static_cast<uint32_t>(tree.leafLen[lastIdx]) & ~7U);
        float ls[128];
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t lOff = r * numLeaves;
            for (uint32_t l = 0; l < numLeaves; ++l) ls[l] = leafOut.GetValue(lOff + l);
            if (tail) {
                float last = ls[lastIdx];
                const uint32_t srcTail = r * rowStride + tailBase;
                for (uint32_t k = 0; k < tail; ++k) last += src.GetValue(srcTail + k);
                ls[lastIdx] = last;
            }
            dst.SetValue(r, MergeNpTree(width, ls));
        }
        Sync<HardEvent::S_V>();
    }

    __aicore__ inline void VecRowSumFp32OrFast(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> work,
                                              uint32_t rows, uint32_t width, uint32_t rowStride,
                                              uint32_t uniformLw, const NpTree&) {
        VecRowSum(dst, src, work, rows, width, rowStride, uniformLw);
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
                                         uint32_t gatherCap, uint32_t packCap) {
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
        SyncAll<true>();
        if (id != 0) return;
        if (!wantMean && !wantRstd) return;
        if (wantMean) GatherOneStat(mean, wsMean, gatherBuf, packBuf, gatherCap, packCap);
        if (wantRstd) GatherOneStat(rstd, wsRstd, gatherBuf, packBuf, gatherCap, packCap);
    }

    // Fast tiled vectorized path for ultra-wide rows (width > 8192, ALL dtypes: FP32, FP16, BF16).
    template<class P>
    __aicore__ inline void WideTiled(uint32_t id, GlobalTensor<P> gGm, GlobalTensor<P> bGm) {
        const uint64_t width = plan->width;
        const uint64_t ng = plan->gammaPeriod;
        const uint64_t nb = plan->betaPeriod;
        const uint64_t widthPad8 = (width + 7ULL) / 8ULL * 8ULL;
        bool cacheX = width <= 32768ULL && plan->ubBytes >= 163840U;
        if constexpr (sizeof(T) == sizeof(float)) {
            // Keep the row in UB for all three passes when it fits. Account for
            // the affine tiles, reduction scratch and statistics before reserving X.
            constexpr uint32_t reservedBytes = 8U * 1024U;
            const uint32_t fixedBytes = wideTile * sizeof(T) +
                ((ng == 1 ? 8U : wideTile) + (nb == 1 ? 8U : wideTile)) * sizeof(P) +
                1024U * sizeof(float) + 128U + reservedBytes;
            cacheX = plan->ubBytes >= fixedBytes &&
                     widthPad8 <= (plan->ubBytes - fixedBytes) / sizeof(T);
        }
        const uint32_t inElems = cacheX ? static_cast<uint32_t>(widthPad8) : wideTile;
        pipe.InitBuffer(batchInput, inElems * sizeof(T));
        pipe.InitBuffer(batchOutput, wideTile * sizeof(T));
        pipe.InitBuffer(batchGamma, (ng == 1 ? 8U : wideTile) * sizeof(P));
        pipe.InitBuffer(batchBeta, (nb == 1 ? 8U : wideTile) * sizeof(P));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(fp32InBuf, wideTile * sizeof(float));
            pipe.InitBuffer(fp32OutBuf, wideTile * sizeof(float));
            if constexpr (sizeof(P) == 2) {
                pipe.InitBuffer(fp32GammaBuf, (ng == 1 ? 8U : wideTile) * sizeof(float));
                pipe.InitBuffer(fp32BetaBuf, (nb == 1 ? 8U : wideTile) * sizeof(float));
            }
        }
        pipe.InitBuffer(sumWorkBuf, 1024 * sizeof(float));
        pipe.InitBuffer(mean32Buf, 32);
        pipe.InitBuffer(root, 32);
        pipe.InitBuffer(batchStats, 64);

        auto rawIn = batchInput.Get<T>();
        auto rawOut = batchOutput.Get<T>();
        auto rawG = batchGamma.Get<P>();
        auto rawB = batchBeta.Get<P>();
        auto sumWork = sumWorkBuf.Get<float>();
        auto sDst = mean32Buf.Get<float>();
        auto roots = root.Get<float>();
        auto statBuf = batchStats.Get<T>();

        LocalTensor<float> x32, y32, g32, b32;
        if constexpr (sizeof(T) == 4) {
            y32 = rawOut.template ReinterpretCast<float>();
            g32 = rawG.template ReinterpretCast<float>();
            b32 = rawB.template ReinterpretCast<float>();
        } else {
            x32 = fp32InBuf.Get<float>();
            y32 = fp32OutBuf.Get<float>();
            if constexpr (sizeof(P) == 4) {
                g32 = rawG.template ReinterpretCast<float>();
                b32 = rawB.template ReinterpretCast<float>();
            } else {
                g32 = fp32GammaBuf.Get<float>();
                b32 = fp32BetaBuf.Get<float>();
            }
        }

        float g0 = 1.0f, b0 = 0.0f;
        if (ng == 1) {
            Load1D(rawG, gGm, 1);
            Sync<HardEvent::MTE2_S>();
            g0 = Number<P>::Read(rawG.GetValue(0));
        }
        if (nb == 1) {
            Load1D(rawB, bGm, 1);
            Sync<HardEvent::MTE2_S>();
            b0 = Number<P>::Read(rawB.GetValue(0));
        }

        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        for (uint64_t r = rowStart; r < rowEnd; ++r) {
            const uint64_t rowBase = r * width;
            if (cacheX) {
                Load1D(rawIn, x[rowBase], static_cast<uint32_t>(width));
                Sync<HardEvent::MTE2_V>();
            }
            float totalSum = 0.0f;
            if constexpr (sizeof(T) == 4) {
                Duplicate(roots, 0.0f, 8);
                for (uint64_t pos = 0; pos < width; pos += wideTile) {
                    const uint32_t n = (width - pos < wideTile) ? static_cast<uint32_t>(width - pos) : wideTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1D(rawIn, x[rowBase + pos], n);
                        Sync<HardEvent::MTE2_V>();
                    }
                    x32 = inSlice.template ReinterpretCast<float>();
                    VecRowSum(sDst, x32, sumWork, 1, n, nPad, 0U);
                    PipeBarrier<PIPE_V>();
                    Add(roots, roots, sDst, 1);
                    if (!cacheX) Sync<HardEvent::V_MTE2>();
                }
                Sync<HardEvent::V_S>();
                totalSum = roots.GetValue(0);
            } else if (plan->bf16) {
                for (uint64_t pos = 0; pos < width; pos += wideTile) {
                    const uint32_t n = (width - pos < wideTile) ? static_cast<uint32_t>(width - pos) : wideTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1D(rawIn, x[rowBase + pos], n);
                        Sync<HardEvent::MTE2_V>();
                    }
                    CastToFp32(x32, inSlice, nPad);
                    Sync<HardEvent::V_S>();
                    for (uint32_t i = 0; i < n; ++i) totalSum = Round(totalSum + x32.GetValue(i));
                    if (!cacheX) Sync<HardEvent::S_MTE2>();
                }
            } else {
                Duplicate(roots, 0.0f, 8);
                for (uint64_t pos = 0; pos < width; pos += wideTile) {
                    const uint32_t n = (width - pos < wideTile) ? static_cast<uint32_t>(width - pos) : wideTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1D(rawIn, x[rowBase + pos], n);
                        Sync<HardEvent::MTE2_V>();
                    }
                    CastToFp32(x32, inSlice, nPad);
                    PipeBarrier<PIPE_V>();
                    VecRowSum(sDst, x32, sumWork, 1, n, nPad);
                    PipeBarrier<PIPE_V>();
                    Add(roots, roots, sDst, 1);
                    if (!cacheX) Sync<HardEvent::V_MTE2>();
                }
                Sync<HardEvent::V_S>();
                totalSum = roots.GetValue(0);
            }
            const float avg = plan->bf16 ? Round(totalSum / plan->widthAsFloat) : (totalSum / plan->widthAsFloat);

            float varSum = 0.0f;
            if constexpr (sizeof(T) == 4) {
                Duplicate(roots, 0.0f, 8);
                for (uint64_t pos = 0; pos < width; pos += wideTile) {
                    const uint32_t n = (width - pos < wideTile) ? static_cast<uint32_t>(width - pos) : wideTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1D(rawIn, x[rowBase + pos], n);
                        Sync<HardEvent::MTE2_V>();
                    }
                    x32 = inSlice.template ReinterpretCast<float>();
                    Adds(y32, x32, -avg, n);
                    PipeBarrier<PIPE_V>();
                    Mul(y32, y32, y32, n);
                    PipeBarrier<PIPE_V>();
                    VecRowSum(sDst, y32, sumWork, 1, n, nPad, 0U);
                    PipeBarrier<PIPE_V>();
                    Add(roots, roots, sDst, 1);
                    if (!cacheX) Sync<HardEvent::V_MTE2>();
                }
                Sync<HardEvent::V_S>();
                varSum = roots.GetValue(0);
            } else if (plan->bf16) {
                for (uint64_t pos = 0; pos < width; pos += wideTile) {
                    const uint32_t n = (width - pos < wideTile) ? static_cast<uint32_t>(width - pos) : wideTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1D(rawIn, x[rowBase + pos], n);
                        Sync<HardEvent::MTE2_V>();
                    }
                    CastToFp32(x32, inSlice, nPad);
                    PipeBarrier<PIPE_V>();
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
                    for (uint32_t i = 0; i < n; ++i) varSum = Round(varSum + y32.GetValue(i));
                    if (!cacheX) Sync<HardEvent::S_MTE2>();
                }
            } else {
                Duplicate(roots, 0.0f, 8);
                for (uint64_t pos = 0; pos < width; pos += wideTile) {
                    const uint32_t n = (width - pos < wideTile) ? static_cast<uint32_t>(width - pos) : wideTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1D(rawIn, x[rowBase + pos], n);
                        Sync<HardEvent::MTE2_V>();
                    }
                    CastToFp32(x32, inSlice, nPad);
                    PipeBarrier<PIPE_V>();
                    Adds(y32, x32, -avg, n);
                    PipeBarrier<PIPE_V>();
                    Mul(y32, y32, y32, n);
                    PipeBarrier<PIPE_V>();
                    VecRowSum(sDst, y32, sumWork, 1, n, nPad);
                    PipeBarrier<PIPE_V>();
                    Add(roots, roots, sDst, 1);
                    if (!cacheX) Sync<HardEvent::V_MTE2>();
                }
                Sync<HardEvent::V_S>();
                varSum = roots.GetValue(0);
            }
            const float var = plan->bf16 ? Round(varSum / plan->widthAsFloat) : (varSum / plan->widthAsFloat);
            roots.SetValue(0, var + plan->epsilon);
            Sync<HardEvent::S_V>();
            Sqrt(roots, roots, 1);
            Sync<HardEvent::V_S>();
            const float inv = 1.0f / roots.GetValue(0);

            if (wantMean) {
                statBuf.SetValue(0, Number<T>::Write(avg));
                Sync<HardEvent::S_MTE3>();
                if (useWs) Write1D(wsMean[uint64_t(id) * slotElems + (r - rowStart)], statBuf, 1);
                else Write1D(mean[r], statBuf, 1);
                Sync<HardEvent::MTE3_S>();
            }
            if (wantRstd) {
                statBuf.SetValue(0, Number<T>::Write(inv));
                Sync<HardEvent::S_MTE3>();
                if (useWs) Write1D(wsRstd[uint64_t(id) * slotElems + (r - rowStart)], statBuf, 1);
                else Write1D(rstd[r], statBuf, 1);
                Sync<HardEvent::MTE3_S>();
            }

            for (uint64_t pos = 0; pos < width; pos += wideTile) {
                const uint32_t n = (width - pos < wideTile) ? static_cast<uint32_t>(width - pos) : wideTile;
                const uint32_t nPad = (n + 7U) / 8U * 8U;
                auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                const bool loadAny = !cacheX || ng != 1 || nb != 1;
                if (!cacheX) Load1D(rawIn, x[rowBase + pos], n);
                if (ng != 1) Load1D(rawG, gGm[pos], n);
                if (nb != 1) Load1D(rawB, bGm[pos], n);
                if (loadAny) Sync<HardEvent::MTE2_V>();
                if constexpr (sizeof(T) == 4) {
                    x32 = inSlice.template ReinterpretCast<float>();
                } else {
                    CastToFp32(x32, inSlice, nPad);
                }
                if constexpr (sizeof(T) == 2 && sizeof(P) == 2) {
                    if (ng != 1) CastToFp32(g32, rawG, nPad);
                    if (nb != 1) CastToFp32(b32, rawB, nPad);
                }
                if constexpr (sizeof(T) == 2) PipeBarrier<PIPE_V>();
                Adds(y32, x32, -avg, n);
                if constexpr (sizeof(T) == 2) {
                    if (plan->bf16) {
                        PipeBarrier<PIPE_V>();
                        CastFromFp32(rawOut, y32, nPad);
                        PipeBarrier<PIPE_V>();
                        CastToFp32(y32, rawOut, nPad);
                    }
                }
                PipeBarrier<PIPE_V>();
                Muls(y32, y32, inv, n);
                if constexpr (sizeof(T) == 2 && sizeof(P) == 4) {
                    if (!plan->bf16) {
                        PipeBarrier<PIPE_V>();
                        Cast(rawOut.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, nPad);
                        PipeBarrier<PIPE_V>();
                        Cast(y32, rawOut.template ReinterpretCast<half>(), RoundMode::CAST_NONE, nPad);
                    }
                }
                PipeBarrier<PIPE_V>();
                if (ng == 1) Muls(y32, y32, g0, n);
                else Mul(y32, y32, g32, n);
                PipeBarrier<PIPE_V>();
                if (nb == 1) Adds(y32, y32, b0, n);
                else Add(y32, y32, b32, n);
                if constexpr (sizeof(T) == 2) {
                    PipeBarrier<PIPE_V>();
                    CastFromFp32(rawOut, y32, nPad);
                }
                Sync<HardEvent::V_MTE3>();
                Write1D(y[rowBase + pos], rawOut, n);
                if (cacheX) {
                    const bool moreChunks = (pos + wideTile < width);
                    if (moreChunks) {
                        Sync<HardEvent::MTE3_V>();
                        if (ng != 1 || nb != 1) Sync<HardEvent::MTE3_MTE2>();
                    } else if (r + 1 < rowEnd || useWs) {
                        Sync<HardEvent::V_MTE2>();
                        Sync<HardEvent::MTE3_V>();
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                } else {
                    Sync<HardEvent::MTE3_MTE2>();
                    Sync<HardEvent::MTE3_V>();
                }
            }
        }
        if (useWs) {
            FinishWorkspaceStats(id, batchInput.Get<T>(), batchOutput.Get<T>(), inElems, wideTile);
        }
    }

    // Unified zero-stall vectorized Batches path for ALL dtypes (FP32, FP16, BF16, mixed),
    // ANY width 1..8192, scalar/vector/row-broadcast gamma & beta!
    template<class P>
    __aicore__ inline void Batches(uint32_t id, GlobalTensor<P> g, GlobalTensor<P> b) {
        const uint32_t width = static_cast<uint32_t>(plan->width);
        const uint32_t gPeriod = static_cast<uint32_t>(plan->gammaPeriod);
        const uint32_t bPeriod = static_cast<uint32_t>(plan->betaPeriod);
        const bool gScalar = (gPeriod == 1);
        const bool bScalar = (bPeriod == 1);
        const bool gExpand = (plan->rowBroadcastParams != 0) && !gScalar && (gPeriod != width);
        const bool bExpand = (plan->rowBroadcastParams != 0) && !bScalar && (bPeriod != width);
        const uint32_t gLoadElems = gScalar ? 1U : (gExpand ? plan->gammaElems : width);
        const uint32_t bLoadElems = bScalar ? 1U : (bExpand ? plan->betaElems : width);

        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        // Zero-stall Brcb + BinaryRepeatParams applies whenever rowStride/8 <= 255 (width <= 2040).
        const bool useBrcb = (rowStride <= 2040U) || (plan->wideRow && width <= 16320U);

        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        const uint64_t myTotalRows = rowEnd - rowStart;

        const uint32_t cap = plan->wideRow ? rowStride : ((sizeof(T) == 4) ? batchCapFp32 : (plan->bf16 ? batchCapBf16 : batchCap16));
        uint32_t rowsPerBatch = plan->wideRow ? 1U : (cap / rowStride);
        if (rowsPerBatch == 0) rowsPerBatch = 1;
        if (rowsPerBatch > 255U) rowsPerBatch = 255U;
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
        const uint32_t bf16MaxCols = (width <= 512U) ? width : 512U;
        const uint32_t bf16TransElems = rowsPadElems * bf16MaxCols;
        const uint32_t uniformLw = 0U;
        const uint32_t swElems = (sizeof(T) == 4) ? 1024U : sumWorkElems;
        const uint32_t packedWorkElems = swElems + 4U * rowsPadElems + (useBrcb ? (rowsPadElems * 8U) : 0U);

        pipe.InitBuffer(batchInput, batchBytes);
        pipe.InitBuffer(batchOutput, batchBytes);
        pipe.InitBuffer(batchGamma, (gLoadElems * sizeof(P) + 31U) / 32U * 32U);
        pipe.InitBuffer(batchBeta, (bLoadElems * sizeof(P) + 31U) / 32U * 32U);
        pipe.InitBuffer(sumWorkBuf, packedWorkElems * sizeof(float));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(batchStats, 2 * statsBytes);
            pipe.InitBuffer(fp32InBuf, elemPerBatch * sizeof(float));
            pipe.InitBuffer(fp32OutBuf, elemPerBatch * sizeof(float));

        }
        const bool needFp32G = (!gScalar) && (sizeof(P) == 2 || gExpand);
        const bool needFp32B = (!bScalar) && (sizeof(P) == 2 || bExpand);
        if (needFp32G) pipe.InitBuffer(fp32GammaBuf, widthPad32);
        if (needFp32B) pipe.InitBuffer(fp32BetaBuf, widthPad32);

        auto input = batchInput.Get<T>();
        auto output = batchOutput.Get<T>();
        auto scales = batchGamma.Get<P>();
        auto biases = batchBeta.Get<P>();
        auto sumWork = sumWorkBuf.Get<float>();
        auto mean32 = sumWork[swElems];
        auto rstd32 = mean32[rowsPadElems];
        auto ones = rstd32[rowsPadElems];
        auto widthVec = ones[rowsPadElems];
        auto brcPacked = widthVec[rowsPadElems];

        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 2) {
            means16 = batchStats.Get<T>();
            invs16 = means16[statsBytes / sizeof(T)];
        }

        const bool pow2Width = (width & (width - 1U)) == 0U;
        const float invWidth = 1.0f / plan->widthAsFloat;

        LocalTensor<float> x32, y32, g32, b32;
        if constexpr (sizeof(T) == 4) {
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
        } else {
            x32 = fp32InBuf.Get<float>();
            y32 = fp32OutBuf.Get<float>();
        }
        if (needFp32G) g32 = fp32GammaBuf.Get<float>();
        else if constexpr (sizeof(P) == 4) g32 = scales.template ReinterpretCast<float>();
        if (needFp32B) b32 = fp32BetaBuf.Get<float>();
        else if constexpr (sizeof(P) == 4) b32 = biases.template ReinterpretCast<float>();

        float g0 = 1.0f, b0 = 0.0f;
        float avgArr[16], invArr[16];
        NpTree npTree{};


        if (myTotalRows > 0) {
            const uint32_t firstRows = (myTotalRows < rowsPerBatch) ? static_cast<uint32_t>(myTotalRows) : rowsPerBatch;
            Load1D(scales, g, gLoadElems);
            Load1D(biases, b, bLoadElems);
            LoadRows(input, x[rowStart * width], firstRows, width, rowStride);
            Duplicate(ones, 1.0f, rowsPerBatch);
            if (!pow2Width) Duplicate(widthVec, plan->widthAsFloat, rowsPerBatch);
            if (gScalar || bScalar || gExpand || bExpand) Sync<HardEvent::MTE2_S>();
            Sync<HardEvent::MTE2_V>();

            if (gScalar) g0 = Number<P>::Read(scales.GetValue(0));
            if (bScalar) b0 = Number<P>::Read(biases.GetValue(0));

            if (gExpand) {
                for (uint32_t i = 0; i < width; ++i) {
                    const uint64_t idx = ParamIndex(i, plan->gammaPeriod, plan->gammaStride);
                    g32.SetValue(i, Number<P>::Read(scales.GetValue(static_cast<uint32_t>(idx))));
                }
            }
            if (bExpand) {
                for (uint32_t i = 0; i < width; ++i) {
                    const uint64_t idx = ParamIndex(i, plan->betaPeriod, plan->betaStride);
                    b32.SetValue(i, Number<P>::Read(biases.GetValue(static_cast<uint32_t>(idx))));
                }
            }
            if (gExpand || bExpand) Sync<HardEvent::S_V>();

            if constexpr (sizeof(P) == 2) {
                const uint32_t wPad = (width + 7U) / 8U * 8U;
                bool didParamCast = false;
                if (!gScalar && !gExpand) {
                    if (plan->bf16) Cast(g32, scales.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, wPad);
                    else Cast(g32, scales.template ReinterpretCast<half>(), RoundMode::CAST_NONE, wPad);
                    didParamCast = true;
                }
                if (!bScalar && !bExpand) {
                    if (plan->bf16) Cast(b32, biases.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, wPad);
                    else Cast(b32, biases.template ReinterpretCast<half>(), RoundMode::CAST_NONE, wPad);
                    didParamCast = true;
                }
                if (didParamCast) PipeBarrier<PIPE_V>();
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

            if (false) {
                // Disabled slow sequential BF16 reduction via [widthChunk, rowsPadElems] column transpose!
                auto transF32 = bf16TransBuf.Get<float>();
                auto transU32 = bf16TransBuf.Get<uint32_t>();
                auto idxU32 = bf16IdxBuf.Get<uint32_t>();
                for (uint32_t c0 = 0; c0 < width; c0 += bf16MaxCols) {
                    const uint32_t nCol = (width - c0 < bf16MaxCols) ? (width - c0) : bf16MaxCols;
                    Gather(transU32, x32.template ReinterpretCast<uint32_t>(), idxU32, c0 * 4U, nCol * rowsPadElems);
                    PipeBarrier<PIPE_V>();
                    uint32_t cStart = 0U;
                    if (c0 == 0U) {
                        Adds(mean32, transF32, 0.0f, rowsPad);
                        PipeBarrier<PIPE_V>();
                        cStart = 1U;
                    }
                    for (uint32_t c = cStart; c < nCol; ++c) {
                        Add(mean32, mean32, transF32[c * rowsPadElems], rows);
                        PipeBarrier<PIPE_V>();
                        Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
                        PipeBarrier<PIPE_V>();
                        Cast(mean32, means16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
                        PipeBarrier<PIPE_V>();
                    }
                }
                VecDivWidth(mean32, widthVec, rows, pow2Width, invWidth);
                if (!pow2Width) {
                    Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
                } else {
                    PipeBarrier<PIPE_V>();
                    Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
                }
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
                        Adds(rstd32, transF32, 0.0f, rowsPad);
                        PipeBarrier<PIPE_V>();
                        cStart = 1U;
                    }
                    for (uint32_t c = cStart; c < nCol; ++c) {
                        Add(rstd32, rstd32, transF32[c * rowsPadElems], rows);
                        PipeBarrier<PIPE_V>();
                        Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
                        PipeBarrier<PIPE_V>();
                        Cast(rstd32, invs16.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowsPad);
                        PipeBarrier<PIPE_V>();
                    }
                }
                Muls(rstd32, rstd32, invWidth, rows);
                if (pow2Width) PipeBarrier<PIPE_V>();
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
            VecRowSumFp32OrFast(mean32, x32, sumWork, rows, width, rowStride, uniformLw, npTree);
            PipeBarrier<PIPE_V>();
            VecDivWidth(mean32, widthVec, rows, pow2Width, invWidth);
            if constexpr (sizeof(T) == 2) {
                if (!plan->bf16) {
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

            PipeBarrier<PIPE_V>();
            Mul(y32, x32, x32, rows * rowStride);
            PipeBarrier<PIPE_V>();
            VecRowSumFp32OrFast(rstd32, y32, sumWork, rows, width, rowStride, uniformLw, npTree);
            PipeBarrier<PIPE_V>();
            Muls(rstd32, rstd32, invWidth, rows);

            PipeBarrier<PIPE_V>();
            Adds(rstd32, rstd32, plan->epsilon, rows);
            PipeBarrier<PIPE_V>();
            Sqrt(sumWork, rstd32, rows);
                PipeBarrier<PIPE_V>();
                Div(rstd32, ones, sumWork, rows);
            if constexpr (sizeof(T) == 2) {
                if (!plan->bf16) {
                    if (wantRstd) {
                        PipeBarrier<PIPE_V>();
                        Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
                    }
                } else if (wantRstd) {
                    PipeBarrier<PIPE_V>();
                    Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
                }
            }
            }

            const bool fuseGScalar = gScalar && !(sizeof(T) == 2 && sizeof(P) == 4 && !plan->bf16);
            if (useBrcb) {
                auto brc = brcPacked;
                PipeBarrier<PIPE_V>();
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
                if (!plan->bf16) {
                    PipeBarrier<PIPE_V>();
                    Cast(output.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, rows * rowStride);
                    PipeBarrier<PIPE_V>();
                    Cast(y32, output.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rows * rowStride);
                }
            }
            if (!fuseGScalar) {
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
            WriteRows(y[row * width], output, rows, width, rowStride);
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
                LoadRows(input, x[nextRow * width], nextRows, width, rowStride);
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
    __aicore__ inline void SplitReductionD(uint32_t id, GlobalTensor<P> gGm, GlobalTensor<P> bGm, GM_ADDR wp) {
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
        // UB budget: tile up to 8192 elems (FP32: 32KB in + 32KB out + 32KB g + 32KB b = 128KB; FP16: 16KB*4 + 32KB*2 = 128KB)
        const uint32_t tileMax = (sizeof(T) == 4) ? 6144U : 4096U;
        const bool keepXInUb = (myCols > 0ULL) && (myCols <= tileMax);
        const uint32_t tileCap = keepXInUb ? static_cast<uint32_t>((myCols + 7ULL) / 8ULL * 8ULL) : tileMax;
        const uint32_t rawCap = (tileCap * sizeof(T) + 31U) / 32U * 32U;

        pipe.InitBuffer(batchInput, rawCap);
        pipe.InitBuffer(batchOutput, rawCap);
        pipe.InitBuffer(batchGamma, gScalar ? 32U : (tileCap * sizeof(P) + 31U) / 32U * 32U);
        pipe.InitBuffer(batchBeta, bScalar ? 32U : (tileCap * sizeof(P) + 31U) / 32U * 32U);
        pipe.InitBuffer(sumWorkBuf, 1024U * sizeof(float));
        pipe.InitBuffer(mean32Buf, 64);
        pipe.InitBuffer(rstd32Buf, 64);
        pipe.InitBuffer(root, 512);  // Holds partial sums / gathered workspace slots (<= 48 * 2 floats)
        pipe.InitBuffer(batchStats, 192);
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(fp32InBuf, tileCap * sizeof(float));
            pipe.InitBuffer(fp32OutBuf, tileCap * sizeof(float));
            if constexpr (sizeof(P) == 2) {
                if (!gScalar) pipe.InitBuffer(fp32GammaBuf, tileCap * sizeof(float));
                if (!bScalar) pipe.InitBuffer(fp32BetaBuf, tileCap * sizeof(float));
            }
        }

        auto rawIn = batchInput.Get<T>();
        auto rawOut = batchOutput.Get<T>();
        auto rawG = batchGamma.Get<P>();
        auto rawB = batchBeta.Get<P>();
        auto sumWork = sumWorkBuf.Get<float>();
        auto sDst = mean32Buf.Get<float>();
        auto sqDst = rstd32Buf.Get<float>();
        auto wsBuf = root.Get<float>();
        auto statBuf = batchStats.Get<T>();
        LocalTensor<float> x32, y32, g32, b32;
        if constexpr (sizeof(T) == 4) {
            x32 = rawIn.template ReinterpretCast<float>();
            y32 = rawOut.template ReinterpretCast<float>();
            g32 = rawG.template ReinterpretCast<float>();
            b32 = rawB.template ReinterpretCast<float>();
        } else {
            x32 = fp32InBuf.Get<float>();
            y32 = fp32OutBuf.Get<float>();
            if constexpr (sizeof(P) == 4) {
                g32 = rawG.template ReinterpretCast<float>();
                b32 = rawB.template ReinterpretCast<float>();
            } else {
                if (!gScalar) g32 = fp32GammaBuf.Get<float>();
                if (!bScalar) b32 = fp32BetaBuf.Get<float>();
            }
        }

        // Read row anchor x0 (1 element L2-broadcast across splitK cores) for shift-invariant one-pass moments!
        Load1D(statBuf, x[rowBase], 1);
        Sync<HardEvent::MTE2_S>();
        const float x0Raw = Number<T>::Read(statBuf.GetValue(0));
        const float shift = (x0Raw > 16.0f || x0Raw < -16.0f) ? x0Raw : 0.0f;
        Sync<HardEvent::S_V>();

        // Phase 1: Shifted One-Pass Moments (sum(x-shift) & sum((x-shift)^2)) across 512B-aligned column slice!
        Duplicate(wsBuf, 0.0f, 16);
        for (uint64_t pos = 0; pos < myCols; pos += tileCap) {
            const uint32_t n = (myCols - pos < tileCap) ? static_cast<uint32_t>(myCols - pos) : tileCap;
            const uint32_t nPad = (n + 7U) / 8U * 8U;
            Load1D(rawIn, x[rowBase + colStart + pos], n);
            Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                CastToFp32(x32, rawIn, nPad);
                PipeBarrier<PIPE_V>();
            }
            if (shift != 0.0f) {
                Adds(y32, x32, -shift, n);
                PipeBarrier<PIPE_V>();
                VecRowSum(sDst, y32, sumWork, 1, n, nPad, 0U);
                PipeBarrier<PIPE_V>();
                Add(wsBuf, wsBuf, sDst, 1);
                Mul(y32, y32, y32, n);
                PipeBarrier<PIPE_V>();
                VecRowSum(sqDst, y32, sumWork, 1, n, nPad, 0U);
                PipeBarrier<PIPE_V>();
                Add(wsBuf[8], wsBuf[8], sqDst, 1);
            } else {
                Mul(y32, x32, x32, n);
                VecRowSum(sDst, x32, sumWork, 1, n, nPad, 0U);
                PipeBarrier<PIPE_V>();
                Add(wsBuf, wsBuf, sDst, 1);
                VecRowSum(sqDst, y32, sumWork, 1, n, nPad, 0U);
                PipeBarrier<PIPE_V>();
                Add(wsBuf[8], wsBuf[8], sqDst, 1);
            }
            if (!keepXInUb) Sync<HardEvent::V_MTE2>();
        }

        GlobalTensor<float> wsGm;
        wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wp));
        Sync<HardEvent::V_MTE3>();
        Write1D(wsGm[uint64_t(id) * 16ULL], wsBuf, 9);
        Sync<HardEvent::MTE3_S>();
        SyncAll<true>();

        // Phase 2: 1 single contiguous Load1D of all splitK slots (<= 48 * 64B = 3 KB) into sumWork!
        float totalSum = 0.0f, totalSumSq = 0.0f;
        const uint64_t rowWsBase = uint64_t(myRow * splitK) * 16ULL;
        Load1D(sumWork, wsGm[rowWsBase], splitK * 16U);
        Sync<HardEvent::MTE2_S>();
        for (uint32_t k = 0; k < splitK; ++k) {
            totalSum += sumWork.GetValue(k * 16U);
            totalSumSq += sumWork.GetValue(k * 16U + 8U);
        }
        Sync<HardEvent::S_V>();

        const float dAvg = totalSum / plan->widthAsFloat;
        float avg = shift + dAvg;
        if constexpr (sizeof(T) == 2) avg = Round(avg);
        float var = totalSumSq / plan->widthAsFloat - dAvg * dAvg;
        if (var < 0.0f) var = 0.0f;
        if constexpr (sizeof(T) == 2) var = Round(var);
        const float inv = 1.0f / Root(var + plan->epsilon);

        if (id == 0U && (wantMean || wantRstd)) {
            if (plan->rows == 1ULL) {
                if (wantMean) {
                    statBuf.SetValue(0, Number<T>::Write(avg));
                    Sync<HardEvent::S_MTE3>();
                    Write1D(mean[0], statBuf, 1);
                    Sync<HardEvent::MTE3_S>();
                }
                if (wantRstd) {
                    statBuf.SetValue(0, Number<T>::Write(inv));
                    Sync<HardEvent::S_MTE3>();
                    Write1D(rstd[0], statBuf, 1);
                    Sync<HardEvent::MTE3_S>();
                }
            } else {
                const uint32_t nRows = static_cast<uint32_t>(plan->rows);
                Load1D(sumWork, wsGm[0], static_cast<uint32_t>(plan->cores) * 16U);
                Sync<HardEvent::MTE2_S>();
                for (uint32_t r = 0; r < nRows; ++r) {
                    Load1D(statBuf[32], x[uint64_t(r) * width], 1);
                    Sync<HardEvent::MTE2_S>();
                    const float rx0 = Number<T>::Read(statBuf.GetValue(32));
                    const float rShift = (rx0 > 16.0f || rx0 < -16.0f) ? rx0 : 0.0f;
                    float rs = 0.0f, rsq = 0.0f;
                    const uint32_t rBase = r * splitK * 16U;
                    for (uint32_t k = 0; k < splitK; ++k) {
                        rs += sumWork.GetValue(rBase + k * 16U);
                        rsq += sumWork.GetValue(rBase + k * 16U + 8U);
                    }
                    const float rDAvg = rs / plan->widthAsFloat;
                    float rAvg = rShift + rDAvg;
                    if constexpr (sizeof(T) == 2) rAvg = Round(rAvg);
                    float rVar = rsq / plan->widthAsFloat - rDAvg * rDAvg;
                    if (rVar < 0.0f) rVar = 0.0f;
                    if constexpr (sizeof(T) == 2) rVar = Round(rVar);
                    const float rInv = 1.0f / Root(rVar + plan->epsilon);
                    if (wantMean) statBuf.SetValue(r, Number<T>::Write(rAvg));
                    if (wantRstd) statBuf.SetValue(16U + r, Number<T>::Write(rInv));
                }
                Sync<HardEvent::S_MTE3>();
                if (wantMean) Write1D(mean[0], statBuf, nRows);
                if (wantRstd) Write1D(rstd[0], statBuf[16], nRows);
                Sync<HardEvent::MTE3_S>();
            }
        }

        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar) {
            Load1D(rawG, gGm, 1);
            Sync<HardEvent::MTE2_S>();
            g0 = Number<P>::Read(rawG.GetValue(0));
        }
        if (bScalar) {
            Load1D(rawB, bGm, 1);
            Sync<HardEvent::MTE2_S>();
            b0 = Number<P>::Read(rawB.GetValue(0));
        }

        // Phase 2 Normalize & Affine on our 512B-aligned slice (ZERO second GM read of x when keepXInUb!)
        for (uint64_t pos = 0; pos < myCols; pos += tileCap) {
            const uint32_t n = (myCols - pos < tileCap) ? static_cast<uint32_t>(myCols - pos) : tileCap;
            const uint32_t nPad = (n + 7U) / 8U * 8U;
            if (!keepXInUb) Load1D(rawIn, x[rowBase + colStart + pos], n);
            if (!gScalar) Load1D(rawG, gGm[colStart + pos], n);
            if (!bScalar) Load1D(rawB, bGm[colStart + pos], n);
            if (!keepXInUb || !gScalar || !bScalar) Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                if (!keepXInUb) CastToFp32(x32, rawIn, nPad);
                if constexpr (sizeof(P) == 2) {
                    if (!gScalar) CastToFp32(g32, rawG, nPad);
                    if (!bScalar) CastToFp32(b32, rawB, nPad);
                }
                if (!keepXInUb || !gScalar || !bScalar) PipeBarrier<PIPE_V>();
            }
            if (shift != 0.0f) {
                Adds(y32, x32, -shift, n);
                PipeBarrier<PIPE_V>();
                Adds(y32, y32, -dAvg, n);
            } else {
                Adds(y32, x32, -avg, n);
            }
            PipeBarrier<PIPE_V>();
            if (gScalar) {
                Muls(y32, y32, inv * g0, n);
            } else {
                Muls(g32, g32, inv, n);
                PipeBarrier<PIPE_V>();
                Mul(y32, y32, g32, n);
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
            Write1D(y[rowBase + colStart + pos], rawOut, n);
            if (pos + tileCap < myCols) {
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_MTE2>();
            }
        }
    }

    // Batched vectorized path for dense row-varying gamma/beta (begin_params_axis < begin_norm_axis)
    template<class P>
    __aicore__ inline void RowVaryingVec(uint32_t id, GlobalTensor<P> gGm, GlobalTensor<P> bGm) {
        const uint32_t width = static_cast<uint32_t>(plan->width);
        const bool gScalar = (plan->gammaPeriod == 1);
        const bool bScalar = (plan->betaPeriod == 1);
        constexpr uint32_t blockElems = 32U / sizeof(T);
        constexpr uint32_t pBlockElems = 32U / sizeof(P);
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t pRowStride = (width + pBlockElems - 1U) / pBlockElems * pBlockElems;
        const uint32_t cap = (sizeof(T) == 4) ? 4096U : 2048U;
        uint32_t rowsPerBatch = cap / rowStride;
        if (rowsPerBatch < 1U) rowsPerBatch = 1U;
        if (rowsPerBatch > 32U) rowsPerBatch = 32U;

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

        pipe.InitBuffer(batchInput, batchElems * sizeof(T));
        pipe.InitBuffer(batchOutput, batchElems * sizeof(T));
        pipe.InitBuffer(batchGamma, gScalar ? 32U : ((pBatchElems * sizeof(P) + 31U) / 32U * 32U));
        pipe.InitBuffer(batchBeta, bScalar ? 32U : ((pBatchElems * sizeof(P) + 31U) / 32U * 32U));
        pipe.InitBuffer(sumWorkBuf, packedWorkElems * sizeof(float));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(fp32InBuf, batchElems * sizeof(float));
            pipe.InitBuffer(fp32OutBuf, batchElems * sizeof(float));
            pipe.InitBuffer(batchStats, 2U * rowsPad * sizeof(T));
        }
        if constexpr (sizeof(P) == 2) {
            if (!gScalar) pipe.InitBuffer(fp32GammaBuf, batchElems * sizeof(float));
            if (!bScalar) pipe.InitBuffer(fp32BetaBuf, batchElems * sizeof(float));
        }

        auto input = batchInput.Get<T>();
        auto output = batchOutput.Get<T>();
        auto rawG = batchGamma.Get<P>();
        auto rawB = batchBeta.Get<P>();
        auto sumWork = sumWorkBuf.Get<float>();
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
            x32 = fp32InBuf.Get<float>();
            y32 = fp32OutBuf.Get<float>();
            auto s16 = batchStats.Get<T>();
            means16 = s16;
            invs16 = s16[rowsPad];
        }
        if constexpr (sizeof(P) == 4) {
            if (!gScalar) g32 = rawG.template ReinterpretCast<float>();
            if (!bScalar) b32 = rawB.template ReinterpretCast<float>();
        } else {
            if (!gScalar) g32 = fp32GammaBuf.Get<float>();
            if (!bScalar) b32 = fp32BetaBuf.Get<float>();
        }

        const bool pow2Width = (width & (width - 1U)) == 0U;
        const float invWidth = 1.0f / plan->widthAsFloat;
        Duplicate(ones, 1.0f, rowsPerBatch);
        if (!pow2Width && !plan->bf16) Duplicate(widthVec, plan->widthAsFloat, rowsPerBatch);

        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar) {
            Load1D(rawG, gGm, 1);
            Sync<HardEvent::MTE2_S>();
            g0 = Number<P>::Read(rawG.GetValue(0));
        }
        if (bScalar) {
            Load1D(rawB, bGm, 1);
            Sync<HardEvent::MTE2_S>();
            b0 = Number<P>::Read(rawB.GetValue(0));
        }

        for (uint64_t row = rowStart; row < rowEnd; row += rowsPerBatch) {
            const uint32_t rows = (rowEnd - row < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - row) : rowsPerBatch;
            const uint32_t rPad = (rows + 7U) / 8U * 8U;
            const uint64_t base = row * width;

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
            if (plan->bf16) Sync<HardEvent::MTE2_S>();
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
                if (!gScalar || !bScalar) PipeBarrier<PIPE_V>();
            }

            if (plan->bf16) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t rBase = r * rowStride;
                    float sum = 0.0f;
                    for (uint32_t c = 0; c < width; ++c) sum = Round(sum + Number<T>::Read(input.GetValue(rBase + c)));
                    const float avg = Round(sum / plan->widthAsFloat);
                    if (wantMean) means16.SetValue(r, Number<T>::Write(avg));
                    float vsum = 0.0f;
                    for (uint32_t c = 0; c < width; ++c) {
                        const float d = Round(Number<T>::Read(input.GetValue(rBase + c)) - avg);
                        x32.SetValue(rBase + c, d);
                        vsum = Round(vsum + Round(d * d));
                    }
                    rstd32.SetValue(r, Round(vsum / plan->widthAsFloat) + plan->epsilon);
                }
                Sync<HardEvent::S_V>();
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
                VecRowSum(mean32, x32, sumWork, rows, width, rowStride, 0U);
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
                VecRowSum(rstd32, y32, sumWork, rows, width, rowStride, 0U);
                PipeBarrier<PIPE_V>();
                Muls(rstd32, rstd32, invWidth, rows);
                if constexpr (sizeof(T) == 2) {
                    PipeBarrier<PIPE_V>();
                    Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rPad);
                    PipeBarrier<PIPE_V>();
                    Cast(rstd32, invs16.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rPad);
                }
                PipeBarrier<PIPE_V>();
                Adds(rstd32, rstd32, plan->epsilon, rows);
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

            PipeBarrier<PIPE_V>();
            Brcb(brc, rstd32, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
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
            PipeBarrier<PIPE_V>();
            if (gScalar) Muls(y32, y32, g0, rows * rowStride);
            else Mul(y32, y32, g32, rows * rowStride);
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
            Sync<HardEvent::MTE3_V>();
            Sync<HardEvent::MTE3_MTE2>();
        }
    }

public:
    __aicore__ inline void RunFast(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, GM_ADDR wsAddr, const LayerNormV3TilingData* p) {
        plan = p;
        const uint32_t id = GetBlockIdx();
        workers = p->cores;
        if (id >= workers) return;
        wantMean = (meanAddr != nullptr);
        wantRstd = (rstdAddr != nullptr);
        useWs = (p->useWorkspace == 1U) && (wsAddr != nullptr);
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
        Batches<T>(id, gamma, beta);
    }

    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR gp, GM_ADDR bp, GM_ADDR yp,
                               GM_ADDR mp, GM_ADDR rp, GM_ADDR wp, const LayerNormV3TilingData* p) {
        plan = p;
        workers = p->cores;
        useWs = p->useWorkspace != 0 && workers > 1 && wp != nullptr;
        const uint64_t alignMask = useWs ? reinterpret_cast<uint64_t>(yp)
                                         : (reinterpret_cast<uint64_t>(yp) |
                                            reinterpret_cast<uint64_t>(mp) |
                                            reinterpret_cast<uint64_t>(rp));
        if (alignMask & 511U) {
            workers = 1;
            useWs = false;
        }
        uint32_t id = GetBlockIdx();
        if (id >= workers || !p->rows) return;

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
            SplitReductionD<T>(id, gamma, beta, wp);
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
        if (simpleParams && p->width > 2048 && !p->wideRow) {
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
