#ifndef PRELUGRADUPDATE_H
#define PRELUGRADUPDATE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "p_relu_grad_update_tiling_data.h"
#include "p_relu_grad_update_tiling_key.h"

namespace NsPReluGradUpdate {
using namespace AscendC;

template <typename T, bool IsBF16 = false>
class PReluGradUpdate {
    static constexpr uint32_t Lanes = 64;
    using Buffer = TBuf<TPosition::VECCALC>;

    __aicore__ inline uint32_t Limit(uint32_t n, int64_t remaining) {
        return remaining < static_cast<int64_t>(n) ? static_cast<uint32_t>(remaining) : n;
    }
    __aicore__ inline uint32_t RoundLanes(uint32_t n) {
        return (n + Lanes - 1) / Lanes * Lanes;
    }
    template<HardEvent E>
    __aicore__ inline void Sync() {
        auto id = pipe_.FetchEventID(E);
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }
    __aicore__ inline void Read(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t n) {
        constexpr uint32_t elemsPerBlock = 32 / sizeof(T);
        const uint8_t padElems = (n % elemsPerBlock != 0)
            ? static_cast<uint8_t>(elemsPerBlock - (n % elemsPerBlock)) : 0;
        DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{padElems != 0, 0, padElems, static_cast<T>(0)};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void Write(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t n) {
        DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline void Widen(const LocalTensor<float>& dst, const LocalTensor<T>& raw, uint32_t n) {
        if constexpr (IsBF16)
            Cast(dst, raw.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, n);
        else if constexpr (sizeof(T) == 2)
            Cast(dst, raw, RoundMode::CAST_NONE, n);
    }
    __aicore__ inline void Narrow(const LocalTensor<T>& raw, const LocalTensor<float>& src, uint32_t n) {
        if constexpr (IsBF16)
            Cast(raw.template ReinterpretCast<bfloat16_t>(), src, RoundMode::CAST_RINT, n);
        else if constexpr (sizeof(T) == 2)
            Cast(raw, src, RoundMode::CAST_RINT, n);
    }
    __aicore__ inline float ScalarWeight(int64_t channel) {
        const T v = weightGM_.GetValue(channel);
        if constexpr (IsBF16) {
            uint16_t raw = static_cast<uint16_t>(v);
            return __builtin_bit_cast(float, static_cast<uint32_t>(raw) << 16);
        } else {
            return static_cast<float>(v);
        }
    }

    // Build byte-offset gather table for a tile starting at channel phase.
    // Fast vector doubling is used whenever alignment and spatial_ allow it.
    __aicore__ inline void MakeIndices(int64_t phase, uint32_t n, bool cyclic) {
        if (phase == mapPhase_ && n <= mapSize_) return;
        const int64_t startChan = phase / spatial_;
        const int64_t within = phase % spatial_;
        auto indexU32 = indices_.Get<uint32_t>();
        auto indexI32 = indices_.Get<int32_t>();
        if (!cyclic && within == 0 && (spatial_ % 8 == 0)) {
            const uint32_t sp = static_cast<uint32_t>(spatial_);
            Duplicate(indexI32, 0, static_cast<int32_t>(sp));
            PipeBarrier<PIPE_V>();
            const uint32_t groups = (n + sp - 1) / sp;
            for (uint32_t k = 1; k < groups; k *= 2) {
                const uint32_t more = Limit(k, static_cast<int64_t>(groups - k));
                const uint32_t elems = Limit(more * sp, static_cast<int64_t>(n - k * sp));
                Adds(indexI32[k * sp], indexI32, static_cast<int32_t>(k * sizeof(float)), static_cast<int32_t>(elems));
                PipeBarrier<PIPE_V>();
            }
        } else {
            if (mapSize_ > 0) Sync<HardEvent::V_S>();
            int64_t channel = cyclic ? startChan : 0;
            int64_t run = spatial_ - within;
            for (uint32_t i = 0; i < n;) {
                const uint32_t end = i + Limit(n - i, run);
                const uint32_t byteOffset = static_cast<uint32_t>(channel) * sizeof(float);
                for (; i < end; ++i) indexU32.SetValue(i, byteOffset);
                ++channel;
                if (cyclic && channel == channels_) channel = 0;
                run = spatial_;
            }
            Sync<HardEvent::S_V>();
        }
        mapPhase_ = phase;
        mapSize_ = n;
    }

    // Generic multi-axis broadcast path for non-contiguous grads/features or generic weights.
    __aicore__ inline void Offsets(uint64_t pos, uint64_t& g, uint64_t& f, uint64_t& w) {
        g = f = w = 0;
        for (int d = static_cast<int>(td_->rank) - 1; d >= 0; --d) {
            uint64_t coord = pos % td_->dims[d];
            pos /= td_->dims[d];
            g += coord * td_->gradsStrides[d];
            f += coord * td_->featureStrides[d];
            w += coord * td_->weightStrides[d];
        }
    }

    __aicore__ inline void ReadRun(const LocalTensor<T>& dst, uint32_t dstOffset, GlobalTensor<T>& src,
                                   uint64_t offset, uint64_t stride, uint32_t n, uint64_t limit, bool aligned) {
        if (aligned && dstOffset == 0 && stride == 1 && offset < limit && n <= limit - offset) {
            Read(dst, src[offset], n);
            Sync<HardEvent::MTE2_S>();
        } else if (stride == 0 || offset >= limit) {
            T v = offset < limit ? src.GetValue(offset) : static_cast<T>(0);
            if (aligned && dstOffset == 0) {
                Duplicate(dst, v, n);
                Sync<HardEvent::V_S>();
            } else {
                for (uint32_t j = 0; j < n; ++j) dst.SetValue(dstOffset + j, v);
            }
        } else {
            for (uint32_t j = 0; j < n; ++j) {
                uint64_t at = offset + j * stride;
                dst.SetValue(dstOffset + j, at < limit ? src.GetValue(at) : static_cast<T>(0));
            }
        }
    }

    __aicore__ inline void LoadBroadcastTile(int64_t pos, uint32_t n,
                                             const LocalTensor<T>& g, const LocalTensor<T>& f, const LocalTensor<T>& w) {
        if (td_->sameInputs) {
            Read(g, gradGM_[pos], n);
            Read(f, featGM_[pos], n);
            Sync<HardEvent::MTE2_S>();
        }
        for (uint32_t used = 0; used < n;) {
            uint64_t gi, fi, wi;
            Offsets(static_cast<uint64_t>(pos + used), gi, fi, wi);
            const uint32_t run = Limit(n - used, static_cast<int64_t>(td_->vectorSpan - (pos + used) % td_->vectorSpan));
            const bool whole = used == 0 && run == n;
            const uint64_t axis = td_->vectorAxis;
            if (!td_->sameInputs) {
                ReadRun(g, used, gradGM_, gi, td_->gradsStrides[axis], run, UINT64_MAX, whole);
                ReadRun(f, used, featGM_, fi, td_->featureStrides[axis], run, UINT64_MAX, whole);
            }
            ReadRun(w, used, weightGM_, wi, td_->weightStrides[axis], run, td_->weightCount, whole);
            used += run;
        }
        Sync<HardEvent::S_V>();
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessGeneric(uint32_t cap) {
        const uint32_t bytes = cap * sizeof(float);
        pipe_.InitBuffer(gBuf_, bytes);
        pipe_.InitBuffer(fBuf_, bytes);
        pipe_.InitBuffer(tmp_, bytes);
        pipe_.InitBuffer(compact_, bytes);
        pipe_.InitBuffer(dxBuf_, bytes);
        pipe_.InitBuffer(upBuf_, bytes);
        pipe_.InitBuffer(zero_, bytes);
        pipe_.InitBuffer(mask_, ((cap / 8 + 31) / 32) * 32);
        if constexpr (sizeof(T) == 2) {
            pipe_.InitBuffer(rawG_, cap * sizeof(T));
            pipe_.InitBuffer(rawF_, cap * sizeof(T));
            pipe_.InitBuffer(rawW_, cap * sizeof(T));
        }
        Duplicate(zero_.Get<float>(), 0.0f, cap);
        Duplicate(fBuf_.Get<float>(), 0.0f, cap);
        Sync<HardEvent::V_MTE2>();
        Sync<HardEvent::V_S>();

        auto gRaw = sizeof(T) == 4 ? gBuf_.Get<T>() : rawG_.Get<T>();
        auto fRaw = sizeof(T) == 4 ? fBuf_.Get<T>() : rawF_.Get<T>();
        auto wRaw = sizeof(T) == 4 ? compact_.Get<T>() : rawW_.Get<T>();

        for (int64_t done = 0; done < size_;) {
            const int64_t pos = start_ + done;
            uint32_t n = Limit(cap, size_ - done);
            if (td_->vectorSpan >= 64) {
                n = Limit(n, static_cast<int64_t>(td_->vectorSpan - pos % td_->vectorSpan));
            }
            LoadBroadcastTile(pos, n, gRaw, fRaw, wRaw);
            Widen(gBuf_.Get<float>(), gRaw, n);
            Widen(fBuf_.Get<float>(), fRaw, n);
            Widen(compact_.Get<float>(), wRaw, n);
            PipeBarrier<PIPE_V>();

            auto g = gBuf_.Get<float>();
            auto f = fBuf_.Get<float>();
            auto mask = mask_.Get<uint8_t>();
            auto tmp = tmp_.Get<float>();
            CompareScalar(mask, f, 0.0f, CMPMODE::GT, RoundLanes(n));
            Mul(tmp, f, g, n);
            PipeBarrier<PIPE_V>();
            Select(upBuf_.Get<float>(), mask, zero_.Get<float>(), tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp, g, compact_.Get<float>(), n);
            PipeBarrier<PIPE_V>();
            Select(dxBuf_.Get<float>(), mask, g, tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
            Narrow(gRaw, dxBuf_.Get<float>(), n);
            Narrow(fRaw, upBuf_.Get<float>(), n);
            Sync<HardEvent::V_MTE3>();
            Write(dxGM_[pos], sizeof(T) == 4 ? dxBuf_.Get<T>() : gRaw, n);
            Write(updateGM_[pos], sizeof(T) == 4 ? upBuf_.Get<T>() : fRaw, n);
            done += n;
            if (done < size_) {
                Sync<HardEvent::MTE3_MTE2>();
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_S>();
            }
        }
    }

    __aicore__ inline void ComputeFastTile(
        const LocalTensor<T>& gIn, const LocalTensor<T>& fIn, const LocalTensor<T>& wIn,
        bool hasWIn, bool useWeightVec, const LocalTensor<float>& weightVec,
        float alpha, uint32_t n, int64_t phase, bool cyclic, bool indexed, bool needWLoad)
    {
        auto mask = mask_.Get<uint8_t>();
        auto tmp = tmp_.Get<float>();
        if constexpr (sizeof(T) == 4) {
            // Distinct non-aliased FP32 registers/queues: zero_ + tmp_ + in/out queues.
            auto dxOut = outQueDx_.template AllocTensor<T>();
            auto upOut = outQueUp_.template AllocTensor<T>();
            const uint32_t aligned8 = (n + 7) / 8 * 8;
            if (aligned8 < RoundLanes(n)) {
                Duplicate(fIn[aligned8], 0.0f, static_cast<int32_t>(RoundLanes(n) - aligned8));
                PipeBarrier<PIPE_V>();
            }
            CompareScalar(mask, fIn, 0.0f, CMPMODE::GT, RoundLanes(n));
            Mul(tmp, fIn, gIn, n);
            PipeBarrier<PIPE_V>();
            Select(upOut, mask, zero_.Get<float>(), tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            inQueF_.FreeTensor(fIn);
            outQueUp_.EnQue(upOut);

            if (scalarWeights_) {
                Muls(tmp, gIn, alpha, n);
            } else if (!indexed) {
                Mul(tmp, gIn, needWLoad ? wIn : weightVec, n);
                if (hasWIn) inQueW_.FreeTensor(wIn);
            } else {
                LocalTensor<float> wSrc = weightVec;
                if (needWLoad) {
                    wSrc = wIn;
                    if (!cyclic || phase != mapPhase_ || n > mapSize_) {
                        MakeIndices(phase, n, cyclic);
                    }
                    Gather(expanded_.Get<float>(), wSrc, indices_.Get<uint32_t>(), 0U, n);
                    inQueW_.FreeTensor(wIn);
                    PipeBarrier<PIPE_V>();
                    wSrc = expanded_.Get<float>();
                }
                Mul(tmp, gIn, wSrc, n);
            }
            PipeBarrier<PIPE_V>();
            Select(dxOut, mask, gIn, tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            inQueG_.FreeTensor(gIn);
            outQueDx_.EnQue(dxOut);
        } else {
            auto g = gBuf_.Get<float>();
            auto f = fBuf_.Get<float>();
            Widen(g, gIn, n);
            Widen(f, fIn, n);
            inQueG_.FreeTensor(gIn);
            inQueF_.FreeTensor(fIn);
            if (hasWIn) {
                uint32_t wElems = needWLoad ? static_cast<uint32_t>((phase % spatial_ + n - 1) / spatial_ + 1) : 0;
                if (wElems) Widen(compact_.Get<float>(), wIn, wElems);
                inQueW_.FreeTensor(wIn);
            }
            PipeBarrier<PIPE_V>();

            auto up32 = upBuf_.Get<float>();
            CompareScalar(mask, f, 0.0f, CMPMODE::GT, RoundLanes(n));
            Mul(tmp, f, g, n);
            PipeBarrier<PIPE_V>();
            Select(up32, mask, zero_.Get<float>(), tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            auto upOut = outQueUp_.template AllocTensor<T>();
            PipeBarrier<PIPE_V>();
            Narrow(upOut, up32, n);
            outQueUp_.EnQue(upOut);

            if (scalarWeights_) {
                Muls(tmp, g, alpha, n);
            } else if (!indexed) {
                Mul(tmp, g, compact_.Get<float>(), n);
            } else if (needWLoad) {
                if (phase % spatial_ != 0 && phase != mapPhase_) {
                    MakeIndices(phase, n, false);
                } else if (phase % spatial_ == 0 && (phase != mapPhase_ || n > mapSize_)) {
                    MakeIndices(phase, n, false);
                }
                Gather(expanded_.Get<float>(), compact_.Get<float>(), indices_.Get<uint32_t>(), 0U, n);
                PipeBarrier<PIPE_V>();
                Mul(tmp, g, expanded_.Get<float>(), n);
            } else {
                Mul(tmp, g, useWeightVec ? weightVec : expanded_.Get<float>(), n);
            }
            auto dx32 = upBuf_.Get<float>();
            PipeBarrier<PIPE_V>();
            Select(dx32, mask, g, tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            auto dxOut = outQueDx_.template AllocTensor<T>();
            PipeBarrier<PIPE_V>();
            Narrow(dxOut, dx32, n);
            outQueDx_.EnQue(dxOut);
        }
    }

    __aicore__ inline void ProcessFast() {
        const uint32_t cap = RoundLanes(Limit(static_cast<uint32_t>(td_->ubFactor), size_));
        const int64_t cycle = channels_ * spatial_;
        scalarWeights_ = shared_ || (spatial_ >= static_cast<int64_t>(cap));
        const bool cyclic = !scalarWeights_ && cycle <= static_cast<int64_t>(cap);
        const bool indexed = !scalarWeights_ && (cyclic || spatial_ != 1);
        const uint32_t depth = size_ > static_cast<int64_t>(cap) ? 2 : 1;
        const uint32_t bytes = cap * sizeof(float);

        pipe_.InitBuffer(inQueG_, depth, cap * sizeof(T));
        pipe_.InitBuffer(inQueF_, depth, cap * sizeof(T));
        pipe_.InitBuffer(outQueDx_, depth, cap * sizeof(T));
        pipe_.InitBuffer(outQueUp_, depth, cap * sizeof(T));
        const bool needWQue = !scalarWeights_ && !cyclic;
        uint32_t wCap = 0;
        if (needWQue) {
            const uint32_t maxW = indexed ? static_cast<uint32_t>(cap / spatial_ + 2) : cap;
            wCap = RoundLanes(maxW);
            pipe_.InitBuffer(inQueW_, depth, wCap * sizeof(T));
        }

        pipe_.InitBuffer(zero_, bytes);
        pipe_.InitBuffer(tmp_, bytes);
        pipe_.InitBuffer(mask_, ((cap / 8 + 31) / 32) * 32);
        if constexpr (sizeof(T) == 2) {
            pipe_.InitBuffer(gBuf_, bytes);
            pipe_.InitBuffer(fBuf_, bytes);
            pipe_.InitBuffer(upBuf_, bytes);
        }

        const bool preloadScalarWeights = scalarWeights_ && !shared_ && channels_ <= static_cast<int64_t>(cap);
        if (preloadScalarWeights || !scalarWeights_) {
            const uint32_t compactElems = preloadScalarWeights ? RoundLanes(static_cast<uint32_t>(channels_)) : cap;
            pipe_.InitBuffer(compact_, compactElems * sizeof(float));
            if (indexed) {
                pipe_.InitBuffer(expanded_, bytes);
                pipe_.InitBuffer(indices_, bytes);
            }
            if constexpr (sizeof(T) == 2) {
                if (cyclic || preloadScalarWeights) {
                    pipe_.InitBuffer(rawW_, compactElems * sizeof(T));
                }
            }
        }

        Duplicate(zero_.Get<float>(), 0.0f, cap);
        if constexpr (sizeof(T) == 2) {
            Duplicate(fBuf_.Get<float>(), 0.0f, cap);
        }
        PipeBarrier<PIPE_V>();

        // Preload cyclic channel weights once (and pre-expand for the whole core when cyclic).
        uint32_t step = cap;
        if (cyclic && size_ > cap) step = static_cast<uint32_t>((cap / cycle) * cycle);
        if (!cyclic && indexed && size_ > cap) step = static_cast<uint32_t>((cap / spatial_) * spatial_);
        if (step == 0) step = cap;

        if (preloadScalarWeights) {
            const uint32_t chCount = static_cast<uint32_t>(channels_);
            auto wLocal = sizeof(T) == 4 ? compact_.Get<T>() : rawW_.Get<T>();
            Read(wLocal, weightGM_[0], chCount);
            Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                Widen(compact_.Get<float>(), wLocal, chCount);
                PipeBarrier<PIPE_V>();
            }
            Sync<HardEvent::V_S>();
        }

        if (cyclic) {
            const uint32_t chCount = static_cast<uint32_t>(channels_);
            auto wLocal = sizeof(T) == 4 ? compact_.Get<T>() : rawW_.Get<T>();
            Read(wLocal, weightGM_[0], chCount);
            Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                Widen(compact_.Get<float>(), wLocal, chCount);
                PipeBarrier<PIPE_V>();
            }
            const uint32_t initElems = Limit(step, size_);
            MakeIndices(start_ % cycle, initElems, true);
            Gather(expanded_.Get<float>(), compact_.Get<float>(), indices_.Get<uint32_t>(), 0U, initElems);
            PipeBarrier<PIPE_V>();
            // If start_ % cycle == 0 (multi-core), phase=0 may match a later core's start,
            // or if a remainder tile has length > initElems we still don't recompute unless needed.
        }

        const float sharedWeight = shared_ ? ScalarWeight(0) : 0.0f;
        int64_t lastChannel = -1;
        float alpha = 0.0f;

        for (int64_t done = 0; done < size_;) {
            const int64_t pos = start_ + done;
            const int64_t phase = shared_ ? 0 : pos % cycle;
            const int64_t within = shared_ ? 0 : phase % spatial_;
            const int64_t channel = shared_ ? 0 : phase / spatial_;

            uint32_t n = Limit(step, size_ - done);
            if (scalarWeights_ && !shared_) {
                n = Limit(n, spatial_ - within);
            } else if (!scalarWeights_ && !cyclic) {
                n = Limit(n, cycle - phase);
                // Align the very first unaligned tile onto within == 0 so all steady-state
                // tiles vectorize MakeIndices with zero scalar PIPE_S overhead.
                if (indexed && done == 0 && within != 0 && (size_ - done) > static_cast<int64_t>(step)) {
                    n = Limit(n, spatial_ - within);
                }
            }

            if (scalarWeights_) {
                if (shared_) {
                    alpha = sharedWeight;
                } else if (channel != lastChannel) {
                    alpha = preloadScalarWeights ? compact_.Get<float>().GetValue(static_cast<uint32_t>(channel))
                                                 : ScalarWeight(channel);
                    lastChannel = channel;
                }
            }

            auto gIn = inQueG_.template AllocTensor<T>();
            auto fIn = inQueF_.template AllocTensor<T>();
            Read(gIn, gradGM_[pos], n);
            Read(fIn, featGM_[pos], n);
            inQueG_.EnQue(gIn);
            inQueF_.EnQue(fIn);

            bool hasWIn = false;
            if (needWQue) {
                const uint32_t weightsRead = indexed
                    ? static_cast<uint32_t>((within + n - 1) / spatial_ + 1)
                    : n;
                auto wIn = inQueW_.template AllocTensor<T>();
                Read(wIn, weightGM_[channel], weightsRead);
                inQueW_.EnQue(wIn);
                hasWIn = true;
            }

            auto gReady = inQueG_.template DeQue<T>();
            auto fReady = inQueF_.template DeQue<T>();
            LocalTensor<T> wReady;
            if (hasWIn) wReady = inQueW_.template DeQue<T>();

            auto weightVec = cyclic ? expanded_.Get<float>() : compact_.Get<float>();
            if constexpr (sizeof(T) == 4) {
                if (indexed && !cyclic && hasWIn) {
                    if (within != mapPhase_ || n > mapSize_) {
                        MakeIndices(within, n, false);
                    }
                    Gather(expanded_.Get<float>(), wReady, indices_.Get<uint32_t>(), 0U, n);
                    inQueW_.FreeTensor(wReady);
                    PipeBarrier<PIPE_V>();
                    hasWIn = false;
                    weightVec = expanded_.Get<float>();
                }
            }

            ComputeFastTile(gReady, fReady, wReady, hasWIn, cyclic, weightVec, alpha, n,
                            indexed && !cyclic ? within : phase, cyclic, indexed, hasWIn);

            auto dxOut = outQueDx_.template DeQue<T>();
            auto upOut = outQueUp_.template DeQue<T>();
            Write(dxGM_[pos], dxOut, n);
            Write(updateGM_[pos], upOut, n);
            outQueDx_.FreeTensor(dxOut);
            outQueUp_.FreeTensor(upOut);

            done += n;
        }
        if (preloadScalarWeights) {
            Sync<HardEvent::S_MTE2>();
        }
    }

public:
    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
                                GM_ADDR dx, GM_ADDR update, const PReluGradUpdateTilingData* td) {
        gradGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
        featGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
        weightGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
        dxGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
        updateGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));
        start_ = static_cast<int64_t>(GetBlockIdx()) * static_cast<int64_t>(td->blockFactor);
        int64_t remaining = static_cast<int64_t>(td->totalNum) - start_;
        size_ = remaining < static_cast<int64_t>(td->blockFactor) ? remaining : static_cast<int64_t>(td->blockFactor);
        channels_ = static_cast<int64_t>(td->channels);
        spatial_ = static_cast<int64_t>(td->channelSpan);
        td_ = td;
        generic_ = !td->sameInputs || td->scalarWeight == 0;
        shared_ = td->scalarWeight == 1;
        scalarWeights_ = shared_;
    }

    __aicore__ inline void Process() {
        if (size_ <= 0 || spatial_ <= 0 || channels_ <= 0) return;
        const uint32_t cap = RoundLanes(Limit(static_cast<uint32_t>(td_->ubFactor), size_));
        if (generic_) {
            ProcessGeneric(cap);
        } else {
            ProcessFast();
        }
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> inQueG_, inQueF_, inQueW_;
    TQue<QuePosition::VECOUT, 2> outQueDx_, outQueUp_;
    Buffer gBuf_, fBuf_, tmp_, dxBuf_, upBuf_, zero_, mask_;
    Buffer compact_, expanded_, indices_, rawG_, rawF_, rawW_;
    GlobalTensor<T> gradGM_, featGM_, weightGM_, dxGM_, updateGM_;
    int64_t start_ = 0, size_ = 0, channels_ = 0, spatial_ = 0, mapPhase_ = -1;
    uint32_t mapSize_ = 0;
    bool shared_ = false, scalarWeights_ = false, generic_ = false;
    const PReluGradUpdateTilingData* td_ = nullptr;
};
} // namespace NsPReluGradUpdate
#endif
