#ifndef PRELUGRADUPDATE_H
#define PRELUGRADUPDATE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "p_relu_grad_update_tiling_data.h"
#include "p_relu_grad_update_tiling_key.h"

namespace NsPReluGradUpdate {
using namespace AscendC;

template <typename T, bool IsBF16 = false> class PReluGradUpdate {
    static constexpr uint32_t Lanes = 64;
    using Buffer = TBuf<TPosition::VECCALC>;

    __aicore__ inline uint32_t Limit(uint32_t n, int64_t remaining) {
        return remaining < n ? static_cast<uint32_t>(remaining) : n;
    }
    __aicore__ inline uint32_t RoundLanes(uint32_t n) {
        return (n + Lanes - 1) / Lanes * Lanes;
    }
    template<HardEvent E> __aicore__ inline void Sync() {
        auto id = pipe_.FetchEventID(E);
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }
    __aicore__ inline void Read(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t n) {
        DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void Write(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t n) {
        DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    // Float DMA goes directly into the calculation buffer. Narrow inputs
    // stage in their native format and are widened before multiplication.
    __aicore__ inline LocalTensor<T> Staging(Buffer& raw, Buffer& fp) {
        if constexpr (sizeof(T) == 4) return fp.Get<T>();
        else return raw.Get<T>();
    }
    __aicore__ inline void Widen(Buffer& dst, Buffer& raw, uint32_t n) {
        if constexpr (IsBF16)
            Cast(dst.Get<float>(), raw.Get<bfloat16_t>(), RoundMode::CAST_NONE, n);
        else if constexpr (sizeof(T) == 2)
            Cast(dst.Get<float>(), raw.Get<T>(), RoundMode::CAST_NONE, n);
    }
    __aicore__ inline void Narrow(Buffer& raw, Buffer& src, uint32_t n) {
        if constexpr (IsBF16)
            Cast(raw.Get<bfloat16_t>(), src.Get<float>(), RoundMode::CAST_RINT, n);
        else if constexpr (sizeof(T) == 2)
            Cast(raw.Get<T>(), src.Get<float>(), RoundMode::CAST_RINT, n);
    }
    __aicore__ inline float ScalarWeight(int64_t channel) {
        const T v = weightGM_.GetValue(channel);
        if constexpr (IsBF16)
            return __builtin_bit_cast(float, static_cast<uint32_t>(v) << 16);
        else return static_cast<float>(v);
    }

    __aicore__ inline void Allocate(uint32_t cap, bool indexed) {
        const uint32_t bytes = cap * sizeof(float);
        pipe_.InitBuffer(g_, bytes);
        pipe_.InitBuffer(f_, bytes);
        pipe_.InitBuffer(weighted_, bytes);
        pipe_.InitBuffer(product_, bytes);
        pipe_.InitBuffer(dx_, bytes);
        pipe_.InitBuffer(update_, bytes);
        pipe_.InitBuffer(zero_, bytes);
        pipe_.InitBuffer(mask_, ((cap / 8 + 31) / 32) * 32);
        if (!scalarWeights_) {
            pipe_.InitBuffer(compact_, bytes);
            if (indexed) {
                pipe_.InitBuffer(expanded_, bytes);
                pipe_.InitBuffer(indices_, bytes);
            }
        }
        if constexpr (sizeof(T) == 2) {
            pipe_.InitBuffer(rawG_, cap * sizeof(T));
            pipe_.InitBuffer(rawF_, cap * sizeof(T));
            if (!scalarWeights_) pipe_.InitBuffer(rawW_, cap * sizeof(T));
        }
        Duplicate(zero_.Get<float>(), 0.0f, cap);
        // CompareScalar reads complete 256-byte vectors, including the tail.
        Duplicate(f_.Get<float>(), 0.0f, cap);
        Sync<HardEvent::V_MTE2>();
        if (generic_) Sync<HardEvent::V_S>();
    }

    // A small channel cycle is loaded once per core. For larger cycles,
    // load only the channel slice touched by this tile, within one batch.
    __aicore__ inline void MakeIndices(int64_t phase, uint32_t n, bool cyclic) {
        if (phase == mapPhase_ && n <= mapSize_) return;
        int64_t channel = phase / spatial_;
        int64_t run = spatial_ - phase % spatial_;
        auto index = indices_.Get<uint32_t>();
        for (uint32_t i = 0; i < n;) {
            const uint32_t end = i + Limit(n - i, run);
            const uint32_t byteOffset = static_cast<uint32_t>(channel) * sizeof(float);
            for (; i < end; ++i) index.SetValue(i, byteOffset);
            ++channel;
            if (cyclic && channel == channels_) channel = 0;
            run = spatial_;
        }
        Sync<HardEvent::S_V>();
        mapPhase_ = phase;
        mapSize_ = n;
    }

    // The last non-singleton axis has unit or zero input stride. Decode the
    // outer coordinates once per run, including runs split across core tiles.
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

    __aicore__ inline void ReadRun(LocalTensor<T> dst, GlobalTensor<T>& src,
        uint64_t offset, uint64_t stride, uint32_t n, uint64_t limit, bool aligned) {
        if (aligned && stride == 1 && offset < limit && n <= limit - offset) {
            Read(dst, src[offset], n);
        } else if (stride == 0 || offset >= limit) {
            T v = offset < limit ? src.GetValue(offset) : static_cast<T>(0);
            if (aligned) Duplicate(dst, v, n);
            else for (uint32_t j = 0; j < n; ++j) dst.SetValue(j, v);
        } else {
            for (uint32_t j = 0; j < n; ++j) {
                uint64_t at = offset + j * stride;
                dst.SetValue(j, at < limit ? src.GetValue(at) : static_cast<T>(0));
            }
        }
    }

    __aicore__ inline void LoadBroadcastTile(int64_t pos, uint32_t n) {
        auto g = Staging(rawG_, g_);
        auto f = Staging(rawF_, f_);
        auto w = Staging(rawW_, compact_);
        if (td_->sameInputs) {
            Read(g, gradGM_[pos], n);
            Read(f, featGM_[pos], n);
        }
        for (uint32_t used = 0; used < n;) {
            uint64_t gi, fi, wi;
            Offsets(pos + used, gi, fi, wi);
            const uint32_t run = Limit(n - used, td_->vectorSpan - (pos + used) % td_->vectorSpan);
            // DMA padding can touch a whole UB block. Only use it for a
            // complete tile here; adjacent short runs use exact scalar writes.
            const bool whole = used == 0 && run == n;
            const uint64_t axis = td_->vectorAxis;
            if (!td_->sameInputs) {
                ReadRun(g[used], gradGM_, gi, td_->gradsStrides[axis], run, UINT64_MAX, whole);
                ReadRun(f[used], featGM_, fi, td_->featureStrides[axis], run, UINT64_MAX, whole);
            }
            ReadRun(w[used], weightGM_, wi, td_->weightStrides[axis], run, td_->weightCount, whole);
            used += run;
        }
        Sync<HardEvent::S_V>();
        PipeBarrier<PIPE_V>();
    }

public:
    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
        GM_ADDR dx, GM_ADDR update, const PReluGradUpdateTilingData* td) {
        gradGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
        featGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
        weightGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
        dxGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
        updateGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));
        start_ = static_cast<int64_t>(GetBlockIdx()) * td->blockFactor;
        int64_t remaining = static_cast<int64_t>(td->totalNum) - start_;
        size_ = remaining < static_cast<int64_t>(td->blockFactor) ? remaining : static_cast<int64_t>(td->blockFactor);
        channels_ = td->channels;
        spatial_ = td->channelSpan;
        td_ = td;
        generic_ = !td->sameInputs || td->scalarWeight == 0;
        shared_ = td->scalarWeight == 1;
        scalarWeights_ = !generic_ && (shared_ || spatial_ >= 64);
    }

    __aicore__ inline void Process() {
        if (size_ <= 0 || spatial_ <= 0 || channels_ <= 0) return;
        const uint32_t cap = RoundLanes(Limit(static_cast<uint32_t>(td_->ubFactor), size_));
        const int64_t cycle = channels_ * spatial_;
        const bool cyclic = !generic_ && !scalarWeights_ && cycle <= cap;
        const bool indexed = !generic_ && !scalarWeights_ && (cyclic || spatial_ != 1);
        Allocate(cap, indexed);

        // Multiples of the broadcast period reuse the same lane-to-weight map.
        uint32_t step = cap;
        if (cyclic && size_ > cap) step = static_cast<uint32_t>((cap / cycle) * cycle);
        if (!cyclic && indexed && size_ > cap) step = static_cast<uint32_t>((cap / spatial_) * spatial_);
        if (step == 0) step = cap;
        int64_t lastChannel = -1;
        float alpha = 0.0f;
        if (cyclic) {
            Read(Staging(rawW_, compact_), weightGM_[0], static_cast<uint32_t>(channels_));
            Sync<HardEvent::MTE2_V>();
            Widen(compact_, rawW_, static_cast<uint32_t>(channels_));
            PipeBarrier<PIPE_V>();
        }

        for (int64_t done = 0; done < size_;) {
            const int64_t pos = start_ + done;
            const int64_t phase = (generic_ || shared_) ? 0 : pos % cycle;
            const int64_t within = shared_ ? 0 : phase % spatial_;
            const int64_t channel = shared_ ? 0 : phase / spatial_;
            uint32_t n = Limit(step, size_ - done);
            if (scalarWeights_ && !shared_) n = Limit(n, spatial_ - within);
            if (!generic_ && !scalarWeights_ && !cyclic) n = Limit(n, cycle - phase);
            if (generic_ && td_->vectorSpan >= 64)
                n = Limit(n, td_->vectorSpan - pos % td_->vectorSpan);

            uint32_t weightsRead = 0;
            if (generic_) {
                LoadBroadcastTile(pos, n);
                weightsRead = n;
            } else {
                Read(Staging(rawG_, g_), gradGM_[pos], n);
                Read(Staging(rawF_, f_), featGM_[pos], n);
                if (!scalarWeights_ && !cyclic) {
                    weightsRead = static_cast<uint32_t>((within + n - 1) / spatial_ + 1);
                    Read(Staging(rawW_, compact_), weightGM_[channel], weightsRead);
                }
            }
            Sync<HardEvent::MTE2_V>();
            Widen(g_, rawG_, n);
            Widen(f_, rawF_, n);
            if (weightsRead) Widen(compact_, rawW_, weightsRead);
            PipeBarrier<PIPE_V>();

            auto g = g_.Get<float>();
            auto f = f_.Get<float>();
            auto mask = mask_.Get<uint8_t>();
            CompareScalar(mask, f, 0.0f, CMPMODE::GT, RoundLanes(n));
            Mul(product_.Get<float>(), f, g, n);
            if (scalarWeights_) {
                if (channel != lastChannel) {
                    alpha = ScalarWeight(channel);
                    lastChannel = channel;
                }
                Muls(weighted_.Get<float>(), g, alpha, n);
            } else if (!indexed) {
                Mul(weighted_.Get<float>(), g, compact_.Get<float>(), n);
            } else {
                if (!cyclic || phase != mapPhase_ || n > mapSize_) {
                    MakeIndices(cyclic ? phase : within, n, cyclic);
                    Gather(expanded_.Get<float>(), compact_.Get<float>(), indices_.Get<uint32_t>(), 0U, n);
                    PipeBarrier<PIPE_V>();
                }
                Mul(weighted_.Get<float>(), g, expanded_.Get<float>(), n);
            }

            PipeBarrier<PIPE_V>();
            Select(dx_.Get<float>(), mask, g, weighted_.Get<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            Select(update_.Get<float>(), mask, zero_.Get<float>(), product_.Get<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
            Narrow(rawG_, dx_, n);
            Narrow(rawF_, update_, n);
            Sync<HardEvent::V_MTE3>();
            Write(dxGM_[pos], Staging(rawG_, dx_), n);
            Write(updateGM_[pos], Staging(rawF_, update_), n);
            done += n;
            if (done < size_) {
                // Complete both stores before reusing UB for the next tile.
                Sync<HardEvent::MTE3_MTE2>();
                Sync<HardEvent::MTE3_V>();
                if (indexed || generic_) Sync<HardEvent::MTE3_S>();
            }
        }
    }

private:
    TPipe pipe_;
    Buffer g_, f_, weighted_, product_, dx_, update_, zero_, mask_;
    Buffer compact_, expanded_, indices_, rawG_, rawF_, rawW_;
    GlobalTensor<T> gradGM_, featGM_, weightGM_, dxGM_, updateGM_;
    int64_t start_, size_, channels_, spatial_, mapPhase_ = -1;
    uint32_t mapSize_ = 0;
    bool shared_, scalarWeights_, generic_;
    const PReluGradUpdateTilingData* td_;
};
} // namespace NsPReluGradUpdate
#endif
