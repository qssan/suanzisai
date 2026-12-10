#pragma once
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multilabel_margin_loss_tiling_data.h"
#include "multilabel_margin_loss_tiling_key.h"

namespace NsMultilabelMarginLoss {
using namespace AscendC;
union FloatWord { float f; uint32_t u; };

// Exact nonnegative FP32 accumulator (used ONLY as fallback for non-finite or 16-bit rounding ties).
struct MarginSum {
    uint32_t words[12]{};
    bool inf = false, nan = false;
    __aicore__ inline void AddTerm(float value) {
        FloatWord v; v.f = value;
        const uint32_t e = (v.u >> 23) & 255, fraction = v.u & 0x7fffff;
        if (e == 255) { if (fraction) nan = true; else inf = true; return; }
        if (!v.u) return;
        const uint32_t shift = e ? e - 1 : 0;
        uint64_t bits = uint64_t(e ? fraction | 0x800000U : fraction) << (shift % 32);
        for (uint32_t i = shift / 32; bits; ++i) {
            const uint64_t sum = uint64_t(words[i]) + static_cast<uint32_t>(bits);
            words[i] = static_cast<uint32_t>(sum);
            bits = (bits >> 32) + (sum >> 32);
        }
    }
    __aicore__ inline void AddSum(const MarginSum& other) {
        nan |= other.nan;
        inf |= other.inf;
        uint64_t carry = 0;
        for (uint32_t i = 0; i < 12; ++i) {
            const uint64_t s = uint64_t(words[i]) + uint64_t(other.words[i]) + carry;
            words[i] = static_cast<uint32_t>(s);
            carry = s >> 32;
        }
    }
    __aicore__ inline uint32_t Rounded(uint64_t divisor, uint32_t fractionBits, int32_t bias) const {
        const uint32_t infinity = uint32_t(2 * bias + 1) << fractionBits;
        if (!divisor || nan) return infinity | (1U << (fractionBits - 1));
        if (inf) return infinity;
        int top = 11;
        while (top >= 0 && !words[top]) --top;
        if (top < 0) return 0;
        uint32_t q[12]{};
        uint64_t rem = 0;
        for (int w = top; w >= 0; --w) {
            if (divisor <= UINT32_MAX) {
                const uint64_t x = (rem << 32) | words[w];
                q[w] = static_cast<uint32_t>(x / divisor); rem = x % divisor;
            } else {
                for (int k = 31; k >= 0; --k) {
                    rem = 2 * rem + ((words[w] >> k) & 1);
                    if (rem >= divisor) { rem -= divisor; q[w] |= 1U << k; }
                }
            }
        }
        int hi = top * 32 + 31;
        while (hi >= 0 && ((q[hi / 32] >> (hi % 32)) & 1) == 0) --hi;
        int shift = hi - static_cast<int>(fractionBits);
        const int minimum = 149 + 1 - bias - static_cast<int>(fractionBits);
        if (shift < minimum) shift = minimum;
        uint32_t mant = 0;
        for (int k = hi; k >= shift; --k) mant = 2 * mant + ((q[k / 32] >> (k % 32)) & 1);
        bool above = false, tie = false;
        if (!shift) { above = 2 * rem > divisor; tie = 2 * rem == divisor; }
        else {
            const int k = shift - 1;
            if ((q[k / 32] >> (k % 32)) & 1) {
                bool sticky = rem != 0 || (q[k / 32] & ((1U << (k % 32)) - 1)) != 0;
                for (int w = 0; w < k / 32 && !sticky; ++w) sticky = q[w] != 0;
                above = sticky; tie = !sticky;
            }
        }
        if (above || (tie && (mant & 1))) ++mant;
        const int exponent = shift + static_cast<int>(fractionBits) - 149 + bias;
        if (exponent > 2 * bias) return infinity;
        return mant + (uint32_t(exponent - 1) << fractionBits);
    }
};

template<class T> struct InputValue {
    __aicore__ static inline float Read(T x) { return static_cast<float>(x); }
};
template<> struct InputValue<uint16_t> {
    __aicore__ static inline float Read(uint16_t x) { FloatWord v; v.u = uint32_t(x) << 16; return v.f; }
};

__aicore__ static inline uint64_t Gcd64(uint64_t a, uint64_t b) {
    while (b) { uint64_t t = a % b; a = b; b = t; }
    return a ? a : 1;
}

template<class T>
class MultilabelMarginLoss {
    static constexpr uint32_t kLabelChunk = 1024;
    TPipe pipe;
    TBuf<TPosition::VECCALC> countsBuf, labelsBuf, xBuf, x32Buf, othersBuf, maskBuf, workBuf, accBuf, sumWorkBuf, outBuf, brcBuf;
    GlobalTensor<T> x;
    GlobalTensor<int32_t> labels, counts, wsCounts;
    GlobalTensor<uint16_t> y16, wsY16;
    GlobalTensor<float> y32, wsY32;
    GlobalTensor<uint32_t> wsSlots;
    const MultilabelMarginLossTilingData* p;
    uint32_t tile;
    bool stageCounts;

    template<HardEvent e> __aicore__ inline void Wait() {
        auto id = pipe.FetchEventID(e); SetFlag<e>(id); WaitFlag<e>(id);
    }
    template<class U> __aicore__ inline void Read(LocalTensor<U> dst, GlobalTensor<U> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(U)), 0, 0, 0};
        const DataCopyPadExtParams<U> pad{false, 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(dst, src, copy, pad);
        Wait<HardEvent::MTE2_S>();
    }
    template<class U> __aicore__ inline void Write(GlobalTensor<U> dst, LocalTensor<U> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(U)), 0, 0, 0};
        Wait<HardEvent::S_MTE3>(); DataCopyPad(dst, src, copy); Wait<HardEvent::MTE3_S>();
    }
    __aicore__ inline uint32_t Size(uint32_t start) const {
        return p->classes - start < tile ? static_cast<uint32_t>(p->classes - start) : tile;
    }
    __aicore__ inline bool Finite(float xval) const {
        FloatWord v; v.f = xval; return (v.u & 0x7f800000U) != 0x7f800000U;
    }
    __aicore__ inline void CastXToFp32(LocalTensor<float> dst, LocalTensor<T> src, uint32_t count) {
        if constexpr (sizeof(T) == 2) {
            const uint32_t nPad = (count + 7U) / 8U * 8U;
            if (p->bf16) Cast(dst, src.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, nPad);
            else Cast(dst, src.template ReinterpretCast<half>(), RoundMode::CAST_NONE, nPad);
        }
    }

    // Hardware WholeReduceSum of 1D FP32 vector of length n <= 4096 into dst[0] (1-2 vector ops!).
    __aicore__ inline float VecSum1D(LocalTensor<float> src, LocalTensor<float> work, uint32_t n) {
        if (n == 0) return 0.0f;
        if (n <= 64U) {
            WholeReduceSum(work, src, static_cast<int32_t>(n), 1, 1, 1, 0);
        } else {
            const uint32_t full = n / 64U;  // 1..64 (since tile <= 4096)
            const uint32_t tail = n & 63U;
            WholeReduceSum(work[64], src, 64, static_cast<int32_t>(full), 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work, work[64], static_cast<int32_t>(full), 1, 1, 1, 0);
            if (tail) {
                PipeBarrier<PIPE_V>();
                WholeReduceSum(work[128], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
                PipeBarrier<PIPE_V>();
                Add(work, work, work[128], 1);
            }
        }
        Wait<HardEvent::V_S>();
        return work.GetValue(0);
    }

    __aicore__ inline void Histogram(uint64_t row, uint32_t start, uint32_t size, uint32_t& end) {
        auto cnt = countsBuf.Get<int32_t>();
        if (size >= 32) {
            Wait<HardEvent::S_V>();
            Duplicate(cnt, int32_t(0), size);
            Wait<HardEvent::V_S>();
        } else {
            for (uint32_t i = 0; i < size; ++i) cnt.SetValue(i, 0);
        }
        auto buf = labelsBuf.Get<int32_t>();
        for (uint32_t pos = 0; pos < end;) {
            uint32_t n = end - pos < kLabelChunk ? end - pos : kLabelChunk;
            Read(buf, labels[row * p->labels + pos], n);
            for (uint32_t i = 0; i < n; ++i) {
                const int32_t k = buf.GetValue(i);
                if (k < 0) { end = pos + i; return; }
                const uint32_t idx = static_cast<uint32_t>(k) - start;
                if (idx < size) cnt.SetValue(idx, cnt.GetValue(idx) + 1);
            }
            pos += n;
        }
    }

    __aicore__ inline void PairsScalar(MarginSum& sum, uint32_t n, float score, int32_t weight) {
        auto other = othersBuf.Get<float>();
        for (uint32_t j = 0; j < n; ++j) {
            const float d = other.GetValue(j) - score;
            if (!(d <= 0.0f)) sum.AddTerm(d * static_cast<float>(weight));
        }
    }

    // Exact fallback for a row (handles NaN/Inf/16-bit tie boundaries bit-accurately).
    __aicore__ inline void RowExact(uint64_t row, MarginSum& sum, bool emit) {
        const uint64_t base = row * p->classes;
        uint32_t end = static_cast<uint32_t>(p->labels);
        auto cnt = countsBuf.Get<int32_t>();
        auto vals = xBuf.Get<T>();
        auto other = othersBuf.Get<float>();
        auto& dstCounts = stageCounts ? wsCounts : counts;
        for (uint32_t start = 0; start < p->classes; start += tile) {
            const uint32_t size = Size(start);
            Histogram(row, start, size, end);
            if (!end) {
                if (emit) Write(dstCounts[base + start], cnt, size);
                continue;
            }
            if (emit) Write(dstCounts[base + start], cnt, size);
            Read(vals, x[base + start], size);
            uint32_t n = 0;
            for (uint32_t j = 0; j < size; ++j) {
                if (!cnt.GetValue(j)) other.SetValue(n++, InputValue<T>::Read(vals.GetValue(j)) + 1.0f);
            }
            if (!n) continue;
            for (uint32_t t = 0; t < p->classes; t += tile) {
                const uint32_t len = Size(t);
                if (p->classes > tile) {
                    Histogram(row, t, len, end);
                    Read(vals, x[base + t], len);
                }
                for (uint32_t l = 0; l < len; ++l) {
                    const int32_t w = cnt.GetValue(l);
                    if (w) PairsScalar(sum, n, InputValue<T>::Read(vals.GetValue(l)), w);
                }
            }
        }
    }

    // Ultra-fast vectorized Row using pulled-out non-target mask + WholeReduceSum!
    // Zero O(C) scalar compaction loop, zero MarginSum bignum math on finite inputs!
    __aicore__ inline bool RowFast(uint64_t row, float& outRowSum, bool emit,
                                   uint32_t subId = 0, uint32_t subWorkers = 1) {
        const uint64_t base = row * p->classes;
        const uint32_t size = static_cast<uint32_t>(p->classes);
        if (size > tile || size < 16U) {
            // Multi-tile or tiny width: use exact / scalar helper below.
            return false;
        }
        auto cnt = countsBuf.Get<int32_t>();
        auto vals = xBuf.Get<T>();
        auto lbuf = labelsBuf.Get<int32_t>();
        auto shifted = othersBuf.Get<float>();
        auto mask = maskBuf.Get<float>();
        auto work = workBuf.Get<float>();
        auto acc = accBuf.Get<float>();
        auto swork = sumWorkBuf.Get<float>();
        auto& dstCounts = stageCounts ? wsCounts : counts;

        // Overlap vector init (cnt=0, mask=1.0, acc=0.0) with MTE2 reads (x + first labels chunk)!
        const uint32_t firstLabels = static_cast<uint32_t>(p->labels) < kLabelChunk
                                         ? static_cast<uint32_t>(p->labels)
                                         : kLabelChunk;
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
        Wait<HardEvent::S_V>();
        Duplicate(cnt, int32_t(0), size);
        Duplicate(mask, 1.0f, size);
        Duplicate(acc, 0.0f, size);
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[base], rdX, padX);
        if (firstLabels > 0) {
            const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
            const DataCopyExtParams rdL{1, static_cast<uint32_t>(firstLabels * 4), 0, 0, 0};
            DataCopyPad(lbuf, labels[row * p->labels], rdL, padL);
        }
        Wait<HardEvent::V_S>();
        Wait<HardEvent::MTE2_S>();

        // Scan labels, build histogram cnt[] + mask[k]=0 + record unique target list (up to 64)!
        uint16_t uniqIdx[64];
        uint32_t numUnique = 0;
        uint32_t totalUnique = 0;
        bool listComplete = true;
        uint32_t end = static_cast<uint32_t>(p->labels);
        for (uint32_t pos = 0; pos < end;) {
            const uint32_t n = (pos == 0) ? firstLabels : ((end - pos < kLabelChunk) ? (end - pos) : kLabelChunk);
            if (pos > 0) Read(lbuf, labels[row * p->labels + pos], n);
            bool hitNeg = false;
            for (uint32_t i = 0; i < n; ++i) {
                const int32_t k = lbuf.GetValue(i);
                if (k < 0) { end = pos + i; hitNeg = true; break; }
                const uint32_t idx = static_cast<uint32_t>(k);
                if (idx < size) {
                    const int32_t prev = cnt.GetValue(idx);
                    if (prev == 0) {
                        mask.SetValue(idx, 0.0f);
                        ++totalUnique;
                        if (numUnique < 64U) uniqIdx[numUnique++] = static_cast<uint16_t>(idx);
                        else listComplete = false;
                    }
                    cnt.SetValue(idx, prev + 1);
                }
            }
            if (hitNeg) break;
            pos += n;
        }

        // Emit counts via MTE3 asynchronously (cnt is NEVER modified after this!).
        const bool doEmit = emit && (subId == 0);
        if (doEmit) {
            const DataCopyExtParams wrC{1, static_cast<uint32_t>(size * 4), 0, 0, 0};
            Wait<HardEvent::S_MTE3>();
            DataCopyPad(dstCounts[base], cnt, wrC);
        }

        if (totalUnique == 0 || totalUnique == size) {
            outRowSum = 0.0f;
            if (doEmit) Wait<HardEvent::MTE3_S>();
            return true;
        }

        // Convert x -> fp32 once (if 16-bit) so both dual and vector paths read native float!
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) {
            x32 = vals.template ReinterpretCast<float>();
        } else {
            x32 = x32Buf.Get<float>();
            Wait<HardEvent::S_V>();
            CastXToFp32(x32, vals, size);
            Wait<HardEvent::V_S>();
        }

        // Fast dual path when almost all classes are targets (<= 16 non-targets, e.g. 8x256_u255):
        // iterate over the few non-targets instead of hundreds of target vector passes!
        const uint32_t nonTargets = size - totalUnique;
        if (nonTargets <= 16U && totalUnique > 16U) {
            float nonT[16];
            uint32_t nt = 0;
            bool ok = true;
            for (uint32_t j = 0; j < size; ++j) {
                if (cnt.GetValue(j) == 0) {
                    const float sh = x32.GetValue(j) + 1.0f;
                    if (!Finite(sh)) { ok = false; break; }
                    nonT[nt++] = sh;
                }
            }
            float sVal = 0.0f;
            if (ok) {
                uint32_t targetIdx = 0;
                for (uint32_t l = 0; l < size; ++l) {
                    const int32_t w = cnt.GetValue(l);
                    if (!w) continue;
                    if (subWorkers == 1 || (targetIdx % subWorkers == subId)) {
                        const float score = x32.GetValue(l);
                        if (!Finite(score)) { ok = false; break; }
                        const float wf = static_cast<float>(w);
                        for (uint32_t k = 0; k < nt; ++k) {
                            const float d = nonT[k] - score;
                            if (d > 0.0f) sVal += d * wf;
                        }
                    }
                    ++targetIdx;
                }
            }
            if (doEmit) Wait<HardEvent::MTE3_S>();
            if (!ok || !Finite(sVal)) return false;
            outRowSum = sVal;
            return true;
        }

        // Compute shifted = x + 1.0f on vector and pre-cache scores when listComplete.
        bool anyNonFinite = false;
        float cachedScores[64];
        int32_t cachedWeights[64];
        if (listComplete) {
            for (uint32_t i = subId; i < numUnique; i += subWorkers) {
                const uint32_t l = uniqIdx[i];
                cachedWeights[i] = cnt.GetValue(l);
                const float sc = x32.GetValue(l);
                cachedScores[i] = sc;
                if (!Finite(sc)) { anyNonFinite = true; break; }
            }
            if (anyNonFinite) {
                if (doEmit) Wait<HardEvent::MTE3_S>();
                return false;
            }
        }
        Wait<HardEvent::S_V>();
        Adds(shifted, x32, 1.0f, size);
        PipeBarrier<PIPE_V>();

        if (listComplete) {
            for (uint32_t i = subId; i < numUnique; i += subWorkers) {
                const int32_t w = cachedWeights[i];
                const float score = cachedScores[i];
                Adds(work, shifted, -score, size);
                PipeBarrier<PIPE_V>();
                Maxs(work, work, 0.0f, size);
                PipeBarrier<PIPE_V>();
                if (w != 1) {
                    Muls(work, work, static_cast<float>(w), size);
                    PipeBarrier<PIPE_V>();
                }
                Add(acc, acc, work, size);
                PipeBarrier<PIPE_V>();
            }
        } else {
            uint32_t targetIdx = 0;
            for (uint32_t l = 0; l < size; ++l) {
                const int32_t w = cnt.GetValue(l);
                if (!w) continue;
                if (subWorkers == 1 || (targetIdx % subWorkers == subId)) {
                    const float score = x32.GetValue(l);
                    if (!Finite(score)) { anyNonFinite = true; break; }
                    Adds(work, shifted, -score, size);
                    PipeBarrier<PIPE_V>();
                    Maxs(work, work, 0.0f, size);
                    PipeBarrier<PIPE_V>();
                    if (w != 1) {
                        Muls(work, work, static_cast<float>(w), size);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(acc, acc, work, size);
                    PipeBarrier<PIPE_V>();
                }
                ++targetIdx;
            }
        }

        if (doEmit) Wait<HardEvent::MTE3_S>();
        if (anyNonFinite) return false;

        // Pull non-target mask multiplication OUTSIDE the target loop — ONLY 1 Mul per row!
        Mul(acc, acc, mask, size);
        PipeBarrier<PIPE_V>();
        const float sumVal = VecSum1D(acc, swork, size);
        if (!Finite(sumVal)) return false;
        outRowSum = sumVal;
        return true;
    }

    __aicore__ inline uint32_t Result(const MarginSum& s, uint64_t divisor) const {
        if (sizeof(T) == 4) return s.Rounded(divisor, 23, 127);
        return p->bf16 ? s.Rounded(divisor, 7, 127) : s.Rounded(divisor, 10, 15);
    }
    __aicore__ inline uint32_t Narrow(float val) const {
        FloatWord v; v.f = val;
        if (p->bf16) return (v.u + 0x7fffU + ((v.u >> 16) & 1)) >> 16;
        union HalfWord { half h; uint16_t u; }; HalfWord h; h.h = static_cast<half>(val); return h.u;
    }
    __aicore__ inline uint32_t FloatToOutBits(float val) const {
        if constexpr (sizeof(T) == 4) {
            FloatWord v; v.f = val; return v.u;
        } else {
            return Narrow(val);
        }
    }
    __aicore__ inline bool Near16Tie(float val) const {
        return sizeof(T) == 2 && Narrow(val * 0.99998f) != Narrow(val * 1.00002f);
    }
    __aicore__ inline void StoreBits(uint64_t i, uint32_t bits) {
        if constexpr (sizeof(T) == 4) {
            FloatWord v; v.u = bits; auto buf = outBuf.Get<float>(); buf.SetValue(0, v.f); Write(y32[i], buf, 1);
        } else {
            auto buf = outBuf.Get<uint16_t>(); buf.SetValue(0, static_cast<uint16_t>(bits)); Write(y16[i], buf, 1);
        }
    }

    __aicore__ inline void WriteFastSlot(uint32_t slotId, float sumVal, bool needExact) {
        auto buf = outBuf.Get<uint32_t>();
        FloatWord fw; fw.f = sumVal;
        buf.SetValue(0, fw.u);
        buf.SetValue(1, needExact ? 1U : 0U);
        Write(wsSlots[uint64_t(slotId) * kFastSlotWords], buf, kFastPayloadWords);
    }

    static constexpr uint32_t kFastSlotWords = 128U;
    static constexpr uint32_t kFastPayloadWords = 8U;

    __aicore__ inline void ReadFastSlots(LocalTensor<uint32_t> dst, uint32_t firstSlot, uint32_t count) {
        // Each worker owns a 512-byte slot in GM. DMA only its first 32-byte block into UB.
        constexpr uint32_t blockBytes = kFastPayloadWords * sizeof(uint32_t);
        constexpr uint32_t gapBytes = (kFastSlotWords - kFastPayloadWords) * sizeof(uint32_t);
        const DataCopyExtParams copy{static_cast<uint16_t>(count), blockBytes, gapBytes, 0, 0};
        const DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(dst, wsSlots[uint64_t(firstSlot) * kFastSlotWords], copy, pad);
        Wait<HardEvent::MTE2_S>();
    }

    __aicore__ inline void SumFastSlots(LocalTensor<uint32_t> src, uint32_t count,
                                       float& sum, bool& needExact) {
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t offset = i * kFastPayloadWords;
            FloatWord value;
            value.u = src.GetValue(offset);
            sum += value.f;
            needExact |= src.GetValue(offset + 1U) != 0U;
        }
    }

    __aicore__ inline void GatherFastSlots(uint32_t firstSlot, uint32_t count, float& sum, bool& needExact) {
        auto buf = workBuf.Get<uint32_t>();
        const uint32_t slotsPerRead = tile / kFastPayloadWords;
        sum = 0.0f;
        needExact = false;
        for (uint32_t off = 0; off < count; off += slotsPerRead) {
            const uint32_t chunk = count - off < slotsPerRead ? count - off : slotsPerRead;
            ReadFastSlots(buf, firstSlot + off, chunk);
            SumFastSlots(buf, chunk, sum, needExact);
        }
    }

    // Copy staged counts from 512B-aligned wsCounts to unaligned GM counts in disjoint 512B blocks.
    __aicore__ inline void CopyStagedCounts(uint32_t id, uint32_t workers, GM_ADDR cp) {
        const uint64_t totalBytes = p->rows * p->classes * 4ULL;
        const uint64_t bias = reinterpret_cast<uint64_t>(cp) & 511ULL;
        const uint64_t blocks = (totalBytes + bias + 511ULL) / 512ULL;
        const uint64_t baseB = blocks / workers;
        const uint64_t extraB = blocks % workers;
        const uint64_t firstB = id * baseB + (id < extraB ? id : extraB);
        const uint64_t bCount = baseB + (id < extraB ? 1 : 0);
        if (!bCount) return;
        const uint64_t beginByte = (id == 0) ? 0ULL : (firstB * 512ULL - bias);
        uint64_t endByte = (id + 1 < workers) ? ((firstB + bCount) * 512ULL - bias) : totalBytes;
        if (endByte > totalBytes) endByte = totalBytes;
        if (beginByte >= endByte) return;
        const uint64_t beginIdx = beginByte / 4ULL;
        const uint64_t endIdx = endByte / 4ULL;
        auto buf = countsBuf.Get<int32_t>();
        for (uint64_t pos = beginIdx; pos < endIdx; pos += tile) {
            const uint32_t n = (endIdx - pos < tile) ? static_cast<uint32_t>(endIdx - pos) : tile;
            const DataCopyExtParams rd{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
            const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(buf, wsCounts[pos], rd, pad);
            Wait<HardEvent::MTE2_MTE3>();
            const DataCopyExtParams wr{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
            DataCopyPad(counts[pos], buf, wr);
            Wait<HardEvent::MTE3_MTE2>();
        }
    }

    // Zero-stall multi-row batched vector processor for any contiguous chunk [r0, r0 + chunkRows).
    // Replaces per-row O(C) scalar compaction & S<->V stalls with Brcb+Sub+Maxs+Add and WholeReduceSum!
    __aicore__ inline void ProcessBatchChunk(uint64_t r0, uint32_t chunkRows, uint32_t classes, uint32_t labelCount,
                                             uint32_t cStride, bool directOutput, bool writeYWs, uint64_t wsYFlatOff,
                                             float& workerSum, bool& workerExact) {
        auto vals = xBuf.Get<T>();
        auto ids = labelsBuf.Get<int32_t>();
        auto cnt = countsBuf.Get<int32_t>();
        auto shiftedAll = othersBuf.Get<float>();
        auto maskAll = maskBuf.Get<float>();
        auto work = workBuf.Get<float>();
        auto accAll = accBuf.Get<float>();
        auto swork = sumWorkBuf.Get<float>();
        auto out32 = outBuf.Get<float>();
        auto out16 = outBuf.Get<uint16_t>();
        const uint32_t totalElems = chunkRows * classes;
        const uint32_t strideElems = chunkRows * cStride;
        const uint32_t cntAligned = (totalElems + 7U) / 8U * 8U;

        // Overlap vector init (cnt=0, maskAll=1.0, accAll=0.0) with MTE2 reads (x + labels)!
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        const DataCopyExtParams rdX{(classes == cStride || chunkRows == 1) ? uint16_t(1) : static_cast<uint16_t>(chunkRows),
                                    static_cast<uint32_t>(((classes == cStride || chunkRows == 1) ? totalElems : classes) * sizeof(T)),
                                    0, 0, 0};
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(chunkRows * labelCount * 4), 0, 0, 0};
        Duplicate(cnt, int32_t(0), cntAligned);
        Duplicate(maskAll, 1.0f, strideElems);
        Duplicate(accAll, 0.0f, strideElems);
        DataCopyPad(vals, x[r0 * classes], rdX, padX);
        DataCopyPad(ids, labels[r0 * labelCount], rdL, padL);
        Wait<HardEvent::MTE2_V>();

        LocalTensor<float> x32All;
        if constexpr (sizeof(T) == 4) {
            x32All = vals.template ReinterpretCast<float>();
        } else {
            x32All = x32Buf.Get<float>();
            CastXToFp32(x32All, vals, strideElems);
            PipeBarrier<PIPE_V>();
        }
        Adds(shiftedAll, x32All, 1.0f, strideElems);
        Wait<HardEvent::V_S>();
        Wait<HardEvent::MTE2_S>();

        // Scan labels once on PIPE_S using sumWorkBuf metadata sub-ranges (saves 22.8 KB scalar stack!).
        auto imeta = sumWorkBuf.Get<int32_t>();
        uint32_t uniqCursor = 0;

        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t sBase = row * cStride;
            const uint32_t lbase = row * labelCount;
            for (uint32_t j = classes; j < cStride; ++j) maskAll.SetValue(sBase + j, 0.0f);
            imeta.SetValue(8320U + row, static_cast<int32_t>(uniqCursor));
            uint32_t numT = 0;
            bool nonFin = false;
            for (uint32_t j = 0; j < labelCount; ++j) {
                const int32_t label = ids.GetValue(lbase + j);
                if (label < 0) break;
                const uint32_t ul = static_cast<uint32_t>(label);
                if (ul < classes) {
                    const uint32_t pos = base + ul;
                    const int32_t prev = cnt.GetValue(pos);
                    if (prev == 0) {
                        maskAll.SetValue(sBase + ul, 0.0f);
                        const float sc = x32All.GetValue(sBase + ul);
                        if (!Finite(sc)) nonFin = true;
                        imeta.SetValue(6272U + uniqCursor, static_cast<int32_t>(ul));
                        swork.SetValue(2176U + uniqCursor, sc);
                        ++uniqCursor;
                        ++numT;
                    }
                    cnt.SetValue(pos, prev + 1);
                }
            }
            imeta.SetValue(8576U + row, static_cast<int32_t>(numT));
            imeta.SetValue(8832U + row, nonFin ? 1 : 0);
        }

        // Launch counts MTE3 store right away so it overlaps vector accumulation across all rows!
        Wait<HardEvent::S_MTE3>();
        const DataCopyExtParams wrC{1, static_cast<uint32_t>(totalElems * 4), 0, 0, 0};
        DataCopyPad(stageCounts ? wsCounts[r0 * classes] : counts[r0 * classes], cnt, wrC);

        // Cache integer target weights before leaving PIPE_S (single S_V barrier for entire batch!).
        bool anyInactive = false;
        uint32_t minNumT = UINT32_MAX;
        uint32_t maxNumT = 0;
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t off = static_cast<uint32_t>(imeta.GetValue(8320U + row));
            const uint32_t numT = static_cast<uint32_t>(imeta.GetValue(8576U + row));
            if (numT == 0 || numT == classes || imeta.GetValue(8832U + row) != 0) {
                anyInactive = true;
            } else {
                if (numT < minNumT) minNumT = numT;
                if (numT > maxNumT) maxNumT = numT;
            }
            for (uint32_t ti = 0; ti < numT; ++ti) {
                const uint32_t ul = static_cast<uint32_t>(imeta.GetValue(6272U + off + ti));
                imeta.SetValue(4224U + off + ti, cnt.GetValue(base + ul));
            }
        }
        if (maxNumT == 0U) minNumT = 0U;

        const bool anyActive = (maxNumT > 0U);
        uint32_t startTi = 0U;
        if (anyActive && cStride <= 2040U && chunkRows >= 2U && !anyInactive && minNumT > 0U) {
            const uint32_t rowsPad = (chunkRows + 7U) / 8U * 8U;
            const uint32_t tiBatch = 1024U / rowsPad;
            auto brc = brcBuf.Get<float>();
            const uint8_t rCnt = static_cast<uint8_t>(chunkRows);
            const uint8_t repStride = static_cast<uint8_t>(cStride / 8U);
            const BinaryRepeatParams rep{1, 1, 0, repStride, repStride, 1};
            const uint32_t full64 = cStride / 64U;
            const uint32_t tail64 = cStride & 63U;
            bool allW1[128];
            for (uint32_t t0 = 0; t0 < minNumT; t0 += tiBatch) {
                if (t0 > 0U) Wait<HardEvent::V_S>();
                const uint32_t chunkLen = (minNumT - t0 < tiBatch) ? (minNumT - t0) : tiBatch;
                for (uint32_t dt = 0; dt < chunkLen; ++dt) {
                    const uint32_t t = t0 + dt;
                    bool one = true;
                    for (uint32_t r = 0; r < chunkRows; ++r) {
                        const uint32_t off = static_cast<uint32_t>(imeta.GetValue(8320U + r));
                        const int32_t w = imeta.GetValue(4224U + off + t);
                        if (w != 1) one = false;
                        swork.SetValue(6272U + dt * rowsPad + r, swork.GetValue(2176U + off + t));
                        swork.SetValue(7296U + dt * rowsPad + r, static_cast<float>(w));
                    }
                    allW1[dt] = one;
                }
                Wait<HardEvent::S_V>();
                for (uint32_t dt = 0; dt < chunkLen; ++dt) {
                    Brcb(brc, swork[6272U + dt * rowsPad], static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t c = 0; c < full64; ++c) {
                        Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                    }
                    if (tail64) {
                        Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                    }
                    PipeBarrier<PIPE_V>();
                    Maxs(work, work, 0.0f, strideElems);
                    PipeBarrier<PIPE_V>();
                    if (!allW1[dt]) {
                        Brcb(brc, swork[7296U + dt * rowsPad], static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t c = 0; c < full64; ++c) {
                            Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                        }
                        if (tail64) {
                            Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    Add(accAll, accAll, work, strideElems);
                    PipeBarrier<PIPE_V>();
                }
            }
            startTi = minNumT;
        } else {
            Wait<HardEvent::S_V>();
        }

        if (anyActive) {
            for (uint32_t ti = startTi; ti < maxNumT; ++ti) {
                bool needMul = false;
                for (uint32_t row = 0; row < chunkRows; ++row) {
                    const uint32_t numT = static_cast<uint32_t>(imeta.GetValue(8576U + row));
                    if (ti >= numT || numT == classes || imeta.GetValue(8832U + row) != 0) continue;
                    const uint32_t off = static_cast<uint32_t>(imeta.GetValue(8320U + row));
                    const uint32_t sBase = row * cStride;
                    const float score = swork.GetValue(2176U + off + ti);
                    if (imeta.GetValue(4224U + off + ti) != 1) needMul = true;
                    Adds(work[sBase], shiftedAll[sBase], -score, cStride);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t row = 0; row < chunkRows; ++row) {
                    const uint32_t numT = static_cast<uint32_t>(imeta.GetValue(8576U + row));
                    if (ti >= numT || numT == classes || imeta.GetValue(8832U + row) != 0) continue;
                    const uint32_t sBase = row * cStride;
                    Maxs(work[sBase], work[sBase], 0.0f, cStride);
                }
                PipeBarrier<PIPE_V>();
                if (needMul) {
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t numT = static_cast<uint32_t>(imeta.GetValue(8576U + row));
                        if (ti >= numT || numT == classes || imeta.GetValue(8832U + row) != 0) continue;
                        const uint32_t off = static_cast<uint32_t>(imeta.GetValue(8320U + row));
                        const int32_t w = imeta.GetValue(4224U + off + ti);
                        if (w != 1) {
                            const uint32_t sBase = row * cStride;
                            Muls(work[sBase], work[sBase], static_cast<float>(w), cStride);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t row = 0; row < chunkRows; ++row) {
                    const uint32_t numT = static_cast<uint32_t>(imeta.GetValue(8576U + row));
                    if (ti >= numT || numT == classes || imeta.GetValue(8832U + row) != 0) continue;
                    const uint32_t sBase = row * cStride;
                    Add(accAll[sBase], accAll[sBase], work[sBase], cStride);
                }
                PipeBarrier<PIPE_V>();
            }
            Mul(accAll, accAll, maskAll, strideElems);
            PipeBarrier<PIPE_V>();
            if (cStride <= 64U) {
                WholeReduceSum(swork, accAll, static_cast<int32_t>(classes), static_cast<int32_t>(chunkRows),
                               1, 1, static_cast<int32_t>(cStride / 8U));
            } else {
                for (uint32_t row = 0; row < chunkRows; ++row) {
                    const uint32_t numT = static_cast<uint32_t>(imeta.GetValue(8576U + row));
                    if (numT == 0 || numT == classes || imeta.GetValue(8832U + row) != 0) continue;
                    const uint32_t sBase = row * cStride;
                    const uint32_t sOff = row * 8U;
                    if (classes <= 64U) {
                        WholeReduceSum(swork[sOff], accAll[sBase], static_cast<int32_t>(classes), 1, 1, 1, 0);
                    } else {
                        const uint32_t full = classes / 64U;
                        const uint32_t tail = classes & 63U;
                        WholeReduceSum(swork[2048], accAll[sBase], 64, static_cast<int32_t>(full), 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        WholeReduceSum(swork[sOff], swork[2048], static_cast<int32_t>(full), 1, 1, 1, 0);
                        if (tail) {
                            PipeBarrier<PIPE_V>();
                            WholeReduceSum(swork[2112], accAll[sBase + full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
                            PipeBarrier<PIPE_V>();
                            Add(swork[sOff], swork[sOff], swork[2112], 1);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
        } else {
            Duplicate(swork, 0.0f, chunkRows);
        }
        Wait<HardEvent::V_S>();
        Wait<HardEvent::MTE3_S>();

        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        float totalSum = 0.0f;
        bool needExactAll = false;
        auto other = othersBuf.Get<float>();

        auto evalRowExact = [&](uint32_t row, MarginSum& dst) {
            const uint32_t base = row * classes;
            const uint32_t sBase = row * cStride;
            uint32_t n = 0;
            for (uint32_t j = 0; j < classes; ++j)
                if (!cnt.GetValue(base + j)) other.SetValue(n++, x32All.GetValue(sBase + j) + 1.0f);
            for (uint32_t j = 0; j < classes; ++j) {
                const int32_t w = cnt.GetValue(base + j);
                if (w) PairsScalar(dst, n, x32All.GetValue(sBase + j), w);
            }
        };

        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t numT = static_cast<uint32_t>(imeta.GetValue(8576U + row));
            const bool trivial = (numT == 0 || numT == classes);
            const float rowSum = trivial ? 0.0f : swork.GetValue(cStride <= 64U ? row : row * 8U);
            const bool rowOk = trivial || (imeta.GetValue(8832U + row) == 0 && Finite(rowSum));
            if (!rowOk) needExactAll = true;
            if (!p->reduction) {
                const float val = rowSum * invC;
                if (!rowOk || !Finite(val) || Near16Tie(val)) {
                    MarginSum one{};
                    evalRowExact(row, one);
                    const uint32_t bits = Result(one, classes);
                    if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(row, v.f); }
                    else out16.SetValue(row, static_cast<uint16_t>(bits));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(row, val);
                    else out16.SetValue(row, static_cast<uint16_t>(Narrow(val)));
                }
            } else {
                totalSum += rowSum;
            }
        }

        if (p->reduction) {
            if (directOutput) {
                const uint64_t div = p->reduction == 1 ? uint64_t(chunkRows) * classes : uint64_t(classes);
                const float val = totalSum / static_cast<float>(static_cast<int32_t>(div));
                if (needExactAll || !Finite(val) || Near16Tie(val)) {
                    MarginSum total{};
                    for (uint32_t row = 0; row < chunkRows; ++row) evalRowExact(row, total);
                    const uint32_t bits = Result(total, div);
                    if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(0, v.f); }
                    else out16.SetValue(0, static_cast<uint16_t>(bits));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(0, val);
                    else out16.SetValue(0, static_cast<uint16_t>(Narrow(val)));
                }
            } else {
                if (needExactAll) workerExact = true;
                else workerSum += totalSum;
            }
        }

        if (directOutput || !p->reduction) {
            Wait<HardEvent::S_MTE3>();
            const uint32_t yCount = p->reduction ? 1U : chunkRows;
            const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};
            if (writeYWs) {
                if constexpr (sizeof(T) == 4) DataCopyPad(wsY32[wsYFlatOff], out32, wrY);
                else DataCopyPad(wsY16[wsYFlatOff], out16, wrY);
            } else {
                const uint64_t yOff = p->reduction ? 0ULL : r0;
                if constexpr (sizeof(T) == 4) DataCopyPad(y32[yOff], out32, wrY);
                else DataCopyPad(y16[yOff], out16, wrY);
            }
            Wait<HardEvent::MTE3_S>();
        }
    }

    __aicore__ inline void SmallBatchBatched(uint32_t rows, uint32_t classes, uint32_t labelCount, uint32_t cStride) {
        float dummySum = 0.0f;
        bool dummyExact = false;
        ProcessBatchChunk(0, rows, classes, labelCount, cStride, true, false, 0, dummySum, dummyExact);
    }

    // Legacy SmallBatch fallback for tiny-class huge-row shapes (rows > 255 && rows*classes <= 2048).
    // Zero SyncAll, overlapped DMA + Duplicate(cnt, 0), vectorized Adds/Maxs/WholeReduceSum when classes >= 16!
    __aicore__ inline void SmallBatch(uint32_t rows, uint32_t classes, uint32_t labelCount) {
        auto vals = xBuf.Get<T>();
        auto ids = labelsBuf.Get<int32_t>();
        auto cnt = countsBuf.Get<int32_t>();
        auto other = othersBuf.Get<float>();
        auto out32 = outBuf.Get<float>();
        auto out16 = outBuf.Get<uint16_t>();
        const uint32_t totalElems = rows * classes;

        // Overlap MTE2 loads (x + labels) with vector zero-fill of cnt!
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(rows * labelCount * 4), 0, 0, 0};
        if (totalElems >= 32U) Duplicate(cnt, int32_t(0), totalElems);
        DataCopyPad(vals, x, rdX, padX);
        DataCopyPad(ids, labels, rdL, padL);
        if (totalElems < 32U) {
            for (uint32_t i = 0; i < totalElems; ++i) cnt.SetValue(i, 0);
        } else {
            Wait<HardEvent::V_S>();
        }
        Wait<HardEvent::MTE2_S>();

        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        float totalSum = 0.0f;
        bool needExactAll = false;
        const bool canVec = (classes >= 16U);

        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t lbase = row * labelCount;
            uint16_t uniq[256];
            uint32_t numT = 0;
            for (uint32_t j = 0; j < labelCount; ++j) {
                const int32_t label = ids.GetValue(lbase + j);
                if (label < 0) break;
                const uint32_t ul = static_cast<uint32_t>(label);
                if (ul < classes) {
                    const uint32_t pos = base + ul;
                    const int32_t prev = cnt.GetValue(pos);
                    if (prev == 0) uniq[numT++] = static_cast<uint16_t>(ul);
                    cnt.SetValue(pos, prev + 1);
                }
            }
            float rowSum = 0.0f;
            bool rowFinite = true;
            if (numT > 0 && numT < classes) {
                uint32_t n = 0;
                for (uint32_t j = 0; j < classes; ++j) {
                    if (!cnt.GetValue(base + j)) {
                        const float sh = InputValue<T>::Read(vals.GetValue(base + j)) + 1.0f;
                        other.SetValue(n++, sh);
                        if (!Finite(sh)) rowFinite = false;
                    }
                }
                if (canVec && n >= 16U && rowFinite) {
                    auto work = workBuf.Get<float>();
                    auto acc = accBuf.Get<float>();
                    auto swork = sumWorkBuf.Get<float>();
                    Wait<HardEvent::S_V>();
                    Duplicate(acc, 0.0f, n);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t ti = 0; ti < numT; ++ti) {
                        const uint32_t l = uniq[ti];
                        const int32_t w = cnt.GetValue(base + l);
                        const float score = InputValue<T>::Read(vals.GetValue(base + l));
                        if (!Finite(score)) { rowFinite = false; break; }
                        Adds(work, other, -score, n);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, n);
                        PipeBarrier<PIPE_V>();
                        if (w != 1) {
                            Muls(work, work, static_cast<float>(w), n);
                            PipeBarrier<PIPE_V>();
                        }
                        Add(acc, acc, work, n);
                        PipeBarrier<PIPE_V>();
                    }
                    if (rowFinite) {
                        rowSum = VecSum1D(acc, swork, n);
                        if (!Finite(rowSum)) rowFinite = false;
                    }
                } else {
                    for (uint32_t ti = 0; ti < numT; ++ti) {
                        const uint32_t l = uniq[ti];
                        const int32_t w = cnt.GetValue(base + l);
                        const float score = InputValue<T>::Read(vals.GetValue(base + l));
                        if (!Finite(score)) { rowFinite = false; break; }
                        const float wf = static_cast<float>(w);
                        for (uint32_t k = 0; k < n; ++k) {
                            const float d = other.GetValue(k) - score;
                            if (d > 0.0f) rowSum += d * wf;
                        }
                    }
                    if (!Finite(rowSum)) rowFinite = false;
                }
            }
            if (!rowFinite) needExactAll = true;
            if (!p->reduction) {
                const float val = rowSum * invC;
                if (!rowFinite || !Finite(val) || Near16Tie(val)) {
                    MarginSum one{};
                    uint32_t n = 0;
                    for (uint32_t j = 0; j < classes; ++j)
                        if (!cnt.GetValue(base + j)) other.SetValue(n++, InputValue<T>::Read(vals.GetValue(base + j)) + 1.0f);
                    for (uint32_t j = 0; j < classes; ++j) {
                        const int32_t w = cnt.GetValue(base + j);
                        if (w) PairsScalar(one, n, InputValue<T>::Read(vals.GetValue(base + j)), w);
                    }
                    const uint32_t bits = Result(one, classes);
                    if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(row, v.f); }
                    else out16.SetValue(row, static_cast<uint16_t>(bits));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(row, val);
                    else out16.SetValue(row, static_cast<uint16_t>(Narrow(val)));
                }
            } else {
                totalSum += rowSum;
            }
        }

        if (p->reduction) {
            const uint64_t div = p->reduction == 1 ? uint64_t(rows) * classes : uint64_t(classes);
            const float val = totalSum / static_cast<float>(static_cast<int32_t>(div));
            if (needExactAll || !Finite(val) || Near16Tie(val)) {
                MarginSum total{};
                for (uint32_t row = 0; row < rows; ++row) {
                    const uint32_t base = row * classes;
                    uint32_t n = 0;
                    for (uint32_t j = 0; j < classes; ++j)
                        if (!cnt.GetValue(base + j))
                            other.SetValue(n++, InputValue<T>::Read(vals.GetValue(base + j)) + 1.0f);
                    for (uint32_t j = 0; j < classes; ++j) {
                        const int32_t w = cnt.GetValue(base + j);
                        if (w) PairsScalar(total, n, InputValue<T>::Read(vals.GetValue(base + j)), w);
                    }
                }
                const uint32_t bits = Result(total, div);
                if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(0, v.f); }
                else out16.SetValue(0, static_cast<uint16_t>(bits));
            } else {
                if constexpr (sizeof(T) == 4) out32.SetValue(0, val);
                else out16.SetValue(0, static_cast<uint16_t>(Narrow(val)));
            }
        }

        // Back-to-back MTE3 writes of counts and y!
        Wait<HardEvent::S_MTE3>();
        const DataCopyExtParams wrC{1, static_cast<uint32_t>(totalElems * 4), 0, 0, 0};
        DataCopyPad(counts, cnt, wrC);
        const uint32_t yCount = p->reduction ? 1U : rows;
        const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};
        if constexpr (sizeof(T) == 4) DataCopyPad(y32, out32, wrY);
        else DataCopyPad(y16, out16, wrY);
        Wait<HardEvent::MTE3_S>();
    }

public:
    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp, GM_ADDR wp,
                               const MultilabelMarginLossTilingData* plan) {
        p = plan;
        tile = static_cast<uint32_t>(p->tile);
        stageCounts = false;
        const uint32_t id = GetBlockIdx();
        uint32_t workers = static_cast<uint32_t>(p->cores);
        const bool cpUnaligned = (reinterpret_cast<uint64_t>(cp) & 511U) != 0;
        const bool canStageCounts = (p->rows * p->classes <= 262144ULL) && (wp != nullptr);
        if (workers > 1 && (wp == nullptr || (cpUnaligned && !canStageCounts))) {
            workers = 1;
        }
        if (id >= workers) return;

        x.SetGlobalBuffer((__gm__ T*)xp);
        labels.SetGlobalBuffer((__gm__ int32_t*)tp);
        counts.SetGlobalBuffer((__gm__ int32_t*)cp);
        if constexpr (sizeof(T) == 4) y32.SetGlobalBuffer((__gm__ float*)yp);
        else y16.SetGlobalBuffer((__gm__ uint16_t*)yp);

        // Expanded SmallBatch path (single core, <= 2048 elements, classes <= 2048)
        if (workers == 1 && p->rows >= 1 && p->classes > 0 && p->classes <= 2048 &&
            p->labels > 0 && p->rows * p->classes <= 2048 && p->rows * p->labels <= 2048) {
            const uint32_t count = static_cast<uint32_t>(p->rows * p->classes);
            const uint32_t labelsCount = static_cast<uint32_t>(p->rows * p->labels);
            if (p->rows <= 255 && p->classes >= 16) {
                constexpr uint32_t blockElems = 32U / sizeof(T);
                const uint32_t rows = static_cast<uint32_t>(p->rows);
                const uint32_t classes = static_cast<uint32_t>(p->classes);
                const uint32_t cStride = (classes + blockElems - 1U) / blockElems * blockElems;
                const uint32_t strideElems = rows * cStride;
                pipe.InitBuffer(countsBuf, (count * 4 + 31) / 32 * 32);
                pipe.InitBuffer(xBuf, strideElems * sizeof(T));
                if constexpr (sizeof(T) == 2) pipe.InitBuffer(x32Buf, strideElems * 4);
                pipe.InitBuffer(labelsBuf, (labelsCount * 4 + 31) / 32 * 32);
                pipe.InitBuffer(othersBuf, strideElems * 4);
                pipe.InitBuffer(maskBuf, strideElems * 4);
                pipe.InitBuffer(workBuf, strideElems * 4);
                pipe.InitBuffer(accBuf, strideElems * 4);
                pipe.InitBuffer(sumWorkBuf, 9088 * 4);
                pipe.InitBuffer(outBuf, (rows * sizeof(T) + 31) / 32 * 32);
                if (cStride <= 2040U && rows >= 2U) {
                    const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
                    pipe.InitBuffer(brcBuf, rowsPad * 8U * 4U);
                }
                SmallBatchBatched(rows, classes, static_cast<uint32_t>(p->labels), cStride);
                return;
            } else if (p->classes <= 256) {
                const uint32_t cPad = (static_cast<uint32_t>(p->classes) + 7U) / 8U * 8U;
                pipe.InitBuffer(countsBuf, (count * 4 + 31) / 32 * 32);
                pipe.InitBuffer(xBuf, (count * sizeof(T) + 31) / 32 * 32);
                pipe.InitBuffer(labelsBuf, (labelsCount * 4 + 31) / 32 * 32);
                pipe.InitBuffer(othersBuf, cPad * 4);
                pipe.InitBuffer(outBuf, (static_cast<uint32_t>(p->rows) * sizeof(T) + 31) / 32 * 32);
                SmallBatch(static_cast<uint32_t>(p->rows), static_cast<uint32_t>(p->classes),
                           static_cast<uint32_t>(p->labels));
                return;
            }
        }

        const bool intraRow = (workers > 1 && workers > p->rows);
        const uint64_t countRowUnit = 512ULL / Gcd64(512ULL, p->classes * 4ULL);
        uint64_t maxRowsPerCore = p->rows;
        if (workers > 1 && !intraRow) {
            const uint64_t groups = (p->rows + countRowUnit - 1) / countRowUnit;
            maxRowsPerCore = ((groups + workers - 1) / workers) * countRowUnit;
        }
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t classes32 = static_cast<uint32_t>(p->classes);
        const uint32_t label32 = static_cast<uint32_t>(p->labels);
        const uint32_t cStride32 = (classes32 + blockElems - 1U) / blockElems * blockElems;
        uint32_t maxB = 0U;
        if (!intraRow && p->classes >= 16 && p->classes <= 512 && p->labels > 0 && p->labels <= 2048) {
            uint64_t capB = 2048U / cStride32;
            if (2048U / label32 < capB) capB = 2048U / label32;
            if (maxRowsPerCore < capB) capB = maxRowsPerCore;
            if (128ULL < capB) capB = 128ULL;
            if (capB >= 2ULL) maxB = static_cast<uint32_t>(capB);
        }
        const bool useBatchRows = (maxB >= 2U);
        const uint32_t batchElems = useBatchRows ? (maxB * cStride32) : 0U;
        const uint32_t bufElems = (batchElems > tile) ? batchElems : tile;
        const uint32_t labelElems = (useBatchRows && maxB * label32 > kLabelChunk) ? (maxB * label32) : kLabelChunk;

        pipe.InitBuffer(countsBuf, bufElems * 4);
        pipe.InitBuffer(xBuf, (bufElems * sizeof(T) + 31) / 32 * 32);
        if constexpr (sizeof(T) == 2) pipe.InitBuffer(x32Buf, bufElems * 4);
        pipe.InitBuffer(labelsBuf, labelElems * 4);
        pipe.InitBuffer(othersBuf, bufElems * 4);
        pipe.InitBuffer(maskBuf, bufElems * 4);
        pipe.InitBuffer(workBuf, bufElems * 4);
        pipe.InitBuffer(accBuf, bufElems * 4);
        pipe.InitBuffer(sumWorkBuf, (useBatchRows ? 9088U : 256U) * 4);
        const uint32_t outBytes = (useBatchRows && maxB * sizeof(T) > 512U) ? ((maxB * sizeof(T) + 31U) / 32U * 32U) : 512U;
        pipe.InitBuffer(outBuf, outBytes);
        if (useBatchRows && cStride32 <= 2040U) {
            const uint32_t rowsPad = (maxB + 7U) / 8U * 8U;
            pipe.InitBuffer(brcBuf, rowsPad * 8U * 4U);
        }

        const uint64_t divisor = p->classes ? p->classes : 1;
        const float invDiv = 1.0f / static_cast<float>(static_cast<int32_t>(divisor));

        if (workers == 1) {
            float totalFast = 0.0f;
            bool needExactAll = false;
            if (useBatchRows) {
                for (uint64_t r0 = 0; r0 < p->rows; r0 += maxB) {
                    const uint32_t cr = (p->rows - r0 < maxB) ? static_cast<uint32_t>(p->rows - r0) : maxB;
                    ProcessBatchChunk(r0, cr, classes32, label32, cStride32, false, false, 0, totalFast, needExactAll);
                }
            } else {
                for (uint64_t r = 0; r < p->rows; ++r) {
                    float rSum = 0.0f;
                    const bool ok = RowFast(r, rSum, true);
                    if (!p->reduction) {
                        if (ok) {
                            const float val = rSum * invDiv;
                            if (Finite(val) && !Near16Tie(val)) {
                                StoreBits(r, FloatToOutBits(val));
                                continue;
                            }
                        }
                        MarginSum one{};
                        RowExact(r, one, !ok);
                        StoreBits(r, Result(one, divisor));
                    } else {
                        if (ok) totalFast += rSum;
                        else {
                            needExactAll = true;
                            MarginSum dummy{};
                            RowExact(r, dummy, true);
                        }
                    }
                }
            }
            if (p->reduction) {
                const uint64_t finalDiv = p->reduction == 1 ? divisor * p->rows : divisor;
                const float val = finalDiv ? (totalFast / static_cast<float>(static_cast<int32_t>(finalDiv))) : 0.0f;
                if (!needExactAll && p->rows > 0 && p->classes > 0 && Finite(val) && !Near16Tie(val)) {
                    StoreBits(0, FloatToOutBits(val));
                } else {
                    MarginSum exact{};
                    for (uint64_t r = 0; r < p->rows; ++r) RowExact(r, exact, false);
                    StoreBits(0, Result(exact, finalDiv));
                }
            }
            return;
        }

        // Multi-core execution
        uint64_t yWsBytes = uint64_t(workers) * 512ULL;
        uint64_t ySlotElems = 0;
        if (!p->reduction && !intraRow) {
            const uint64_t ySlotBytes = ((maxRowsPerCore * sizeof(T)) + 511ULL) / 512ULL * 512ULL;
            ySlotElems = ySlotBytes / sizeof(T);
            yWsBytes = uint64_t(workers) * ySlotBytes;
        }
        wsSlots.SetGlobalBuffer((__gm__ uint32_t*)wp);
        if constexpr (sizeof(T) == 4) wsY32.SetGlobalBuffer((__gm__ float*)wp);
        else wsY16.SetGlobalBuffer((__gm__ uint16_t*)wp);
        if (cpUnaligned) {
            stageCounts = true;
            wsCounts.SetGlobalBuffer((__gm__ int32_t*)(wp + yWsBytes));
        }

        if (intraRow) {
            const uint32_t subWorkers = workers / static_cast<uint32_t>(p->rows);
            const uint64_t myRow = id / subWorkers;
            const uint32_t subId = id % subWorkers;
            float partSum = 0.0f;
            const bool ok = RowFast(myRow, partSum, true, subId, subWorkers);
            WriteFastSlot(id, ok ? partSum : 0.0f, !ok);
            SyncAll<true>();
            if (stageCounts) CopyStagedCounts(id, workers, cp);
            if (id == 0) {
                if (!p->reduction) {
                    const bool readAllSlots = workers <= tile / kFastPayloadWords;
                    auto slots = workBuf.Get<uint32_t>();
                    if (readAllSlots) ReadFastSlots(slots, 0, workers);
                    for (uint64_t r = 0; r < p->rows; ++r) {
                        const uint32_t firstSlot = static_cast<uint32_t>(r) * subWorkers;
                        float rSum = 0.0f;
                        bool exactNeeded = false;
                        if (readAllSlots) {
                            // RowExact uses its own input and count buffers, so slots survive a replay.
                            SumFastSlots(slots[firstSlot * kFastPayloadWords], subWorkers, rSum, exactNeeded);
                        } else {
                            GatherFastSlots(firstSlot, subWorkers, rSum, exactNeeded);
                        }
                        const float val = rSum * invDiv;
                        if (!exactNeeded && Finite(val) && !Near16Tie(val)) {
                            StoreBits(r, FloatToOutBits(val));
                        } else {
                            const bool saved = stageCounts; stageCounts = false;
                            MarginSum one{}; RowExact(r, one, false); stageCounts = saved;
                            StoreBits(r, Result(one, divisor));
                        }
                    }
                } else {
                    float grand = 0.0f; bool exactNeeded = false;
                    GatherFastSlots(0, workers, grand, exactNeeded);
                    const uint64_t finalDiv = p->reduction == 1 ? divisor * p->rows : divisor;
                    const float val = grand / static_cast<float>(static_cast<int32_t>(finalDiv));
                    if (!exactNeeded && Finite(val) && !Near16Tie(val)) {
                        StoreBits(0, FloatToOutBits(val));
                    } else {
                        const bool saved = stageCounts; stageCounts = false;
                        MarginSum exact{};
                        for (uint64_t r = 0; r < p->rows; ++r) RowExact(r, exact, false);
                        stageCounts = saved;
                        StoreBits(0, Result(exact, finalDiv));
                    }
                }
            }
            return;
        }

        // Row-parallel multi-core mode
        const uint64_t totalGroups = (p->rows + countRowUnit - 1) / countRowUnit;
        const uint64_t baseG = totalGroups / workers;
        const uint64_t extraG = totalGroups % workers;
        const uint64_t gStart = id * baseG + (id < extraG ? id : extraG);
        const uint64_t gCount = baseG + (id < extraG ? 1 : 0);
        uint64_t rStart = gStart * countRowUnit;
        uint64_t rEnd = (gStart + gCount) * countRowUnit;
        if (rStart > p->rows) rStart = p->rows;
        if (rEnd > p->rows) rEnd = p->rows;

        if (useBatchRows) {
            float workerSum = 0.0f;
            bool workerExact = false;
            for (uint64_t r0 = rStart; r0 < rEnd; r0 += maxB) {
                const uint32_t cr = (rEnd - r0 < maxB) ? static_cast<uint32_t>(rEnd - r0) : maxB;
                ProcessBatchChunk(r0, cr, classes32, label32, cStride32, false, true,
                                  uint64_t(id) * ySlotElems + (r0 - rStart), workerSum, workerExact);
            }
            if (p->reduction) {
                WriteFastSlot(id, workerSum, workerExact);
            }
        } else if (!p->reduction) {
            constexpr uint32_t outCap = 512U / sizeof(T);
            uint32_t buffered = 0;
            uint64_t bufOffset = 0;
            for (uint64_t r = rStart; r < rEnd; ++r) {
                float rSum = 0.0f;
                const bool ok = RowFast(r, rSum, true);
                uint32_t bits = 0;
                if (ok) {
                    const float val = rSum * invDiv;
                    if (Finite(val) && !Near16Tie(val)) {
                        bits = FloatToOutBits(val);
                    } else {
                        MarginSum one{}; RowExact(r, one, false);
                        bits = Result(one, divisor);
                    }
                } else {
                    MarginSum one{}; RowExact(r, one, true);
                    bits = Result(one, divisor);
                }
                if constexpr (sizeof(T) == 4) {
                    FloatWord v; v.u = bits;
                    outBuf.Get<float>().SetValue(buffered++, v.f);
                } else {
                    outBuf.Get<uint16_t>().SetValue(buffered++, static_cast<uint16_t>(bits));
                }
                if (buffered == outCap) {
                    if constexpr (sizeof(T) == 4) Write(wsY32[uint64_t(id) * ySlotElems + bufOffset], outBuf.Get<float>(), buffered);
                    else Write(wsY16[uint64_t(id) * ySlotElems + bufOffset], outBuf.Get<uint16_t>(), buffered);
                    bufOffset += buffered;
                    buffered = 0;
                }
            }
            if (buffered) {
                if constexpr (sizeof(T) == 4) Write(wsY32[uint64_t(id) * ySlotElems + bufOffset], outBuf.Get<float>(), buffered);
                else Write(wsY16[uint64_t(id) * ySlotElems + bufOffset], outBuf.Get<uint16_t>(), buffered);
            }
        } else {
            float workerSum = 0.0f;
            bool workerExact = false;
            for (uint64_t r = rStart; r < rEnd; ++r) {
                float rSum = 0.0f;
                const bool ok = RowFast(r, rSum, true);
                if (ok) workerSum += rSum;
                else {
                    workerExact = true;
                    MarginSum dummy{}; RowExact(r, dummy, true);
                }
            }
            WriteFastSlot(id, workerSum, workerExact);
        }

        SyncAll<true>();
        if (stageCounts) CopyStagedCounts(id, workers, cp);

        if (id == 0) {
            if (!p->reduction) {
                // Batched Core 0 gather: pack all workers' y slots and issue ONE contiguous Write!
                const uint32_t totalRows = static_cast<uint32_t>(p->rows);
                const uint32_t capElems = tile * (4U / sizeof(T));
                if (totalRows <= capElems && ySlotElems <= capElems) {
                    const uint32_t batchW = static_cast<uint32_t>(capElems / ySlotElems);
                    for (uint32_t w0 = 0; w0 < workers; w0 += batchW) {
                        const uint32_t wn = (workers - w0 < batchW) ? (workers - w0) : batchW;
                        if constexpr (sizeof(T) == 4) {
                            auto rdB = workBuf.Get<float>();
                            auto pkB = accBuf.Get<float>();
                            Read(rdB, wsY32[uint64_t(w0) * ySlotElems], wn * static_cast<uint32_t>(ySlotElems));
                            for (uint32_t dw = 0; dw < wn; ++dw) {
                                const uint32_t w = w0 + dw;
                                const uint64_t wgStart = w * baseG + (w < extraG ? w : extraG);
                                const uint64_t wgCount = baseG + (w < extraG ? 1 : 0);
                                uint64_t wrStart = wgStart * countRowUnit;
                                uint64_t wrEnd = (wgStart + wgCount) * countRowUnit;
                                if (wrStart > p->rows) wrStart = p->rows;
                                if (wrEnd > p->rows) wrEnd = p->rows;
                                const uint32_t cnt = static_cast<uint32_t>(wrEnd - wrStart);
                                const uint32_t sOff = dw * static_cast<uint32_t>(ySlotElems);
                                for (uint32_t k = 0; k < cnt; ++k) pkB.SetValue(static_cast<uint32_t>(wrStart) + k, rdB.GetValue(sOff + k));
                            }
                        } else {
                            auto rdB = workBuf.Get<uint16_t>();
                            auto pkB = accBuf.Get<uint16_t>();
                            Read(rdB, wsY16[uint64_t(w0) * ySlotElems], wn * static_cast<uint32_t>(ySlotElems));
                            for (uint32_t dw = 0; dw < wn; ++dw) {
                                const uint32_t w = w0 + dw;
                                const uint64_t wgStart = w * baseG + (w < extraG ? w : extraG);
                                const uint64_t wgCount = baseG + (w < extraG ? 1 : 0);
                                uint64_t wrStart = wgStart * countRowUnit;
                                uint64_t wrEnd = (wgStart + wgCount) * countRowUnit;
                                if (wrStart > p->rows) wrStart = p->rows;
                                if (wrEnd > p->rows) wrEnd = p->rows;
                                const uint32_t cnt = static_cast<uint32_t>(wrEnd - wrStart);
                                const uint32_t sOff = dw * static_cast<uint32_t>(ySlotElems);
                                for (uint32_t k = 0; k < cnt; ++k) pkB.SetValue(static_cast<uint32_t>(wrStart) + k, rdB.GetValue(sOff + k));
                            }
                        }
                    }
                    if constexpr (sizeof(T) == 4) Write(y32, accBuf.Get<float>(), totalRows);
                    else Write(y16, accBuf.Get<uint16_t>(), totalRows);
                } else {
                    const uint32_t cap = tile;
                    for (uint32_t w = 0; w < workers; ++w) {
                        const uint64_t wgStart = w * baseG + (w < extraG ? w : extraG);
                        const uint64_t wgCount = baseG + (w < extraG ? 1 : 0);
                        uint64_t wrStart = wgStart * countRowUnit;
                        uint64_t wrEnd = (wgStart + wgCount) * countRowUnit;
                        if (wrStart > p->rows) wrStart = p->rows;
                        if (wrEnd > p->rows) wrEnd = p->rows;
                        for (uint64_t off = 0; off < wrEnd - wrStart; off += cap) {
                            const uint32_t n = (wrEnd - wrStart - off < cap) ? static_cast<uint32_t>(wrEnd - wrStart - off) : cap;
                            if constexpr (sizeof(T) == 4) {
                                auto b = workBuf.Get<float>();
                                Read(b, wsY32[uint64_t(w) * ySlotElems + off], n);
                                Write(y32[wrStart + off], b, n);
                            } else {
                                auto b = workBuf.Get<uint16_t>();
                                Read(b, wsY16[uint64_t(w) * ySlotElems + off], n);
                                Write(y16[wrStart + off], b, n);
                            }
                        }
                    }
                }
            } else {
                float grand = 0.0f;
                bool exactNeeded = false;
                GatherFastSlots(0, workers, grand, exactNeeded);
                const uint64_t finalDiv = p->reduction == 1 ? divisor * p->rows : divisor;
                const float val = grand / static_cast<float>(static_cast<int32_t>(finalDiv));
                if (!exactNeeded && Finite(val) && !Near16Tie(val)) {
                    StoreBits(0, FloatToOutBits(val));
                } else {
                    const bool saved = stageCounts; stageCounts = false;
                    MarginSum exact{};
                    for (uint64_t r = 0; r < p->rows; ++r) RowExact(r, exact, false);
                    stageCounts = saved;
                    StoreBits(0, Result(exact, finalDiv));
                }
            }
        }
    }
};
}
