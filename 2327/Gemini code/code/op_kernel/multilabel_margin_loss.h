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
    TBuf<TPosition::VECCALC> countsBuf, labelsBuf, xBuf, x32Buf, pairBufA, pairBufB, sumWorkBuf, outBuf, brcBuf;
    GlobalTensor<T> x;
    GlobalTensor<int32_t> labels, counts, wsCounts;
    GlobalTensor<uint16_t> y16, wsY16;
    GlobalTensor<float> y32, wsY32;
    GlobalTensor<uint32_t> wsSlots;
    const MultilabelMarginLossTilingData* p;
    uint32_t tile;
    uint32_t pairStride;
    bool stageCounts;
    bool slottedStage;
    bool boundaryStage;
    uint64_t myCountStageBase;
    uint64_t myRowStart;
    uint64_t countSlotElems;
    uint64_t myEStart;
    uint64_t myEEnd;
    uint64_t myIntStart;
    uint64_t myIntEnd;
    uint64_t myBoundSlot;

    __aicore__ inline LocalTensor<float> GetOthers() { return pairBufA.Get<float>(); }
    __aicore__ inline LocalTensor<float> GetMask() { return pairBufA.Get<float>()[pairStride]; }
    __aicore__ inline LocalTensor<float> GetWork() { return pairBufB.Get<float>(); }
    __aicore__ inline LocalTensor<float> GetAcc() { return pairBufB.Get<float>()[pairStride]; }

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
    __aicore__ inline GlobalTensor<int32_t> DstCountsAt(uint64_t row, uint64_t col) {
        if (!stageCounts || boundaryStage) return counts[row * p->classes + col];
        if (!slottedStage) return wsCounts[row * p->classes + col];
        return wsCounts[myCountStageBase + (row - myRowStart) * p->classes + col];
    }
    __aicore__ inline void WriteCntSliceAligned(GlobalTensor<int32_t> dst, LocalTensor<int32_t> src,
                                                uint32_t srcOff, uint32_t len) {
        if (len == 0U) return;
        if ((srcOff & 7U) == 0U) {
            const DataCopyExtParams wr{1, static_cast<uint32_t>(len * 4U), 0, 0, 0};
            DataCopyPad(dst, src[srcOff], wr);
            return;
        }
        auto tmp = labelsBuf.Get<int32_t>();
        uint32_t done = 0U;
        while (done < len) {
            const uint32_t n = (len - done < kLabelChunk) ? (len - done) : kLabelChunk;
            for (uint32_t i = 0; i < n; ++i) tmp.SetValue(i, src.GetValue(srcOff + done + i));
            Wait<HardEvent::S_MTE3>();
            const DataCopyExtParams wr{1, static_cast<uint32_t>(n * 4U), 0, 0, 0};
            DataCopyPad(dst[done], tmp, wr);
            Wait<HardEvent::MTE3_S>();
            done += n;
        }
    }
    __aicore__ inline void EmitCountsRange(uint64_t row, uint64_t col, LocalTensor<int32_t> cnt, uint32_t len) {
        if (!boundaryStage) {
            const DataCopyExtParams wrC{1, static_cast<uint32_t>(len * 4U), 0, 0, 0};
            DataCopyPad(DstCountsAt(row, col), cnt, wrC);
            return;
        }
        const uint64_t flatStart = row * p->classes + col;
        const uint64_t flatEnd = flatStart + static_cast<uint64_t>(len);
        if (myIntStart < myIntEnd && flatStart >= myIntStart && flatEnd <= myIntEnd) {
            const DataCopyExtParams wrC{1, static_cast<uint32_t>(len * 4U), 0, 0, 0};
            DataCopyPad(counts[flatStart], cnt, wrC);
            return;
        }
        if (myIntStart >= myIntEnd) {
            WriteCntSliceAligned(wsCounts[myBoundSlot + (flatStart - myEStart)], cnt, 0U, len);
            return;
        }
        if (flatStart < myIntStart) {
            const uint64_t hEnd = (flatEnd < myIntStart) ? flatEnd : myIntStart;
            WriteCntSliceAligned(wsCounts[myBoundSlot + (flatStart - myEStart)], cnt, 0U, static_cast<uint32_t>(hEnd - flatStart));
        }
        const uint64_t iStart = (flatStart > myIntStart) ? flatStart : myIntStart;
        const uint64_t iEnd = (flatEnd < myIntEnd) ? flatEnd : myIntEnd;
        if (iStart < iEnd) {
            WriteCntSliceAligned(counts[iStart], cnt, static_cast<uint32_t>(iStart - flatStart), static_cast<uint32_t>(iEnd - iStart));
        }
        if (flatEnd > myIntEnd) {
            const uint64_t tStart = (flatStart > myIntEnd) ? flatStart : myIntEnd;
            WriteCntSliceAligned(wsCounts[myBoundSlot + 192ULL + (tStart - myIntEnd)], cnt,
                                 static_cast<uint32_t>(tStart - flatStart), static_cast<uint32_t>(flatEnd - tStart));
        }
    }
    __aicore__ inline void ComputeBoundaryRange(uint64_t cpAddr, uint64_t eStart, uint64_t eEnd,
                                                uint64_t& intStart, uint64_t& intEnd) const {
        if (eStart >= eEnd) { intStart = eStart; intEnd = eStart; return; }
        const uint64_t headBytes = (512ULL - ((cpAddr + eStart * 4ULL) & 511ULL)) & 511ULL;
        const uint64_t tailBytes = (cpAddr + eEnd * 4ULL) & 511ULL;
        uint64_t headElems = headBytes >> 2;
        const uint64_t tailElems = tailBytes >> 2;
        // Align headElems up to multiple of 8 (<= 134 <= 192) so interior slice offset is ALWAYS 32B-aligned!
        headElems = (headElems + 7ULL) & ~7ULL;
        if (eStart + headElems + tailElems >= eEnd) {
            intStart = eEnd;
            intEnd = eStart;
        } else {
            intStart = eStart + headElems;
            intEnd = eEnd - tailElems;
        }
    }
    __aicore__ inline void FlushBoundaryCounts(uint32_t id, uint32_t workers, GM_ADDR cp,
                                               bool intraRow, uint64_t baseG, uint64_t extraG, uint64_t countRowUnit) {
        if (id != 0U) return;
        const uint64_t cpAddr = reinterpret_cast<uint64_t>(cp);
        const uint32_t numWriters = intraRow ? static_cast<uint32_t>(p->rows) : workers;
        auto buf = labelsBuf.Get<int32_t>();
        for (uint32_t w = 0; w < numWriters; ++w) {
            uint64_t eStart = 0, eEnd = 0;
            if (intraRow) {
                eStart = uint64_t(w) * p->classes;
                eEnd = eStart + p->classes;
            } else {
                const uint64_t gStart = uint64_t(w) * baseG + (w < extraG ? uint64_t(w) : extraG);
                const uint64_t gCount = baseG + (w < extraG ? 1ULL : 0ULL);
                uint64_t rStart = gStart * countRowUnit;
                uint64_t rEnd = (gStart + gCount) * countRowUnit;
                if (rStart > p->rows) rStart = p->rows;
                if (rEnd > p->rows) rEnd = p->rows;
                eStart = rStart * p->classes;
                eEnd = rEnd * p->classes;
            }
            if (eStart >= eEnd) continue;
            uint64_t iStart = 0, iEnd = 0;
            ComputeBoundaryRange(cpAddr, eStart, eEnd, iStart, iEnd);
            const uint64_t slot = uint64_t(w) * 384ULL;
            if (iStart >= iEnd) {
                const uint32_t n = static_cast<uint32_t>(eEnd - eStart);
                Read(buf, wsCounts[slot], n);
                Write(counts[eStart], buf, n);
            } else {
                if (iStart > eStart) {
                    const uint32_t hLen = static_cast<uint32_t>(iStart - eStart);
                    Read(buf, wsCounts[slot], hLen);
                    Write(counts[eStart], buf, hLen);
                }
                if (eEnd > iEnd) {
                    const uint32_t tLen = static_cast<uint32_t>(eEnd - iEnd);
                    Read(buf, wsCounts[slot + 192ULL], tLen);
                    Write(counts[iEnd], buf, tLen);
                }
            }
        }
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
        auto other = GetOthers();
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
        auto other = GetOthers();
        auto& dstCounts = stageCounts ? wsCounts : counts;
        for (uint32_t start = 0; start < p->classes; start += tile) {
            const uint32_t size = Size(start);
            Histogram(row, start, size, end);
            if (!end) {
                if (emit) { Wait<HardEvent::S_MTE3>(); EmitCountsRange(row, start, cnt, size); Wait<HardEvent::MTE3_S>(); }
                continue;
            }
            if (emit) { Wait<HardEvent::S_MTE3>(); EmitCountsRange(row, start, cnt, size); Wait<HardEvent::MTE3_S>(); }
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

    // Zero-cnt-scan vectorized multi-tile RowFast for ultra-wide classes (classes > tile, e.g. 6144, 8192).
    // Supports intra-row subWorkers parallelism, up to 1024 unique targets, and PIPE_V mask computation!
    __aicore__ inline bool RowFastMultiTile(uint64_t row, float& outRowSum, bool emit,
                                            uint32_t subId = 0, uint32_t subWorkers = 1) {
        const uint64_t base = row * p->classes;
        auto cnt = countsBuf.Get<int32_t>();
        auto vals = xBuf.Get<T>();
        auto lbuf = labelsBuf.Get<int32_t>();
        auto shifted = GetOthers();
        auto mask = GetMask();
        auto work = GetWork();
        auto acc = GetAcc();
        auto swork = sumWorkBuf.Get<float>();
        auto iswork = sumWorkBuf.Get<int32_t>();

        // Zero-Overflow Batched MultiTile: streams 512 targets per pass -> NEVER falls back to scalar RowExact!
        uint32_t end = static_cast<uint32_t>(p->labels);
        bool nonFinite = false;
        const bool doEmitTile = emit && (subId == 0);
        const bool canReadBack = emit && (subId == 0) && !boundaryStage;
        float rowTotal = 0.0f;
        uint32_t totalMyTargets = 0;
        uint32_t totalGlobalTargets = 0;

        for (uint32_t targetBatchBase = 0; ; targetBatchBase += 512U) {
            uint32_t myUnique = 0;
            uint32_t mySeen = 0;
            uint32_t globalTargetIdx = 0;
            bool hasMore = false;
            for (uint32_t start = 0; start < p->classes; start += tile) {
                const uint32_t size = Size(start);
                if (targetBatchBase == 0U || !canReadBack) {
                    Wait<HardEvent::S_V>();
                    Duplicate(cnt, int32_t(0), size);
                    Wait<HardEvent::V_S>();
                    uint32_t myTileTargets = 0;
                    for (uint32_t pos = 0; pos < end;) {
                        const uint32_t n = (end - pos < kLabelChunk) ? (end - pos) : kLabelChunk;
                        Read(lbuf, labels[row * p->labels + pos], n);
                        bool hitNeg = false;
                        for (uint32_t i = 0; i < n; ++i) {
                            const int32_t k = lbuf.GetValue(i);
                            if (k < 0) { end = pos + i; hitNeg = true; break; }
                            const uint32_t idx = static_cast<uint32_t>(k);
                            if (idx >= start && idx < start + size) {
                                const uint32_t loc = idx - start;
                                const int32_t prev = cnt.GetValue(loc);
                                if (prev == 0) {
                                    if (subWorkers == 1U || (globalTargetIdx % subWorkers == subId)) {
                                        if (mySeen >= targetBatchBase && mySeen < targetBatchBase + 512U) {
                                            iswork.SetValue(1280U + myTileTargets, static_cast<int32_t>(loc));
                                            ++myTileTargets;
                                        } else if (mySeen >= targetBatchBase + 512U) {
                                            hasMore = true;
                                        }
                                        ++mySeen;
                                    }
                                    ++globalTargetIdx;
                                }
                                cnt.SetValue(loc, prev + 1);
                            }
                        }
                        if (hitNeg) break;
                        pos += n;
                    }
                    if (targetBatchBase == 0U && doEmitTile) {
                        Wait<HardEvent::S_MTE3>();
                        EmitCountsRange(row, start, cnt, size);
                    }
                    if (myTileTargets > 0 && !nonFinite) {
                        Read(vals, x[base + start], size);
                        for (uint32_t t = 0; t < myTileTargets; ++t) {
                            const uint32_t loc = static_cast<uint32_t>(iswork.GetValue(1280U + t));
                            const int32_t w = cnt.GetValue(loc);
                            const float sc = InputValue<T>::Read(vals.GetValue(loc));
                            if (!Finite(sc)) { nonFinite = true; break; }
                            swork.SetValue(256U + myUnique, sc);
                            iswork.SetValue(768U + myUnique, w);
                            ++myUnique;
                        }
                    }
                    if (targetBatchBase == 0U && doEmitTile) Wait<HardEvent::MTE3_S>();
                } else {
                    Read(cnt, DstCountsAt(row, start), size);
                    uint32_t myTileTargets = 0;
                    for (uint32_t loc = 0; loc < size; ++loc) {
                        if (cnt.GetValue(loc) > 0) {
                            if (subWorkers == 1U || (globalTargetIdx % subWorkers == subId)) {
                                if (mySeen >= targetBatchBase && mySeen < targetBatchBase + 512U) {
                                    iswork.SetValue(1280U + myTileTargets, static_cast<int32_t>(loc));
                                    ++myTileTargets;
                                } else if (mySeen >= targetBatchBase + 512U) {
                                    hasMore = true;
                                }
                                ++mySeen;
                            }
                            ++globalTargetIdx;
                        }
                    }
                    if (myTileTargets > 0 && !nonFinite) {
                        Read(vals, x[base + start], size);
                        for (uint32_t t = 0; t < myTileTargets; ++t) {
                            const uint32_t loc = static_cast<uint32_t>(iswork.GetValue(1280U + t));
                            const int32_t w = cnt.GetValue(loc);
                            const float sc = InputValue<T>::Read(vals.GetValue(loc));
                            if (!Finite(sc)) { nonFinite = true; break; }
                            swork.SetValue(256U + myUnique, sc);
                            iswork.SetValue(768U + myUnique, w);
                            ++myUnique;
                        }
                    }
                }
            }
            if (nonFinite) return false;
            if (targetBatchBase == 0U) {
                totalGlobalTargets = globalTargetIdx;
                totalMyTargets = mySeen;
                if (totalGlobalTargets == 0 || totalGlobalTargets == p->classes) { outRowSum = 0.0f; return true; }
            }
            if (myUnique == 0U) break;

            for (uint32_t start = 0; start < p->classes; start += tile) {
                const uint32_t size = Size(start);
                if (canReadBack) {
                    const DataCopyPadExtParams<int32_t> padC{false, 0, 0, 0};
                    const DataCopyExtParams rdC{1, static_cast<uint32_t>(size * 4), 0, 0, 0};
                    const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
                    const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
                    Wait<HardEvent::S_MTE2>();
                    DataCopyPad(cnt, DstCountsAt(row, start), rdC, padC);
                    DataCopyPad(vals, x[base + start], rdX, padX);
                    Wait<HardEvent::MTE2_V>();
                } else {
                    uint32_t tmpEnd = end;
                    Histogram(row, start, size, tmpEnd);
                    const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
                    const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
                    Wait<HardEvent::S_MTE2>();
                    DataCopyPad(vals, x[base + start], rdX, padX);
                    Wait<HardEvent::MTE2_V>();
                }
                LocalTensor<float> x32;
                if constexpr (sizeof(T) == 4) {
                    x32 = vals.template ReinterpretCast<float>();
                } else {
                    x32 = x32Buf.Get<float>();
                    CastXToFp32(x32, vals, size);
                    PipeBarrier<PIPE_V>();
                }
                Duplicate(acc, 0.0f, size);
                Adds(shifted, x32, 1.0f, size);
                PipeBarrier<PIPE_V>();
                for (uint32_t i = 0; i < myUnique; ++i) {
                    const float score = swork.GetValue(256U + i);
                    const int32_t w = iswork.GetValue(768U + i);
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
                Cast(mask, cnt, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                Mins(mask, mask, 1.0f, size);
                PipeBarrier<PIPE_V>();
                Adds(mask, mask, -1.0f, size);
                PipeBarrier<PIPE_V>();
                Muls(mask, mask, -1.0f, size);
                PipeBarrier<PIPE_V>();
                Mul(acc, acc, mask, size);
                PipeBarrier<PIPE_V>();
                const float tileSum = VecSum1D(acc, swork, size);
                if (!Finite(tileSum)) return false;
                rowTotal += tileSum;
            }
            if (!hasMore || targetBatchBase + 512U >= totalMyTargets) break;
        }
        if (!Finite(rowTotal)) return false;
        outRowSum = rowTotal;
        return true;
    }


    // Hardware Sort32 + 4-way MrgSort ping-pong: sorts sizePad32 (multiple of 32, <= 4096) descending by float key.
    // Returns true if final sorted 8-byte (float key, uint32_t payload) pairs reside in sortA, false if in sortB.
    __aicore__ inline bool SortPairs32(LocalTensor<float> sortA, LocalTensor<float> sortB,
                                       LocalTensor<float> keys, LocalTensor<uint32_t> payload,
                                       uint32_t sizePad32) {
        const int32_t nBlocks = static_cast<int32_t>(sizePad32 >> 5);
        Sort32<float>(sortA, keys, payload, nBlocks);
        PipeBarrier<PIPE_V>();
        uint32_t runLen = 32U;
        uint32_t numRuns = sizePad32 >> 5;
        bool inA = true;
        while (numRuns > 1U) {
            LocalTensor<float> src = inA ? sortA : sortB;
            LocalTensor<float> dst = inA ? sortB : sortA;
            const uint32_t lastLen = sizePad32 - (numRuns - 1U) * runLen;
            uint32_t fullGroups = numRuns >> 2;
            if ((numRuns & 3U) == 0U && lastLen < runLen) --fullGroups;
            if (fullGroups > 0U) {
                MrgSortSrcList<float> sList;
                sList.src1 = src[0];
                sList.src2 = src[runLen * 2U];
                sList.src3 = src[runLen * 4U];
                sList.src4 = src[runLen * 6U];
                MrgSort4Info info;
                info.elementLengths[0] = static_cast<uint16_t>(runLen);
                info.elementLengths[1] = static_cast<uint16_t>(runLen);
                info.elementLengths[2] = static_cast<uint16_t>(runLen);
                info.elementLengths[3] = static_cast<uint16_t>(runLen);
                info.ifExhaustedSuspension = false;
                info.validBit = 15U;
                info.repeatTimes = static_cast<uint8_t>(fullGroups);
                MrgSort<float>(dst, sList, info);
            }
            const uint32_t doneRuns = fullGroups << 2;
            const uint32_t remRuns = numRuns - doneRuns;
            if (remRuns > 0U) {
                const uint32_t baseFloat = doneRuns * runLen * 2U;
                if (remRuns == 1U) {
                    Adds(dst.template ReinterpretCast<int32_t>()[baseFloat],
                         src.template ReinterpretCast<int32_t>()[baseFloat],
                         int32_t(0), lastLen * 2U);
                } else {
                    MrgSortSrcList<float> sList;
                    sList.src1 = src[baseFloat];
                    sList.src2 = src[baseFloat + runLen * 2U];
                    sList.src3 = src[baseFloat];
                    sList.src4 = src[baseFloat];
                    MrgSort4Info info;
                    info.ifExhaustedSuspension = false;
                    info.repeatTimes = 1U;
                    if (remRuns == 2U) {
                        info.elementLengths[0] = static_cast<uint16_t>(runLen);
                        info.elementLengths[1] = static_cast<uint16_t>(lastLen);
                        info.elementLengths[2] = 0U;
                        info.elementLengths[3] = 0U;
                        info.validBit = 3U;
                    } else if (remRuns == 3U) {
                        sList.src3 = src[baseFloat + runLen * 4U];
                        info.elementLengths[0] = static_cast<uint16_t>(runLen);
                        info.elementLengths[1] = static_cast<uint16_t>(runLen);
                        info.elementLengths[2] = static_cast<uint16_t>(lastLen);
                        info.elementLengths[3] = 0U;
                        info.validBit = 7U;
                    } else {
                        sList.src3 = src[baseFloat + runLen * 4U];
                        sList.src4 = src[baseFloat + runLen * 6U];
                        info.elementLengths[0] = static_cast<uint16_t>(runLen);
                        info.elementLengths[1] = static_cast<uint16_t>(runLen);
                        info.elementLengths[2] = static_cast<uint16_t>(runLen);
                        info.elementLengths[3] = static_cast<uint16_t>(lastLen);
                        info.validBit = 15U;
                    }
                    MrgSort<float>(dst[baseFloat], sList, info);
                }
            }
            PipeBarrier<PIPE_V>();
            inA = !inA;
            runLen <<= 2;
            numRuns = (numRuns + 3U) >> 2;
        }
        return inA;
    }

    // Exact descending linear prefix-sum over sorted (key, w) pairs:
    // Non-target (w == 0): key = x_j + 1 -> cntA += 1, sumA += key
    // Target (w > 0):      key = x_l     -> total += w * (sumA - cntA * key)
    // Padding (w == 0x80000000U): skipped.
    __aicore__ inline bool EvalSortedRow(LocalTensor<float> sortedF, uint32_t sizePad32, float& outRowSum) {
        auto sortedU = sortedF.template ReinterpretCast<uint32_t>();
        float cntA = 0.0f;
        float sumA = 0.0f, sumAC = 0.0f;
        float total = 0.0f, totalC = 0.0f;
        for (uint32_t i = 0; i < sizePad32; ++i) {
            const uint32_t w = sortedU.GetValue(i * 2U + 1U);
            if (w == 0x80000000U) continue;
            const float key = sortedF.GetValue(i * 2U);
            if (w == 0U) {
                cntA += 1.0f;
                const float y = key - sumAC;
                const float t = sumA + y;
                sumAC = (t - sumA) - y;
                sumA = t;
            } else {
                const float diff = sumA - cntA * key;
                if (diff > 0.0f) {
                    const float term = static_cast<float>(static_cast<int32_t>(w)) * diff;
                    const float y = term - totalC;
                    const float t = total + y;
                    totalC = (t - total) - y;
                    total = t;
                }
            }
        }
        if (!Finite(sumA) || !Finite(total)) return false;
        outRowSum = total;
        return true;
    }


    // 100% Vectorized O(C log C) prefix-sum evaluation after SortPairs32:
    // Uses Extract -> Cast/Mins/Mul -> 2D CumSum(B, 64) -> WholeReduceSum -> 64-elem block scan -> Brcb+Add -> VecSum1D.
    // ZERO O(C) scalar loop! Zero extra UB (reuses pairBufA, pairBufB, countsBuf, x32, sumWorkBuf).
    __aicore__ inline bool EvalSortedRowVec(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                            LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                            LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                            float& outRowSum) {
        auto keyVec = otherPair;
        auto wf = otherPair[pairStride];
        auto wU32 = cntBuf.template ReinterpretCast<uint32_t>();
        Extract(keyVec, wU32, sortedF, sizePad64 >> 5);
        if (size < sizePad64) {
            Wait<HardEvent::V_S>();
            for (uint32_t i = size; i < sizePad64; ++i) {
                if (wU32.GetValue(i) != 0U) return false;
                keyVec.SetValue(i, 0.0f);
            }
            Wait<HardEvent::S_V>();
        } else {
            PipeBarrier<PIPE_V>();
        }
        // sortedF[0..pairStride-1] and sortedF[pairStride..2*pairStride-1] are now completely free!
        auto s0 = sortedF;
        auto s1 = sortedF[pairStride];
        Cast(wf, cntBuf, RoundMode::CAST_NONE, sizePad64);
        PipeBarrier<PIPE_V>();
        Mins(s0, wf, 1.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Adds(s0, s0, -1.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Muls(s0, s0, -1.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Mul(s1, keyVec, s0, sizePad64);
        PipeBarrier<PIPE_V>();

        // 2D Blocked Prefix Sum over [B, 64] where B = sizePad64 / 64 <= 64
        const uint32_t B = sizePad64 >> 6;
        auto prefNT = cntBuf.template ReinterpretCast<float>();
        auto prefSumA = x32Reuse;
        auto dummyLast = swork[640U];
        const CumSumInfo csInfo{B, 64U};
        CumSum<float>(prefNT, dummyLast, s0, csInfo);
        CumSum<float>(prefSumA, dummyLast, s1, csInfo);
        PipeBarrier<PIPE_V>();

        if (B > 1U) {
            auto blkNT = swork;
            auto blkSumA = swork[64U];
            auto brcTmp = swork[128U];
            WholeReduceSum(blkNT, s0, 64, static_cast<int32_t>(B), 1, 1, 8);
            WholeReduceSum(blkSumA, s1, 64, static_cast<int32_t>(B), 1, 1, 8);
            Wait<HardEvent::V_S>();
            float runNT = 0.0f, runSum = 0.0f, runSumC = 0.0f;
            for (uint32_t b = 0; b < B; ++b) {
                const float c = blkNT.GetValue(b);
                const float s = blkSumA.GetValue(b);
                blkNT.SetValue(b, runNT);
                blkSumA.SetValue(b, runSum);
                runNT += c;
                const float y = s - runSumC;
                const float t = runSum + y;
                runSumC = (t - runSum) - y;
                runSum = t;
            }
            const uint8_t bRep = static_cast<uint8_t>((B + 7U) >> 3);
            Wait<HardEvent::S_V>();
            Brcb(brcTmp, blkNT, bRep, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            Add(prefNT, prefNT, brcTmp, 64, static_cast<uint8_t>(B), BinaryRepeatParams{1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
            Brcb(brcTmp, blkSumA, bRep, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            Add(prefSumA, prefSumA, brcTmp, 64, static_cast<uint8_t>(B), BinaryRepeatParams{1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
        }

        // loss = wf * max(0, prefSumA - prefNT * keyVec)
        Mul(s0, prefNT, keyVec, sizePad64);
        PipeBarrier<PIPE_V>();
        Sub(s0, prefSumA, s0, sizePad64);
        PipeBarrier<PIPE_V>();
        Maxs(s0, s0, 0.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Mul(s0, s0, wf, sizePad64);
        PipeBarrier<PIPE_V>();
        const float total = VecSum1D(s0, swork, sizePad64);
        if (!Finite(total)) return false;
        outRowSum = total;
        return true;
    }

    // Ultra-fast vectorized Row using pulled-out non-target mask + WholeReduceSum!
    // Supports up to 512 unique targets without O(C) cnt scan, and overlaps Cast+Adds with label scan!
    __aicore__ inline bool RowFast(uint64_t row, float& outRowSum, bool emit,
                                   uint32_t subId = 0, uint32_t subWorkers = 1) {
        const uint64_t base = row * p->classes;
        const uint32_t size = static_cast<uint32_t>(p->classes);
        if (size > tile) {
            return RowFastMultiTile(row, outRowSum, emit, subId, subWorkers);
        }
        if (size < 16U) {
            return false;
        }
        auto cnt = countsBuf.Get<int32_t>();
        auto vals = xBuf.Get<T>();
        auto lbuf = labelsBuf.Get<int32_t>();
        auto shifted = GetOthers();
        auto mask = GetMask();
        auto work = GetWork();
        auto acc = GetAcc();
        auto swork = sumWorkBuf.Get<float>();
        auto iswork = sumWorkBuf.Get<int32_t>();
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
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[base], rdX, padX);
        if (firstLabels > 0) {
            const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
            const DataCopyExtParams rdL{1, static_cast<uint32_t>(firstLabels * 4), 0, 0, 0};
            DataCopyPad(lbuf, labels[row * p->labels], rdL, padL);
        }
        Wait<HardEvent::MTE2_V>();
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) {
            x32 = vals.template ReinterpretCast<float>();
        } else {
            x32 = x32Buf.Get<float>();
            CastXToFp32(x32, vals, size);
            PipeBarrier<PIPE_V>();
        }
        Wait<HardEvent::V_S>();
        Wait<HardEvent::MTE2_S>();

        // 4x-unrolled histogram: hides UB load latency and stops tracking uniq list once past sort threshold!
        uint16_t uniqStack[64];
        uint32_t numUnique = 0;
        uint32_t totalUnique = 0;
        bool listComplete = true;
        const uint32_t trackCap = (size >= 64U) ? (16U * subWorkers + 4U) : 512U;
        const uint32_t effCap = (trackCap < 512U) ? trackCap : 512U;
        uint32_t end = static_cast<uint32_t>(p->labels);
        for (uint32_t pos = 0; pos < end;) {
            const uint32_t n = (pos == 0) ? firstLabels : ((end - pos < kLabelChunk) ? (end - pos) : kLabelChunk);
            if (pos > 0) Read(lbuf, labels[row * p->labels + pos], n);
            bool hitNeg = false;
            uint32_t i = 0;
            for (; i + 4U <= n; i += 4U) {
                const int32_t k0 = lbuf.GetValue(i);
                const int32_t k1 = lbuf.GetValue(i + 1U);
                const int32_t k2 = lbuf.GetValue(i + 2U);
                const int32_t k3 = lbuf.GetValue(i + 3U);
                if ((k0 | k1 | k2 | k3) < 0) break;
                const uint32_t u0 = static_cast<uint32_t>(k0);
                if (u0 < size) {
                    const int32_t p0 = cnt.GetValue(u0);
                    cnt.SetValue(u0, p0 + 1);
                    if (p0 == 0) {
                        mask.SetValue(u0, 0.0f);
                        ++totalUnique;
                        if (numUnique < 64U) uniqStack[numUnique++] = static_cast<uint16_t>(u0);
                        else if (numUnique < effCap) iswork.SetValue(256U + numUnique++, static_cast<int32_t>(u0));
                        else listComplete = false;
                    }
                }
                const uint32_t u1 = static_cast<uint32_t>(k1);
                if (u1 < size) {
                    const int32_t p1 = cnt.GetValue(u1);
                    cnt.SetValue(u1, p1 + 1);
                    if (p1 == 0) {
                        mask.SetValue(u1, 0.0f);
                        ++totalUnique;
                        if (numUnique < 64U) uniqStack[numUnique++] = static_cast<uint16_t>(u1);
                        else if (numUnique < effCap) iswork.SetValue(256U + numUnique++, static_cast<int32_t>(u1));
                        else listComplete = false;
                    }
                }
                const uint32_t u2 = static_cast<uint32_t>(k2);
                if (u2 < size) {
                    const int32_t p2 = cnt.GetValue(u2);
                    cnt.SetValue(u2, p2 + 1);
                    if (p2 == 0) {
                        mask.SetValue(u2, 0.0f);
                        ++totalUnique;
                        if (numUnique < 64U) uniqStack[numUnique++] = static_cast<uint16_t>(u2);
                        else if (numUnique < effCap) iswork.SetValue(256U + numUnique++, static_cast<int32_t>(u2));
                        else listComplete = false;
                    }
                }
                const uint32_t u3 = static_cast<uint32_t>(k3);
                if (u3 < size) {
                    const int32_t p3 = cnt.GetValue(u3);
                    cnt.SetValue(u3, p3 + 1);
                    if (p3 == 0) {
                        mask.SetValue(u3, 0.0f);
                        ++totalUnique;
                        if (numUnique < 64U) uniqStack[numUnique++] = static_cast<uint16_t>(u3);
                        else if (numUnique < effCap) iswork.SetValue(256U + numUnique++, static_cast<int32_t>(u3));
                        else listComplete = false;
                    }
                }
            }
            for (; i < n; ++i) {
                const int32_t k = lbuf.GetValue(i);
                if (k < 0) { end = pos + i; hitNeg = true; break; }
                const uint32_t idx = static_cast<uint32_t>(k);
                if (idx < size) {
                    const int32_t prev = cnt.GetValue(idx);
                    if (prev == 0) {
                        mask.SetValue(idx, 0.0f);
                        ++totalUnique;
                        if (numUnique < 64U) uniqStack[numUnique++] = static_cast<uint16_t>(idx);
                        else if (numUnique < effCap) iswork.SetValue(256U + numUnique++, static_cast<int32_t>(idx));
                        else listComplete = false;
                    }
                    cnt.SetValue(idx, prev + 1);
                }
            }
            if (hitNeg) break;
            pos += n;
        }

        const uint32_t nonTargets = size - totalUnique;
        const uint32_t minUT = (totalUnique < nonTargets) ? totalUnique : nonTargets;
        const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
        const bool useSortPath = (totalUnique > 0U && nonTargets > 0U &&
                                  size >= 64U && sizePad64 <= 4096U && sizePad64 <= pairStride &&
                                  minUT > 16U * subWorkers);
        if (useSortPath && subId == 0 && size < sizePad64) {
            for (uint32_t i = size; i < sizePad64; ++i) {
                cnt.SetValue(i, 0);
            }
        }

        // Emit counts via MTE3 asynchronously (cnt[0..size-1] is NEVER modified until after MTE3_S wait!).
        const bool doEmit = emit && (subId == 0);
        if (doEmit) {
            Wait<HardEvent::S_MTE3>();
            EmitCountsRange(row, 0, cnt, size);
        }

        if (totalUnique == 0 || totalUnique == size) {
            outRowSum = 0.0f;
            if (doEmit) Wait<HardEvent::MTE3_S>();
            return true;
        }

        // O(C log C) Hardware Sort32 + MrgSort + 100% Vectorized 2D CumSum Prefix Sum!
        if (useSortPath) {
            if (subWorkers > 1U && subId > 0U) {
                outRowSum = 0.0f;
                return true;
            }
            Wait<HardEvent::S_V>();
            const float xCheckSum = VecSum1D(x32, swork, size);
            if (!Finite(xCheckSum)) {
                if (doEmit) Wait<HardEvent::MTE3_S>();
                return false;
            }
            auto sortA = pairBufA.Get<float>();
            auto sortB = pairBufB.Get<float>();
            Add(sortB, x32, mask, size);
            if (size < sizePad64) {
                Wait<HardEvent::V_S>();
                for (uint32_t i = size; i < sizePad64; ++i) {
                    sortB.SetValue(i, -3.4028234e38f);
                }
                Wait<HardEvent::S_V>();
            } else {
                PipeBarrier<PIPE_V>();
            }
            auto cntU32 = cnt.template ReinterpretCast<uint32_t>();
            const bool inA = SortPairs32(sortA, sortB, sortB, cntU32, sizePad64);
            // Wait for MTE3 counts store to finish before Extract reuses countsBuf!
            if (doEmit) {
                Wait<HardEvent::MTE3_S>(); Wait<HardEvent::S_V>();
            }
            return EvalSortedRowVec(inA ? sortA : sortB, inA ? sortB : sortA,
                                    cnt, x32, swork, size, sizePad64, outRowSum);
        }

        // Fast dual path when almost all classes are targets (<= 16 non-targets, e.g. 8x256_u255):
        if (nonTargets <= 16U && totalUnique > 16U && size < 64U) {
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

        // Vectorized DUAL path when nonTargets < totalUnique:
        // Contiguous [jStart, jEnd) split across subWorkers -> O(C / subWorkers) scan!
        // negX = -x32 and weightF = float(cnt) pulled OUTSIDE -> zero Muls(w) inside loop!
        if (nonTargets < totalUnique) {
            bool anyNonFiniteDual = false;
            float ntShiftedStack[64];
            uint32_t myNtCount = 0;
            uint32_t ntIdx = 0;
            uint32_t resumeJ = size;
            for (uint32_t j = 0; j < size; ++j) {
                if (cnt.GetValue(j) != 0) continue;
                if (subWorkers == 1 || (ntIdx % subWorkers == subId)) {
                    if (myNtCount < 512U) {
                        const float sh = x32.GetValue(j) + 1.0f;
                        if (!Finite(sh)) { anyNonFiniteDual = true; break; }
                        if (myNtCount < 64U) ntShiftedStack[myNtCount] = sh;
                        else swork.SetValue(768U + myNtCount, sh);
                        ++myNtCount;
                    } else {
                        resumeJ = j;
                        break;
                    }
                }
                ++ntIdx;
            }
            if (anyNonFiniteDual) {
                if (doEmit) Wait<HardEvent::MTE3_S>();
                return false;
            }
            Wait<HardEvent::S_V>();
            Duplicate(acc, 0.0f, size);
            Muls(shifted, x32, -1.0f, size);
            Cast(mask, cnt, RoundMode::CAST_NONE, size);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < myNtCount; ++i) {
                const float sh = (i < 64U) ? ntShiftedStack[i] : swork.GetValue(768U + i);
                Adds(work, shifted, sh, size);
                PipeBarrier<PIPE_V>();
                Maxs(work, work, 0.0f, size);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, work, size);
                PipeBarrier<PIPE_V>();
            }
            if (resumeJ < size) {
                for (uint32_t j = resumeJ; j < size; ++j) {
                    if (cnt.GetValue(j) != 0) continue;
                    if (subWorkers == 1 || (ntIdx % subWorkers == subId)) {
                        const float sh = x32.GetValue(j) + 1.0f;
                        if (!Finite(sh)) { anyNonFiniteDual = true; break; }
                        Adds(work, shifted, sh, size);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, size);
                        PipeBarrier<PIPE_V>();
                        Add(acc, acc, work, size);
                        PipeBarrier<PIPE_V>();
                    }
                    ++ntIdx;
                }
            }
            if (doEmit) Wait<HardEvent::MTE3_S>();
            if (anyNonFiniteDual) return false;
            Mul(acc, acc, mask, size);
            PipeBarrier<PIPE_V>();
            const float sumVal = VecSum1D(acc, swork, size);
            if (!Finite(sumVal)) return false;
            outRowSum = sumVal;
            return true;
        }

        // Pre-cache my sub-worker's target scores & weights (stack for <=64, sumWorkBuf for 65..512).
        bool anyNonFinite = false;
        float cachedScores[64];
        int32_t cachedWeights[64];
        uint32_t myCount = 0;
        if (listComplete) {
            for (uint32_t i = subId; i < numUnique; i += subWorkers) {
                const uint32_t l = (i < 64U) ? static_cast<uint32_t>(uniqStack[i])
                                             : static_cast<uint32_t>(iswork.GetValue(256U + i));
                const float sc = x32.GetValue(l);
                if (!Finite(sc)) { anyNonFinite = true; break; }
                const int32_t w = cnt.GetValue(l);
                if (myCount < 64U) {
                    cachedScores[myCount] = sc;
                    cachedWeights[myCount] = w;
                } else {
                    swork.SetValue(768U + myCount, sc);
                    iswork.SetValue(1280U + myCount, w);
                }
                ++myCount;
            }
            if (anyNonFinite) {
                if (doEmit) Wait<HardEvent::MTE3_S>();
                return false;
            }
        }

        Wait<HardEvent::S_V>();
        Duplicate(acc, 0.0f, size);
        Adds(shifted, x32, 1.0f, size);
        PipeBarrier<PIPE_V>();
        if (listComplete) {
            for (uint32_t i = 0; i < myCount; ++i) {
                const float score = (i < 64U) ? cachedScores[i] : swork.GetValue(768U + i);
                const int32_t w = (i < 64U) ? cachedWeights[i] : iswork.GetValue(1280U + i);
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
        if (totalUnique > 512U) {
            Cast(mask, cnt, RoundMode::CAST_NONE, size);
            PipeBarrier<PIPE_V>();
            Mins(mask, mask, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Adds(mask, mask, -1.0f, size);
            PipeBarrier<PIPE_V>();
            Muls(mask, mask, -1.0f, size);
            PipeBarrier<PIPE_V>();
        }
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
        return sizeof(T) == 2 && Narrow(val * 0.999999f) != Narrow(val * 1.000001f);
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
        auto buf = pairBufB.Get<uint32_t>();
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

    __aicore__ inline void EvalBatchRowExact(uint32_t row, uint32_t classes, uint32_t cStride,
                                             LocalTensor<int32_t> cnt, LocalTensor<float> x32All,
                                             LocalTensor<float> other, MarginSum& dst) {
        const uint32_t base = row * classes;
        const uint32_t sBase = row * cStride;
        uint32_t n = 0;
        for (uint32_t j = 0; j < classes; ++j)
            if (!cnt.GetValue(base + j)) other.SetValue(n++, x32All.GetValue(sBase + j) + 1.0f);
        for (uint32_t j = 0; j < classes; ++j) {
            const int32_t w = cnt.GetValue(base + j);
            if (w) PairsScalar(dst, n, x32All.GetValue(sBase + j), w);
        }
    }


    // Parallel 512B-disjoint Gather of wsY -> flat GM y across all workers (8x faster on large-N reduction==NONE!)
    __aicore__ inline void ParallelGatherYFromWs(uint32_t id, uint32_t workers, GM_ADDR yp,
                                                 uint64_t ySlotElems, uint64_t baseG, uint64_t extraG,
                                                 uint64_t rowUnit, uint32_t bufElems) {
        const uint64_t totalRows = p->rows;
        const uint64_t totalBytes = totalRows * sizeof(T);
        const uint64_t bias = reinterpret_cast<uint64_t>(yp) & 511ULL;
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
        const uint64_t beginIdx = beginByte / sizeof(T);
        const uint64_t endIdx = endByte / sizeof(T);
        const uint32_t capElems = bufElems * (4U / sizeof(T));
        const uint64_t splitThresholdG = extraG * (baseG + 1ULL);

        for (uint64_t pos = beginIdx; pos < endIdx; pos += capElems) {
            const uint32_t n = (endIdx - pos < capElems) ? static_cast<uint32_t>(endIdx - pos) : capElems;
            // Find first and last worker overlapping [pos, pos + n)
            const uint64_t g0 = pos / rowUnit;
            const uint64_t g1 = (pos + n - 1ULL) / rowUnit;
            const uint32_t wFirst = static_cast<uint32_t>(
                (g0 < splitThresholdG) ? (g0 / (baseG + 1ULL)) : (extraG + (g0 - splitThresholdG) / baseG));
            uint32_t wLast = static_cast<uint32_t>(
                (g1 < splitThresholdG) ? (g1 / (baseG + 1ULL)) : (extraG + (g1 - splitThresholdG) / baseG));
            if (wLast >= workers) wLast = workers - 1U;
            const uint32_t wn = wLast - wFirst + 1U;

            if (uint64_t(wn) * ySlotElems <= capElems) {
                // Single batched Read for all overlapping workers!
                if constexpr (sizeof(T) == 4) {
                    auto rdB = GetWork();
                    auto pkB = GetAcc();
                    Read(rdB, wsY32[uint64_t(wFirst) * ySlotElems], wn * static_cast<uint32_t>(ySlotElems));
                    for (uint32_t dw = 0; dw < wn; ++dw) {
                        const uint32_t w = wFirst + dw;
                        const uint64_t wgStart = w * baseG + (w < extraG ? w : extraG);
                        const uint64_t wgCount = baseG + (w < extraG ? 1 : 0);
                        const uint64_t wrStart = wgStart * rowUnit;
                        uint64_t wrEnd = (wgStart + wgCount) * rowUnit;
                        if (wrEnd > totalRows) wrEnd = totalRows;
                        const uint64_t lo = (wrStart > pos) ? wrStart : pos;
                        const uint64_t hi = (wrEnd < pos + n) ? wrEnd : (pos + n);
                        if (lo >= hi) continue;
                        const uint32_t sOff = dw * static_cast<uint32_t>(ySlotElems) + static_cast<uint32_t>(lo - wrStart);
                        const uint32_t dOff = static_cast<uint32_t>(lo - pos);
                        const uint32_t cnt = static_cast<uint32_t>(hi - lo);
                        for (uint32_t k = 0; k < cnt; ++k) pkB.SetValue(dOff + k, rdB.GetValue(sOff + k));
                    }
                    Write(y32[pos], pkB, n);
                } else {
                    auto rdB = pairBufB.Get<uint16_t>();
                    auto pkB = pairBufB.Get<uint16_t>()[pairStride * 2U];
                    Read(rdB, wsY16[uint64_t(wFirst) * ySlotElems], wn * static_cast<uint32_t>(ySlotElems));
                    for (uint32_t dw = 0; dw < wn; ++dw) {
                        const uint32_t w = wFirst + dw;
                        const uint64_t wgStart = w * baseG + (w < extraG ? w : extraG);
                        const uint64_t wgCount = baseG + (w < extraG ? 1 : 0);
                        const uint64_t wrStart = wgStart * rowUnit;
                        uint64_t wrEnd = (wgStart + wgCount) * rowUnit;
                        if (wrEnd > totalRows) wrEnd = totalRows;
                        const uint64_t lo = (wrStart > pos) ? wrStart : pos;
                        const uint64_t hi = (wrEnd < pos + n) ? wrEnd : (pos + n);
                        if (lo >= hi) continue;
                        const uint32_t sOff = dw * static_cast<uint32_t>(ySlotElems) + static_cast<uint32_t>(lo - wrStart);
                        const uint32_t dOff = static_cast<uint32_t>(lo - pos);
                        const uint32_t cnt = static_cast<uint32_t>(hi - lo);
                        for (uint32_t k = 0; k < cnt; ++k) pkB.SetValue(dOff + k, rdB.GetValue(sOff + k));
                    }
                    Write(y16[pos], pkB, n);
                }
            } else {
                // Batched multi-worker Read (batchW = capElems / ySlotElems) packed into ONE Write!
                const uint32_t batchW = (ySlotElems <= capElems && ySlotElems > 0) ? static_cast<uint32_t>(capElems / ySlotElems) : 0U;
                if constexpr (sizeof(T) == 4) {
                    auto rdB = GetWork();
                    auto pkB = GetAcc();
                    if (batchW >= 2U) {
                        for (uint32_t w0 = wFirst; w0 <= wLast; w0 += batchW) {
                            const uint32_t bw = (wLast - w0 + 1U < batchW) ? (wLast - w0 + 1U) : batchW;
                            Read(rdB, wsY32[uint64_t(w0) * ySlotElems], bw * static_cast<uint32_t>(ySlotElems));
                            for (uint32_t dw = 0; dw < bw; ++dw) {
                                const uint32_t w = w0 + dw;
                                const uint64_t wgStart = w * baseG + (w < extraG ? w : extraG);
                                const uint64_t wgCount = baseG + (w < extraG ? 1 : 0);
                                const uint64_t wrStart = wgStart * rowUnit;
                                uint64_t wrEnd = (wgStart + wgCount) * rowUnit;
                                if (wrEnd > totalRows) wrEnd = totalRows;
                                const uint64_t lo = (wrStart > pos) ? wrStart : pos;
                                const uint64_t hi = (wrEnd < pos + n) ? wrEnd : (pos + n);
                                if (lo >= hi) continue;
                                const uint32_t sOff = dw * static_cast<uint32_t>(ySlotElems) + static_cast<uint32_t>(lo - wrStart);
                                const uint32_t dOff = static_cast<uint32_t>(lo - pos);
                                const uint32_t cnt = static_cast<uint32_t>(hi - lo);
                                for (uint32_t k = 0; k < cnt; ++k) pkB.SetValue(dOff + k, rdB.GetValue(sOff + k));
                            }
                        }
                    } else {
                        for (uint32_t w = wFirst; w <= wLast; ++w) {
                            const uint64_t wgStart = w * baseG + (w < extraG ? w : extraG);
                            const uint64_t wgCount = baseG + (w < extraG ? 1 : 0);
                            const uint64_t wrStart = wgStart * rowUnit;
                            uint64_t wrEnd = (wgStart + wgCount) * rowUnit;
                            if (wrEnd > totalRows) wrEnd = totalRows;
                            const uint64_t lo = (wrStart > pos) ? wrStart : pos;
                            const uint64_t hi = (wrEnd < pos + n) ? wrEnd : (pos + n);
                            if (lo >= hi) continue;
                            const uint32_t cnt = static_cast<uint32_t>(hi - lo);
                            Read(rdB, wsY32[uint64_t(w) * ySlotElems + (lo - wrStart)], cnt);
                            const uint32_t dOff = static_cast<uint32_t>(lo - pos);
                            for (uint32_t k = 0; k < cnt; ++k) pkB.SetValue(dOff + k, rdB.GetValue(k));
                        }
                    }
                    Write(y32[pos], pkB, n);
                } else {
                    auto rdB = pairBufB.Get<uint16_t>();
                    auto pkB = pairBufB.Get<uint16_t>()[pairStride * 2U];
                    if (batchW >= 2U) {
                        for (uint32_t w0 = wFirst; w0 <= wLast; w0 += batchW) {
                            const uint32_t bw = (wLast - w0 + 1U < batchW) ? (wLast - w0 + 1U) : batchW;
                            Read(rdB, wsY16[uint64_t(w0) * ySlotElems], bw * static_cast<uint32_t>(ySlotElems));
                            for (uint32_t dw = 0; dw < bw; ++dw) {
                                const uint32_t w = w0 + dw;
                                const uint64_t wgStart = w * baseG + (w < extraG ? w : extraG);
                                const uint64_t wgCount = baseG + (w < extraG ? 1 : 0);
                                const uint64_t wrStart = wgStart * rowUnit;
                                uint64_t wrEnd = (wgStart + wgCount) * rowUnit;
                                if (wrEnd > totalRows) wrEnd = totalRows;
                                const uint64_t lo = (wrStart > pos) ? wrStart : pos;
                                const uint64_t hi = (wrEnd < pos + n) ? wrEnd : (pos + n);
                                if (lo >= hi) continue;
                                const uint32_t sOff = dw * static_cast<uint32_t>(ySlotElems) + static_cast<uint32_t>(lo - wrStart);
                                const uint32_t dOff = static_cast<uint32_t>(lo - pos);
                                const uint32_t cnt = static_cast<uint32_t>(hi - lo);
                                for (uint32_t k = 0; k < cnt; ++k) pkB.SetValue(dOff + k, rdB.GetValue(sOff + k));
                            }
                        }
                    } else {
                        for (uint32_t w = wFirst; w <= wLast; ++w) {
                            const uint64_t wgStart = w * baseG + (w < extraG ? w : extraG);
                            const uint64_t wgCount = baseG + (w < extraG ? 1 : 0);
                            const uint64_t wrStart = wgStart * rowUnit;
                            uint64_t wrEnd = (wgStart + wgCount) * rowUnit;
                            if (wrEnd > totalRows) wrEnd = totalRows;
                            const uint64_t lo = (wrStart > pos) ? wrStart : pos;
                            const uint64_t hi = (wrEnd < pos + n) ? wrEnd : (pos + n);
                            if (lo >= hi) continue;
                            const uint32_t cnt = static_cast<uint32_t>(hi - lo);
                            Read(rdB, wsY16[uint64_t(w) * ySlotElems + (lo - wrStart)], cnt);
                            const uint32_t dOff = static_cast<uint32_t>(lo - pos);
                            for (uint32_t k = 0; k < cnt; ++k) pkB.SetValue(dOff + k, rdB.GetValue(k));
                        }
                    }
                    Write(y16[pos], pkB, n);
                }
            }
        }
    }

    // Copy slotted 512B-aligned wsCounts into flat GM counts in disjoint 512B blocks across all workers!
    __aicore__ inline void CopyStagedCountsSlotted(uint32_t id, uint32_t workers, GM_ADDR cp,
                                                   bool intraRow, uint64_t baseG, uint64_t extraG, uint64_t rowUnit) {
        const uint64_t totalElems = p->rows * p->classes;
        const uint64_t totalBytes = totalElems * 4ULL;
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
        auto wrBuf = countsBuf.Get<int32_t>();
        auto rdBuf = pairBufB.Get<int32_t>();
        const uint64_t C = p->classes;
        const uint64_t splitThresholdG = extraG * (baseG + 1ULL);

        for (uint64_t pos = beginIdx; pos < endIdx; pos += tile) {
            const uint32_t n = (endIdx - pos < tile) ? static_cast<uint32_t>(endIdx - pos) : tile;
            uint32_t filled = 0;
            while (filled < n) {
                const uint64_t cur = pos + filled;
                const uint64_t r = cur / C;
                const uint64_t col = cur % C;
                uint64_t srcOff = 0;
                uint64_t avail = 0;
                if (intraRow) {
                    srcOff = r * countSlotElems + col;
                    avail = C - col;
                } else {
                    uint64_t ow = 0;
                    uint64_t owStart = 0;
                    uint64_t owEnd = 0;
                    const uint64_t g = r / rowUnit;
                    if (g < splitThresholdG) {
                        ow = g / (baseG + 1ULL);
                        owStart = ow * (baseG + 1ULL) * rowUnit;
                        owEnd = owStart + (baseG + 1ULL) * rowUnit;
                    } else {
                        ow = extraG + (g - splitThresholdG) / baseG;
                        owStart = (splitThresholdG + (ow - extraG) * baseG) * rowUnit;
                        owEnd = owStart + baseG * rowUnit;
                    }
                    if (owEnd > p->rows) owEnd = p->rows;
                    srcOff = ow * countSlotElems + (r - owStart) * C + col;
                    avail = (owEnd - r) * C - col;
                }
                const uint32_t take = (n - filled < avail) ? (n - filled) : static_cast<uint32_t>(avail);
                if (filled == 0 && take == n) {
                    // Fast single-DMA path: entire chunk lives contiguously inside one worker slot!
                    const DataCopyExtParams rd{1, static_cast<uint32_t>(take * 4), 0, 0, 0};
                    const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
                    Wait<HardEvent::S_MTE2>();
                    DataCopyPad(wrBuf, wsCounts[srcOff], rd, pad);
                    Wait<HardEvent::MTE2_MTE3>();
                    const DataCopyExtParams wr{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
                    DataCopyPad(counts[pos], wrBuf, wr);
                    Wait<HardEvent::MTE3_S>();
                    filled = n;
                    break;
                } else {
                    Read(rdBuf, wsCounts[srcOff], take);
                    for (uint32_t k = 0; k < take; ++k) wrBuf.SetValue(filled + k, rdBuf.GetValue(k));
                    filled += take;
                    if (filled == n) {
                        Write(counts[pos], wrBuf, n);
                    }
                }
            }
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
        auto shiftedAll = GetOthers();
        auto maskAll = GetMask();
        auto work = GetWork();
        auto accAll = GetAcc();
        auto swork = sumWorkBuf.Get<float>();
        auto out32 = outBuf.Get<float>();
        auto out16 = outBuf.Get<uint16_t>();
        const uint32_t totalElems = chunkRows * classes;
        const uint32_t strideElems = chunkRows * cStride;
        const uint32_t cntAligned = (totalElems + 7U) / 8U * 8U;

        const uint32_t full64 = cStride / 64U;
        const uint32_t tail64 = cStride & 63U;
        const uint32_t stripes = full64 + (tail64 ? 1U : 0U);
        const bool useBrcb = (cStride <= 2040U && chunkRows >= 2U && chunkRows > stripes);
        const uint32_t rowsPad = (chunkRows + 7U) / 8U * 8U;
        const uint32_t tiBatch = 1024U / rowsPad;
        const bool vecMask = (classes == cStride);

        // Overlap vector init (cnt=0, accAll=0.0, swork direct-fill slots=0) with MTE2 reads!
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        const DataCopyExtParams rdX{(classes == cStride || chunkRows == 1) ? uint16_t(1) : static_cast<uint16_t>(chunkRows),
                                    static_cast<uint32_t>(((classes == cStride || chunkRows == 1) ? totalElems : classes) * sizeof(T)),
                                    0, 0, 0};
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(chunkRows * labelCount * 4), 0, 0, 0};
        Duplicate(cnt, int32_t(0), cntAligned);
        if (!vecMask) Duplicate(maskAll, 1.0f, strideElems);
        Duplicate(accAll, 0.0f, strideElems);
        if (useBrcb) {
            Duplicate(swork[4224U], 0.0f, 2048U);
        }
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

        // Stack-tracked Zero-Shuffle scan: ZERO imeta UB writes & ZERO hasDup second pass on useBrcb fast path!
        auto imeta = sumWorkBuf.Get<int32_t>();
        uint16_t rowOff[256];
        uint16_t rowNumT[256];
        uint8_t rowNonFin[256];
        uint16_t stepActiveCnt[128];
        uint8_t stepHasDup[128];
        uint16_t curUniq[128];
        if (useBrcb) {
            for (uint32_t k = 0; k < tiBatch; ++k) { stepActiveCnt[k] = 0U; stepHasDup[k] = 0U; }
        }
        uint32_t uniqCursor = 0;
        bool directOverflow = false;

        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t sBase = row * cStride;
            const uint32_t lbase = row * labelCount;
            if (!vecMask) {
                for (uint32_t j = classes; j < cStride; ++j) maskAll.SetValue(sBase + j, 0.0f);
            }
            rowOff[row] = static_cast<uint16_t>(uniqCursor);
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
                        if (!vecMask) maskAll.SetValue(sBase + ul, 0.0f);
                        const float sc = x32All.GetValue(sBase + ul);
                        if (!Finite(sc)) nonFin = true;
                        if (useBrcb) {
                            if (numT < tiBatch) {
                                curUniq[numT] = static_cast<uint16_t>(ul);
                                swork.SetValue(4224U + numT * rowsPad + row, sc);
                                swork.SetValue(5248U + numT * rowsPad + row, 1.0f);
                            } else {
                                directOverflow = true;
                            }
                        } else {
                            imeta.SetValue(6272U + uniqCursor, static_cast<int32_t>(ul));
                            swork.SetValue(2176U + uniqCursor, sc);
                        }
                        ++uniqCursor;
                        ++numT;
                    } else if (useBrcb && !directOverflow) {
                        for (uint32_t dt = 0; dt < numT; ++dt) {
                            if (curUniq[dt] == static_cast<uint16_t>(ul)) {
                                swork.SetValue(5248U + dt * rowsPad + row, static_cast<float>(prev + 1));
                                stepHasDup[dt] = 1U;
                                break;
                            }
                        }
                    }
                    cnt.SetValue(pos, prev + 1);
                }
            }
            rowNumT[row] = static_cast<uint16_t>(numT);
            rowNonFin[row] = nonFin ? 1U : 0U;
            if (useBrcb && !directOverflow) {
                if (numT > 0 && numT < classes && !nonFin) {
                    for (uint32_t t = 0; t < numT; ++t) ++stepActiveCnt[t];
                } else if (numT > 0) {
                    for (uint32_t t = 0; t < numT; ++t) swork.SetValue(5248U + t * rowsPad + row, 0.0f);
                }
            }
        }

        // Launch counts MTE3 store right away so it overlaps vector accumulation across all rows!
        Wait<HardEvent::S_MTE3>();
        EmitCountsRange(r0, 0, cnt, totalElems);

        uint32_t maxNumT = 0;
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t numT = rowNumT[row];
            if (numT > 0 && numT < classes && rowNonFin[row] == 0U) {
                if (numT > maxNumT) maxNumT = numT;
            }
        }

        const bool anyActive = (maxNumT > 0U);
        const bool fastReduce64 = (cStride > 64U && (cStride & 63U) == 0U && classes == cStride);
        const uint32_t full64Reduce = classes / 64U;

        // O(C log C) Hardware Sort32 + MrgSort + 100% Vectorized EvalSortedRowVec inside ProcessBatchChunk!
        const uint32_t cPad64 = (classes + 63U) / 64U * 64U;
        const uint32_t sortThresh = (vecMask && classes == cPad64) ? 24U : 48U;
        if (anyActive && classes >= 32U && cPad64 <= 512U && 2U * cPad64 <= pairStride && maxNumT > sortThresh) {
            Wait<HardEvent::S_V>();
            auto sortA = pairBufA.Get<float>();
            auto sortB = pairBufB.Get<float>();
            auto rowKey = swork[2048U];
            auto rowW32 = sumWorkBuf.Get<int32_t>()[2560U];
            auto rowWU32 = sumWorkBuf.Get<uint32_t>()[2560U];
            auto rowX32 = swork[3072U];

            const uint64_t divisor = classes;
            const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
            float totalSum = 0.0f;
            bool needExactAll = false;
            for (uint32_t row = 0; row < chunkRows; ++row) {
                const uint32_t numT = rowNumT[row];
                const uint32_t base = row * classes;
                const uint32_t sBase = row * cStride;
                float rSum = 0.0f;
                bool ok = true;
                if (rowNonFin[row] != 0U) {
                    ok = false;
                } else if (numT > 0U && numT < classes) {
                    const float xRowSum = VecSum1D(x32All[sBase], swork, classes);
                    if (!Finite(xRowSum)) {
                        ok = false;
                    } else {
                        if (vecMask && (classes == cPad64)) {
                            Cast(rowKey, cnt[base], RoundMode::CAST_NONE, classes);
                            PipeBarrier<PIPE_V>();
                            Mins(rowKey, rowKey, 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Adds(rowKey, rowKey, -1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Muls(rowKey, rowKey, -1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Add(rowKey, x32All[sBase], rowKey, classes);
                            PipeBarrier<PIPE_V>();
                            auto cntU32 = cnt.template ReinterpretCast<uint32_t>();
                            const bool inA = SortPairs32(sortA, sortB, rowKey, cntU32[base], cPad64);
                            ok = EvalSortedRowVec(inA ? sortA : sortB, inA ? sortB : sortA,
                                                  rowW32, rowX32, swork, classes, cPad64, rSum);
                        } else {
                            for (uint32_t j = 0; j < classes; ++j) {
                                const int32_t wv = cnt.GetValue(base + j);
                                rowW32.SetValue(j, wv);
                                const float xv = x32All.GetValue(sBase + j);
                                rowKey.SetValue(j, wv == 0 ? (xv + 1.0f) : xv);
                            }
                            for (uint32_t j = classes; j < cPad64; ++j) {
                                rowW32.SetValue(j, 0);
                                rowKey.SetValue(j, -3.4028234e38f);
                            }
                            Wait<HardEvent::S_V>();
                            const bool inA = SortPairs32(sortA, sortB, rowKey, rowWU32, cPad64);
                            ok = EvalSortedRowVec(inA ? sortA : sortB, inA ? sortB : sortA,
                                                  rowW32, rowX32, swork, classes, cPad64, rSum);
                        }
                        if (row + 1U < chunkRows) Wait<HardEvent::S_V>();
                    }
                }
                if (!p->reduction) {
                    uint32_t bits = 0;
                    if (ok) {
                        const float val = rSum * invC;
                        if (Finite(val) && !Near16Tie(val)) {
                            bits = FloatToOutBits(val);
                        } else {
                            MarginSum one{};
                            EvalBatchRowExact(row, classes, cStride, cnt, x32All, sortA, one);
                            bits = Result(one, divisor);
                        }
                    } else {
                        MarginSum one{};
                        EvalBatchRowExact(row, classes, cStride, cnt, x32All, sortA, one);
                        bits = Result(one, divisor);
                    }
                    if constexpr (sizeof(T) == 4) {
                        FloatWord v; v.u = bits; out32.SetValue(row, v.f);
                    } else {
                        out16.SetValue(row, static_cast<uint16_t>(bits));
                    }
                } else {
                    if (ok) totalSum += rSum;
                    else needExactAll = true;
                }
            }
            Wait<HardEvent::MTE3_S>();
            if (!p->reduction) {
                if (directOutput) {
                    if constexpr (sizeof(T) == 4) Write(y32, out32, chunkRows);
                    else Write(y16, out16, chunkRows);
                } else if (writeYWs) {
                    if constexpr (sizeof(T) == 4) Write(wsY32[wsYFlatOff], out32, chunkRows);
                    else Write(wsY16[wsYFlatOff], out16, chunkRows);
                } else {
                    if constexpr (sizeof(T) == 4) Write(y32[r0], out32, chunkRows);
                    else Write(y16[r0], out16, chunkRows);
                }
            } else if (directOutput) {
                const uint64_t div = p->reduction == 1 ? uint64_t(chunkRows) * classes : uint64_t(classes);
                const float val = totalSum / static_cast<float>(static_cast<int64_t>(div));
                if (!needExactAll && Finite(val) && !Near16Tie(val)) {
                    const uint32_t bits = FloatToOutBits(val);
                    if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(0, v.f); Write(y32, out32, 1); }
                    else { out16.SetValue(0, static_cast<uint16_t>(bits)); Write(y16, out16, 1); }
                } else {
                    MarginSum exact{};
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        EvalBatchRowExact(row, classes, cStride, cnt, x32All, sortA, exact);
                    }
                    const uint32_t bits = Result(exact, div);
                    if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(0, v.f); Write(y32, out32, 1); }
                    else { out16.SetValue(0, static_cast<uint16_t>(bits)); Write(y16, out16, 1); }
                }
            } else {
                workerSum += totalSum;
                if (needExactAll) workerExact = true;
            }
            return;
        }

        if (anyActive && useBrcb) {
            auto brc = brcBuf.Get<float>();
            const uint8_t rCnt = static_cast<uint8_t>(chunkRows);
            const uint8_t repStride = static_cast<uint8_t>(cStride / 8U);
            const BinaryRepeatParams rep{1, 1, 0, repStride, repStride, 1};
            bool allW1[128];

            if (!directOverflow) {
                // FAST ZERO-SHUFFLE PATH: swork[4224..] and swork[5248..] are ALREADY populated (including duplicates)!
                for (uint32_t dt = 0; dt < maxNumT; ++dt) {
                    allW1[dt] = (stepActiveCnt[dt] == chunkRows) && (stepHasDup[dt] == 0U);
                }
                Wait<HardEvent::S_V>();
                for (uint32_t dt = 0; dt < maxNumT; ++dt) {
                    Brcb(brc, swork[4224U + dt * rowsPad], static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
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
                        Brcb(brc, swork[5248U + dt * rowsPad], static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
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
            } else {
                // Rare overflow fallback (when maxNumT > tiBatch): gather (score, weight) from cnt
                uint32_t cursor = 0;
                for (uint32_t row = 0; row < chunkRows; ++row) {
                    const uint32_t base = row * classes;
                    const uint32_t sBase = row * cStride;
                    rowOff[row] = static_cast<uint16_t>(cursor);
                    uint32_t nt = 0;
                    for (uint32_t ul = 0; ul < classes; ++ul) {
                        const int32_t w = cnt.GetValue(base + ul);
                        if (w > 0) {
                            swork.SetValue(2176U + cursor, x32All.GetValue(sBase + ul));
                            imeta.SetValue(4224U + cursor, w);
                            ++cursor;
                            ++nt;
                        }
                    }
                    rowNumT[row] = static_cast<uint16_t>(nt);
                }
                for (uint32_t t0 = 0; t0 < maxNumT; t0 += tiBatch) {
                    if (t0 > 0U) Wait<HardEvent::V_S>();
                    const uint32_t chunkLen = (maxNumT - t0 < tiBatch) ? (maxNumT - t0) : tiBatch;
                    for (uint32_t dt = 0; dt < chunkLen; ++dt) {
                        const uint32_t t = t0 + dt;
                        bool one = true;
                        const uint32_t sOff = 6272U + dt * rowsPad;
                        const uint32_t wOff = 7296U + dt * rowsPad;
                        for (uint32_t r = 0; r < chunkRows; ++r) {
                            const uint32_t numT = rowNumT[r];
                            if (t < numT && numT < classes && rowNonFin[r] == 0U) {
                                const uint32_t off = rowOff[r];
                                const int32_t w = imeta.GetValue(4224U + off + t);
                                if (w != 1) one = false;
                                swork.SetValue(sOff + r, swork.GetValue(2176U + off + t));
                                swork.SetValue(wOff + r, static_cast<float>(w));
                            } else {
                                one = false;
                                swork.SetValue(sOff + r, 0.0f);
                                swork.SetValue(wOff + r, 0.0f);
                            }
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
            }
        } else {
            if (anyActive) {
                for (uint32_t row = 0; row < chunkRows; ++row) {
                    const uint32_t base = row * classes;
                    const uint32_t off = rowOff[row];
                    const uint32_t numT = rowNumT[row];
                    for (uint32_t ti = 0; ti < numT; ++ti) {
                        const uint32_t ul = static_cast<uint32_t>(imeta.GetValue(6272U + off + ti));
                        imeta.SetValue(4224U + off + ti, cnt.GetValue(base + ul));
                    }
                }
            }
            Wait<HardEvent::S_V>();
            if (anyActive) {
                for (uint32_t ti = 0; ti < maxNumT; ++ti) {
                    bool needMul = false;
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t numT = rowNumT[row];
                        if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                        const uint32_t off = rowOff[row];
                        const uint32_t sBase = row * cStride;
                        const float score = swork.GetValue(2176U + off + ti);
                        if (imeta.GetValue(4224U + off + ti) != 1) needMul = true;
                        Adds(work[sBase], shiftedAll[sBase], -score, cStride);
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t numT = rowNumT[row];
                        if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                        const uint32_t sBase = row * cStride;
                        Maxs(work[sBase], work[sBase], 0.0f, cStride);
                    }
                    PipeBarrier<PIPE_V>();
                    if (needMul) {
                        for (uint32_t row = 0; row < chunkRows; ++row) {
                            const uint32_t numT = rowNumT[row];
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                            const uint32_t off = rowOff[row];
                            const int32_t w = imeta.GetValue(4224U + off + ti);
                            if (w != 1) {
                                const uint32_t sBase = row * cStride;
                                Muls(work[sBase], work[sBase], static_cast<float>(w), cStride);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t numT = rowNumT[row];
                        if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                        const uint32_t sBase = row * cStride;
                        Add(accAll[sBase], accAll[sBase], work[sBase], cStride);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
        }

        if (anyActive) {
            if (vecMask) {
                Cast(maskAll, cnt, RoundMode::CAST_NONE, strideElems);
                PipeBarrier<PIPE_V>();
                Mins(maskAll, maskAll, 1.0f, strideElems);
                PipeBarrier<PIPE_V>();
                Adds(maskAll, maskAll, -1.0f, strideElems);
                PipeBarrier<PIPE_V>();
                Muls(maskAll, maskAll, -1.0f, strideElems);
                PipeBarrier<PIPE_V>();
            }
            Mul(accAll, accAll, maskAll, strideElems);
            PipeBarrier<PIPE_V>();
            if (cStride <= 64U) {
                WholeReduceSum(swork, accAll, static_cast<int32_t>(classes), static_cast<int32_t>(chunkRows),
                               1, 1, static_cast<int32_t>(cStride / 8U));
            } else if (fastReduce64) {
                WholeReduceSum(swork[2048], accAll, 64, static_cast<int32_t>(chunkRows * full64Reduce), 1, 1, 8);
            } else {
                for (uint32_t row = 0; row < chunkRows; ++row) {
                    const uint32_t numT = rowNumT[row];
                    if (numT == 0 || numT == classes || rowNonFin[row] != 0U) continue;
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
        auto other = GetOthers();



        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t numT = rowNumT[row];
            const bool trivial = (numT == 0 || numT == classes);
            float rowSum = 0.0f;
            if (!trivial) {
                if (cStride <= 64U) {
                    rowSum = swork.GetValue(row);
                } else if (fastReduce64) {
                    const uint32_t pOff = 2048U + row * full64Reduce;
                    for (uint32_t k = 0; k < full64Reduce; ++k) rowSum += swork.GetValue(pOff + k);
                } else {
                    rowSum = swork.GetValue(row * 8U);
                }
            }
            const bool rowOk = trivial || (rowNonFin[row] == 0U && Finite(rowSum));
            if (!rowOk) needExactAll = true;
            if (!p->reduction) {
                const float val = rowSum * invC;
                if (!rowOk || !Finite(val) || Near16Tie(val)) {
                    MarginSum one{};
                    EvalBatchRowExact(row, classes, cStride, cnt, x32All, other, one);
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
                const float val = totalSum / static_cast<float>(static_cast<int64_t>(div));
                if (needExactAll || !Finite(val) || Near16Tie(val)) {
                    MarginSum total{};
                    for (uint32_t row = 0; row < chunkRows; ++row) EvalBatchRowExact(row, classes, cStride, cnt, x32All, other, total);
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

    // Batched register-level processor for tiny-class rows (1 <= classes < 16, e.g. 1024x8, 2048x6).
    // Avoids catastrophic O(N) per-row RowExact 384-bit bignum fallback!
    __aicore__ inline void ProcessTinyClassChunk(uint64_t r0, uint32_t chunkRows, uint32_t classes, uint32_t labelCount,
                                                 bool writeYWs, uint64_t wsYFlatOff,
                                                 float& workerSum, bool& workerExact) {
        auto vals = xBuf.Get<T>();
        auto ids = labelsBuf.Get<int32_t>();
        auto cnt = countsBuf.Get<int32_t>();
        auto other = GetOthers();
        auto out32 = outBuf.Get<float>();
        auto out16 = outBuf.Get<uint16_t>();
        const uint32_t totalElems = chunkRows * classes;

        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(chunkRows * labelCount * 4), 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[r0 * classes], rdX, padX);
        DataCopyPad(ids, labels[r0 * labelCount], rdL, padL);
        Wait<HardEvent::MTE2_S>();

        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        float chunkSum = 0.0f;
        bool chunkNeedExact = false;

        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t lbase = row * labelCount;
            int32_t cReg[16];
            for (uint32_t j = 0; j < classes; ++j) cReg[j] = 0;
            uint8_t uniq[16];
            uint32_t numT = 0;
            for (uint32_t j = 0; j < labelCount; ++j) {
                const int32_t label = ids.GetValue(lbase + j);
                if (label < 0) break;
                const uint32_t ul = static_cast<uint32_t>(label);
                if (ul < classes) {
                    if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                    cReg[ul] += 1;
                }
            }
            for (uint32_t j = 0; j < classes; ++j) cnt.SetValue(base + j, cReg[j]);

            float rowSum = 0.0f;
            bool rowFinite = true;
            if (numT > 0 && numT < classes) {
                float otherReg[16];
                uint32_t n = 0;
                for (uint32_t j = 0; j < classes; ++j) {
                    if (cReg[j] == 0) {
                        const float sh = InputValue<T>::Read(vals.GetValue(base + j)) + 1.0f;
                        otherReg[n++] = sh;
                        if (!Finite(sh)) rowFinite = false;
                    }
                }
                if (rowFinite) {
                    for (uint32_t ti = 0; ti < numT; ++ti) {
                        const uint32_t l = uniq[ti];
                        const float score = InputValue<T>::Read(vals.GetValue(base + l));
                        if (!Finite(score)) { rowFinite = false; break; }
                        const float wf = static_cast<float>(cReg[l]);
                        for (uint32_t k = 0; k < n; ++k) {
                            const float d = otherReg[k] - score;
                            if (d > 0.0f) rowSum += d * wf;
                        }
                    }
                    if (!Finite(rowSum)) rowFinite = false;
                }
            }
            if (!rowFinite) chunkNeedExact = true;
            if (!p->reduction) {
                const float val = rowSum * invC;
                if (!rowFinite || !Finite(val) || Near16Tie(val)) {
                    MarginSum one{};
                    uint32_t n = 0;
                    for (uint32_t j = 0; j < classes; ++j)
                        if (cReg[j] == 0) other.SetValue(n++, InputValue<T>::Read(vals.GetValue(base + j)) + 1.0f);
                    for (uint32_t j = 0; j < classes; ++j) {
                        if (cReg[j]) PairsScalar(one, n, InputValue<T>::Read(vals.GetValue(base + j)), cReg[j]);
                    }
                    const uint32_t bits = Result(one, classes);
                    if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(row, v.f); }
                    else out16.SetValue(row, static_cast<uint16_t>(bits));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(row, val);
                    else out16.SetValue(row, static_cast<uint16_t>(Narrow(val)));
                }
            } else {
                chunkSum += rowSum;
            }
        }

        if (p->reduction) {
            if (chunkNeedExact) workerExact = true;
            else workerSum += chunkSum;
        }

        Wait<HardEvent::S_MTE3>();
        EmitCountsRange(r0, 0, cnt, totalElems);
        if (!p->reduction) {
            const DataCopyExtParams wrY{1, static_cast<uint32_t>(chunkRows * sizeof(T)), 0, 0, 0};
            if (writeYWs) {
                if constexpr (sizeof(T) == 4) DataCopyPad(wsY32[wsYFlatOff], out32, wrY);
                else DataCopyPad(wsY16[wsYFlatOff], out16, wrY);
            } else {
                if constexpr (sizeof(T) == 4) DataCopyPad(y32[r0], out32, wrY);
                else DataCopyPad(y16[r0], out16, wrY);
            }
        }
        Wait<HardEvent::MTE3_S>();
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
        auto other = GetOthers();
        auto out32 = outBuf.Get<float>();
        auto out16 = outBuf.Get<uint16_t>();
        const uint32_t totalElems = rows * classes;

        // Overlap MTE2 loads (x + labels) with vector zero-fill of cnt (skip zero-fill when classes < 16)!
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(rows * labelCount * 4), 0, 0, 0};
        const bool canVec = (classes >= 16U);
        if (canVec && totalElems >= 32U) Duplicate(cnt, int32_t(0), totalElems);
        DataCopyPad(vals, x, rdX, padX);
        DataCopyPad(ids, labels, rdL, padL);
        if (canVec) {
            if (totalElems < 32U) {
                for (uint32_t i = 0; i < totalElems; ++i) cnt.SetValue(i, 0);
            } else {
                Wait<HardEvent::V_S>();
            }
        }
        Wait<HardEvent::MTE2_S>();

        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        float totalSum = 0.0f;
        bool needExactAll = false;

        if (!canVec) {
            // Pure register-resident path for classes < 16 (e.g. Test 1 4x6): single UB read of vals, single UB write of cnt!
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t base = row * classes;
                const uint32_t lbase = row * labelCount;
                int32_t cReg[16];
                for (uint32_t j = 0; j < classes; ++j) cReg[j] = 0;
                uint8_t uniq[16];
                uint32_t numT = 0;
                for (uint32_t j = 0; j < labelCount; ++j) {
                    const int32_t label = ids.GetValue(lbase + j);
                    if (label < 0) break;
                    const uint32_t ul = static_cast<uint32_t>(label);
                    if (ul < classes) {
                        if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                        cReg[ul] += 1;
                    }
                }
                for (uint32_t j = 0; j < classes; ++j) cnt.SetValue(base + j, cReg[j]);
                float rowSum = 0.0f;
                bool rowFinite = true;
                if (numT > 0 && numT < classes) {
                    float xReg[16];
                    float otherReg[16];
                    uint32_t n = 0;
                    for (uint32_t j = 0; j < classes; ++j) {
                        const float xv = InputValue<T>::Read(vals.GetValue(base + j));
                        xReg[j] = xv;
                        if (cReg[j] == 0) {
                            const float sh = xv + 1.0f;
                            otherReg[n++] = sh;
                            if (!Finite(sh)) rowFinite = false;
                        }
                    }
                    if (rowFinite) {
                        for (uint32_t ti = 0; ti < numT; ++ti) {
                            const uint32_t l = uniq[ti];
                            const float score = xReg[l];
                            if (!Finite(score)) { rowFinite = false; break; }
                            const float wf = static_cast<float>(cReg[l]);
                            for (uint32_t k = 0; k < n; ++k) {
                                const float d = otherReg[k] - score;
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
                            if (cReg[j] == 0) other.SetValue(n++, InputValue<T>::Read(vals.GetValue(base + j)) + 1.0f);
                        for (uint32_t j = 0; j < classes; ++j) {
                            if (cReg[j]) PairsScalar(one, n, InputValue<T>::Read(vals.GetValue(base + j)), cReg[j]);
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
        } else {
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
                    if (n >= 16U && rowFinite) {
                        auto work = GetWork();
                        auto acc = GetAcc();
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
        }

        if (p->reduction) {
            const uint64_t div = p->reduction == 1 ? uint64_t(rows) * classes : uint64_t(classes);
            const float val = totalSum / static_cast<float>(static_cast<int64_t>(div));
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
        const uint32_t id = GetBlockIdx();
        uint32_t workers = static_cast<uint32_t>(p->cores);
        if (id >= workers) return;
        tile = static_cast<uint32_t>(p->tile);
        pairStride = tile;
        stageCounts = false;
        slottedStage = false;
        boundaryStage = false;
        myCountStageBase = 0;
        myRowStart = 0;
        countSlotElems = 0;

        x.SetGlobalBuffer((__gm__ T*)xp);
        labels.SetGlobalBuffer((__gm__ int32_t*)tp);
        counts.SetGlobalBuffer((__gm__ int32_t*)cp);
        if constexpr (sizeof(T) == 4) y32.SetGlobalBuffer((__gm__ float*)yp);
        else y16.SetGlobalBuffer((__gm__ uint16_t*)yp);

        // Ultra-lean single-core early-exit BEFORE Gcd64 and multi-core staging math (Tests 1-5 fast path!)
        if (workers == 1 && p->rows >= 1 && p->classes > 0 && p->classes <= 2048 &&
            p->labels > 0 && p->rows * p->classes <= 2048 && p->rows * p->labels <= 2048) {
            const uint32_t count = static_cast<uint32_t>(p->rows * p->classes);
            const uint32_t labelsCount = static_cast<uint32_t>(p->rows * p->labels);
            if (p->classes < 16) {
                // Minimal 5-buffer register-resident path (zero sumWorkBuf/brcBuf/pairBufB InitBuffer!)
                const uint32_t cPad = (static_cast<uint32_t>(p->classes) + 7U) / 8U * 8U;
                pairStride = cPad;
                pipe.InitBuffer(countsBuf, (count * 4 + 31) / 32 * 32);
                pipe.InitBuffer(xBuf, (count * sizeof(T) + 31) / 32 * 32);
                pipe.InitBuffer(labelsBuf, (labelsCount * 4 + 31) / 32 * 32);
                pipe.InitBuffer(pairBufA, cPad * 4);
                pipe.InitBuffer(outBuf, (static_cast<uint32_t>(p->rows) * sizeof(T) + 31) / 32 * 32);
                SmallBatch(static_cast<uint32_t>(p->rows), static_cast<uint32_t>(p->classes),
                           static_cast<uint32_t>(p->labels));
                return;
            }
            if (p->rows <= 255) {
                constexpr uint32_t blockElems = 32U / sizeof(T);
                const uint32_t rows = static_cast<uint32_t>(p->rows);
                const uint32_t classes = static_cast<uint32_t>(p->classes);
                const uint32_t cStride = (classes + blockElems - 1U) / blockElems * blockElems;
                const uint32_t strideElems = rows * cStride;
                const uint32_t stridePad32 = (strideElems + 31U) / 32U * 32U;
                pairStride = stridePad32;
                pipe.InitBuffer(countsBuf, (count * 4 + 31) / 32 * 32);
                pipe.InitBuffer(xBuf, strideElems * sizeof(T));
                if constexpr (sizeof(T) == 2) pipe.InitBuffer(x32Buf, strideElems * 4);
                pipe.InitBuffer(labelsBuf, (labelsCount * 4 + 31) / 32 * 32);
                pipe.InitBuffer(pairBufA, stridePad32 * 2U * 4U);
                pipe.InitBuffer(pairBufB, stridePad32 * 2U * 4U);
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
                pairStride = cPad;
                pipe.InitBuffer(countsBuf, (count * 4 + 31) / 32 * 32);
                pipe.InitBuffer(xBuf, (count * sizeof(T) + 31) / 32 * 32);
                pipe.InitBuffer(labelsBuf, (labelsCount * 4 + 31) / 32 * 32);
                pipe.InitBuffer(pairBufA, cPad * 4);
                pipe.InitBuffer(outBuf, (static_cast<uint32_t>(p->rows) * sizeof(T) + 31) / 32 * 32);
                SmallBatch(static_cast<uint32_t>(p->rows), static_cast<uint32_t>(p->classes),
                           static_cast<uint32_t>(p->labels));
                return;
            }
        }

        const bool cpUnaligned = (reinterpret_cast<uint64_t>(cp) & 511U) != 0;
        const uint64_t rawCountRowUnit = 512ULL / Gcd64(512ULL, p->classes * 4ULL);
        const uint64_t rawGroups = (p->rows + rawCountRowUnit - 1ULL) / rawCountRowUnit;
        const uint64_t maxByWork = ((p->rows * p->classes) / 256ULL > 1ULL) ? ((p->rows * p->classes) / 256ULL) : 1ULL;
        uint64_t targetW = static_cast<uint64_t>(workers);
        if (p->rows < targetW) targetW = p->rows;
        if (maxByWork < targetW) targetW = maxByWork;
        const bool canStageCounts = (wp != nullptr);
        const bool useFullSlotted = (p->rows * p->classes <= 1048576ULL && p->classes < 2048ULL);
        const bool rawLimitsParallel = (rawCountRowUnit > 1ULL) &&
            ((workers > p->rows) || (rawGroups * 2ULL <= targetW));
        const bool needSlottedStage = (workers > 1 && canStageCounts && (rawLimitsParallel || cpUnaligned));
        if (workers > 1 && (wp == nullptr || (cpUnaligned && !canStageCounts))) {
            workers = 1;
        }
        if (id >= workers) return;

        const bool intraRow = (workers > 1 && workers > p->rows);
        const uint64_t countRowUnit = (canStageCounts && rawLimitsParallel) ? 1ULL : rawCountRowUnit;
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
        uint32_t maxTinyB = 0U;
        if (!intraRow && p->classes >= 16 && p->classes <= 512 && p->labels > 0 && p->labels <= 2048) {
            constexpr uint32_t batchElemCap = 2048U;
            uint64_t capB = batchElemCap / cStride32;
            if (batchElemCap / label32 < capB) capB = batchElemCap / label32;
            if (maxRowsPerCore < capB) capB = maxRowsPerCore;
            if (128ULL < capB) capB = 128ULL;
            if (capB >= 2ULL) maxB = static_cast<uint32_t>(capB);
        } else if (!intraRow && p->classes >= 1 && p->classes < 16 && p->labels > 0 && p->labels <= 2048) {
            uint64_t capB = 2048U / classes32;
            if (2048U / label32 < capB) capB = 2048U / label32;
            if (maxRowsPerCore < capB) capB = maxRowsPerCore;
            if (256ULL < capB) capB = 256ULL;
            if (capB >= 1ULL) maxTinyB = static_cast<uint32_t>(capB);
        }
        const bool useBatchRows = (maxB >= 2U);
        const bool useTinyBatch = (maxTinyB >= 1U);
        const uint32_t batchElems = useBatchRows ? (maxB * cStride32) : (useTinyBatch ? (maxTinyB * classes32) : 0U);
        const uint32_t rawBufElems = (batchElems > tile) ? batchElems : tile;
        const uint32_t bufElems = (rawBufElems >= 64U) ? ((rawBufElems + 63U) / 64U * 64U) : ((rawBufElems >= 32U) ? ((rawBufElems + 31U) / 32U * 32U) : rawBufElems);
        pairStride = bufElems;
        const uint32_t effB = useBatchRows ? maxB : maxTinyB;
        const uint32_t labelElems = ((useBatchRows || useTinyBatch) && effB * label32 > kLabelChunk) ? (effB * label32) : kLabelChunk;

        pipe.InitBuffer(countsBuf, bufElems * 4);
        pipe.InitBuffer(xBuf, (bufElems * sizeof(T) + 31) / 32 * 32);
        if constexpr (sizeof(T) == 2) pipe.InitBuffer(x32Buf, bufElems * 4);
        pipe.InitBuffer(labelsBuf, labelElems * 4);
        pipe.InitBuffer(pairBufA, bufElems * 2U * 4U);
        pipe.InitBuffer(pairBufB, bufElems * 2U * 4U);
        pipe.InitBuffer(sumWorkBuf, (useBatchRows ? 9088U : 1792U) * 4);
        const uint32_t outBytes = ((useBatchRows || useTinyBatch) && effB * sizeof(T) > 512U) ? ((effB * sizeof(T) + 31U) / 32U * 32U) : 512U;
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
            } else if (useTinyBatch) {
                for (uint64_t r0 = 0; r0 < p->rows; r0 += maxTinyB) {
                    const uint32_t cr = (p->rows - r0 < maxTinyB) ? static_cast<uint32_t>(p->rows - r0) : maxTinyB;
                    ProcessTinyClassChunk(r0, cr, classes32, label32, false, 0, totalFast, needExactAll);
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
                const float val = finalDiv ? (totalFast / static_cast<float>(static_cast<int64_t>(finalDiv))) : 0.0f;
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
        if (needSlottedStage) {
            stageCounts = true;
            wsCounts.SetGlobalBuffer((__gm__ int32_t*)(wp + yWsBytes));
            if (useFullSlotted) {
                slottedStage = true;
                if (intraRow) {
                    countSlotElems = ((p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                } else {
                    countSlotElems = ((maxRowsPerCore * p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                }
            } else {
                boundaryStage = true;
            }
        }

        if (intraRow) {
            const uint32_t subWorkers = workers / static_cast<uint32_t>(p->rows);
            const uint64_t myRow = id / subWorkers;
            const uint32_t subId = id % subWorkers;
            myRowStart = myRow;
            myCountStageBase = myRow * countSlotElems;
            myEStart = myRow * p->classes;
            myEEnd = myEStart + p->classes;
            myBoundSlot = myRow * 384ULL;
            if (boundaryStage) ComputeBoundaryRange(reinterpret_cast<uint64_t>(cp), myEStart, myEEnd, myIntStart, myIntEnd);
            float partSum = 0.0f;
            const bool ok = RowFast(myRow, partSum, true, subId, subWorkers);
            WriteFastSlot(id, ok ? partSum : 0.0f, !ok);
            SyncAll<true>();
            if (boundaryStage) FlushBoundaryCounts(id, workers, cp, true, 1, 0, 1);
            else if (stageCounts) CopyStagedCountsSlotted(id, workers, cp, true, 1, 0, 1);
            if (id == 0) {
                if (!p->reduction) {
                    const bool readAllSlots = workers <= tile / kFastPayloadWords;
                    auto slots = pairBufB.Get<uint32_t>();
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
                    const float val = grand / static_cast<float>(static_cast<int64_t>(finalDiv));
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
        myRowStart = rStart;
        myCountStageBase = uint64_t(id) * countSlotElems;
        myEStart = rStart * p->classes;
        myEEnd = rEnd * p->classes;
        myBoundSlot = uint64_t(id) * 384ULL;
        if (boundaryStage) ComputeBoundaryRange(reinterpret_cast<uint64_t>(cp), myEStart, myEEnd, myIntStart, myIntEnd);

        constexpr uint64_t yRowUnit = 512ULL / sizeof(T);
        const bool ypAligned = (reinterpret_cast<uint64_t>(yp) & 511ULL) == 0ULL;
        const bool ySplitAligned = ((baseG * countRowUnit) % yRowUnit == 0ULL) &&
                                   (extraG == 0ULL || (((baseG + 1ULL) * countRowUnit) % yRowUnit == 0ULL));
        const bool directYNoSync = (!p->reduction && !stageCounts && ypAligned && ySplitAligned);

        if (useBatchRows) {
            float workerSum = 0.0f;
            bool workerExact = false;
            for (uint64_t r0 = rStart; r0 < rEnd; r0 += maxB) {
                const uint32_t cr = (rEnd - r0 < maxB) ? static_cast<uint32_t>(rEnd - r0) : maxB;
                ProcessBatchChunk(r0, cr, classes32, label32, cStride32, false, !directYNoSync,
                                  uint64_t(id) * ySlotElems + (r0 - rStart), workerSum, workerExact);
            }
            if (p->reduction) {
                WriteFastSlot(id, workerSum, workerExact);
            }
        } else if (useTinyBatch) {
            float workerSum = 0.0f;
            bool workerExact = false;
            for (uint64_t r0 = rStart; r0 < rEnd; r0 += maxTinyB) {
                const uint32_t cr = (rEnd - r0 < maxTinyB) ? static_cast<uint32_t>(rEnd - r0) : maxTinyB;
                ProcessTinyClassChunk(r0, cr, classes32, label32, !directYNoSync,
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

        if (directYNoSync) return;
        SyncAll<true>();
        if (boundaryStage) FlushBoundaryCounts(id, workers, cp, false, baseG, extraG, countRowUnit);
        else if (stageCounts) CopyStagedCountsSlotted(id, workers, cp, false, baseG, extraG, countRowUnit);
        if (!p->reduction) {
            ParallelGatherYFromWs(id, workers, yp, ySlotElems, baseG, extraG, countRowUnit, bufElems);
        } else if (id == 0) {
            if (false) {
            } else {
                float grand = 0.0f;
                bool exactNeeded = false;
                GatherFastSlots(0, workers, grand, exactNeeded);
                const uint64_t finalDiv = p->reduction == 1 ? divisor * p->rows : divisor;
                const float val = grand / static_cast<float>(static_cast<int64_t>(finalDiv));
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

// Ultra-lean dedicated kernel for single-core C < 16 small shapes (SCH_MODE_3/4/5):
// ~130 lines total, zero Sort32/CumSum/SyncAll/workspace bloat -> minimal I-Cache & register footprint!
template<class T>
class SmallTinyLoss {
    TPipe pipe;
    TBuf<TPosition::VECCALC> countsBuf, xBuf, labelsBuf, otherBuf, outBuf;
    GlobalTensor<T> x;
    GlobalTensor<int32_t> labels, counts;
    GlobalTensor<float> y32;
    GlobalTensor<uint16_t> y16;
    const MultilabelMarginLossTilingData* p;

    template<HardEvent e> __aicore__ inline void Wait() {
        const auto id = pipe.FetchEventID(e);
        SetFlag<e>(id);
        WaitFlag<e>(id);
    }
    __aicore__ inline bool Finite(float xval) const {
        FloatWord v; v.f = xval;
        return (v.u & 0x7f800000U) != 0x7f800000U;
    }
    __aicore__ inline uint32_t Result(const MarginSum& s, uint64_t divisor) const {
        if (sizeof(T) == 4) return s.Rounded(divisor, 23, 127);
        return p->bf16 ? s.Rounded(divisor, 7, 127) : s.Rounded(divisor, 10, 15);
    }
    __aicore__ inline uint32_t Narrow(float val) const {
        if (p->bf16) { FloatWord v; v.f = val; return (v.u + 0x7fffU + ((v.u >> 16) & 1U)) >> 16; }
        half h = static_cast<half>(val);
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h));
    }
    __aicore__ inline bool Near16Tie(float val) const {
        if constexpr (sizeof(T) == 4) return false;
        FloatWord v; v.f = val;
        const uint32_t a = v.u & 0x7fffffffU;
        if (p->bf16) return ((a & 0xffffU) - 0x7f00U) <= 0x200U;
        if (a < 0x38800000U) return true;
        return ((a & 0x1fffU) - 0x0f80U) <= 0x100U;
    }
    __aicore__ inline void PairsScalar(MarginSum& sum, LocalTensor<float> other, uint32_t n, float score, int32_t weight) {
        for (uint32_t j = 0; j < n; ++j) {
            const float d = other.GetValue(j) - score;
            if (d > 0.0f) for (int32_t w = 0; w < weight; ++w) sum.AddTerm(d);
            else if (d != d) sum.nan = true;
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,
                               const MultilabelMarginLossTilingData* plan) {
        p = plan;
        if (GetBlockIdx() != 0U) return;
        const uint32_t rows = static_cast<uint32_t>(p->rows);
        const uint32_t classes = static_cast<uint32_t>(p->classes);
        const uint32_t labelCount = static_cast<uint32_t>(p->labels);
        const uint32_t totalElems = rows * classes;
        const uint32_t totalLabels = rows * labelCount;

        x.SetGlobalBuffer((__gm__ T*)xp);
        labels.SetGlobalBuffer((__gm__ int32_t*)tp);
        counts.SetGlobalBuffer((__gm__ int32_t*)cp);
        if constexpr (sizeof(T) == 4) y32.SetGlobalBuffer((__gm__ float*)yp);
        else y16.SetGlobalBuffer((__gm__ uint16_t*)yp);

        const uint32_t cPad = (classes + 7U) / 8U * 8U;
        const uint32_t yCount = p->reduction ? 1U : rows;
        pipe.InitBuffer(countsBuf, (totalElems * 4U + 31U) / 32U * 32U);
        pipe.InitBuffer(xBuf, (totalElems * sizeof(T) + 31U) / 32U * 32U);
        pipe.InitBuffer(labelsBuf, (totalLabels * 4U + 31U) / 32U * 32U);
        pipe.InitBuffer(otherBuf, cPad * 4U);
        pipe.InitBuffer(outBuf, (yCount * sizeof(T) + 31U) / 32U * 32U);

        auto vals = xBuf.Get<T>();
        auto ids = labelsBuf.Get<int32_t>();
        auto cnt = countsBuf.Get<int32_t>();
        auto other = otherBuf.Get<float>();
        auto out32 = outBuf.Get<float>();
        auto out16 = outBuf.Get<uint16_t>();

        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(totalLabels * 4U), 0, 0, 0};
        DataCopyPad(vals, x, rdX, padX);
        DataCopyPad(ids, labels, rdL, padL);
        Wait<HardEvent::MTE2_S>();

        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        float totalSum = 0.0f;
        bool needExactAll = false;

        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t lbase = row * labelCount;
            int32_t cReg[16];
            for (uint32_t j = 0; j < classes; ++j) cReg[j] = 0;
            uint8_t uniq[16];
            uint32_t numT = 0;
            for (uint32_t j = 0; j < labelCount; ++j) {
                const int32_t label = ids.GetValue(lbase + j);
                if (label < 0) break;
                const uint32_t ul = static_cast<uint32_t>(label);
                if (ul < classes) {
                    if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                    cReg[ul] += 1;
                }
            }
            for (uint32_t j = 0; j < classes; ++j) cnt.SetValue(base + j, cReg[j]);
            float rowSum = 0.0f;
            bool rowFinite = true;
            if (numT > 0 && numT < classes) {
                float xReg[16];
                float otherReg[16];
                uint32_t n = 0;
                for (uint32_t j = 0; j < classes; ++j) {
                    const float xv = InputValue<T>::Read(vals.GetValue(base + j));
                    xReg[j] = xv;
                    if (cReg[j] == 0) {
                        const float sh = xv + 1.0f;
                        otherReg[n++] = sh;
                        if (!Finite(sh)) rowFinite = false;
                    }
                }
                if (rowFinite) {
                    for (uint32_t ti = 0; ti < numT; ++ti) {
                        const uint32_t l = uniq[ti];
                        const float score = xReg[l];
                        if (!Finite(score)) { rowFinite = false; break; }
                        const float wf = static_cast<float>(cReg[l]);
                        for (uint32_t k = 0; k < n; ++k) {
                            const float d = otherReg[k] - score;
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
                        if (cReg[j] == 0) other.SetValue(n++, InputValue<T>::Read(vals.GetValue(base + j)) + 1.0f);
                    for (uint32_t j = 0; j < classes; ++j) {
                        if (cReg[j]) PairsScalar(one, other, n, InputValue<T>::Read(vals.GetValue(base + j)), cReg[j]);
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
            const float val = totalSum / static_cast<float>(static_cast<int64_t>(div));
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
                        if (w) PairsScalar(total, other, n, InputValue<T>::Read(vals.GetValue(base + j)), w);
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

        Wait<HardEvent::S_MTE3>();
        const DataCopyExtParams wrC{1, static_cast<uint32_t>(totalElems * 4U), 0, 0, 0};
        DataCopyPad(counts, cnt, wrC);
        const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};
        if constexpr (sizeof(T) == 4) DataCopyPad(y32, out32, wrY);
        else DataCopyPad(y16, out16, wrY);
        Wait<HardEvent::MTE3_S>();
    }
};

}
