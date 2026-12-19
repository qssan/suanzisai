namespace hostPB{static uint64_t Gcd64(uint64_t a, uint64_t b)
{
    while (b) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}
Plan run(uint64_t n,uint64_t c,uint64_t k,int mode,uint64_t elemSize,uint32_t cores){
 uint64_t ub=196608;
    const uint64_t capacity = std::min<uint64_t>(4096, (ub > 8192 ? ub - 8192 : ub / 2) / 32 / 8 * 8);
    const uint64_t tile = std::max<uint64_t>(8, std::min<uint64_t>(capacity, (static_cast<uint64_t>(c) + 7) / 8 * 8));

    const uint64_t un = static_cast<uint64_t>(n);
    const uint64_t uc = static_cast<uint64_t>(c);
    const uint64_t uk = static_cast<uint64_t>(k);
    const uint64_t yRowUnit = 32ULL / elemSize;
    uint64_t workers = 1;
    uint64_t wsSize = 0;
    uint64_t maxRowsHost = un;

    if (un > 0 && uc > 0 && (un * uc > 2048ULL || (un >= 2ULL && uc >= 256ULL) || (un >= 4ULL && uc >= 32ULL && un * uc >= 1024ULL) || (mode == 0 && uc < 32ULL && un >= 2ULL * yRowUnit && un * uc >= 512ULL))) {
        const uint64_t countRowBytes = uc * 4ULL;
        const uint64_t rawCountRowUnit = 32ULL / Gcd64(32ULL, countRowBytes);
        const uint64_t rawGroups = (un + rawCountRowUnit - 1ULL) / rawCountRowUnit;
        const uint64_t workDiv = (mode == 0) ? ((uc >= 128ULL) ? 256ULL : 128ULL) : 64ULL;
        const uint64_t maxByWork = std::max<uint64_t>(1ULL, (un * uc) / workDiv);
        const uint64_t targetWorkers = std::min<uint64_t>({static_cast<uint64_t>(cores), un, maxByWork});
        const uint64_t groupsY = (un + yRowUnit - 1ULL) / yRowUnit;
        const bool useDirectYUnit = (mode == 0) && (un >= 2ULL * yRowUnit) &&
            (groupsY >= targetWorkers || (groupsY >= 24ULL && groupsY * 2ULL >= targetWorkers) ||
             (groupsY >= 16ULL && un * uc <= 65536ULL) ||
             (groupsY >= 4ULL && uc < 32ULL && un * uc <= 4096ULL));

        uint64_t effRowUnit = rawCountRowUnit;
        if (useDirectYUnit) {
            effRowUnit = yRowUnit;
            workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groupsY, maxByWork});
        } else {
            const bool rawLimitsParallel = (rawCountRowUnit > 1ULL) &&
                ((un < cores && uc >= 512ULL) || (rawGroups * 2ULL <= targetWorkers));
            effRowUnit = rawLimitsParallel ? 1ULL : rawCountRowUnit;
            if (un < cores && uc >= 512ULL && effRowUnit == 1ULL) {
                const uint64_t subWorkers = std::min<uint64_t>(cores / un, std::max<uint64_t>(1ULL, uc / 128ULL));
                workers = un * subWorkers;
            } else if (un > effRowUnit) {
                const uint64_t groups = (un + effRowUnit - 1ULL) / effRowUnit;
                workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groups, maxByWork});
            }
        }

        if (workers > 1ULL) {
            if (workers <= un) {
                const uint64_t groupsH = (un + effRowUnit - 1ULL) / effRowUnit;
                maxRowsHost = ((groupsH + workers - 1ULL) / workers) * effRowUnit;
            } else {
                maxRowsHost = 1ULL;
            }
            const bool intraRow = (workers > un);
            const bool hostDirectY = (mode == 0 && !intraRow && un >= 2ULL * yRowUnit && workers <= groupsY);
            uint64_t sortWsBytes = 0ULL;
            if (uc > 4096ULL && uc <= 16384ULL) {
                const uint64_t nTilesWs = (uc + 4095ULL) / 4096ULL;
                const uint64_t sortWriters = intraRow ? un : workers;
                sortWsBytes = sortWriters * nTilesWs * 32768ULL;
            }
            if (hostDirectY) {
                wsSize = sortWsBytes;
            } else {
                const uint64_t minWorkerElems = intraRow ? uc : ((un / workers) * uc);
                const bool useFullSlotted = (un * uc <= 1048576ULL && minWorkerElems < 768ULL);
                uint64_t yWsBytes = workers * 512ULL;
                uint64_t maxRowsPerCore = 1ULL;
                if (!intraRow) {
                    const uint64_t groups = (un + effRowUnit - 1ULL) / effRowUnit;
                    maxRowsPerCore = ((groups + workers - 1ULL) / workers) * effRowUnit;
                    if (mode == 0) {
                        const uint64_t ySlotBytes = ((maxRowsPerCore * elemSize) + 511ULL) / 512ULL * 512ULL;
                        yWsBytes = workers * ySlotBytes;
                    }
                }
                uint64_t countsStageBytes = 0ULL;
                if (useFullSlotted) {
                    if (intraRow) {
                        const uint64_t rowSlotBytes = ((uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                        countsStageBytes = un * rowSlotBytes;
                    } else {
                        const uint64_t workerSlotBytes = ((maxRowsPerCore * uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                        countsStageBytes = workers * workerSlotBytes;
                    }
                } else {
                    countsStageBytes = workers * 1536ULL;
                }
                uint64_t histWsBytes = 0ULL;
                if (intraRow && (workers / un) >= 4ULL && uc >= 64ULL && uc <= 8192ULL && uk >= 1024ULL) {
                    const uint64_t histSlotBytes = ((uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                    histWsBytes = workers * histSlotBytes + workers * 512ULL;
                }
                wsSize = yWsBytes + countsStageBytes + sortWsBytes + histWsBytes;
            }
        }
    }
    if (workers == 1ULL && uc > 4096ULL && uc <= 16384ULL) {
        const uint64_t nTilesWs = (uc + 4095ULL) / 4096ULL;
        wsSize = nTilesWs * 32768ULL;
    }

    const bool useTinySmallKey = (workers == 1ULL && un >= 1ULL && uc > 0ULL && k > 0 &&
                                  ((uc < 16ULL && un * uc <= 2048ULL && un * uk <= 2048ULL) ||
                                   (uc >= 16ULL && uc <= 256ULL && un <= 64ULL &&
                                    un * uc <= 2048ULL && un * uk <= 2048ULL)));
    bool useFastBatchKey = false;
    if (!useTinySmallKey && un >= 1ULL && uc >= 16ULL && uc <= 512ULL && uk > 0ULL && uk <= 2048ULL && workers <= un) {
        if (workers == 1ULL && un <= 255ULL && un * uc <= 2048ULL && un * uk <= 2048ULL) {
            useFastBatchKey = true;
        } else {
            const uint64_t blockElemsH = 32ULL / elemSize;
            const uint64_t cStrideH = (uc + blockElemsH - 1ULL) / blockElemsH * blockElemsH;
            uint64_t capBH = 2048ULL / cStrideH;
            if (2048ULL / uk < capBH) capBH = 2048ULL / uk;
            if (maxRowsHost < capBH) capBH = maxRowsHost;
            if (128ULL < capBH) capBH = 128ULL;
            if (capBH >= 2ULL) useFastBatchKey = true;
        }
    }
    const bool hostHasParHist = (workers > 1ULL && workers > un && (workers / un) >= 4ULL &&
                                 uc >= 64ULL && uc <= 8192ULL && uk >= 1024ULL);
    const bool useSingleTileRowKey = (!useTinySmallKey && !useFastBatchKey && !hostHasParHist &&
                                      uc >= 16ULL && uc <= tile);
return {workers,wsSize,tile,useTinySmallKey?3:useFastBatchKey?1:useSingleTileRowKey?2:0};}}
namespace NSPB {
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

template<class T, uint32_t kPath = 0U>
class MultilabelMarginLoss {
    static constexpr uint32_t kLabelChunk = 1024;
    template<class A, class B> struct IsSameType { static constexpr bool k = false; };
    template<class A> struct IsSameType<A, A> { static constexpr bool k = true; };
    TPipe* pipe;
    TBuf<TPosition::VECCALC> countsBuf, labelsBuf, xBuf, x32Buf, pairBufA, pairBufB, sumWorkBuf, outBuf, brcBuf, scanOffBuf;
    GlobalTensor<T> x;
    GlobalTensor<int32_t> labels, counts, wsCounts;
    GlobalTensor<float> wsSort;
    GlobalTensor<int32_t> wsHist, wsHistMeta;
    bool hasHistWs = false;
    uint64_t histSlotElems = 0;
    bool cntZeroed = false;
    bool hasSortWs;
    uint64_t mySortSlot;
    GlobalTensor<uint16_t> y16, wsY16;
    GlobalTensor<float> y32, wsY32;
    GlobalTensor<uint32_t> wsSlots;
    const MultilabelMarginLossTilingData* p;
    uint32_t tile;
    uint32_t pairStride;
    uint32_t rowFastProbe = 256U;
    bool rowFastMte3Pending = false;
    bool batchCntZeroed = false;
    uint8_t scanOffLevel = 0U;
    uint32_t scanOffStride = 1024U;
    __aicore__ inline void DrainRowFastMte3() {
        if (rowFastMte3Pending) {
            Wait<HardEvent::MTE3_S>();
            rowFastMte3Pending = false;
        }
    }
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
        auto id = pipe->FetchEventID(e); SetFlag<e>(id); WaitFlag<e>(id);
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
    __aicore__ inline void ComputeWriterSpan(uint32_t w, bool intraRow, uint64_t baseG, uint64_t extraG,
                                             uint64_t countRowUnit, uint64_t& eStart, uint64_t& eEnd) const {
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
    }
    __aicore__ inline void FlushBoundaryCounts(uint32_t id, uint32_t workers, GM_ADDR cp,
                                               bool intraRow, uint64_t baseG, uint64_t extraG, uint64_t countRowUnit) {
        const uint64_t cpAddr = reinterpret_cast<uint64_t>(cp);
        const uint32_t numWriters = intraRow ? static_cast<uint32_t>(p->rows) : workers;
        uint32_t activeW = 0U;
        bool canParallel = (numWriters > 1U && numWriters <= workers);
        for (uint32_t w = 0U; w < numWriters; ++w) {
            uint64_t eStart = 0, eEnd = 0;
            ComputeWriterSpan(w, intraRow, baseG, extraG, countRowUnit, eStart, eEnd);
            if (eStart >= eEnd) break;
            activeW = w + 1U;
            if (canParallel) {
                uint64_t iStart = 0, iEnd = 0;
                ComputeBoundaryRange(cpAddr, eStart, eEnd, iStart, iEnd);
                if (iStart >= iEnd) {
                    canParallel = false;
                } else if (iStart > eStart && eEnd > iEnd) {
                    const uint64_t headLastBlk = (cpAddr + (iStart - 1ULL) * 4ULL) >> 9;
                    const uint64_t tailFirstBlk = (cpAddr + iEnd * 4ULL) >> 9;
                    if (headLastBlk >= tailFirstBlk) {
                        canParallel = false;
                    }
                }
            }
        }
        auto buf = labelsBuf.Get<int32_t>();
        if (canParallel && activeW > 0U) {
            if (id >= activeW) return;
            uint64_t eStart = 0, eEnd = 0, iStart = 0, iEnd = 0;
            ComputeWriterSpan(id, intraRow, baseG, extraG, countRowUnit, eStart, eEnd);
            ComputeBoundaryRange(cpAddr, eStart, eEnd, iStart, iEnd);
            const uint64_t slot = uint64_t(id) * 384ULL;
            if (id == 0U && iStart > eStart) {
                const uint32_t hLen = static_cast<uint32_t>(iStart - eStart);
                Read(buf, wsCounts[slot], hLen);
                Write(counts[eStart], buf, hLen);
            }
            uint32_t tLen = (eEnd > iEnd) ? static_cast<uint32_t>(eEnd - iEnd) : 0U;
            uint32_t nhLen = 0U;
            uint64_t neStart = 0ULL;
            if (id + 1U < activeW) {
                uint64_t neEnd = 0, niStart = 0, niEnd = 0;
                ComputeWriterSpan(id + 1U, intraRow, baseG, extraG, countRowUnit, neStart, neEnd);
                ComputeBoundaryRange(cpAddr, neStart, neEnd, niStart, niEnd);
                if (niStart > neStart) nhLen = static_cast<uint32_t>(niStart - neStart);
            }
            if (tLen > 0U && nhLen > 0U) {
                const DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
                const DataCopyExtParams rdT{1, static_cast<uint32_t>(tLen * 4U), 0, 0, 0};
                const DataCopyExtParams rdH{1, static_cast<uint32_t>(nhLen * 4U), 0, 0, 0};
                const DataCopyExtParams wrT{1, static_cast<uint32_t>(tLen * 4U), 0, 0, 0};
                const DataCopyExtParams wrH{1, static_cast<uint32_t>(nhLen * 4U), 0, 0, 0};
                Wait<HardEvent::S_MTE2>();
                DataCopyPad(buf, wsCounts[slot + 192ULL], rdT, padI);
                DataCopyPad(buf[256U], wsCounts[uint64_t(id + 1U) * 384ULL], rdH, padI);
                Wait<HardEvent::MTE2_MTE3>();
                DataCopyPad(counts[iEnd], buf, wrT);
                DataCopyPad(counts[neStart], buf[256U], wrH);
                Wait<HardEvent::MTE3_S>();
            } else if (tLen > 0U) {
                Read(buf, wsCounts[slot + 192ULL], tLen);
                Write(counts[iEnd], buf, tLen);
            } else if (nhLen > 0U) {
                Read(buf, wsCounts[uint64_t(id + 1U) * 384ULL], nhLen);
                Write(counts[neStart], buf, nhLen);
            }
            return;
        }
        if (id != 0U) return;
        for (uint32_t w = 0; w < numWriters; ++w) {
            uint64_t eStart = 0, eEnd = 0;
            ComputeWriterSpan(w, intraRow, baseG, extraG, countRowUnit, eStart, eEnd);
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
            Wait<HardEvent::V_S>();
            return work.GetValue(0);
        }
        const uint32_t full = n >> 6;  // 1..64 (since tile <= 4096)
        const uint32_t tail = n & 63U;
        if (full <= 8U) {
            BlockReduceSum<float>(work[64], src, static_cast<int32_t>(full), 64, 1, 1, 8);
            if (tail) WholeReduceSum(work[192], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work, work[64], static_cast<int32_t>(full << 3), 1, 1, 1, 0);
            Wait<HardEvent::V_S>();
            return tail ? (work.GetValue(0) + work.GetValue(192)) : work.GetValue(0);
        }
        if (full <= 16U) {
            BlockReduceSum<float>(work[64], src, static_cast<int32_t>(full), 64, 1, 1, 8);
            if (tail) WholeReduceSum(work[192], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            const uint32_t n1 = full << 3;  // 72..128 floats at work[64..191]
            const uint32_t full2 = n1 >> 6; // 1..2
            const uint32_t tail2 = n1 & 63U;
            BlockReduceSum<float>(work[200], work[64], static_cast<int32_t>(full2), 64, 1, 1, 8);
            if (tail2) WholeReduceSum(work[224], work[64U + (full2 << 6)], static_cast<int32_t>(tail2), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work, work[200], static_cast<int32_t>(full2 << 3), 1, 1, 1, 0);
            Wait<HardEvent::V_S>();
            float res = work.GetValue(0);
            if (tail2) res += work.GetValue(224);
            if (tail) res += work.GetValue(192);
            return res;
        }
        // full in 17..64: strictly within work[0..255] via 16-repeat BlockReduceSum chunks!
        BlockReduceSum<float>(work, src, 16, 64, 1, 1, 8);
        for (uint32_t off = 16U; off < full; off += 16U) {
            const uint32_t c = (full - off < 16U) ? (full - off) : 16U;
            PipeBarrier<PIPE_V>();
            BlockReduceSum<float>(work[128], src[off * 64U], static_cast<int32_t>(c), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Add(work, work, work[128], c << 3);
        }
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float>(work[128], work, 2, 64, 1, 1, 8);
        if (tail) WholeReduceSum(work[192], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(work, work[128], 16, 1, 1, 1, 0);
        Wait<HardEvent::V_S>();
        return tail ? (work.GetValue(0) + work.GetValue(192)) : work.GetValue(0);
    }

    // Hardware ReduceMax of 1D FP32 vector of length n <= 4096 strictly within work[0..255].
    __aicore__ inline float VecMax1D(LocalTensor<float> src, LocalTensor<float> work, uint32_t n) {
        if (n == 0) return -3.4028234e38f;
        ReduceMax<float>(work, src, work[64], static_cast<int32_t>(n), false);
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
        DrainRowFastMte3();
        const uint64_t base = row * p->classes;
        uint32_t end = static_cast<uint32_t>(p->labels);
        auto cnt = countsBuf.Get<int32_t>();
        auto vals = xBuf.Get<T>();
        auto other = GetOthers();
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
    __aicore__ inline void LoadWsSortSub(LocalTensor<float> dst, uint32_t tIdx, uint32_t off, uint32_t len) {
        const DataCopyPadExtParams<float> padS{false, 0, 0, 0};
        const uint32_t padLen = (len + 31U) & ~31U;
        if (len > 0U) {
            Wait<HardEvent::S_MTE2>();
            const DataCopyExtParams rd{1, static_cast<uint32_t>(len * 8U), 0, 0, 0};
            DataCopyPad(dst, wsSort[mySortSlot + uint64_t(tIdx) * 8192ULL + uint64_t(off) * 2ULL], rd, padS);
            Wait<HardEvent::MTE2_S>();
        }
        if (len < padLen) {
            auto dstU = dst.template ReinterpretCast<uint32_t>();
            for (uint32_t i = len; i < padLen; ++i) {
                dst.SetValue(i * 2U, -3.402823466e38f);
                dstU.SetValue(i * 2U + 1U, 0U);
            }
        }
    }
    __aicore__ inline bool RowFastMultiTile(uint64_t row, float& outRowSum, bool emit,
                                            uint32_t subId = 0, uint32_t subWorkers = 1) {
        const uint64_t base = row * p->classes;
        auto cnt = countsBuf.Get<int32_t>();
        // 100% Hardware-Vectorized O(C log C) 3/4-tile sort for 8192 < C <= 16384 via exact pairwise inclusion-exclusion:
        if (hasSortWs && tile == 4096U && p->classes > 4096ULL && p->classes <= 16384ULL && pairStride >= 4096U) {
            auto lbuf0 = labelsBuf.Get<int32_t>();
            const uint32_t probeN = (p->labels < 512ULL) ? static_cast<uint32_t>(p->labels) : 512U;
            const uint32_t gateRaw = (subWorkers > 1U) ? (96U * subWorkers) : 128U;
            const uint32_t gate = (gateRaw < 512U) ? gateRaw : 512U;
            uint32_t probeValid = 0U;
            if (probeN >= gate) {
                Read(lbuf0, labels[row * p->labels], probeN);
                uint32_t pi = 0U;
                for (; pi + 3U < probeN; pi += 4U) {
                    const int32_t k0 = lbuf0.GetValue(pi);
                    const int32_t k1 = lbuf0.GetValue(pi + 1U);
                    const int32_t k2 = lbuf0.GetValue(pi + 2U);
                    const int32_t k3 = lbuf0.GetValue(pi + 3U);
                    if ((k0 | k1 | k2 | k3) < 0) break;
                    if (static_cast<uint64_t>(k0) < p->classes) ++probeValid;
                    if (static_cast<uint64_t>(k1) < p->classes) ++probeValid;
                    if (static_cast<uint64_t>(k2) < p->classes) ++probeValid;
                    if (static_cast<uint64_t>(k3) < p->classes) ++probeValid;
                    if (probeValid >= gate) break;
                }
                if (probeValid < gate) {
                    for (; pi < probeN; ++pi) {
                        const int32_t k = lbuf0.GetValue(pi);
                        if (k < 0) break;
                        if (static_cast<uint64_t>(k) < p->classes) {
                            ++probeValid;
                            if (probeValid >= gate) break;
                        }
                    }
                }
            }
            if (probeValid >= gate) {
                if (subWorkers > 1U && subId > 0U) {
                    outRowSum = 0.0f;
                    return true;
                }
                const uint32_t nTiles = static_cast<uint32_t>((p->classes + 4095ULL) / 4096ULL);
                auto vals = xBuf.Get<T>();
                LocalTensor<float> x32 = (sizeof(T) == 4) ? vals.template ReinterpretCast<float>() : x32Buf.Get<float>();
                auto swork = sumWorkBuf.Get<float>();
                auto sortA = pairBufA.Get<float>();
                auto sortB = pairBufB.Get<float>();
                auto x32Reuse = xBuf.Get<float>();
                uint32_t sz[4] = {0U, 0U, 0U, 0U};
                uint32_t szPad[4] = {0U, 0U, 0U, 0U};
                float selfLoss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t totalU = 0U;
                bool sortFailed = false;
                for (uint32_t t = 0U; t < nTiles; ++t) {
                    const uint32_t start = t * 4096U;
                    const uint32_t size = Size(start);
                    const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
                    sz[t] = size;
                    szPad[t] = sizePad64;
                    Wait<HardEvent::S_V>();
                    Duplicate(cnt, int32_t(0), size);
                    Wait<HardEvent::S_MTE2>();
                    const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
                    const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
                    DataCopyPad(vals, x[base + start], rdX, padX);
                    Wait<HardEvent::MTE2_V>();
                    if constexpr (sizeof(T) != 4) {
                        CastXToFp32(x32, vals, size);
                        PipeBarrier<PIPE_V>();
                    }
                    Wait<HardEvent::V_S>();
                    const uint32_t end = static_cast<uint32_t>(p->labels);
                    for (uint32_t pos = 0U; pos < end;) {
                        const uint32_t n = (end - pos < kLabelChunk) ? (end - pos) : kLabelChunk;
                        if (!(t == 0U && pos == 0U && n <= probeN)) {
                            Read(lbuf0, labels[row * p->labels + pos], n);
                        }
                        bool hitNeg = false;
                        uint32_t i = 0U;
                        for (; i + 4U <= n; i += 4U) {
                            const int32_t k0 = lbuf0.GetValue(i);
                            const int32_t k1 = lbuf0.GetValue(i + 1U);
                            const int32_t k2 = lbuf0.GetValue(i + 2U);
                            const int32_t k3 = lbuf0.GetValue(i + 3U);
                            if ((k0 | k1 | k2 | k3) < 0) break;
                            const uint32_t u0 = static_cast<uint32_t>(k0) - start;
                            if (u0 < size) { const int32_t p0 = cnt.GetValue(u0); cnt.SetValue(u0, p0 + 1); if (p0 == 0) ++totalU; }
                            const uint32_t u1 = static_cast<uint32_t>(k1) - start;
                            if (u1 < size) { const int32_t p1 = cnt.GetValue(u1); cnt.SetValue(u1, p1 + 1); if (p1 == 0) ++totalU; }
                            const uint32_t u2 = static_cast<uint32_t>(k2) - start;
                            if (u2 < size) { const int32_t p2 = cnt.GetValue(u2); cnt.SetValue(u2, p2 + 1); if (p2 == 0) ++totalU; }
                            const uint32_t u3 = static_cast<uint32_t>(k3) - start;
                            if (u3 < size) { const int32_t p3 = cnt.GetValue(u3); cnt.SetValue(u3, p3 + 1); if (p3 == 0) ++totalU; }
                        }
                        for (; i < n; ++i) {
                            const int32_t k = lbuf0.GetValue(i);
                            if (k < 0) { hitNeg = true; break; }
                            const uint32_t u = static_cast<uint32_t>(k) - start;
                            if (u < size) { const int32_t prev = cnt.GetValue(u); cnt.SetValue(u, prev + 1); if (prev == 0) ++totalU; }
                        }
                        if (hitNeg) break;
                        pos += n;
                    }
                    if (emit) {
                        Wait<HardEvent::S_MTE3>();
                        EmitCountsRange(row, start, cnt, size);
                        Wait<HardEvent::MTE3_S>();
                    }
                    if (sortFailed) continue;
                    auto keyBuf = sortB;
                    auto wfTmp = sortA;
                    Wait<HardEvent::S_V>();
                    Cast(wfTmp, cnt, RoundMode::CAST_NONE, size);
                    PipeBarrier<PIPE_V>();
                    Mins(keyBuf, wfTmp, 1.0f, size);
                    PipeBarrier<PIPE_V>();
                    Adds(wfTmp, x32, 1.0f, size);
                    PipeBarrier<PIPE_V>();
                    Sub(keyBuf, wfTmp, keyBuf, size);
                    PipeBarrier<PIPE_V>();
                    auto wU32 = cnt.template ReinterpretCast<uint32_t>();
                    if (size < sizePad64) {
                        Wait<HardEvent::V_S>();
                        for (uint32_t i = size; i < sizePad64; ++i) {
                            keyBuf.SetValue(i, -3.402823466e38f);
                            wU32.SetValue(i, 0U);
                        }
                        Wait<HardEvent::S_V>();
                    }
                    const bool inA = SortPairs32(sortA, sortB, keyBuf, wU32, sizePad64);
                    auto sortedF = inA ? sortA : sortB;
                    auto otherP = inA ? sortB : sortA;
                    Wait<HardEvent::V_MTE3>();
                    const DataCopyExtParams wrS{1, static_cast<uint32_t>(sizePad64 * 8U), 0, 0, 0};
                    DataCopyPad(wsSort[mySortSlot + uint64_t(t) * 8192ULL], sortedF, wrS);
                    Wait<HardEvent::MTE3_S>();
                    Wait<HardEvent::S_V>();
                    if (nTiles > 2U) {
                        if (!EvalSortedRowVec(sortedF, otherP, cnt, x32Reuse, swork, size, sizePad64, selfLoss[t])) {
                            sortFailed = true;
                        }
                    }
                }
                if (sortFailed) return false;
                if (totalU == 0U || totalU >= static_cast<uint32_t>(p->classes)) {
                    outRowSum = 0.0f;
                    return true;
                }
                const DataCopyPadExtParams<float> padS{false, 0, 0, 0};
                float total = 0.0f;
                for (uint32_t t = 0U; t < nTiles; ++t) total += selfLoss[t];
                for (uint32_t ta = 0U; ta < nTiles; ++ta) {
                    for (uint32_t tb = ta + 1U; tb < nTiles; ++tb) {
                        const uint32_t n0 = sz[ta];
                        const uint32_t n1 = sz[tb];
                        Wait<HardEvent::S_MTE2>();
                        const DataCopyExtParams rdS0{1, static_cast<uint32_t>(szPad[ta] * 8U), 0, 0, 0};
                        const DataCopyExtParams rdS1{1, static_cast<uint32_t>(szPad[tb] * 8U), 0, 0, 0};
                        DataCopyPad(sortA, wsSort[mySortSlot + uint64_t(ta) * 8192ULL], rdS0, padS);
                        DataCopyPad(sortB, wsSort[mySortSlot + uint64_t(tb) * 8192ULL], rdS1, padS);
                        Wait<HardEvent::MTE2_S>();
                        const uint32_t kTop = 4096U;
                        uint32_t lo = (kTop > n1) ? (kTop - n1) : 0U;
                        uint32_t hi = (kTop < n0) ? kTop : n0;
                        while (lo < hi) {
                            const uint32_t mid = (lo + hi) >> 1;
                            const uint32_t j = kTop - mid;
                            const float aMid = sortA.GetValue(mid * 2U);
                            const float bPrev = sortB.GetValue((j - 1U) * 2U);
                            if (aMid > bPrev) lo = mid + 1U;
                            else hi = mid;
                        }
                        const uint32_t p0 = lo;
                        const uint32_t p1 = kTop - p0;
                        float pivot = 3.402823466e38f;
                        if (p0 > 0U) { const float v = sortA.GetValue((p0 - 1U) * 2U); if (v < pivot) pivot = v; }
                        if (p1 > 0U) { const float v = sortB.GetValue((p1 - 1U) * 2U); if (v < pivot) pivot = v; }
                        if (!Finite(pivot)) return false;
                        float topSum = 0.0f, topNneg = 0.0f, topSumDiff = 0.0f;
                        float botSum = 0.0f, botWpos = 0.0f, botSumDiff = 0.0f;
                        const uint32_t b0 = n0 - p0;
                        const uint32_t b1 = n1 - p1;
                        const uint32_t kBot = b0 + b1;
                        for (uint32_t h = 0U; h < 2U; ++h) {
                            const uint32_t l0 = (h == 0U) ? p0 : b0;
                            const uint32_t l1 = (h == 0U) ? p1 : b1;
                            const uint32_t o0 = (h == 0U) ? 0U : p0;
                            const uint32_t o1 = (h == 0U) ? 0U : p1;
                            const uint32_t kCur = (h == 0U) ? kTop : kBot;
                            if (kCur == 0U) continue;
                            const uint32_t kPad64 = (kCur + 63U) / 64U * 64U;
                            LocalTensor<float> curSorted = sortA;
                            LocalTensor<float> curOther = sortB;
                            if (l0 == 0U || l1 == 0U) {
                                const uint32_t tOnly = (l0 > 0U) ? ta : tb;
                                const uint32_t offOnly = (l0 > 0U) ? o0 : o1;
                                LoadWsSortSub(sortA, tOnly, offOnly, kCur);
                                if (kCur < kPad64) {
                                    auto dstU = sortA.template ReinterpretCast<uint32_t>();
                                    for (uint32_t i = kCur; i < kPad64; ++i) {
                                        sortA.SetValue(i * 2U, -3.402823466e38f);
                                        dstU.SetValue(i * 2U + 1U, 0U);
                                    }
                                }
                                Wait<HardEvent::S_V>();
                            } else {
                                const bool aLarger = (l0 >= l1);
                                const uint32_t lgT = aLarger ? ta : tb;
                                const uint32_t smT = aLarger ? tb : ta;
                                const uint32_t lgOff = aLarger ? o0 : o1;
                                const uint32_t smOff = aLarger ? o1 : o0;
                                const uint32_t lgLen = aLarger ? l0 : l1;
                                const uint32_t smLen = aLarger ? l1 : l0;
                                auto smBuf = cnt.template ReinterpretCast<float>();
                                LoadWsSortSub(sortA, lgT, lgOff, lgLen);
                                LoadWsSortSub(smBuf, smT, smOff, smLen);
                                Wait<HardEvent::S_V>();
                                MrgSortSrcList<float> srcH(sortA, smBuf, sortA, sortA);
                                MrgSort4Info infoH;
                                infoH.elementLengths[0] = static_cast<uint16_t>(lgLen);
                                infoH.elementLengths[1] = static_cast<uint16_t>(smLen);
                                infoH.elementLengths[2] = 0;
                                infoH.elementLengths[3] = 0;
                                infoH.ifExhaustedSuspension = false;
                                infoH.validBit = 0x3;
                                infoH.repeatTimes = 1;
                                MrgSort<float>(sortB, srcH, infoH);
                                curSorted = sortB;
                                curOther = sortA;
                                if (kCur < kPad64) {
                                    Wait<HardEvent::V_S>();
                                    auto dstU = sortB.template ReinterpretCast<uint32_t>();
                                    for (uint32_t i = kCur; i < kPad64; ++i) {
                                        sortB.SetValue(i * 2U, -3.402823466e38f);
                                        dstU.SetValue(i * 2U + 1U, 0U);
                                    }
                                    Wait<HardEvent::S_V>();
                                } else {
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                            float hSum = 0.0f, hStat1 = 0.0f, hStat2 = 0.0f;
                            if (!EvalSortedRowVecExt(curSorted, curOther, cnt, x32Reuse, swork, kCur, kPad64, pivot, h == 0U,
                                                     hSum, hStat1, hStat2)) return false;
                            if (h == 0U) { topSum = hSum; topNneg = hStat1; topSumDiff = hStat2; }
                            else { botSum = hSum; botWpos = hStat1; botSumDiff = hStat2; }
                        }
                        const float pairSum = topSum + botSum + botWpos * topSumDiff + topNneg * botSumDiff;
                        if (!Finite(pairSum)) return false;
                        const float cross = pairSum - selfLoss[ta] - selfLoss[tb];
                        if (cross > 0.0f) total += cross;
                    }
                }
                if (!Finite(total)) return false;
                outRowSum = total;
                return true;
            }
        }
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
                bool useTilePrune = false;
                float tileMaxShifted = 0.0f;
                if (myUnique >= 4U && size >= 64U) {
                    tileMaxShifted = VecMax1D(shifted, swork, size);
                    useTilePrune = Finite(tileMaxShifted);
                    Wait<HardEvent::S_V>();
                }
                bool tileActive = false;
                for (uint32_t i = 0; i < myUnique; ++i) {
                    const float score = swork.GetValue(256U + i);
                    if (useTilePrune && score >= tileMaxShifted) {++m.prune; continue;}
                    tileActive = true;
                    const int32_t w = iswork.GetValue(768U + i);
                    Adds(work, shifted, -score, size);
                    PipeBarrier<PIPE_V>();
                    Maxs(work, work, 0.0f, size);
                    PipeBarrier<PIPE_V>();
                    if (w != 1) {
                        Axpy(acc, work, static_cast<float>(w), static_cast<int32_t>(size));
                    } else {
                        Add(acc, acc, work, size);
                    }
                    PipeBarrier<PIPE_V>();
                }
                if (!tileActive) {
                    const float xCheck = VecSum1D(x32, swork, size);
                    if (!Finite(xCheck)) return false;
                    continue;
                }
                Cast(mask, cnt, RoundMode::CAST_NONE, size);
                Duplicate(work, 1.0f, size);
                PipeBarrier<PIPE_V>();
                Mins(mask, mask, 1.0f, size);
                PipeBarrier<PIPE_V>();
                Sub(mask, work, mask, size);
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

    // Lazily initialize byte-offset tables for Level-0 PIPE_V Gather prefix-sum (k=1,2,4) ONCE per core:
    // 32 scalar 64-bit stores for base 64 elems, then 4 PIPE_V Adds to expand to 1024 elems (16 repeats)!
    __aicore__ inline void EnsureScanOffsets(uint32_t needB) {
        const uint32_t maxChunkB = scanOffStride >> 6;
        const uint32_t effB = (needB < maxChunkB) ? needB : maxChunkB;
        const uint8_t targetLevel = (effB > 8U) ? 3U : ((effB > 1U) ? 2U : 1U);
        if (scanOffLevel >= targetLevel) return;
        const uint32_t s1 = scanOffStride;
        const uint32_t s2 = scanOffStride << 1;
        if (scanOffLevel == 0U) {
            auto off64 = scanOffBuf.Get<uint64_t>();
            const uint32_t h1 = s1 >> 1;
            const uint32_t h2 = s2 >> 1;
            for (uint32_t i = 0; i < 64U; i += 2U) {
                const uint32_t a1 = (i > 0U) ? ((i - 1U) << 2) : 0U;
                const uint32_t b1 = i << 2;
                off64.SetValue(i >> 1, static_cast<uint64_t>(a1) | (static_cast<uint64_t>(b1) << 32));
                const uint32_t a2 = (i > 1U) ? ((i - 2U) << 2) : 0U;
                const uint32_t b2 = (i > 0U) ? ((i - 1U) << 2) : 0U;
                off64.SetValue(h1 + (i >> 1), static_cast<uint64_t>(a2) | (static_cast<uint64_t>(b2) << 32));
                const uint32_t a4 = (i > 3U) ? ((i - 4U) << 2) : 0U;
                const uint32_t b4 = (i > 2U) ? ((i - 3U) << 2) : 0U;
                off64.SetValue(h2 + (i >> 1), static_cast<uint64_t>(a4) | (static_cast<uint64_t>(b4) << 32));
            }
            Wait<HardEvent::S_V>();
            scanOffLevel = 1U;
        }
        auto offI32 = scanOffBuf.Get<int32_t>();
        auto o1 = offI32;
        auto o2 = offI32[s1];
        auto o4 = offI32[s2];
        if (targetLevel >= 2U && scanOffLevel < 2U) {
            Adds(o1[64U], o1, int32_t(256), 64U);
            Adds(o2[64U], o2, int32_t(256), 64U);
            Adds(o4[64U], o4, int32_t(256), 64U);
            PipeBarrier<PIPE_V>();
            Adds(o1[128U], o1, int32_t(512), 128U);
            Adds(o2[128U], o2, int32_t(512), 128U);
            Adds(o4[128U], o4, int32_t(512), 128U);
            PipeBarrier<PIPE_V>();
            Adds(o1[256U], o1, int32_t(1024), 256U);
            Adds(o2[256U], o2, int32_t(1024), 256U);
            Adds(o4[256U], o4, int32_t(1024), 256U);
            PipeBarrier<PIPE_V>();
            scanOffLevel = 2U;
        }
        if (targetLevel >= 3U && scanOffLevel < 3U) {
            Adds(o1[512U], o1, int32_t(2048), 512U);
            Adds(o2[512U], o2, int32_t(2048), 512U);
            Adds(o4[512U], o4, int32_t(2048), 512U);
            PipeBarrier<PIPE_V>();
            scanOffLevel = 3U;
        }
    }

    // 100% Level-0 PIPE_V 6-step Hillis-Steele inclusive prefix sum across B blocks of 64 floats (ZERO CumSum API!).
    // Adaptive 512/1024-elem Gather chunks + early-exit for validInner <= 2 / <= 4 / <= 8 / <= 16 / <= 32!
    __aicore__ inline void PrefixSum64Dual(LocalTensor<float> dst0, LocalTensor<float> dst1,
                                           LocalTensor<float> src0, LocalTensor<float> src1, uint32_t B,
                                           uint32_t validInner = 64U) {
        auto offAll = scanOffBuf.Get<uint32_t>();
        auto off1 = offAll;
        auto off2 = offAll[scanOffStride];
        auto off4 = offAll[scanOffStride << 1];
        const uint32_t chunkB = scanOffStride >> 6;
        uint64_t m1[2] = {0xFFFFFFFFFFFFFFFEULL, 0ULL};
        uint64_t m2[2] = {0xFFFFFFFFFFFFFFFCULL, 0ULL};
        uint64_t m4[2] = {0xFFFFFFFFFFFFFFF0ULL, 0ULL};
        const BinaryRepeatParams rp{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams up{1, 1, 8, 8};
        const uint8_t repB = static_cast<uint8_t>(B);

        for (uint32_t b0 = 0; b0 < B; b0 += chunkB) {
            const uint32_t cN = ((B - b0 < chunkB) ? (B - b0) : chunkB) * 64U;
            Gather(dst0[b0 * 64U], src0[b0 * 64U], off1, 0U, cN);
            Gather(dst1[b0 * 64U], src1[b0 * 64U], off1, 0U, cN);
        }
        PipeBarrier<PIPE_V>();
        Add(src0, src0, dst0, m1, repB, rp);
        Add(src1, src1, dst1, m1, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 2U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }

        for (uint32_t b0 = 0; b0 < B; b0 += chunkB) {
            const uint32_t cN = ((B - b0 < chunkB) ? (B - b0) : chunkB) * 64U;
            Gather(dst0[b0 * 64U], src0[b0 * 64U], off2, 0U, cN);
            Gather(dst1[b0 * 64U], src1[b0 * 64U], off2, 0U, cN);
        }
        PipeBarrier<PIPE_V>();
        Add(src0, src0, dst0, m2, repB, rp);
        Add(src1, src1, dst1, m2, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 4U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }

        for (uint32_t b0 = 0; b0 < B; b0 += chunkB) {
            const uint32_t cN = ((B - b0 < chunkB) ? (B - b0) : chunkB) * 64U;
            Gather(dst0[b0 * 64U], src0[b0 * 64U], off4, 0U, cN);
            Gather(dst1[b0 * 64U], src1[b0 * 64U], off4, 0U, cN);
        }
        PipeBarrier<PIPE_V>();
        Add(src0, src0, dst0, m4, repB, rp);
        Add(src1, src1, dst1, m4, repB, rp);
        PipeBarrier<PIPE_V>();

        if (validInner <= 8U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }
        Adds(dst0, src0, 0.0f, 8ULL, repB, up);
        Add(dst0[8U], src0[8U], src0, 56ULL, repB, rp);
        Adds(dst1, src1, 0.0f, 8ULL, repB, up);
        Add(dst1[8U], src1[8U], src1, 56ULL, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 16U) return;

        Adds(src0, dst0, 0.0f, 16ULL, repB, up);
        Add(src0[16U], dst0[16U], dst0, 48ULL, repB, rp);
        Adds(src1, dst1, 0.0f, 16ULL, repB, up);
        Add(src1[16U], dst1[16U], dst1, 48ULL, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 32U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }

        Adds(dst0, src0, 0.0f, 32ULL, repB, up);
        Add(dst0[32U], src0[32U], src0, 32ULL, repB, rp);
        Adds(dst1, src1, 0.0f, 32ULL, repB, up);
        Add(dst1[32U], src1[32U], src1, 32ULL, repB, rp);
        PipeBarrier<PIPE_V>();
    }

    // 100% Vectorized O(C log C) prefix-sum evaluation after SortPairs32:
    // Uses Extract -> Cast/Mins/Mul -> 2D CumSum(B, 64) -> WholeReduceSum -> 64-elem block scan -> Brcb+Add -> VecSum1D.
    // ZERO O(C) scalar loop! Zero extra UB (reuses pairBufA, pairBufB, countsBuf, x32, sumWorkBuf).
    __aicore__ inline bool EvalSortedRowVecCore(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                                LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                                LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                                bool useExt, float pivot, bool isTop,
                                                float& outRowSum, float& outStat0, float& outStat1) {
        auto keyVec = otherPair;
        auto wf = otherPair[pairStride];
        auto wU32 = cntBuf.template ReinterpretCast<uint32_t>();
        Extract(keyVec, wU32, sortedF, sizePad64 >> 5);
        if (size < sizePad64) {
            Wait<HardEvent::V_S>();
            auto wU64 = cntBuf.template ReinterpretCast<uint64_t>();
            auto keyVec64 = keyVec.template ReinterpretCast<uint64_t>();
            uint32_t i = size;
            if ((i & 1U) != 0U) {
                if (wU32.GetValue(i) != 0U) return false;
                keyVec.SetValue(i, 0.0f);
                ++i;
            }
            for (; i + 2U <= sizePad64; i += 2U) {
                if (wU64.GetValue(i >> 1) != 0ULL) return false;
                keyVec64.SetValue(i >> 1, 0ULL);
            }
            Wait<HardEvent::S_V>();
        } else {
            PipeBarrier<PIPE_V>();
        }
        auto s0 = sortedF;
        auto s1 = sortedF[pairStride];
        Cast(wf, cntBuf, RoundMode::CAST_NONE, sizePad64);
        Duplicate(s1, 1.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Mins(s0, wf, 1.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Sub(s0, s1, s0, sizePad64);
        PipeBarrier<PIPE_V>();
        if (useExt) {
            if (size < sizePad64) {
                Wait<HardEvent::V_S>();
                for (uint32_t i = size; i < sizePad64; ++i) s0.SetValue(i, 0.0f);
                Wait<HardEvent::S_V>();
            }
            if (isTop) {
                outStat0 = VecSum1D(s0, swork, size);
                Adds(s1, keyVec, -pivot, size);
                PipeBarrier<PIPE_V>();
                Mul(s1, s1, s0, size);
                PipeBarrier<PIPE_V>();
                outStat1 = VecSum1D(s1, swork, size);
            } else {
                outStat0 = VecSum1D(wf, swork, size);
                Adds(s1, keyVec, -pivot, size);
                PipeBarrier<PIPE_V>();
                Muls(s1, s1, -1.0f, size);
                PipeBarrier<PIPE_V>();
                Mul(s1, s1, wf, size);
                PipeBarrier<PIPE_V>();
                outStat1 = VecSum1D(s1, swork, size);
            }
            if (!Finite(outStat0) || !Finite(outStat1)) return false;
        }
        const uint32_t B = sizePad64 >> 6;
        auto prefNT = cntBuf.template ReinterpretCast<float>();
        auto prefSumA = x32Reuse;
        Mul(s1, keyVec, s0, sizePad64);
        if (B > 1U) {
            WholeReduceSum(swork, s0, 64, static_cast<int32_t>(B), 1, 1, 8);
        }
        EnsureScanOffsets(B);
        PipeBarrier<PIPE_V>();
        if (B > 1U) {
            WholeReduceSum(swork[64U], s1, 64, static_cast<int32_t>(B), 1, 1, 8);
        }
        PrefixSum64Dual(prefNT, prefSumA, s0, s1, B);

        if (B > 1U) {
            auto blkNT = swork;
            auto blkSumA = swork[64U];
            auto brcTmp0 = swork[128U];
            auto brcTmp1 = swork[640U];
            auto blkTmp0 = swork[1216U];
            auto blkTmp1 = swork[1280U];
            auto exNT = swork[1344U];
            auto exSumA = swork[1408U];
            Adds(blkTmp0, blkNT, 0.0f, 64U);
            Adds(blkTmp1, blkSumA, 0.0f, 64U);
            PipeBarrier<PIPE_V>();
            PrefixSum64Dual(exNT, exSumA, blkTmp0, blkTmp1, 1U, B);
            Sub(exNT, exNT, blkNT, B);
            Sub(exSumA, exSumA, blkSumA, B);
            PipeBarrier<PIPE_V>();
            const uint32_t bPad = (B + 7U) & ~7U;
            const uint8_t bRep = static_cast<uint8_t>(bPad >> 3);
            BinaryRepeatParams addP{1, 1, 0, 8, 8, 1};
            Brcb(brcTmp0, exNT, bRep, BrcbRepeatParams{1, 8});
            Brcb(brcTmp1, exSumA, bRep, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            Add(prefNT, prefNT, brcTmp0, 64, static_cast<uint8_t>(B), addP);
            Add(prefSumA, prefSumA, brcTmp1, 64, static_cast<uint8_t>(B), addP);
            PipeBarrier<PIPE_V>();
        }

        Mul(s0, prefNT, keyVec, sizePad64);
        PipeBarrier<PIPE_V>();
        Sub(s0, prefSumA, s0, sizePad64);
        PipeBarrier<PIPE_V>();
        Maxs(s0, s0, 0.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Mul(s0, s0, wf, sizePad64);
        PipeBarrier<PIPE_V>();
        const float total = VecSum1D(s0, swork, useExt ? size : sizePad64);
        if (!Finite(total)) return false;
        outRowSum = total;
        return true;
    }

    __aicore__ inline bool EvalSortedRowVec(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                            LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                            LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                            float& outRowSum) {
        float d0 = 0.0f, d1 = 0.0f;
        return EvalSortedRowVecCore(sortedF, otherPair, cntBuf, x32Reuse, swork, size, sizePad64,
                                    false, 0.0f, false, outRowSum, d0, d1);
    }

    __aicore__ inline bool EvalSortedRowVecExt(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                               LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                               LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                               float pivot, bool isTop,
                                               float& outHalfSum, float& outStat0, float& outStat1) {
        return EvalSortedRowVecCore(sortedF, otherPair, cntBuf, x32Reuse, swork, size, sizePad64,
                                    true, pivot, isTop, outHalfSum, outStat0, outStat1);
    }

    __aicore__ inline float ReadWsSortKey(uint64_t pairIdx, LocalTensor<float> tmp) {
        const DataCopyExtParams rd{1, 4U, 0, 0, 0};
        const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(tmp, wsSort[mySortSlot + pairIdx * 2ULL], rd, pad);
        Wait<HardEvent::MTE2_S>();
        return tmp.GetValue(0);
    }

    // Ultra-fast vectorized Row using pulled-out non-target mask + WholeReduceSum!
    // Supports up to 512 unique targets without O(C) cnt scan, and overlaps Cast+Adds with label scan!
    __aicore__ inline bool RowFast(uint64_t row, float& outRowSum, bool emit,
                                   uint32_t subId = 0, uint32_t subWorkers = 1) {
        const uint64_t base = row * p->classes;
        const uint32_t size = static_cast<uint32_t>(p->classes);
        if constexpr (kPath != 2U) {
            if (size > tile) {
                return RowFastMultiTile(row, outRowSum, emit, subId, subWorkers);
            }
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

        // V12_C2: Read first labels chunk first (overlapped with cnt=0 only if !cntZeroed).
        // Inactive rows (labels[0] < 0) skip x DMA, CastXToFp32, MTE2_V, and redundant Duplicate!
        const uint32_t probeLen = rowFastProbe;
        const uint32_t firstLabels = static_cast<uint32_t>(p->labels) < probeLen
                                         ? static_cast<uint32_t>(p->labels)
                                         : probeLen;
        if (!cntZeroed) {
            DrainRowFastMte3();
            Wait<HardEvent::S_V>();
            Duplicate(cnt, int32_t(0), size);
        }
        if (firstLabels > 0) {
            const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
            const DataCopyExtParams rdL{1, static_cast<uint32_t>(firstLabels * 4), 0, 0, 0};
            Wait<HardEvent::S_MTE2>();
            DataCopyPad(lbuf, labels[row * p->labels], rdL, padL);
            Wait<HardEvent::MTE2_S>();
        }
        if (!cntZeroed) {
            Wait<HardEvent::V_S>();
            cntZeroed = true;
        }
        if (firstLabels == 0 || lbuf.GetValue(0) < 0) {
            rowFastProbe = 32U;
            if (emit && (subId == 0)) {
                if (!rowFastMte3Pending) Wait<HardEvent::S_MTE3>();
                EmitCountsRange(row, 0, cnt, size);
                rowFastMte3Pending = true;
            }
            outRowSum = 0.0f;
            return true;
        }
        DrainRowFastMte3();
        cntZeroed = false;
        // Active row: issue x DMA NOW so it overlaps the scalar histogram loop on real 910B!
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[base], rdX, padX);
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) {
            x32 = vals.template ReinterpretCast<float>();
        } else {
            x32 = x32Buf.Get<float>();
        }

        // 4x-unrolled histogram: hides UB load latency and stops tracking uniq list once past sort threshold!
        uint16_t uniqStack[64];
        uint32_t numUnique = 0;
        uint32_t totalUnique = 0;
        bool listComplete = true;
        const uint32_t minTrack = (16U * subWorkers + 4U > 64U) ? (16U * subWorkers + 4U) : 64U;
        const uint32_t trackCap = (size >= 64U) ? minTrack : 512U;
        const uint32_t effCap = (trackCap < 512U) ? trackCap : 512U;
        uint32_t end = static_cast<uint32_t>(p->labels);
        for (uint32_t pos = 0; pos < end;) {
            const uint32_t n = (pos == 0) ? firstLabels : ((end - pos < kLabelChunk) ? (end - pos) : kLabelChunk);
            if (pos > 0) Read(lbuf, labels[row * p->labels + pos], n);
            bool hitNeg = false;
            uint32_t i = 0;
            auto lbuf64 = lbuf.template ReinterpretCast<uint64_t>();
            if (listComplete) {
                for (; i + 4U <= n; i += 4U) {
                    const uint64_t p01 = lbuf64.GetValue(i >> 1);
                    const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                    const int32_t k0 = static_cast<int32_t>(p01);
                    const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                    const int32_t k2 = static_cast<int32_t>(p23);
                    const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                    if ((k0 | k1 | k2 | k3) < 0) break;
                    const uint32_t u0 = static_cast<uint32_t>(k0);
                    if (u0 < size) {
                        const int32_t p0 = cnt.GetValue(u0);
                        cnt.SetValue(u0, p0 + 1);
                        if (p0 == 0) {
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
                            ++totalUnique;
                            if (numUnique < 64U) uniqStack[numUnique++] = static_cast<uint16_t>(u3);
                            else if (numUnique < effCap) iswork.SetValue(256U + numUnique++, static_cast<int32_t>(u3));
                            else listComplete = false;
                        }
                    }
                    if (!listComplete) { i += 4U; break; }
                }
            }
            if (!listComplete) {
                for (; i + 4U <= n; i += 4U) {
                    const uint64_t p01 = lbuf64.GetValue(i >> 1);
                    const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                    const int32_t k0 = static_cast<int32_t>(p01);
                    const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                    const int32_t k2 = static_cast<int32_t>(p23);
                    const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                    if ((k0 | k1 | k2 | k3) < 0) break;
                    const uint32_t u0 = static_cast<uint32_t>(k0);
                    if (u0 < size) {
                        const int32_t p0 = cnt.GetValue(u0);
                        cnt.SetValue(u0, p0 + 1);
                        if (p0 == 0) ++totalUnique;
                    }
                    const uint32_t u1 = static_cast<uint32_t>(k1);
                    if (u1 < size) {
                        const int32_t p1 = cnt.GetValue(u1);
                        cnt.SetValue(u1, p1 + 1);
                        if (p1 == 0) ++totalUnique;
                    }
                    const uint32_t u2 = static_cast<uint32_t>(k2);
                    if (u2 < size) {
                        const int32_t p2 = cnt.GetValue(u2);
                        cnt.SetValue(u2, p2 + 1);
                        if (p2 == 0) ++totalUnique;
                    }
                    const uint32_t u3 = static_cast<uint32_t>(k3);
                    if (u3 < size) {
                        const int32_t p3 = cnt.GetValue(u3);
                        cnt.SetValue(u3, p3 + 1);
                        if (p3 == 0) ++totalUnique;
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
        rowFastProbe = (end <= 128U) ? 128U : ((end <= 256U) ? 256U : kLabelChunk);

        const uint32_t nonTargets = size - totalUnique;
        const uint32_t minUT = (totalUnique < nonTargets) ? totalUnique : nonTargets;
        const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
        const uint32_t sortThresh = (subWorkers == 1U && size >= 1024U) ? 64U : (48U * subWorkers);
        const bool useSortPath = (totalUnique > 0U && nonTargets > 0U &&
                                  size >= 64U && sizePad64 <= 4096U && sizePad64 <= pairStride &&
                                  minUT > sortThresh);
        if (useSortPath && subId == 0 && size < sizePad64) {
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            uint32_t i = size;
            if ((i & 1U) != 0U) { cnt.SetValue(i, 0); ++i; }
            for (; i + 2U <= sizePad64; i += 2U) cnt64.SetValue(i >> 1, 0ULL);
        }

        // Emit counts via MTE3 asynchronously (cnt[0..size-1] is NEVER modified until after MTE3_S wait!).
        const bool doEmit = emit && (subId == 0);
        if (doEmit) {
            Wait<HardEvent::S_MTE3>();
            EmitCountsRange(row, 0, cnt, size);
        }

        if (totalUnique == 0 || totalUnique == size) {
            if (totalUnique == 0) cntZeroed = true;
            Wait<HardEvent::MTE2_S>();
            outRowSum = 0.0f;
            if (doEmit) Wait<HardEvent::MTE3_S>();
            return true;
        }

        if (useSortPath && subWorkers > 1U && subId > 0U) {
            Wait<HardEvent::MTE2_S>();
            outRowSum = 0.0f;
            return true;
        }

        // Complete x DMA (and FP16/BF16 -> FP32 cast); skip dead MTE2_S / V_S when useSortPath!
        const bool sortScalarKey = (useSortPath && listComplete && numUnique <= 64U && (numUnique * 48U <= size));
        if constexpr (sizeof(T) == 4) {
            Wait<HardEvent::MTE2_V>();
            if (!useSortPath || sortScalarKey) Wait<HardEvent::MTE2_S>();
        } else {
            Wait<HardEvent::MTE2_V>();
            CastXToFp32(x32, vals, size);
            PipeBarrier<PIPE_V>();
            if (!useSortPath) Wait<HardEvent::V_S>();
        }

        // O(C log C) Hardware Sort32 + MrgSort + 100% Level-0 PIPE_V Prefix Sum!
        if (useSortPath) {
            auto sortA = pairBufA.Get<float>();
            auto sortB = pairBufB.Get<float>();
            Wait<HardEvent::S_V>();
            const uint32_t full64 = size >> 6;
            const uint32_t tail64 = size & 63U;
            const uint32_t nPart = full64 + (tail64 > 0U ? 1U : 0U);
            if (sortScalarKey) {
                Adds(sortB, x32, 1.0f, size);
                const float xFinSum = VecSum1D(x32, swork, size);
                if (!Finite(xFinSum)) {
                    if (doEmit) Wait<HardEvent::MTE3_S>();
                    return false;
                }
                for (uint32_t i = 0; i < numUnique; ++i) {
                    const uint32_t u = static_cast<uint32_t>(uniqStack[i]);
                    sortB.SetValue(u, x32.GetValue(u));
                }
                for (uint32_t i = size; i < sizePad64; ++i) {
                    sortB.SetValue(i, -3.4028234e38f);
                }
                Wait<HardEvent::S_V>();
            } else {
                Cast(mask, cnt, RoundMode::CAST_NONE, size);
                Adds(sortB, x32, 1.0f, size);
                if (full64 > 0U) WholeReduceSum(swork[1536U], x32, 64, static_cast<int32_t>(full64), 1, 1, 8);
                if (tail64 > 0U) WholeReduceSum(swork[1536U + full64], x32[full64 * 64U], static_cast<int32_t>(tail64), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Mins(mask, mask, 1.0f, size);
                if (nPart > 1U) WholeReduceSum(swork[1536U], swork[1536U], static_cast<int32_t>(nPart), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Sub(sortB, sortB, mask, size);
                if (size < sizePad64) {
                    Wait<HardEvent::V_S>();
                    if (!Finite(swork.GetValue(1536U))) {
                        if (doEmit) Wait<HardEvent::MTE3_S>();
                        return false;
                    }
                    auto sortB64 = sortB.template ReinterpretCast<uint64_t>();
                    FloatWord nf; nf.f = -3.4028234e38f;
                    const uint64_t nfPair = static_cast<uint64_t>(nf.u) | (static_cast<uint64_t>(nf.u) << 32);
                    uint32_t i = size;
                    if ((i & 1U) != 0U) { sortB.SetValue(i, -3.4028234e38f); ++i; }
                    for (; i + 2U <= sizePad64; i += 2U) sortB64.SetValue(i >> 1, nfPair);
                    Wait<HardEvent::S_V>();
                } else {
                    PipeBarrier<PIPE_V>();
                }
            }
            auto cntU32 = cnt.template ReinterpretCast<uint32_t>();
            const bool inA = SortPairs32(sortA, sortB, sortB, cntU32, sizePad64);
            // Wait for MTE3 counts store to finish before Extract reuses countsBuf!
            if (doEmit) {
                Wait<HardEvent::MTE3_S>(); Wait<HardEvent::S_V>();
            }
            const bool okEval = EvalSortedRowVec(inA ? sortA : sortB, inA ? sortB : sortA,
                                                 cnt, x32, swork, size, sizePad64, outRowSum);
            if (!sortScalarKey && size == sizePad64 && !Finite(swork.GetValue(1536U))) return false;
            return okEval;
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
            uint32_t activeNtCount = myNtCount;
            if (myNtCount >= 4U && size >= 64U && resumeJ == size) {
                const float negMinX = VecMax1D(shifted, swork, size);
                if (Finite(negMinX)) {
                    const float minX = -negMinX;
                    uint32_t wIdx = 0U;
                    for (uint32_t i = 0; i < myNtCount; ++i) {
                        const float sh = (i < 64U) ? ntShiftedStack[i] : swork.GetValue(768U + i);
                        if (sh > minX) {
                            if (wIdx < 64U) ntShiftedStack[wIdx] = sh;
                            else swork.SetValue(768U + wIdx, sh);
                            ++wIdx;
                        }
                    }
                    activeNtCount = wIdx;
                    if (activeNtCount == 0U) {
                        Wait<HardEvent::S_V>();
                        const float xCheck = VecSum1D(x32, swork, size);
                        if (doEmit) Wait<HardEvent::MTE3_S>();
                        if (!Finite(xCheck)) return false;
                        outRowSum = 0.0f;
                        return true;
                    }
                }
                Wait<HardEvent::S_V>();
            }
            for (uint32_t i = 0; i < activeNtCount; ++i) {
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
            uint32_t activeCount = myCount;
            if (myCount >= 4U && size >= 64U) {
                const float maxShifted = VecMax1D(shifted, swork, size);
                if (Finite(maxShifted)) {
                    uint32_t wIdx = 0U;
                    for (uint32_t k = 0; k < myCount; ++k) {
                        const float sc = (k < 64U) ? cachedScores[k] : swork.GetValue(768U + k);
                        if (sc < maxShifted) {
                            const int32_t wv = (k < 64U) ? cachedWeights[k] : iswork.GetValue(1280U + k);
                            if (wIdx < 64U) {
                                cachedScores[wIdx] = sc;
                                cachedWeights[wIdx] = wv;
                            } else {
                                swork.SetValue(768U + wIdx, sc);
                                iswork.SetValue(1280U + wIdx, wv);
                            }
                            ++wIdx;
                        }
                    }
                    m.prune += activeCount-wIdx; activeCount = wIdx;
                    if (activeCount == 0U) { ++m.zero;
                        Wait<HardEvent::S_V>();
                        const float xCheck = VecSum1D(x32, swork, size);
                        if (doEmit) Wait<HardEvent::MTE3_S>();
                        if (!Finite(xCheck)) return false;
                        outRowSum = 0.0f;
                        return true;
                    }
                }
                Wait<HardEvent::S_V>();
            }
            auto work1 = mask;
            const bool useDualAcc = (activeCount >= 6U && size <= kLabelChunk);
            auto acc1 = lbuf.template ReinterpretCast<float>();
            if (useDualAcc) {
                Duplicate(acc1, 0.0f, size);
                PipeBarrier<PIPE_V>();
            }
            uint32_t i = 0;
            for (; i + 1U < activeCount; i += 2U) {
                const float score0 = (i < 64U) ? cachedScores[i] : swork.GetValue(768U + i);
                const int32_t w0 = (i < 64U) ? cachedWeights[i] : iswork.GetValue(1280U + i);
                const float score1 = (i + 1U < 64U) ? cachedScores[i + 1U] : swork.GetValue(768U + i + 1U);
                const int32_t w1 = (i + 1U < 64U) ? cachedWeights[i + 1U] : iswork.GetValue(1280U + i + 1U);
                Adds(work, shifted, -score0, size);
                Adds(work1, shifted, -score1, size);
                PipeBarrier<PIPE_V>();
                Maxs(work, work, 0.0f, size);
                Maxs(work1, work1, 0.0f, size);
                PipeBarrier<PIPE_V>();
                if (useDualAcc) {
                    if (w0 != 1) Axpy(acc, work, static_cast<float>(w0), static_cast<int32_t>(size));
                    else Add(acc, acc, work, size);
                    if (w1 != 1) Axpy(acc1, work1, static_cast<float>(w1), static_cast<int32_t>(size));
                    else Add(acc1, acc1, work1, size);
                    PipeBarrier<PIPE_V>();
                } else {
                    if (w0 != 1 || w1 != 1) {
                        if (w0 != 1) Muls(work, work, static_cast<float>(w0), size);
                        if (w1 != 1) Muls(work1, work1, static_cast<float>(w1), size);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(work, work, work1, size);
                    PipeBarrier<PIPE_V>();
                    Add(acc, acc, work, size);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (useDualAcc) {
                Add(acc, acc, acc1, size);
                PipeBarrier<PIPE_V>();
            }
            if (i < activeCount) {
                const float score = (i < 64U) ? cachedScores[i] : swork.GetValue(768U + i);
                const int32_t w = (i < 64U) ? cachedWeights[i] : iswork.GetValue(1280U + i);
                Adds(work, shifted, -score, size);
                PipeBarrier<PIPE_V>();
                Maxs(work, work, 0.0f, size);
                PipeBarrier<PIPE_V>();
                if (w != 1) {
                    Axpy(acc, work, static_cast<float>(w), static_cast<int32_t>(size));
                } else {
                    Add(acc, acc, work, size);
                }
                PipeBarrier<PIPE_V>();
            }
        } else {
            bool useRangePrune = false;
            float maxShifted = 0.0f;
            if (size >= 64U) {
                maxShifted = VecMax1D(shifted, swork, size);
                useRangePrune = Finite(maxShifted);
                Wait<HardEvent::S_V>();
            }
            bool anyUsed = false;
            uint32_t targetIdx = 0;
            for (uint32_t l = 0; l < size; ++l) {
                const int32_t w = cnt.GetValue(l);
                if (!w) continue;
                if (subWorkers == 1 || (targetIdx % subWorkers == subId)) {
                    const float score = x32.GetValue(l);
                    if (!Finite(score)) { anyNonFinite = true; break; }
                    if (!useRangePrune || score < maxShifted) {
                        anyUsed = true;
                        Adds(work, shifted, -score, size);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, size);
                        PipeBarrier<PIPE_V>();
                        if (w != 1) {
                            Axpy(acc, work, static_cast<float>(w), static_cast<int32_t>(size));
                        } else {
                            Add(acc, acc, work, size);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
                ++targetIdx;
            }
            if (!anyNonFinite && !anyUsed) {
                const float xCheck = VecSum1D(x32, swork, size);
                if (doEmit) Wait<HardEvent::MTE3_S>();
                if (!Finite(xCheck)) return false;
                outRowSum = 0.0f;
                return true;
            }
        }

        if (doEmit) Wait<HardEvent::MTE3_S>();
        if (anyNonFinite) return false;
        if (listComplete && numUnique <= 64U) {
            Wait<HardEvent::V_S>();
            for (uint32_t i = 0; i < numUnique; ++i) {
                acc.SetValue(static_cast<uint32_t>(uniqStack[i]), 0.0f);
            }
            Wait<HardEvent::S_V>();
        } else {
            Cast(mask, cnt, RoundMode::CAST_NONE, size);
            Duplicate(work, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Mins(mask, mask, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Sub(mask, work, mask, size);
            PipeBarrier<PIPE_V>();
            Mul(acc, acc, mask, size);
            PipeBarrier<PIPE_V>();
        }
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
    __aicore__ inline bool Near16Tie(float) const {
        return false;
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
        buf.template ReinterpretCast<uint64_t>().SetValue(
            0, static_cast<uint64_t>(fw.u) | (static_cast<uint64_t>(needExact ? 1U : 0U) << 32));
        Write(wsSlots[uint64_t(slotId) * kFastSlotWords], buf, kFastPayloadWords);
    }

    static constexpr uint32_t kFastSlotWords = 128U;
    static constexpr uint32_t kFastPayloadWords = 8U;

    __aicore__ inline void ReadFastSlots(LocalTensor<uint32_t> dst, uint32_t firstSlot, uint32_t count) {
        // Each worker owns a 512-byte L2-cacheline-isolated slot in GM (0 false sharing). DMA its 32B payload.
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
            const uint64_t hdr = src.template ReinterpretCast<uint64_t>().GetValue((i * kFastPayloadWords) >> 1);
            FloatWord value;
            value.u = static_cast<uint32_t>(hdr);
            sum += value.f;
            needExact |= static_cast<uint32_t>(hdr >> 32) != 0U;
        }
    }

    __aicore__ inline void GatherFastSlots(uint32_t firstSlot, uint32_t count, float& sum, bool& needExact) {
        const uint32_t pairWords = pairStride * 2U;
        const bool usePairBuf = (pairWords > 1792U);
        auto buf = usePairBuf ? pairBufA.Get<uint32_t>() : sumWorkBuf.Get<uint32_t>();
        const uint32_t slotsPerRead = (usePairBuf ? pairWords : 1792U) / kFastPayloadWords;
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
    __aicore__ inline void CopyLocalF32(LocalTensor<float> dst, uint32_t dOff,
                                        LocalTensor<float> src, uint32_t sOff, uint32_t cnt) {
        if (cnt == 0U) return;
        auto dst64 = dst.template ReinterpretCast<uint64_t>();
        auto src64 = src.template ReinterpretCast<uint64_t>();
        auto dst32 = dst.template ReinterpretCast<uint32_t>();
        auto src32 = src.template ReinterpretCast<uint32_t>();
        uint32_t k = 0U;
        if (((dOff ^ sOff) & 1U) == 0U) {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            for (; k + 2U <= cnt; k += 2U) {
                dst64.SetValue((dOff + k) >> 1, src64.GetValue((sOff + k) >> 1));
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        } else {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            if (k + 2U <= cnt) {
                // Now dOff+k is even, sOff+k is odd: read 1 leading u32, then 64-bit src -> 64-bit dst!
                uint32_t carry = src32.GetValue(sOff + k);
                for (; k + 3U <= cnt; k += 2U) {
                    const uint64_t sPair = src64.GetValue((sOff + k + 1U) >> 1);
                    const uint64_t outP = static_cast<uint64_t>(carry) | ((sPair & 0xffffffffULL) << 32);
                    dst64.SetValue((dOff + k) >> 1, outP);
                    carry = static_cast<uint32_t>(sPair >> 32);
                }
                if (k + 2U <= cnt) {
                    const uint32_t nextW = src32.GetValue(sOff + k + 1U);
                    dst64.SetValue((dOff + k) >> 1, static_cast<uint64_t>(carry) | (static_cast<uint64_t>(nextW) << 32));
                    k += 2U;
                } else if (k < cnt) {
                    dst32.SetValue(dOff + k, carry);
                    ++k;
                }
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        }
    }

    __aicore__ inline void CopyLocalU16(LocalTensor<uint16_t> dst, uint32_t dOff,
                                        LocalTensor<uint16_t> src, uint32_t sOff, uint32_t cnt) {
        if (cnt == 0U) return;
        auto dst64 = dst.template ReinterpretCast<uint64_t>();
        auto src64 = src.template ReinterpretCast<uint64_t>();
        auto dst32 = dst.template ReinterpretCast<uint32_t>();
        auto src32 = src.template ReinterpretCast<uint32_t>();
        uint32_t k = 0U;
        if (((dOff ^ sOff) & 3U) == 0U) {
            while (k < cnt && (((dOff + k) & 3U) != 0U)) {
                dst.SetValue(dOff + k, src.GetValue(sOff + k));
                ++k;
            }
            for (; k + 4U <= cnt; k += 4U) {
                dst64.SetValue((dOff + k) >> 2, src64.GetValue((sOff + k) >> 2));
            }
            for (; k + 2U <= cnt; k += 2U) {
                dst32.SetValue((dOff + k) >> 1, src32.GetValue((sOff + k) >> 1));
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        } else if (((dOff ^ sOff) & 1U) == 0U) {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            for (; k + 2U <= cnt; k += 2U) {
                dst32.SetValue((dOff + k) >> 1, src32.GetValue((sOff + k) >> 1));
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        } else {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            if (k + 2U <= cnt) {
                uint16_t carry = src.GetValue(sOff + k);
                for (; k + 3U <= cnt; k += 2U) {
                    const uint32_t sPair = src32.GetValue((sOff + k + 1U) >> 1);
                    const uint32_t outP = static_cast<uint32_t>(carry) | ((sPair & 0xffffU) << 16);
                    dst32.SetValue((dOff + k) >> 1, outP);
                    carry = static_cast<uint16_t>(sPair >> 16);
                }
                if (k + 2U <= cnt) {
                    const uint16_t nextW = src.GetValue(sOff + k + 1U);
                    dst32.SetValue((dOff + k) >> 1, static_cast<uint32_t>(carry) | (static_cast<uint32_t>(nextW) << 16));
                    k += 2U;
                } else if (k < cnt) {
                    dst.SetValue(dOff + k, carry);
                    ++k;
                }
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        }
    }

    __aicore__ inline void ParallelGatherYFromWs(uint32_t id, uint32_t workers, GM_ADDR yp,
                                                 uint64_t ySlotElems, uint64_t baseG, uint64_t extraG,
                                                 uint64_t rowUnit, uint32_t bufElems, uint32_t sworkFloats) {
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

            const uint32_t swPkOff = (sworkFloats >= 2560U) ? (sworkFloats - 1280U) : 1024U;
            const uint32_t swRdCap = swPkOff * (4U / sizeof(T));
            const uint32_t swPkCap = (sworkFloats - swPkOff) * (4U / sizeof(T));
            if (uint64_t(wn) * ySlotElems <= swRdCap && n <= swPkCap) {
                // Single batched Read via sumWorkBuf (up to 36 KB) for ALL overlapping workers!
                if constexpr (sizeof(T) == 4) {
                    auto rdB = sumWorkBuf.Get<float>();
                    auto pkB = sumWorkBuf.Get<float>()[swPkOff];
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
                        CopyLocalF32(pkB, dOff, rdB, sOff, cnt);
                    }
                    Write(y32[pos], pkB, n);
                } else {
                    auto rdB = sumWorkBuf.Get<uint16_t>();
                    auto pkB = sumWorkBuf.Get<uint16_t>()[swPkOff * 2U];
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
                        CopyLocalU16(pkB, dOff, rdB, sOff, cnt);
                    }
                    Write(y16[pos], pkB, n);
                }
            } else if (uint64_t(wn) * ySlotElems <= capElems) {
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
                        CopyLocalF32(pkB, dOff, rdB, sOff, cnt);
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
                        CopyLocalU16(pkB, dOff, rdB, sOff, cnt);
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
                                CopyLocalF32(pkB, dOff, rdB, sOff, cnt);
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
                            CopyLocalF32(pkB, dOff, rdB, 0U, cnt);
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
                                CopyLocalU16(pkB, dOff, rdB, sOff, cnt);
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
                            CopyLocalU16(pkB, dOff, rdB, 0U, cnt);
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
                    CopyLocalF32(wrBuf.template ReinterpretCast<float>(), filled, rdBuf.template ReinterpretCast<float>(), 0U, take);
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

        // V13_C5: Read labels first (overlapped with cnt=0); skip x DMA + Cast + Adds on all-inactive chunks!
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(chunkRows * labelCount * 4), 0, 0, 0};
        if (!batchCntZeroed) Duplicate(cnt, int32_t(0), cntAligned);
        DataCopyPad(ids, labels[r0 * labelCount], rdL, padL);
        Wait<HardEvent::MTE2_S>();
        bool anyLabelActive = false;
        for (uint32_t row = 0; row < chunkRows; ++row) {
            if (ids.GetValue(row * labelCount) >= 0) { anyLabelActive = true; break; }
        }
        if (!anyLabelActive) {
            if (!batchCntZeroed) {
                Wait<HardEvent::V_S>();
                batchCntZeroed = true;
            }
            Wait<HardEvent::S_MTE3>();
            EmitCountsRange(r0, 0, cnt, totalElems);
            if (!p->reduction) {
                if constexpr (sizeof(T) == 4) {
                    auto out64 = out32.template ReinterpretCast<uint64_t>();
                    uint32_t row = 0U;
                    for (; row + 2U <= chunkRows; row += 2U) out64.SetValue(row >> 1, 0ULL);
                    if (row < chunkRows) out32.SetValue(row, 0.0f);
                } else {
                    auto out64 = out16.template ReinterpretCast<uint64_t>();
                    uint32_t row = 0U;
                    for (; row + 4U <= chunkRows; row += 4U) out64.SetValue(row >> 2, 0ULL);
                    for (; row < chunkRows; ++row) out16.SetValue(row, static_cast<uint16_t>(0U));
                }
                const DataCopyExtParams wrY{1, static_cast<uint32_t>(chunkRows * sizeof(T)), 0, 0, 0};
                if (writeYWs) {
                    if constexpr (sizeof(T) == 4) DataCopyPad(wsY32[wsYFlatOff], out32, wrY);
                    else DataCopyPad(wsY16[wsYFlatOff], out16, wrY);
                } else {
                    if constexpr (sizeof(T) == 4) DataCopyPad(y32[r0], out32, wrY);
                    else DataCopyPad(y16[r0], out16, wrY);
                }
            } else if (directOutput) {
                if constexpr (sizeof(T) == 4) { out32.SetValue(0, 0.0f); Write(y32, out32, 1); }
                else { out16.SetValue(0, static_cast<uint16_t>(0U)); Write(y16, out16, 1); }
            }
            Wait<HardEvent::MTE3_S>();
            return;
        }
        batchCntZeroed = false;
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{(classes == cStride || chunkRows == 1) ? uint16_t(1) : static_cast<uint16_t>(chunkRows),
                                    static_cast<uint32_t>(((classes == cStride || chunkRows == 1) ? totalElems : classes) * sizeof(T)),
                                    0, 0, 0};
        if (!vecMask) Duplicate(maskAll, 1.0f, strideElems);
        Duplicate(accAll, 0.0f, strideElems);
        if (useBrcb) {
            Duplicate(swork[4224U], 0.0f, 2048U);
        }
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[r0 * classes], rdX, padX);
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

        // Stack-tracked Zero-Shuffle scan: ZERO imeta UB writes & ZERO hasDup second pass on useBrcb fast path!
        auto imeta = sumWorkBuf.Get<int32_t>();
        uint16_t rowOff[256];
        uint16_t rowNumT[256];
        uint8_t rowNonFin[256];
        uint8_t rowHasDup[256];
        uint16_t stepActiveCnt[128];
        uint8_t stepHasDup[128];
        uint16_t curUniq[128];
        if (useBrcb) {
            for (uint32_t k = 0; k < tiBatch; ++k) { stepActiveCnt[k] = 0U; stepHasDup[k] = 0U; }
        }
        uint32_t uniqCursor = 0;
        bool directOverflow = false;
        const uint32_t cPad64Pre = (classes + 63U) / 64U * 64U;
        const uint32_t sortThreshPre = (vecMask && classes == cPad64Pre) ? (useBrcb ? 72U : 48U) : (useBrcb ? 96U : 64U);
        const bool canSortChunk = (classes >= 32U && cPad64Pre <= 512U && 2U * cPad64Pre <= pairStride);
        bool chunkHitSort = false;

        auto ids64 = ids.template ReinterpretCast<uint64_t>();
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t sBase = row * cStride;
            const uint32_t lbase = row * labelCount;
            if (!vecMask && !chunkHitSort) {
                for (uint32_t j = classes; j < cStride; ++j) maskAll.SetValue(sBase + j, 0.0f);
            }
            rowOff[row] = static_cast<uint16_t>(uniqCursor);
            uint32_t numT = 0;
            bool nonFin = false;
            bool hasDup = false;
            uint64_t cachedPair = 0ULL;
            bool hasCachedPair = false;
            for (uint32_t j = 0; j < labelCount; ++j) {
                int32_t label;
                if (hasCachedPair) {
                    label = static_cast<int32_t>(cachedPair >> 32);
                    hasCachedPair = false;
                } else if (((lbase + j) & 1U) == 0U && j + 1U < labelCount) {
                    cachedPair = ids64.GetValue((lbase + j) >> 1);
                    label = static_cast<int32_t>(cachedPair);
                    hasCachedPair = true;
                } else {
                    label = ids.GetValue(lbase + j);
                }
                if (label < 0) break;
                const uint32_t ul = static_cast<uint32_t>(label);
                if (ul < classes) {
                    const uint32_t pos = base + ul;
                    const int32_t prev = cnt.GetValue(pos);
                    if (prev == 0) {
                        if (canSortChunk && (chunkHitSort || numT > sortThreshPre)) {
                            ++numT;
                        } else {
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
                        }
                    } else {
                        hasDup = true;
                        if (useBrcb && !directOverflow && !(canSortChunk && (chunkHitSort || numT > sortThreshPre))) {
                            for (uint32_t dt = 0; dt < numT; ++dt) {
                                if (curUniq[dt] == static_cast<uint16_t>(ul)) {
                                    swork.SetValue(5248U + dt * rowsPad + row, static_cast<float>(prev + 1));
                                    stepHasDup[dt] = 1U;
                                    break;
                                }
                            }
                        }
                    }
                    cnt.SetValue(pos, prev + 1);
                }
            }
            rowNumT[row] = static_cast<uint16_t>(numT);
            rowNonFin[row] = nonFin ? 1U : 0U;
            rowHasDup[row] = hasDup ? 1U : 0U;
            if (canSortChunk && numT > sortThreshPre && numT < classes && !nonFin) {
                chunkHitSort = true;
            }
            if (useBrcb && !directOverflow && !chunkHitSort) {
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
        uint32_t sumActiveT = 0;
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t numT = rowNumT[row];
            if (numT > 0 && numT < classes && rowNonFin[row] == 0U) {
                if (numT > maxNumT) maxNumT = numT;
                sumActiveT += numT;
            }
        }

        const bool anyActive = (maxNumT > 0U);
        const bool fastReduce64 = (cStride > 64U && (cStride & 63U) == 0U && classes == cStride);
        const uint32_t full64Reduce = classes / 64U;

        // O(C log C) Hardware Sort32 + MrgSort + 100% Vectorized EvalSortedRowVec inside ProcessBatchChunk!
        const uint32_t cPad64 = (classes + 63U) / 64U * 64U;
        const uint32_t sortThresh = (vecMask && classes == cPad64) ? (useBrcb ? 72U : 48U) : (useBrcb ? 96U : 64U);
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
            // V14_C2: Single chunk-wide finite check when vecMask (eliminates chunkRows per-row VecSum1D calls!)
            bool chunkAllFinite = false;
            if (vecMask) {
                const float allXSum = VecSum1D(x32All, swork, strideElems);
                chunkAllFinite = Finite(allXSum);
                Wait<HardEvent::S_V>();
            }
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            auto rowW64 = rowW32.template ReinterpretCast<uint64_t>();
            auto x32All64 = x32All.template ReinterpretCast<uint64_t>();
            float totalSum = 0.0f;
            bool needExactAll = false;
            uint32_t sortPrevBits = 0U;
            auto out64S = out32.template ReinterpretCast<uint64_t>();
            auto out16_32S = out16.template ReinterpretCast<uint32_t>();
            for (uint32_t row = 0; row < chunkRows; ++row) {
                const uint32_t numT = rowNumT[row];
                const uint32_t base = row * classes;
                const uint32_t sBase = row * cStride;
                float rSum = 0.0f;
                bool ok = true;
                if (rowNonFin[row] != 0U) {
                    ok = false;
                } else if (numT > 0U && numT < classes) {
                    bool rowFin = chunkAllFinite;
                    if (!rowFin) {
                        const float xRowSum = VecSum1D(x32All[sBase], swork, classes);
                        rowFin = Finite(xRowSum);
                        if (rowFin) Wait<HardEvent::S_V>();
                    }
                    if (!rowFin) {
                        ok = false;
                    } else {
                        LocalTensor<uint32_t> sortW = rowWU32;
                        if (vecMask && (classes == cPad64)) {
                            Cast(rowX32, cnt[base], RoundMode::CAST_NONE, classes);
                            Adds(rowKey, x32All[sBase], 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Mins(rowX32, rowX32, 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Sub(rowKey, rowKey, rowX32, classes);
                            PipeBarrier<PIPE_V>();
                            sortW = cnt.template ReinterpretCast<uint32_t>()[base];
                        } else if ((base & 7U) == 0U) {
                            Cast(rowX32, cnt[base], RoundMode::CAST_NONE, classes);
                            Adds(rowKey, x32All[sBase], 1.0f, classes);
                            Adds(rowW32, cnt[base], int32_t(0), classes);
                            PipeBarrier<PIPE_V>();
                            Mins(rowX32, rowX32, 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Sub(rowKey, rowKey, rowX32, classes);
                            Wait<HardEvent::V_S>();
                            for (uint32_t j = classes; j < cPad64; ++j) {
                                rowW32.SetValue(j, 0);
                                rowKey.SetValue(j, -3.4028234e38f);
                            }
                            Wait<HardEvent::S_V>();
                        } else {
                            uint32_t j = 0U;
                            if (((base & 1U) == 0U) && ((sBase & 1U) == 0U)) {
                                for (; j + 1U < classes; j += 2U) {
                                    const uint64_t wp = cnt64.GetValue((base + j) >> 1);
                                    rowW64.SetValue(j >> 1, wp);
                                    const int32_t w0 = static_cast<int32_t>(wp);
                                    const int32_t w1 = static_cast<int32_t>(wp >> 32);
                                    const uint64_t xp = x32All64.GetValue((sBase + j) >> 1);
                                    FloatWord f0, f1;
                                    f0.u = static_cast<uint32_t>(xp);
                                    f1.u = static_cast<uint32_t>(xp >> 32);
                                    FloatWord k0, k1;
                                    k0.f = (w0 == 0) ? (f0.f + 1.0f) : f0.f;
                                    k1.f = (w1 == 0) ? (f1.f + 1.0f) : f1.f;
                                    rowKey.template ReinterpretCast<uint64_t>().SetValue(
                                        j >> 1, static_cast<uint64_t>(k0.u) | (static_cast<uint64_t>(k1.u) << 32));
                                }
                            }
                            for (; j < classes; ++j) {
                                const int32_t wv = cnt.GetValue(base + j);
                                rowW32.SetValue(j, wv);
                                const float xv = x32All.GetValue(sBase + j);
                                rowKey.SetValue(j, wv == 0 ? (xv + 1.0f) : xv);
                            }
                            for (uint32_t jp = classes; jp < cPad64; ++jp) {
                                rowW32.SetValue(jp, 0);
                                rowKey.SetValue(jp, -3.4028234e38f);
                            }
                            Wait<HardEvent::S_V>();
                        }
                        const bool inA = SortPairs32(sortA, sortB, rowKey, sortW, cPad64);
                        ok = EvalSortedRowVec(inA ? sortA : sortB, inA ? sortB : sortA,
                                              rowW32, rowX32, swork, classes, cPad64, rSum);
                        if (row + 1U < chunkRows && !(vecMask && (classes == cPad64))) Wait<HardEvent::S_V>();
                    }
                }
                if (!p->reduction) {
                    uint32_t bits = 0;
                    const float val = ok ? (rSum * invC) : 0.0f;
                    if (ok && Finite(val) && !Near16Tie(val)) {
                        bits = FloatToOutBits(val);
                    } else {
                        MarginSum one{};
                        EvalBatchRowExact(row, classes, cStride, cnt, x32All, sortA, one);
                        bits = Result(one, divisor);
                    }
                    if constexpr (sizeof(T) == 4) {
                        if ((row & 1U) == 0U) {
                            sortPrevBits = bits;
                            if (row + 1U == chunkRows) { FloatWord v; v.u = bits; out32.SetValue(row, v.f); }
                        } else {
                            out64S.SetValue(row >> 1, static_cast<uint64_t>(sortPrevBits) | (static_cast<uint64_t>(bits) << 32));
                        }
                    } else {
                        const uint32_t b16 = bits & 0xffffU;
                        if ((row & 1U) == 0U) {
                            sortPrevBits = b16;
                            if (row + 1U == chunkRows) out16.SetValue(row, static_cast<uint16_t>(b16));
                        } else {
                            out16_32S.SetValue(row >> 1, sortPrevBits | (b16 << 16));
                        }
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

        const bool brcbSparsePrimal = (useBrcb && !directOverflow && cStride >= 256U && sumActiveT * 5U < maxNumT * chunkRows * 3U);
        if (anyActive && useBrcb && !directOverflow && !brcbSparsePrimal) {
            auto brc = brcBuf.Get<float>();
            const uint8_t rCnt = static_cast<uint8_t>(chunkRows);
            const uint8_t repStride = static_cast<uint8_t>(cStride / 8U);
            const BinaryRepeatParams rep{1, 1, 0, repStride, repStride, 1};
            bool allW1[128];
            {
                // FAST ZERO-SHUFFLE PATH: swork[4224..] and swork[5248..] are ALREADY populated (including duplicates)!
                for (uint32_t dt = 0; dt < maxNumT; ++dt) {
                    allW1[dt] = (stepActiveCnt[dt] == chunkRows) && (stepHasDup[dt] == 0U);
                }
                Wait<HardEvent::S_V>();
                if (vecMask) {
                    auto work1 = maskAll;
                    auto brc1 = brc[rowsPad * 8U];
                    const uint8_t brcRep = static_cast<uint8_t>(rowsPad / 8U);
                    uint32_t dt = 0;
                    bool brcPrefetched = false;
                    const bool useSworkAcc = (strideElems <= 4224U);
                    const bool useDualAcc = (maxNumT >= 4U) && (useSworkAcc || (chunkRows * labelCount >= strideElems));
                    auto accAll1 = useSworkAcc ? swork : ids.template ReinterpretCast<float>();
                    if (maxNumT >= 2U) {
                        if (useDualAcc) Duplicate(accAll1, 0.0f, strideElems);
                        Brcb(brc, swork[4224U], brcRep, BrcbRepeatParams{1, 8});
                        Brcb(brc1, swork[4224U + rowsPad], brcRep, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();
                        brcPrefetched = true;
                    }
                    for (; dt + 1U < maxNumT; dt += 2U) {
                        for (uint32_t c = 0; c < full64; ++c) {
                            Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                            Sub(work1[c * 64U], shiftedAll[c * 64U], brc1, 64, rCnt, rep);
                        }
                        if (tail64) {
                            Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                            Sub(work1[full64 * 64U], shiftedAll[full64 * 64U], brc1, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, strideElems);
                        Maxs(work1, work1, 0.0f, strideElems);
                        if (!allW1[dt] || !allW1[dt + 1U]) {
                            if (!allW1[dt]) Brcb(brc, swork[5248U + dt * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            if (!allW1[dt + 1U]) Brcb(brc1, swork[5248U + (dt + 1U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                            if (!allW1[dt]) {
                                for (uint32_t c = 0; c < full64; ++c) Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                                if (tail64) Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                            }
                            if (!allW1[dt + 1U]) {
                                for (uint32_t c = 0; c < full64; ++c) Mul(work1[c * 64U], work1[c * 64U], brc1, 64, rCnt, rep);
                                if (tail64) Mul(work1[full64 * 64U], work1[full64 * 64U], brc1, tail64, rCnt, rep);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        if (useDualAcc) {
                            Add(accAll, accAll, work, strideElems);
                            Add(accAll1, accAll1, work1, strideElems);
                            if (dt + 3U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                                Brcb(brc1, swork[4224U + (dt + 3U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            } else if (dt + 2U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            }
                            PipeBarrier<PIPE_V>();
                        } else {
                            Add(work, work, work1, strideElems);
                            if (dt + 3U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                                Brcb(brc1, swork[4224U + (dt + 3U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            } else if (dt + 2U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            }
                            PipeBarrier<PIPE_V>();
                            Add(accAll, accAll, work, strideElems);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    if (useDualAcc) {
                        Add(accAll, accAll, accAll1, strideElems);
                        PipeBarrier<PIPE_V>();
                    }
                    if (dt < maxNumT) {
                        if (!brcPrefetched) {
                            Brcb(brc, swork[4224U + dt * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t c = 0; c < full64; ++c) Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                        if (tail64) Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, strideElems);
                        if (!allW1[dt]) {
                            Brcb(brc, swork[5248U + dt * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t c = 0; c < full64; ++c) Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                            if (tail64) Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                        Add(accAll, accAll, work, strideElems);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    const uint8_t brcRepN = static_cast<uint8_t>(rowsPad / 8U);
                    if (maxNumT > 0U) {
                        Brcb(brc, swork[4224U], brcRepN, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t dt = 0; dt < maxNumT; ++dt) {
                        for (uint32_t c = 0; c < full64; ++c) Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                        if (tail64) Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, strideElems);
                        if (!allW1[dt]) {
                            Brcb(brc, swork[5248U + dt * rowsPad], brcRepN, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t c = 0; c < full64; ++c) Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                            if (tail64) Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                        Add(accAll, accAll, work, strideElems);
                        if (dt + 1U < maxNumT) {
                            Brcb(brc, swork[4224U + (dt + 1U) * rowsPad], brcRepN, BrcbRepeatParams{1, 8});
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
        } else {
            uint8_t tiHasDup[128];
            if (anyActive) {
                const uint32_t dupLim = (maxNumT < 128U) ? maxNumT : 128U;
                for (uint32_t ti = 0; ti < dupLim; ++ti) tiHasDup[ti] = brcbSparsePrimal ? stepHasDup[ti] : 0U;
                if (useBrcb && directOverflow) {
                    uint32_t cursor = 0U;
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t base = row * classes;
                        const uint32_t sBase = row * cStride;
                        rowOff[row] = static_cast<uint16_t>(cursor);
                        uint32_t nt = 0U;
                        uint8_t rDup = 0U;
                        for (uint32_t ul = 0; ul < classes; ++ul) {
                            const int32_t wv = cnt.GetValue(base + ul);
                            if (wv > 0) {
                                swork.SetValue(2176U + cursor, x32All.GetValue(sBase + ul));
                                imeta.SetValue(4224U + cursor, wv);
                                if (wv != 1) { rDup = 1U; if (nt < 128U) tiHasDup[nt] = 1U; }
                                ++cursor;
                                ++nt;
                            }
                        }
                        rowNumT[row] = static_cast<uint16_t>(nt);
                        rowHasDup[row] = rDup;
                    }
                } else if (!brcbSparsePrimal) {
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t base = row * classes;
                        if (rowHasDup[row] == 0U) continue;
                        const uint32_t off = rowOff[row];
                        const uint32_t numT = rowNumT[row];
                        for (uint32_t ti = 0; ti < numT; ++ti) {
                            const uint32_t ul = static_cast<uint32_t>(imeta.GetValue(6272U + off + ti));
                            const int32_t wv = cnt.GetValue(base + ul);
                            imeta.SetValue(4224U + off + ti, wv);
                            if (wv != 1 && ti < 128U) tiHasDup[ti] = 1U;
                        }
                    }
                }
            }
            Wait<HardEvent::S_V>();
            if (anyActive) {
                const bool canUnroll2 = (maxNumT >= 2U) && (vecMask || (!brcbSparsePrimal && strideElems <= 2048U));
                const bool useSworkAcc = brcbSparsePrimal && vecMask && (strideElems <= 4224U);
                const bool useDualAcc = canUnroll2 && (maxNumT >= 4U) && (useSworkAcc || (!directOutput && strideElems <= kLabelChunk) || chunkRows * labelCount >= strideElems);
                auto work1 = vecMask ? maskAll : swork;
                auto accAll1 = useSworkAcc ? swork : ids.template ReinterpretCast<float>();
                if (useDualAcc) {
                    Duplicate(accAll1, 0.0f, strideElems);
                    PipeBarrier<PIPE_V>();
                }
                uint32_t ti = 0;
                if (canUnroll2) {
                    for (; ti + 1U < maxNumT; ti += 2U) {
                        const bool needMul0 = (ti >= 128U) || (tiHasDup[ti] != 0U);
                        const bool needMul1 = (ti + 1U >= 128U) || (tiHasDup[ti + 1U] != 0U);
                        for (uint32_t row = 0; row < chunkRows; ++row) {
                            const uint32_t numT = rowNumT[row];
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                            const uint32_t off = rowOff[row];
                            const uint32_t sBase = row * cStride;
                            const float sc0 = brcbSparsePrimal ? swork.GetValue(4224U + ti * rowsPad + row) : swork.GetValue(2176U + off + ti);
                            Adds(work[sBase], shiftedAll[sBase], -sc0, cStride);
                            if (ti + 1U < numT) {
                                const float sc1 = brcbSparsePrimal ? swork.GetValue(4224U + (ti + 1U) * rowsPad + row) : swork.GetValue(2176U + off + ti + 1U);
                                Adds(work1[sBase], shiftedAll[sBase], -sc1, cStride);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        for (uint32_t row = 0; row < chunkRows; ++row) {
                            const uint32_t numT = rowNumT[row];
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                            const uint32_t sBase = row * cStride;
                            Maxs(work[sBase], work[sBase], 0.0f, cStride);
                            if (ti + 1U < numT) Maxs(work1[sBase], work1[sBase], 0.0f, cStride);
                        }
                        PipeBarrier<PIPE_V>();
                        if (needMul0 || needMul1) {
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                                const uint32_t off = rowOff[row];
                                const uint32_t sBase = row * cStride;
                                if (rowHasDup[row] == 0U) continue;
                                if (needMul0) {
                                    const float wf0 = brcbSparsePrimal ? swork.GetValue(5248U + ti * rowsPad + row) : static_cast<float>(static_cast<int32_t>(imeta.GetValue(4224U + off + ti)));
                                    if (wf0 != 1.0f) Muls(work[sBase], work[sBase], wf0, cStride);
                                }
                                if (needMul1 && ti + 1U < numT) {
                                    const float wf1 = brcbSparsePrimal ? swork.GetValue(5248U + (ti + 1U) * rowsPad + row) : static_cast<float>(static_cast<int32_t>(imeta.GetValue(4224U + off + ti + 1U)));
                                    if (wf1 != 1.0f) Muls(work1[sBase], work1[sBase], wf1, cStride);
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        if (useDualAcc) {
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                                const uint32_t sBase = row * cStride;
                                Add(accAll[sBase], accAll[sBase], work[sBase], cStride);
                                if (ti + 1U < numT) Add(accAll1[sBase], accAll1[sBase], work1[sBase], cStride);
                            }
                            PipeBarrier<PIPE_V>();
                        } else {
                            bool anyPair = false;
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti + 1U < numT && numT < classes && rowNonFin[row] == 0U) {
                                    const uint32_t sBase = row * cStride;
                                    Add(work[sBase], work[sBase], work1[sBase], cStride);
                                    anyPair = true;
                                }
                            }
                            if (anyPair) PipeBarrier<PIPE_V>();
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                                const uint32_t sBase = row * cStride;
                                Add(accAll[sBase], accAll[sBase], work[sBase], cStride);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    if (useDualAcc) {
                        Add(accAll, accAll, accAll1, strideElems);
                        PipeBarrier<PIPE_V>();
                    }
                }
                for (; ti < maxNumT; ++ti) {
                    const bool needMul = (ti >= 128U) || (tiHasDup[ti] != 0U);
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t numT = rowNumT[row];
                        if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                        const uint32_t off = rowOff[row];
                        const uint32_t sBase = row * cStride;
                        const float score = brcbSparsePrimal ? swork.GetValue(4224U + ti * rowsPad + row) : swork.GetValue(2176U + off + ti);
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
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U || rowHasDup[row] == 0U) continue;
                            const uint32_t off = rowOff[row];
                            const float wf = brcbSparsePrimal ? swork.GetValue(5248U + ti * rowsPad + row) : static_cast<float>(static_cast<int32_t>(imeta.GetValue(4224U + off + ti)));
                            if (wf != 1.0f) {
                                const uint32_t sBase = row * cStride;
                                Muls(work[sBase], work[sBase], wf, cStride);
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
                Duplicate(work, 1.0f, strideElems);
                PipeBarrier<PIPE_V>();
                Mins(maskAll, maskAll, 1.0f, strideElems);
                PipeBarrier<PIPE_V>();
                Sub(maskAll, work, maskAll, strideElems);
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
        Wait<HardEvent::S_V>();
        Duplicate(cnt, int32_t(0), totalElems);
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[r0 * classes], rdX, padX);
        DataCopyPad(ids, labels[r0 * labelCount], rdL, padL);
        Wait<HardEvent::V_S>();
        Wait<HardEvent::MTE2_S>();

        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        float chunkSum = 0.0f;
        bool chunkNeedExact = false;

        auto ids64 = ids.template ReinterpretCast<uint64_t>();
        auto vals64 = vals.template ReinterpretCast<uint64_t>();
        auto vals32 = vals.template ReinterpretCast<uint32_t>();
        auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
        auto out64 = out32.template ReinterpretCast<uint64_t>();
        uint32_t prevOutBits = 0U;
        auto out16_32 = out16.template ReinterpretCast<uint32_t>();
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t lbase = row * labelCount;
            int32_t cReg[16];
            for (uint32_t j = 0; j < classes; ++j) cReg[j] = 0;
            uint8_t uniq[16];
            uint32_t numT = 0;
            uint32_t j = 0;
            if ((lbase & 1U) != 0U && j < labelCount) {
                const int32_t label = ids.GetValue(lbase);
                if (label < 0) j = labelCount;
                else {
                    const uint32_t ul = static_cast<uint32_t>(label);
                    if (ul < classes) {
                        if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                        cReg[ul] += 1;
                    }
                    j = 1U;
                }
            }
            for (; j + 2U <= labelCount; j += 2U) {
                const uint64_t p01 = ids64.GetValue((lbase + j) >> 1);
                const int32_t k0 = static_cast<int32_t>(p01);
                if (k0 < 0) { j = labelCount; break; }
                const uint32_t u0 = static_cast<uint32_t>(k0);
                if (u0 < classes) {
                    if (cReg[u0] == 0) uniq[numT++] = static_cast<uint8_t>(u0);
                    cReg[u0] += 1;
                }
                const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                if (k1 < 0) { j = labelCount; break; }
                const uint32_t u1 = static_cast<uint32_t>(k1);
                if (u1 < classes) {
                    if (cReg[u1] == 0) uniq[numT++] = static_cast<uint8_t>(u1);
                    cReg[u1] += 1;
                }
            }
            if (j < labelCount) {
                const int32_t label = ids.GetValue(lbase + j);
                if (label >= 0) {
                    const uint32_t ul = static_cast<uint32_t>(label);
                    if (ul < classes) {
                        if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                        cReg[ul] += 1;
                    }
                }
            }
            if (numT > (classes >> 1) && ((base & 1U) == 0U) && ((classes & 1U) == 0U)) {
                for (uint32_t ci = 0; ci < classes; ci += 2U) {
                    const uint64_t p01 = static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci])) |
                                         (static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci + 1U])) << 32);
                    cnt64.SetValue((base + ci) >> 1, p01);
                }
            } else {
                for (uint32_t ti = 0; ti < numT; ++ti) cnt.SetValue(base + uniq[ti], cReg[uniq[ti]]);
            }

            float rowSum = 0.0f;
            bool rowFinite = true;
            if (numT > 0 && numT < classes) {
                float xReg[16];
                if constexpr (sizeof(T) == 4) {
                    uint32_t xi = 0;
                    if ((base & 1U) != 0U) { xReg[0] = InputValue<T>::Read(vals.GetValue(base)); xi = 1U; }
                    for (; xi + 2U <= classes; xi += 2U) {
                        const uint64_t pack = vals64.GetValue((base + xi) >> 1);
                        FloatWord w0, w1;
                        w0.u = static_cast<uint32_t>(pack);
                        w1.u = static_cast<uint32_t>(pack >> 32);
                        xReg[xi] = w0.f;
                        xReg[xi + 1U] = w1.f;
                    }
                    if (xi < classes) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                } else {
                    // 64-bit (4 elems/load) + 32-bit (2 elems/load) UB reads for BOTH half and bf16 (uint16_t)!
                    union HalfBits { uint16_t u; T t; };
                    uint32_t xi = 0;
                    while (xi < classes && (((base + xi) & 3U) != 0U)) {
                        if ((((base + xi) & 1U) == 0U) && (xi + 2U <= classes)) {
                            const uint32_t p2 = vals32.GetValue((base + xi) >> 1);
                            HalfBits h0, h1;
                            h0.u = static_cast<uint16_t>(p2);
                            h1.u = static_cast<uint16_t>(p2 >> 16);
                            xReg[xi] = InputValue<T>::Read(h0.t);
                            xReg[xi + 1U] = InputValue<T>::Read(h1.t);
                            xi += 2U;
                        } else {
                            xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                            ++xi;
                        }
                    }
                    for (; xi + 4U <= classes; xi += 4U) {
                        const uint64_t p4 = vals64.GetValue((base + xi) >> 2);
                        HalfBits h0, h1, h2, h3;
                        h0.u = static_cast<uint16_t>(p4);
                        h1.u = static_cast<uint16_t>(p4 >> 16);
                        h2.u = static_cast<uint16_t>(p4 >> 32);
                        h3.u = static_cast<uint16_t>(p4 >> 48);
                        xReg[xi] = InputValue<T>::Read(h0.t);
                        xReg[xi + 1U] = InputValue<T>::Read(h1.t);
                        xReg[xi + 2U] = InputValue<T>::Read(h2.t);
                        xReg[xi + 3U] = InputValue<T>::Read(h3.t);
                    }
                    if (xi + 2U <= classes) {
                        const uint32_t p2 = vals32.GetValue((base + xi) >> 1);
                        HalfBits h0, h1;
                        h0.u = static_cast<uint16_t>(p2);
                        h1.u = static_cast<uint16_t>(p2 >> 16);
                        xReg[xi] = InputValue<T>::Read(h0.t);
                        xReg[xi + 1U] = InputValue<T>::Read(h1.t);
                        xi += 2U;
                    }
                    if (xi < classes) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                }
                float otherReg[16];
                uint32_t n = 0;
                for (uint32_t k = 0; k < classes; ++k) {
                    if (cReg[k] == 0) {
                        const float sh = xReg[k] + 1.0f;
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
                    if constexpr (sizeof(T) == 4) {
                        if ((row & 1U) == 0U) {
                            prevOutBits = bits;
                            if (row + 1U == chunkRows) { FloatWord v; v.u = bits; out32.SetValue(row, v.f); }
                        } else {
                            out64.SetValue(row >> 1, static_cast<uint64_t>(prevOutBits) | (static_cast<uint64_t>(bits) << 32));
                        }
                    } else {
                        const uint32_t b16 = bits & 0xffffU;
                        if ((row & 1U) == 0U) {
                            prevOutBits = b16;
                            if (row + 1U == chunkRows) out16.SetValue(row, static_cast<uint16_t>(b16));
                        } else {
                            out16_32.SetValue(row >> 1, prevOutBits | (b16 << 16));
                        }
                    }
                } else {
                    if constexpr (sizeof(T) == 4) {
                        FloatWord v; v.f = val;
                        if ((row & 1U) == 0U) {
                            prevOutBits = v.u;
                            if (row + 1U == chunkRows) out32.SetValue(row, val);
                        } else {
                            out64.SetValue(row >> 1, static_cast<uint64_t>(prevOutBits) | (static_cast<uint64_t>(v.u) << 32));
                        }
                    } else {
                        const uint32_t b16 = static_cast<uint32_t>(Narrow(val)) & 0xffffU;
                        if ((row & 1U) == 0U) {
                            prevOutBits = b16;
                            if (row + 1U == chunkRows) out16.SetValue(row, static_cast<uint16_t>(b16));
                        } else {
                            out16_32.SetValue(row >> 1, prevOutBits | (b16 << 16));
                        }
                    }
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

    // Legacy SmallBatch fallback for tiny-class huge-row shapes (rows > 255 && rows*classes <= 2048).
    // Zero SyncAll, overlapped DMA + Duplicate(cnt, 0), vectorized Adds/Maxs/WholeReduceSum when classes >= 16!
public:
    __aicore__ inline bool RunParHistIntraRow2Tile(uint32_t id, uint64_t myRow, uint32_t subId,
                                                   uint32_t subWorkers, float& outPartSum, bool& handled) {
        handled = false;
        const uint32_t size = static_cast<uint32_t>(p->classes);
        const uint32_t n0 = 4096U;
        const uint32_t n1 = size - 4096U;
        const uint32_t histW = (subWorkers < 8U) ? subWorkers : 8U;
        auto lbuf = labelsBuf.Get<int32_t>();
        auto cnt0 = countsBuf.Get<int32_t>();
        auto cnt1 = pairBufA.Get<int32_t>();
        const uint32_t probeN = 256U;
        Read(lbuf, labels[myRow * p->labels], probeN);
        bool hitNegP = false;
        auto lbuf64P = lbuf.template ReinterpretCast<uint64_t>();
        for (uint32_t pi = 0U; pi < probeN; pi += 4U) {
            const uint64_t p01 = lbuf64P.GetValue(pi >> 1);
            const uint64_t p23 = lbuf64P.GetValue((pi >> 1) + 1U);
            if (((static_cast<int32_t>(p01) | static_cast<int32_t>(p01 >> 32)) |
                 (static_cast<int32_t>(p23) | static_cast<int32_t>(p23 >> 32))) < 0) { hitNegP = true; break; }
        }
        if (!hitNegP) {
            handled = true;
            if (subId < histW) {
                const uint32_t totalK = static_cast<uint32_t>(p->labels);
                const uint32_t baseK = totalK / histW;
                const uint32_t extraK = totalK % histW;
                const uint32_t sStart = subId * baseK + (subId < extraK ? subId : extraK);
                const uint32_t sLen = baseK + (subId < extraK ? 1U : 0U);
                const uint32_t sEnd = sStart + sLen;

                Wait<HardEvent::S_V>();
                Duplicate(cnt0, int32_t(0), n0);
                Duplicate(cnt1, int32_t(0), n1);
                Wait<HardEvent::V_S>();

                int32_t localHitNeg = 0;
                for (uint32_t pos = sStart; pos < sEnd;) {
                    const uint32_t n = (sEnd - pos < kLabelChunk) ? (sEnd - pos) : kLabelChunk;
                    if (!(subId == 0U && pos == 0U && n <= probeN)) {
                        Read(lbuf, labels[myRow * p->labels + pos], n);
                    }
                    bool hitNeg = false;
                    uint32_t i = 0U;
                    auto lbuf64 = lbuf.template ReinterpretCast<uint64_t>();
                    for (; i + 4U <= n; i += 4U) {
                        const uint64_t p01 = lbuf64.GetValue(i >> 1);
                        const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                        const int32_t k0 = static_cast<int32_t>(p01);
                        const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                        const int32_t k2 = static_cast<int32_t>(p23);
                        const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                        if ((k0 | k1 | k2 | k3) < 0) break;
                        const uint32_t u0 = static_cast<uint32_t>(k0);
                        if (u0 < n0) cnt0.SetValue(u0, cnt0.GetValue(u0) + 1);
                        else if (u0 < size) cnt1.SetValue(u0 - n0, cnt1.GetValue(u0 - n0) + 1);
                        const uint32_t u1 = static_cast<uint32_t>(k1);
                        if (u1 < n0) cnt0.SetValue(u1, cnt0.GetValue(u1) + 1);
                        else if (u1 < size) cnt1.SetValue(u1 - n0, cnt1.GetValue(u1 - n0) + 1);
                        const uint32_t u2 = static_cast<uint32_t>(k2);
                        if (u2 < n0) cnt0.SetValue(u2, cnt0.GetValue(u2) + 1);
                        else if (u2 < size) cnt1.SetValue(u2 - n0, cnt1.GetValue(u2 - n0) + 1);
                        const uint32_t u3 = static_cast<uint32_t>(k3);
                        if (u3 < n0) cnt0.SetValue(u3, cnt0.GetValue(u3) + 1);
                        else if (u3 < size) cnt1.SetValue(u3 - n0, cnt1.GetValue(u3 - n0) + 1);
                    }
                    for (; i < n; ++i) {
                        const int32_t k = lbuf.GetValue(i);
                        if (k < 0) { hitNeg = true; break; }
                        const uint32_t u = static_cast<uint32_t>(k);
                        if (u < n0) cnt0.SetValue(u, cnt0.GetValue(u) + 1);
                        else if (u < size) cnt1.SetValue(u - n0, cnt1.GetValue(u - n0) + 1);
                    }
                    if (hitNeg) { localHitNeg = 1; break; }
                    pos += n;
                }
                Wait<HardEvent::S_MTE3>();
                if (subId > 0U) {
                    const DataCopyExtParams wrH0{1, static_cast<uint32_t>(n0 * 4U), 0, 0, 0};
                    DataCopyPad(wsHist[uint64_t(id) * histSlotElems], cnt0, wrH0);
                }
                if (subId != 1U) {
                    const DataCopyExtParams wrH1{1, static_cast<uint32_t>(n1 * 4U), 0, 0, 0};
                    DataCopyPad(wsHist[uint64_t(id) * histSlotElems + n0], cnt1, wrH1);
                }
                Wait<HardEvent::MTE3_S>();
                lbuf.SetValue(0, localHitNeg);
                Wait<HardEvent::S_MTE3>();
                const DataCopyExtParams wrM{1, 4U, 0, 0, 0};
                DataCopyPad(wsHistMeta[uint64_t(id) * 128ULL], lbuf, wrM);
                Wait<HardEvent::MTE3_S>();
            }
        }
        if (subId == 0U) {
            lbuf.SetValue(0, handled ? 1 : 0);
            Wait<HardEvent::S_MTE3>();
            const DataCopyExtParams wrHF{1, 4U, 0, 0, 0};
            DataCopyPad(wsHistMeta[uint64_t(id) * 128ULL + 32ULL], lbuf, wrHF);
            Wait<HardEvent::MTE3_S>();
        }
        // Barrier 1: all partial histograms & row-handled flags written to wsHistMeta
        SyncAll<true>();

        // Check if ANY row in the batch entered 2-tile parHist; if none, skip Barrier 2!
        bool anyRowHandled = handled;
        if (!anyRowHandled) {
            auto chkBuf = pairBufB.Get<int32_t>();
            const uint32_t totalW = static_cast<uint32_t>(p->rows) * subWorkers;
            Read(chkBuf, wsHistMeta[0], totalW * 128U);
            for (uint32_t r = 0U; r < static_cast<uint32_t>(p->rows); ++r) {
                if (chkBuf.GetValue((r * subWorkers) * 128U + 32U) != 0) {
                    anyRowHandled = true;
                    break;
                }
            }
        }
        if (!anyRowHandled) return false;

        const uint64_t rowFirstId = myRow * uint64_t(subWorkers);
        bool tileOk = true;
        if (handled && (subId == 0U || subId == 1U)) {
            const uint32_t tOff = (subId == 0U) ? 0U : n0;
            const uint32_t tSz = (subId == 0U) ? n0 : n1;
            const uint32_t tPad64 = (tSz + 63U) / 64U * 64U;
            auto metaBuf = pairBufB.Get<int32_t>();
            Read(metaBuf, wsHistMeta[rowFirstId * 128ULL], histW * 128U);
            uint32_t kStop = histW - 1U;
            for (uint32_t w = 0U; w < histW; ++w) {
                if (metaBuf.GetValue(w * 128U) != 0) { kStop = w; break; }
            }
            // subId==0 already has w==0 in cnt0; subId==1 already has w==1 in cnt1 -> move to cnt0!
            auto tmpCnt = pairBufB.Get<int32_t>();
            if (subId == 1U) {
                Wait<HardEvent::S_V>();
                if (kStop >= 1U) {
                    Adds(cnt0, cnt1, int32_t(0), tSz);
                } else {
                    Duplicate(cnt0, int32_t(0), tSz);
                }
                PipeBarrier<PIPE_V>();
            } else {
                Wait<HardEvent::S_V>();
            }
            auto vals = xBuf.Get<T>();
            const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
            const DataCopyExtParams rdX{1, static_cast<uint32_t>(tSz * sizeof(T)), 0, 0, 0};
            const DataCopyPadExtParams<int32_t> padH{false, 0, 0, 0};
            const DataCopyExtParams rdH{1, static_cast<uint32_t>(tSz * 4U), 0, 0, 0};
            Wait<HardEvent::V_MTE2>();
            DataCopyPad(vals, x[myRow * p->classes + tOff], rdX, padX);
            Wait<HardEvent::MTE2_V>();
            LocalTensor<float> x32;
            if constexpr (sizeof(T) == 4) {
                x32 = vals.template ReinterpretCast<float>();
            } else {
                x32 = x32Buf.Get<float>();
                CastXToFp32(x32, vals, tSz);
                PipeBarrier<PIPE_V>();
            }
            auto tmpCntB = pairBufA.Get<int32_t>();
            uint32_t peerList[8];
            uint32_t nPeers = 0U;
            for (uint32_t w = 0U; w <= kStop; ++w) {
                if (w != subId) peerList[nPeers++] = w;
            }
            uint32_t pi = 0U;
            for (; pi + 1U < nPeers; pi += 2U) {
                Wait<HardEvent::V_MTE2>();
                DataCopyPad(tmpCnt, wsHist[(rowFirstId + uint64_t(peerList[pi])) * histSlotElems + tOff], rdH, padH);
                DataCopyPad(tmpCntB, wsHist[(rowFirstId + uint64_t(peerList[pi + 1U])) * histSlotElems + tOff], rdH, padH);
                Wait<HardEvent::MTE2_V>();
                Add(tmpCnt, tmpCnt, tmpCntB, tSz);
                PipeBarrier<PIPE_V>();
                Add(cnt0, cnt0, tmpCnt, tSz);
                PipeBarrier<PIPE_V>();
            }
            if (pi < nPeers) {
                Wait<HardEvent::V_MTE2>();
                DataCopyPad(tmpCnt, wsHist[(rowFirstId + uint64_t(peerList[pi])) * histSlotElems + tOff], rdH, padH);
                Wait<HardEvent::MTE2_V>();
                Add(cnt0, cnt0, tmpCnt, tSz);
                PipeBarrier<PIPE_V>();
            }
            // V15_C3: Overlap counts MTE3 store with fused finite check + key build + SortPairs32!
            Wait<HardEvent::V_MTE3>();
            if (!boundaryStage || subId == 0U) {
                EmitCountsRange(myRow, tOff, cnt0, tSz);
            } else {
                const DataCopyExtParams wrR{1, static_cast<uint32_t>(tSz * 4U), 0, 0, 0};
                DataCopyPad(wsHist[rowFirstId * histSlotElems + tOff], cnt0, wrR);
            }

            // Fuse WholeReduceSum(x32) finite check into parallel Cast + Adds + Mins + Sub!
            auto swork = sumWorkBuf.Get<float>();
            auto sortA = pairBufA.Get<float>();
            auto sortB = pairBufB.Get<float>();
            auto maskTmp = GetMask();
            auto keyBuf = sortB;
            const uint32_t f64 = tSz >> 6;
            const uint32_t t64 = tSz & 63U;
            const uint32_t nP = f64 + (t64 > 0U ? 1U : 0U);
            Cast(maskTmp, cnt0, RoundMode::CAST_NONE, tSz);
            Adds(keyBuf, x32, 1.0f, tSz);
            if (f64 > 0U) WholeReduceSum(swork, x32, 64, static_cast<int32_t>(f64), 1, 1, 8);
            if (t64 > 0U) WholeReduceSum(swork[f64], x32[f64 * 64U], static_cast<int32_t>(t64), 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Mins(maskTmp, maskTmp, 1.0f, tSz);
            if (nP > 1U) WholeReduceSum(swork, swork, static_cast<int32_t>(nP), 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Sub(keyBuf, keyBuf, maskTmp, tSz);
            Wait<HardEvent::V_S>();
            if (!Finite(swork.GetValue(0))) {
                tileOk = false;
                Wait<HardEvent::MTE3_S>();
            } else {
                auto wU32 = cnt0.template ReinterpretCast<uint32_t>();
                if (tSz < tPad64) {
                    Wait<HardEvent::MTE3_S>();
                    for (uint32_t i = tSz; i < tPad64; ++i) {
                        keyBuf.SetValue(i, -3.4028234e38f);
                        wU32.SetValue(i, 0U);
                    }
                    Wait<HardEvent::S_V>();
                }
                const bool inA = SortPairs32(sortA, sortB, keyBuf, wU32, tPad64);
                if (tSz == tPad64) Wait<HardEvent::MTE3_S>();
                LocalTensor<float> sorted = inA ? sortA : sortB;
                Wait<HardEvent::V_MTE3>();
                const DataCopyExtParams wrS{1, static_cast<uint32_t>(tSz * 8U), 0, 0, 0};
                DataCopyPad(wsSort[mySortSlot + uint64_t(subId) * 8192ULL], sorted, wrS);
                Wait<HardEvent::MTE3_S>();
            }
            if (subId == 1U) {
                lbuf.SetValue(0, tileOk ? 1 : 0);
                Wait<HardEvent::S_MTE3>();
                const DataCopyExtParams wrF{1, 4U, 0, 0, 0};
                DataCopyPad(wsHistMeta[(rowFirstId + 1ULL) * 128ULL + 16ULL], lbuf, wrF);
                Wait<HardEvent::MTE3_S>();
            }
        }
        // Barrier 2: both sorted tiles written to wsSort[mySortSlot + 0/8192]
        SyncAll<true>();
        if (!handled) return false;
        if (subId > 0U) {
            outPartSum = 0.0f;
            return true;
        }
        // subId == 0: if boundaryStage, emit reduced tile 1 safely from subId == 0
        if (boundaryStage) {
            auto tmpCnt = countsBuf.Get<int32_t>();
            Read(tmpCnt, wsHist[rowFirstId * histSlotElems + n0], n1);
            Wait<HardEvent::S_MTE3>();
            EmitCountsRange(myRow, n0, tmpCnt, n1);
            Wait<HardEvent::MTE3_S>();
        }
        Read(lbuf, wsHistMeta[(rowFirstId + 1ULL) * 128ULL + 16ULL], 1U);
        if (!tileOk || lbuf.GetValue(0) == 0) return false;

        // V13_C3: Load both sorted tiles into sortA & sortB once -> 0-MTE2 in-UB binary search!
        auto sortA = pairBufA.Get<float>();
        auto sortB = pairBufB.Get<float>();
        auto swork = sumWorkBuf.Get<float>();
        LocalTensor<float> x32Reuse;
        if constexpr (sizeof(T) == 4) x32Reuse = xBuf.Get<T>().template ReinterpretCast<float>();
        else x32Reuse = x32Buf.Get<float>();
        const DataCopyPadExtParams<float> padF{false, 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        const DataCopyExtParams rdT0{1, static_cast<uint32_t>(n0 * 8U), 0, 0, 0};
        const DataCopyExtParams rdT1{1, static_cast<uint32_t>(n1 * 8U), 0, 0, 0};
        DataCopyPad(sortA, wsSort[mySortSlot], rdT0, padF);
        DataCopyPad(sortB, wsSort[mySortSlot + 8192ULL], rdT1, padF);
        Wait<HardEvent::MTE2_S>();

        const uint32_t totalN = n0 + n1;
        const uint32_t half = totalN >> 1;
        const uint32_t rem = totalN - half;
        uint32_t lo = (half > n1) ? (half - n1) : 0U;
        uint32_t hi = (half < n0) ? half : n0;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            const uint32_t p1 = half - mid;
            const float aMid = sortA.GetValue(mid * 2U);
            const float bPrev = sortB.GetValue((p1 - 1U) * 2U);
            if (aMid > bPrev) lo = mid + 1U;
            else hi = mid;
        }
        const uint32_t p0 = lo;
        const uint32_t p1 = half - p0;
        const float aLast = (p0 > 0U) ? sortA.GetValue((p0 - 1U) * 2U) : 3.4028234e38f;
        const float bLast = (p1 > 0U) ? sortB.GetValue((p1 - 1U) * 2U) : 3.4028234e38f;
        const float pivot = (aLast < bLast) ? aLast : bLast;

        // Evaluate TOP (h=0) and BOT (h=1) via unified hardware MrgSort + EvalSortedRowVecExt
        float topLoss = 0.0f, topNT = 0.0f, topSumShifted = 0.0f;
        float botLoss = 0.0f, botSumW = 0.0f, botSumWX = 0.0f;
        for (uint32_t h = 0U; h < 2U; ++h) {
            const uint32_t lenA = (h == 0U) ? p0 : (n0 - p0);
            const uint32_t lenB = (h == 0U) ? p1 : (n1 - p1);
            const uint32_t offA = (h == 0U) ? 0U : p0;
            const uint32_t offB = (h == 0U) ? 0U : p1;
            const uint32_t totH = (h == 0U) ? half : rem;
            const uint32_t totPad64 = (totH + 63U) / 64U * 64U;
            const uint32_t lenAPad4 = (lenA + 3U) & ~3U;
            Wait<HardEvent::S_MTE2>();
            if (lenA > 0U) {
                const DataCopyExtParams rdA{1, static_cast<uint32_t>(lenA * 8U), 0, 0, 0};
                DataCopyPad(sortA, wsSort[mySortSlot + uint64_t(offA) * 2ULL], rdA, padF);
            }
            if (lenB > 0U) {
                const DataCopyExtParams rdB{1, static_cast<uint32_t>(lenB * 8U), 0, 0, 0};
                DataCopyPad(sortA[lenAPad4 * 2U], wsSort[mySortSlot + 8192ULL + uint64_t(offB) * 2ULL], rdB, padF);
            }
            Wait<HardEvent::MTE2_V>();
            LocalTensor<float> curSorted = sortA;
            LocalTensor<float> curOther = sortB;
            if (lenA > 0U && lenB > 0U) {
                MrgSortSrcList<float> sList;
                sList.src1 = sortA[0];
                sList.src2 = sortA[lenAPad4 * 2U];
                sList.src3 = sortA[0];
                sList.src4 = sortA[0];
                MrgSort4Info info;
                info.elementLengths[0] = static_cast<uint16_t>(lenA);
                info.elementLengths[1] = static_cast<uint16_t>(lenB);
                info.elementLengths[2] = 0U;
                info.elementLengths[3] = 0U;
                info.ifExhaustedSuspension = false;
                info.validBit = 3U;
                info.repeatTimes = 1U;
                MrgSort<float>(sortB, sList, info);
                PipeBarrier<PIPE_V>();
                curSorted = sortB;
                curOther = sortA;
            }
            if (totH < totPad64) {
                Wait<HardEvent::V_S>();
                auto curU = curSorted.template ReinterpretCast<uint32_t>();
                for (uint32_t i = totH; i < totPad64; ++i) {
                    curSorted.SetValue(i * 2U, -3.4028234e38f);
                    curU.SetValue(i * 2U + 1U, 0U);
                }
                Wait<HardEvent::S_V>();
            }
            float hLoss = 0.0f, hStat1 = 0.0f, hStat2 = 0.0f;
            if (!EvalSortedRowVecExt(curSorted, curOther, cnt0, x32Reuse, swork,
                                     totH, totPad64, pivot, h == 0U, hLoss, hStat1, hStat2)) {
                return false;
            }
            if (h == 0U) { topLoss = hLoss; topNT = hStat1; topSumShifted = hStat2; }
            else { botLoss = hLoss; botSumW = hStat1; botSumWX = hStat2; }
        }
        const float grand = topLoss + botLoss + (topSumShifted * botSumW) + (topNT * botSumWX);
        if (!Finite(grand)) return false;
        outPartSum = grand;
        return true;
    }

    __aicore__ inline bool RunParHistIntraRow(uint32_t id, uint64_t myRow, uint32_t subId,
                                              uint32_t subWorkers, float& outPartSum, bool& handled) {
        handled = false;
        const uint32_t size = static_cast<uint32_t>(p->classes);
        if (!hasHistWs) return false;
        if (size > tile && size <= 8192U && tile == 4096U && hasSortWs && pairStride >= 4096U) {
            return RunParHistIntraRow2Tile(id, myRow, subId, subWorkers, outPartSum, handled);
        }
        const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
        if (size > tile || sizePad64 > 4096U || sizePad64 > pairStride) {
            return false;
        }
        auto lbuf = labelsBuf.Get<int32_t>();
        auto cnt = countsBuf.Get<int32_t>();
        // Deterministic 256-label probe identical on all subWorkers of myRow
        const uint32_t probeN = 256U;
        Read(lbuf, labels[myRow * p->labels], probeN);
        bool hitNegP = false;
        auto lbuf64P = lbuf.template ReinterpretCast<uint64_t>();
        for (uint32_t pi = 0U; pi < probeN; pi += 4U) {
            const uint64_t p01 = lbuf64P.GetValue(pi >> 1);
            const uint64_t p23 = lbuf64P.GetValue((pi >> 1) + 1U);
            if (((static_cast<int32_t>(p01) | static_cast<int32_t>(p01 >> 32)) |
                 (static_cast<int32_t>(p23) | static_cast<int32_t>(p23 >> 32))) < 0) { hitNegP = true; break; }
        }
        const uint32_t histW = (subWorkers < 8U) ? subWorkers : 8U;
        if (!hitNegP) {
            handled = true;
            if (subId < histW) {
                const uint32_t totalK = static_cast<uint32_t>(p->labels);
                const uint32_t baseK = totalK / histW;
                const uint32_t extraK = totalK % histW;
                const uint32_t sStart = subId * baseK + (subId < extraK ? subId : extraK);
                const uint32_t sLen = baseK + (subId < extraK ? 1U : 0U);
                const uint32_t sEnd = sStart + sLen;

                Wait<HardEvent::S_V>();
                Duplicate(cnt, int32_t(0), size);
                Wait<HardEvent::V_S>();

                int32_t localHitNeg = 0;
                for (uint32_t pos = sStart; pos < sEnd;) {
                    const uint32_t n = (sEnd - pos < kLabelChunk) ? (sEnd - pos) : kLabelChunk;
                    if (!(subId == 0U && pos == 0U && n <= probeN)) {
                        Read(lbuf, labels[myRow * p->labels + pos], n);
                    }
                    bool hitNeg = false;
                    uint32_t i = 0U;
                    auto lbuf64 = lbuf.template ReinterpretCast<uint64_t>();
                    for (; i + 4U <= n; i += 4U) {
                        const uint64_t p01 = lbuf64.GetValue(i >> 1);
                        const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                        const int32_t k0 = static_cast<int32_t>(p01);
                        const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                        const int32_t k2 = static_cast<int32_t>(p23);
                        const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                        if ((k0 | k1 | k2 | k3) < 0) break;
                        const uint32_t u0 = static_cast<uint32_t>(k0);
                        if (u0 < size) cnt.SetValue(u0, cnt.GetValue(u0) + 1);
                        const uint32_t u1 = static_cast<uint32_t>(k1);
                        if (u1 < size) cnt.SetValue(u1, cnt.GetValue(u1) + 1);
                        const uint32_t u2 = static_cast<uint32_t>(k2);
                        if (u2 < size) cnt.SetValue(u2, cnt.GetValue(u2) + 1);
                        const uint32_t u3 = static_cast<uint32_t>(k3);
                        if (u3 < size) cnt.SetValue(u3, cnt.GetValue(u3) + 1);
                    }
                    for (; i < n; ++i) {
                        const int32_t k = lbuf.GetValue(i);
                        if (k < 0) { hitNeg = true; break; }
                        const uint32_t u = static_cast<uint32_t>(k);
                        if (u < size) cnt.SetValue(u, cnt.GetValue(u) + 1);
                    }
                    if (hitNeg) { localHitNeg = 1; break; }
                    pos += n;
                }
                if (subId > 0U) {
                    Wait<HardEvent::S_MTE3>();
                    const DataCopyExtParams wrH{1, static_cast<uint32_t>(size * 4U), 0, 0, 0};
                    DataCopyPad(wsHist[uint64_t(id) * histSlotElems], cnt, wrH);
                    Wait<HardEvent::MTE3_S>();
                }
                lbuf.SetValue(0, localHitNeg);
                Wait<HardEvent::S_MTE3>();
                const DataCopyExtParams wrM{1, 4U, 0, 0, 0};
                DataCopyPad(wsHistMeta[uint64_t(id) * 128ULL], lbuf, wrM);
                Wait<HardEvent::MTE3_S>();
            }
        }
        // Unconditional barrier across ALL workers (prevents deadlock when rows differ in hitNegP!)
        SyncAll<true>();
        if (!handled) return false;
        if (subId > 0U) {
            outPartSum = 0.0f;
            return true;
        }
        // subId == 0: find first worker with localHitNeg == 1
        auto metaBuf = pairBufA.Get<int32_t>();
        const uint64_t rowFirstId = myRow * uint64_t(subWorkers);
        Read(metaBuf, wsHistMeta[rowFirstId * 128ULL], histW * 128U);
        uint32_t kStop = histW - 1U;
        for (uint32_t w = 0U; w < histW; ++w) {
            if (metaBuf.GetValue(w * 128U) != 0) {
                kStop = w;
                break;
            }
        }
        // Load x[myRow] while reducing wsHist[1..kStop] into cnt via vector Add!
        auto vals = xBuf.Get<T>();
        auto tmpCnt = pairBufA.Get<int32_t>();
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padH{false, 0, 0, 0};
        const DataCopyExtParams rdH{1, static_cast<uint32_t>(size * 4U), 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[myRow * p->classes], rdX, padX);
        Wait<HardEvent::MTE2_V>();
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) {
            x32 = vals.template ReinterpretCast<float>();
        } else {
            x32 = x32Buf.Get<float>();
            CastXToFp32(x32, vals, size);
            PipeBarrier<PIPE_V>();
        }
        auto tmpCntB = pairBufB.Get<int32_t>();
        uint32_t w = 1U;
        for (; w + 1U <= kStop; w += 2U) {
            Wait<HardEvent::V_MTE2>();
            DataCopyPad(tmpCnt, wsHist[(rowFirstId + uint64_t(w)) * histSlotElems], rdH, padH);
            DataCopyPad(tmpCntB, wsHist[(rowFirstId + uint64_t(w + 1U)) * histSlotElems], rdH, padH);
            Wait<HardEvent::MTE2_V>();
            Add(tmpCnt, tmpCnt, tmpCntB, size);
            PipeBarrier<PIPE_V>();
            Add(cnt, cnt, tmpCnt, size);
            PipeBarrier<PIPE_V>();
        }
        if (w <= kStop) {
            Wait<HardEvent::V_MTE2>();
            DataCopyPad(tmpCnt, wsHist[(rowFirstId + uint64_t(w)) * histSlotElems], rdH, padH);
            Wait<HardEvent::MTE2_V>();
            Add(cnt, cnt, tmpCnt, size);
            PipeBarrier<PIPE_V>();
        }
        // V14_C5: Overlap MTE3 counts store with key build + SortPairs32 (cnt is read-only until Extract)!
        Wait<HardEvent::V_MTE3>();
        EmitCountsRange(myRow, 0ULL, cnt, size);

        // Evaluate full row via 100% hardware-vectorized SortPairs32 + EvalSortedRowVec
        auto sortA = pairBufA.Get<float>();
        auto sortB = pairBufB.Get<float>();
        auto swork = sumWorkBuf.Get<float>();
        auto maskTmp = GetMask();
        auto keyBuf = sortB;
        Cast(maskTmp, cnt, RoundMode::CAST_NONE, size);
        Adds(keyBuf, x32, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Mins(maskTmp, maskTmp, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Sub(keyBuf, keyBuf, maskTmp, size);
        auto wU32 = cnt.template ReinterpretCast<uint32_t>();
        if (size < sizePad64) {
            Wait<HardEvent::V_S>();
            for (uint32_t i = size; i < sizePad64; ++i) {
                keyBuf.SetValue(i, -3.4028234e38f);
                wU32.SetValue(i, 0U);
            }
            Wait<HardEvent::S_V>();
        } else {
            PipeBarrier<PIPE_V>();
        }
        const bool inA = SortPairs32(sortA, sortB, keyBuf, wU32, sizePad64);
        Wait<HardEvent::MTE3_S>();
        Wait<HardEvent::S_V>();
        auto sortedF = inA ? sortA : sortB;
        auto otherP = inA ? sortB : sortA;
        return EvalSortedRowVec(sortedF, otherP, cnt, x32, swork, size, sizePad64, outPartSum);
    }
    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp, GM_ADDR wp,
                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn = nullptr) {
        TPipe fallbackPipe;
        pipe = pipeIn ? pipeIn : &fallbackPipe;
        p = plan;
        const uint32_t id = GetBlockIdx();
        uint32_t workers = static_cast<uint32_t>(p->cores);
        if (id >= workers) return;
        tile = static_cast<uint32_t>(p->tile);
        pairStride = tile;
        stageCounts = false;
        slottedStage = false;
        boundaryStage = false;
        hasSortWs = false;
        mySortSlot = 0;
        myCountStageBase = 0;
        myRowStart = 0;
        countSlotElems = 0;

        x.SetGlobalBuffer((__gm__ T*)xp);
        labels.SetGlobalBuffer((__gm__ int32_t*)tp);
        counts.SetGlobalBuffer((__gm__ int32_t*)cp);
        if constexpr (sizeof(T) == 4) y32.SetGlobalBuffer((__gm__ float*)yp);
        else y16.SetGlobalBuffer((__gm__ uint16_t*)yp);

        // Ultra-lean single-core early-exit BEFORE Gcd64 and multi-core staging math (Tests 1-5 fast path!)
        bool earlyDirectBatch = false;
        if (workers == 1 && p->rows >= 1 && p->rows <= 255 && p->classes >= 16 && p->classes <= 2048 &&
            p->labels > 0 && p->rows * p->classes <= 2048 && p->rows * p->labels <= 2048) {
            earlyDirectBatch = true;
        }

        const bool cpUnaligned = (workers > 1) ? ((reinterpret_cast<uint64_t>(cp) & 31ULL) != 0ULL) : false;
        const bool ypUnaligned = (workers > 1 && !p->reduction) ? ((reinterpret_cast<uint64_t>(yp) & 31ULL) != 0ULL) : false;
        constexpr uint64_t yRowUnit = 32ULL / sizeof(T);
        const uint64_t groupsY = (p->rows + yRowUnit - 1ULL) / yRowUnit;
        const bool hostDirectY = (workers > 1 && !p->reduction && uint64_t(workers) <= p->rows &&
                                  p->rows >= 2ULL * yRowUnit && uint64_t(workers) <= groupsY);
        uint64_t countRowUnit = 1ULL;
        bool useFullSlotted = false;
        bool needSlottedStage = false;
        if (workers > 1) {
            if (hostDirectY) {
                if (cpUnaligned || ypUnaligned) {
                    workers = 1;
                    if (id >= workers) return;
                } else {
                    countRowUnit = yRowUnit;
                }
            } else {
                const uint64_t rawCountRowUnit = 32ULL / Gcd64(32ULL, p->classes * 4ULL);
                const uint64_t rawGroups = (p->rows + rawCountRowUnit - 1ULL) / rawCountRowUnit;
                const uint64_t workDiv = (p->reduction == 0) ? ((p->classes >= 128ULL) ? 256ULL : 128ULL) : 64ULL;
                const uint64_t maxByWork = ((p->rows * p->classes) / workDiv > 1ULL) ? ((p->rows * p->classes) / workDiv) : 1ULL;
                uint64_t targetW = static_cast<uint64_t>(workers);
                if (p->rows < targetW) targetW = p->rows;
                if (maxByWork < targetW) targetW = maxByWork;
                const bool canStageCounts = (wp != nullptr);
                const uint64_t minWorkerElems = (uint64_t(workers) > p->rows) ? p->classes : ((p->rows / uint64_t(workers)) * p->classes);
                useFullSlotted = (p->rows * p->classes <= 1048576ULL && minWorkerElems < 768ULL);
                const bool rawLimitsParallel = (rawCountRowUnit > 1ULL) &&
                    ((workers > p->rows) || (rawGroups * 2ULL <= targetW));
                needSlottedStage = (canStageCounts && (rawLimitsParallel || cpUnaligned));
                if (wp == nullptr || (cpUnaligned && !canStageCounts)) {
                    workers = 1;
                }
                if (id >= workers) return;
                countRowUnit = (canStageCounts && rawLimitsParallel) ? 1ULL : rawCountRowUnit;
            }
        }

        const bool intraRow = (workers > 1 && workers > p->rows);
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
        if (earlyDirectBatch) {
            maxB = static_cast<uint32_t>(p->rows);
        } else if (!intraRow && p->classes >= 16 && p->classes <= 512 && p->labels > 0 && p->labels <= 2048) {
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
        const bool useBatchRows = (maxB >= 2U) || earlyDirectBatch;
        const bool useTinyBatch = (!earlyDirectBatch) && (maxTinyB >= 1U);
        uint32_t bufElems = 0U;
        if (earlyDirectBatch) {
            const uint32_t rows = static_cast<uint32_t>(p->rows);
            const uint32_t count = rows * classes32;
            const uint32_t labelsCount = rows * label32;
            const uint32_t strideElems = rows * cStride32;
            const uint32_t stridePad32 = (strideElems + 31U) / 32U * 32U;
            bufElems = stridePad32;
            pairStride = stridePad32;
            pipe->InitBuffer(countsBuf, (count * 4 + 31) / 32 * 32);
            pipe->InitBuffer(xBuf, strideElems * sizeof(T));
            if constexpr (sizeof(T) == 2) pipe->InitBuffer(x32Buf, strideElems * 4);
            pipe->InitBuffer(labelsBuf, (labelsCount * 4 + 31) / 32 * 32);
            pipe->InitBuffer(pairBufA, stridePad32 * 2U * 4U);
            pipe->InitBuffer(pairBufB, stridePad32 * 2U * 4U);
            pipe->InitBuffer(sumWorkBuf, 9088 * 4);
            pipe->InitBuffer(outBuf, (rows * sizeof(T) + 31) / 32 * 32);
            if (cStride32 <= 2040U && rows >= 2U) {
                const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
                pipe->InitBuffer(brcBuf, rowsPad * 16U * 4U);
            }
            if (classes32 >= 32U) { scanOffStride = 512U; pipe->InitBuffer(scanOffBuf, scanOffStride * 3U * 4U); }
        } else {
            const uint32_t batchElems = useBatchRows ? (maxB * cStride32) : (useTinyBatch ? (maxTinyB * classes32) : 0U);
            const uint32_t rawBufElems = (batchElems > tile) ? batchElems : tile;
            bufElems = (rawBufElems >= 64U) ? ((rawBufElems + 63U) / 64U * 64U) : ((rawBufElems >= 32U) ? ((rawBufElems + 31U) / 32U * 32U) : rawBufElems);
            pairStride = bufElems;
            const uint32_t effB = useBatchRows ? maxB : maxTinyB;
            const uint32_t labelElems = ((useBatchRows || useTinyBatch) && effB * label32 > kLabelChunk) ? (effB * label32) : kLabelChunk;
            pipe->InitBuffer(countsBuf, bufElems * 4);
            pipe->InitBuffer(xBuf, (bufElems * sizeof(T) + 31) / 32 * 32);
            if constexpr (sizeof(T) == 2) pipe->InitBuffer(x32Buf, bufElems * 4);
            pipe->InitBuffer(labelsBuf, labelElems * 4);
            pipe->InitBuffer(pairBufA, (bufElems + 8U) * 2U * 4U);
            pipe->InitBuffer(pairBufB, bufElems * 2U * 4U);
            pipe->InitBuffer(sumWorkBuf, (useBatchRows ? 9088U : 1792U) * 4);
            const uint32_t outBytes = ((useBatchRows || useTinyBatch) && effB * sizeof(T) > 512U) ? ((effB * sizeof(T) + 31U) / 32U * 32U) : 512U;
            pipe->InitBuffer(outBuf, outBytes);
            if (useBatchRows && cStride32 <= 2040U) {
                const uint32_t rowsPad = (maxB + 7U) / 8U * 8U;
                pipe->InitBuffer(brcBuf, rowsPad * 16U * 4U);
            }
            if (classes32 >= 32U) { scanOffStride = (classes32 > 512U) ? 1024U : 512U; pipe->InitBuffer(scanOffBuf, scanOffStride * 3U * 4U); }
        }

        const uint64_t divisor = p->classes ? p->classes : 1;
        const float invDiv = 1.0f / static_cast<float>(static_cast<int32_t>(divisor));

        // Multi-core workspace & row-range setup (skipped when workers == 1)
        uint64_t ySlotElems = 0;
        uint64_t baseG = 1, extraG = 0;
        uint64_t rStart = 0, rEnd = p->rows;
        uint32_t subWorkers = 1, subId = 0;
        bool directYNoSync = (workers == 1);
        if (workers > 1) {
            uint64_t yWsBytes = 0ULL;
            uint64_t countsStageBytes = 0ULL;
            if (!hostDirectY) {
                yWsBytes = uint64_t(workers) * 512ULL;
                if (!p->reduction && !intraRow) {
                    const uint64_t ySlotBytes = ((maxRowsPerCore * sizeof(T)) + 511ULL) / 512ULL * 512ULL;
                    ySlotElems = ySlotBytes / sizeof(T);
                    yWsBytes = uint64_t(workers) * ySlotBytes;
                }
                wsSlots.SetGlobalBuffer((__gm__ uint32_t*)wp);
                if constexpr (sizeof(T) == 4) wsY32.SetGlobalBuffer((__gm__ float*)wp);
                else wsY16.SetGlobalBuffer((__gm__ uint16_t*)wp);
                if (useFullSlotted) {
                    if (intraRow) countsStageBytes = p->rows * (((p->classes * 4ULL + 511ULL) / 512ULL) * 512ULL);
                    else countsStageBytes = uint64_t(workers) * (((maxRowsPerCore * p->classes * 4ULL + 511ULL) / 512ULL) * 512ULL);
                } else {
                    countsStageBytes = uint64_t(workers) * 1536ULL;
                }
                if (needSlottedStage) {
                    stageCounts = true;
                    wsCounts.SetGlobalBuffer((__gm__ int32_t*)(wp + yWsBytes));
                    if (useFullSlotted) {
                        slottedStage = true;
                        if (intraRow) countSlotElems = ((p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                        else countSlotElems = ((maxRowsPerCore * p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                    } else {
                        boundaryStage = true;
                    }
                }
                if (intraRow && (uint64_t(workers) / p->rows) >= 4ULL && p->classes >= 64ULL &&
                    p->classes <= 8192ULL && p->labels >= 1024ULL && wp != nullptr) {
                    hasHistWs = true;
                    histSlotElems = ((p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                    uint64_t sortWsBytesLoc = 0ULL;
                    if (p->classes > 4096ULL && p->classes <= 16384ULL) {
                        const uint64_t nTilesWs = (p->classes + 4095ULL) / 4096ULL;
                        sortWsBytesLoc = p->rows * nTilesWs * 32768ULL;
                    }
                    const uint64_t histBaseBytes = yWsBytes + countsStageBytes + sortWsBytesLoc;
                    wsHist.SetGlobalBuffer((__gm__ int32_t*)(wp + histBaseBytes));
                    wsHistMeta.SetGlobalBuffer((__gm__ int32_t*)(wp + histBaseBytes + uint64_t(workers) * histSlotElems * 4ULL));
                }
            }
            if (p->classes > 4096ULL && p->classes <= 16384ULL && wp != nullptr) {
                hasSortWs = true;
                const uint64_t nTilesWs = (p->classes + 4095ULL) / 4096ULL;
                const uint64_t sortBaseBytes = hostDirectY ? 0ULL : (yWsBytes + countsStageBytes);
                wsSort.SetGlobalBuffer((__gm__ float*)(wp + sortBaseBytes));
                const uint64_t writerIdx = intraRow ? (uint64_t(id) / (workers / p->rows)) : uint64_t(id);
                mySortSlot = writerIdx * nTilesWs * 8192ULL;
            }
            if (intraRow) {
                subWorkers = workers / static_cast<uint32_t>(p->rows);
                const uint64_t myRow = id / subWorkers;
                subId = id % subWorkers;
                rStart = myRow;
                rEnd = myRow + 1ULL;
                myRowStart = myRow;
                myCountStageBase = myRow * countSlotElems;
                myEStart = myRow * p->classes;
                myEEnd = myEStart + p->classes;
                myBoundSlot = myRow * 384ULL;
                if (boundaryStage) ComputeBoundaryRange(reinterpret_cast<uint64_t>(cp), myEStart, myEEnd, myIntStart, myIntEnd);
            } else {
                const uint64_t totalGroups = (p->rows + countRowUnit - 1) / countRowUnit;
                baseG = totalGroups / workers;
                extraG = totalGroups % workers;
                const uint64_t gStart = id * baseG + (id < extraG ? id : extraG);
                const uint64_t gCount = baseG + (id < extraG ? 1 : 0);
                rStart = gStart * countRowUnit;
                rEnd = (gStart + gCount) * countRowUnit;
                if (rStart > p->rows) rStart = p->rows;
                if (rEnd > p->rows) rEnd = p->rows;
                myRowStart = rStart;
                myCountStageBase = uint64_t(id) * countSlotElems;
                myEStart = rStart * p->classes;
                myEEnd = rEnd * p->classes;
                myBoundSlot = uint64_t(id) * 384ULL;
                if (boundaryStage) ComputeBoundaryRange(reinterpret_cast<uint64_t>(cp), myEStart, myEEnd, myIntStart, myIntEnd);
                const bool ypAligned = (reinterpret_cast<uint64_t>(yp) & 31ULL) == 0ULL;
                const bool ySplitAligned = ((baseG * countRowUnit) % yRowUnit == 0ULL) &&
                                           (extraG == 0ULL || (((baseG + 1ULL) * countRowUnit) % yRowUnit == 0ULL));
                directYNoSync = (!p->reduction && !stageCounts && ypAligned && ySplitAligned);
            }
        } else if (p->classes > 4096ULL && p->classes <= 16384ULL && wp != nullptr) {
            hasSortWs = true;
            wsSort.SetGlobalBuffer((__gm__ float*)wp);
            mySortSlot = 0ULL;
        }

        // Compile-time split execution body (kPath==1: FastBatch only; kPath==0: Wide/Tiny/IntraRow only!)
        float workerSum = 0.0f;
        bool workerExact = false;
        if constexpr (kPath == 1U) {
            const bool writeYWs = (workers > 1) && (!directYNoSync);
            for (uint64_t r0 = rStart; r0 < rEnd; r0 += maxB) {
                const uint32_t cr = (rEnd - r0 < maxB) ? static_cast<uint32_t>(rEnd - r0) : maxB;
                ProcessBatchChunk(r0, cr, classes32, label32, cStride32, earlyDirectBatch, writeYWs,
                                  writeYWs ? (uint64_t(id) * ySlotElems + (r0 - rStart)) : 0ULL,
                                  workerSum, workerExact);
            }
            if (earlyDirectBatch) return;
            if (workers > 1 && p->reduction) WriteFastSlot(id, workerSum, workerExact);
        } else {
            bool ranTiny = false;
            if constexpr (kPath == 0U) {
                if (useTinyBatch) {
                    const bool writeYWs = (workers > 1) && (!directYNoSync);
                    for (uint64_t r0 = rStart; r0 < rEnd; r0 += maxTinyB) {
                        const uint32_t cr = (rEnd - r0 < maxTinyB) ? static_cast<uint32_t>(rEnd - r0) : maxTinyB;
                        ProcessTinyClassChunk(r0, cr, classes32, label32, writeYWs,
                                              writeYWs ? (uint64_t(id) * ySlotElems + (r0 - rStart)) : 0ULL,
                                              workerSum, workerExact);
                    }
                    if (workers > 1 && p->reduction) WriteFastSlot(id, workerSum, workerExact);
                    ranTiny = true;
                }
            }
            if (!ranTiny) {
            bool handledParHist = false;
            if constexpr (kPath == 0U) {
                if (intraRow && hasHistWs) {
                    float partSum = 0.0f;
                    const bool okH = RunParHistIntraRow(id, rStart, subId, subWorkers, partSum, handledParHist);
                    if (handledParHist) {
                        workerSum = okH ? partSum : 0.0f;
                        workerExact = !okH;
                    }
                }
            }
            if (!handledParHist) {
                constexpr uint32_t outCap = 512U / sizeof(T);
                const bool packWsY = (!intraRow && !p->reduction && (workers > 1U || (rEnd - rStart) > 1ULL));
                uint32_t buffered = 0;
                uint64_t bufOffset = 0;
                uint32_t pendingBits = 0U;
                auto outF32 = outBuf.Get<float>();
                auto outU16 = outBuf.Get<uint16_t>();
                auto outU64 = outBuf.Get<uint64_t>();
                auto outU32 = outBuf.Get<uint32_t>();
                for (uint64_t r = rStart; r < rEnd; ++r) {
                    float rSum = 0.0f;
                    const bool ok = RowFast(r, rSum, true, subId, subWorkers);
                    if (intraRow) {
                        workerSum = ok ? rSum : 0.0f;
                        workerExact = !ok;
                    } else if (!p->reduction) {
                        uint32_t bits = 0;
                        const float val = ok ? (rSum * invDiv) : 0.0f;
                        if (ok && Finite(val) && !Near16Tie(val)) {
                            bits = FloatToOutBits(val);
                        } else {
                            MarginSum one{};
                            RowExact(r, one, !ok);
                            bits = Result(one, divisor);
                        }
                        if (!packWsY) {
                            StoreBits(r, bits);
                        } else {
                            if constexpr (sizeof(T) == 4) {
                                if ((buffered & 1U) == 0U) {
                                    pendingBits = bits;
                                    ++buffered;
                                    if (r + 1ULL == rEnd || buffered == outCap) {
                                        FloatWord v; v.u = bits;
                                        outF32.SetValue(buffered - 1U, v.f);
                                    }
                                } else {
                                    outU64.SetValue(buffered >> 1, static_cast<uint64_t>(pendingBits) | (static_cast<uint64_t>(bits) << 32));
                                    ++buffered;
                                }
                            } else {
                                const uint32_t b16 = bits & 0xffffU;
                                if ((buffered & 1U) == 0U) {
                                    pendingBits = b16;
                                    ++buffered;
                                    if (r + 1ULL == rEnd || buffered == outCap) {
                                        outU16.SetValue(buffered - 1U, static_cast<uint16_t>(b16));
                                    }
                                } else {
                                    outU32.SetValue(buffered >> 1, pendingBits | (b16 << 16));
                                    ++buffered;
                                }
                            }
                            if (buffered == outCap) {
                                if (directYNoSync) {
                                    if constexpr (sizeof(T) == 4) Write(y32[rStart + bufOffset], outF32, buffered);
                                    else Write(y16[rStart + bufOffset], outU16, buffered);
                                } else {
                                    if constexpr (sizeof(T) == 4) Write(wsY32[uint64_t(id) * ySlotElems + bufOffset], outF32, buffered);
                                    else Write(wsY16[uint64_t(id) * ySlotElems + bufOffset], outU16, buffered);
                                }
                                bufOffset += buffered;
                                buffered = 0;
                            }
                        }
                    } else {
                        if (ok) workerSum += rSum;
                        else {
                            workerExact = true;
                            MarginSum dummy{};
                            RowExact(r, dummy, true);
                        }
                    }
                }
                DrainRowFastMte3();
                if (packWsY && buffered) {
                    if (directYNoSync) {
                        if constexpr (sizeof(T) == 4) Write(y32[rStart + bufOffset], outF32, buffered);
                        else Write(y16[rStart + bufOffset], outU16, buffered);
                    } else {
                        if constexpr (sizeof(T) == 4) Write(wsY32[uint64_t(id) * ySlotElems + bufOffset], outF32, buffered);
                        else Write(wsY16[uint64_t(id) * ySlotElems + bufOffset], outU16, buffered);
                    }
                }
            }
            if (workers > 1 && (intraRow || p->reduction)) {
                WriteFastSlot(id, workerSum, workerExact);
            }
            }
        }

        if (workers == 1) {
            if (p->reduction) {
                const uint64_t finalDiv = p->reduction == 1 ? divisor * p->rows : divisor;
                const float val = finalDiv ? (workerSum / static_cast<float>(static_cast<int64_t>(finalDiv))) : 0.0f;
                if (!workerExact && p->rows > 0 && p->classes > 0 && Finite(val) && !Near16Tie(val)) {
                    StoreBits(0, FloatToOutBits(val));
                } else {
                    MarginSum exact{};
                    for (uint64_t r = 0; r < p->rows; ++r) RowExact(r, exact, false);
                    StoreBits(0, Result(exact, finalDiv));
                }
            }
            return;
        }

        if (!intraRow && directYNoSync) return;
        SyncAll<true>();
        const uint64_t fBase = intraRow ? 1ULL : baseG;
        const uint64_t fExtra = intraRow ? 0ULL : extraG;
        const uint64_t fUnit = intraRow ? 1ULL : countRowUnit;
        if (boundaryStage) FlushBoundaryCounts(id, workers, cp, intraRow, fBase, fExtra, fUnit);
        else if (stageCounts) CopyStagedCountsSlotted(id, workers, cp, intraRow, fBase, fExtra, fUnit);

        if (!p->reduction) {
            if (!intraRow) {
                ParallelGatherYFromWs(id, workers, yp, ySlotElems, baseG, extraG, countRowUnit, bufElems, useBatchRows ? 9088U : 1792U);
            } else if (id == 0) {
                const bool readAllSlots = workers <= tile / kFastPayloadWords;
                auto slots = pairBufB.Get<uint32_t>();
                if (readAllSlots) ReadFastSlots(slots, 0, workers);
                for (uint64_t r = 0; r < p->rows; ++r) {
                    const uint32_t firstSlot = static_cast<uint32_t>(r) * subWorkers;
                    float rSum = 0.0f;
                    bool exactNeeded = false;
                    if (readAllSlots) SumFastSlots(slots[firstSlot * kFastPayloadWords], subWorkers, rSum, exactNeeded);
                    else GatherFastSlots(firstSlot, subWorkers, rSum, exactNeeded);
                    const float val = rSum * invDiv;
                    if (!exactNeeded && Finite(val) && !Near16Tie(val)) {
                        StoreBits(r, FloatToOutBits(val));
                    } else {
                        const bool saved = stageCounts; stageCounts = false;
                        MarginSum one{}; RowExact(r, one, false); stageCounts = saved;
                        StoreBits(r, Result(one, divisor));
                    }
                }
            }
        } else if (id == 0) {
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
};

// Ultra-lean dedicated kernel for single-core small shapes (SCH_MODE_3/4/5):
// Branch A (C < 16): register scalar path (4 tiny InitBuffers).
// Branch B (16 <= C <= 64, N*C <= 1024): lean Brcb cross-row PIPE_V path (fits inside 32KB L1 I-Cache).
template<class T>
class SmallTinyLoss {
    TPipe* pipe;
    TBuf<TPosition::VECCALC> countsBuf, xBuf, x32Buf, labelsBuf, workBuf, brcBuf, outBuf;
    GlobalTensor<T> x;
    GlobalTensor<int32_t> labels, counts;
    GlobalTensor<float> y32;
    GlobalTensor<uint16_t> y16;
    const MultilabelMarginLossTilingData* p;

    template<HardEvent e> __aicore__ inline void Wait() {
        const auto id = pipe->FetchEventID(e);
        SetFlag<e>(id);
        WaitFlag<e>(id);
    }
    __aicore__ inline bool Finite(float xval) const {
        FloatWord v; v.f = xval;
        return (v.u & 0x7f800000U) != 0x7f800000U;
    }
    __aicore__ inline uint32_t Result(const MarginSum& s, uint64_t divisor) const {
        if constexpr (sizeof(T) == 4) return s.Rounded(divisor, 23, 127);
        return p->bf16 ? s.Rounded(divisor, 7, 127) : s.Rounded(divisor, 10, 15);
    }
    __aicore__ inline uint32_t Narrow(float val) const {
        if (p->bf16) { FloatWord v; v.f = val; return (v.u + 0x7fffU + ((v.u >> 16) & 1U)) >> 16; }
        half h = static_cast<half>(val);
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h));
    }
    __aicore__ inline void StoreOut(LocalTensor<float> out32, LocalTensor<uint16_t> out16, uint32_t idx, uint32_t bits) const {
        if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(idx, v.f); }
        else out16.SetValue(idx, static_cast<uint16_t>(bits));
    }
    __aicore__ inline void ExactRange(LocalTensor<T> vals, LocalTensor<int32_t> cnt,
                                      uint32_t rBegin, uint32_t rEnd, uint32_t classes, uint32_t cStride,
                                      MarginSum& sum) const {
        float otherReg[256];
        for (uint32_t r = rBegin; r < rEnd; ++r) {
            const uint32_t cBase = r * classes;
            const uint32_t xBase = r * cStride;
            uint32_t n = 0;
            for (uint32_t ci = 0; ci < classes; ++ci) {
                if (cnt.GetValue(cBase + ci) == 0) {
                    otherReg[n++] = InputValue<T>::Read(vals.GetValue(xBase + ci)) + 1.0f;
                }
            }
            for (uint32_t ci = 0; ci < classes; ++ci) {
                const int32_t w = cnt.GetValue(cBase + ci);
                if (w > 0) {
                    const float score = InputValue<T>::Read(vals.GetValue(xBase + ci));
                    for (uint32_t j = 0; j < n; ++j) {
                        const float d = otherReg[j] - score;
                        if (d > 0.0f) {
                            for (int32_t k = 0; k < w; ++k) sum.AddTerm(d);
                        } else if (d != d) {
                            sum.nan = true;
                        }
                    }
                }
            }
        }
    }
    __aicore__ inline void CastXToFp32Small(LocalTensor<float> dst, LocalTensor<T> src, uint32_t count) const {
        if constexpr (sizeof(T) == 4) {
            (void)dst; (void)src; (void)count;
        } else if (p->bf16) {
            Cast(dst, src.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, count);
        } else {
            Cast(dst, src.template ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,
                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn = nullptr) {
        TPipe fallbackPipe;
        pipe = pipeIn ? pipeIn : &fallbackPipe;
        p = plan;
        if (GetBlockIdx() != 0U) return;
        const uint32_t rows = static_cast<uint32_t>(p->rows);
        const uint32_t classes = static_cast<uint32_t>(p->classes);
        const uint32_t labelCount = static_cast<uint32_t>(p->labels);
        const uint32_t totalElems = rows * classes;
        const uint32_t totalLabels = rows * labelCount;
        const uint32_t yCount = p->reduction ? 1U : rows;

        x.SetGlobalBuffer((__gm__ T*)xp);
        labels.SetGlobalBuffer((__gm__ int32_t*)tp);
        counts.SetGlobalBuffer((__gm__ int32_t*)cp);
        if constexpr (sizeof(T) == 4) y32.SetGlobalBuffer((__gm__ float*)yp);
        else y16.SetGlobalBuffer((__gm__ uint16_t*)yp);

        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));

        if (classes < 16U) {
            pipe->InitBuffer(countsBuf, (totalElems * 4U + 31U) / 32U * 32U);
            pipe->InitBuffer(xBuf, (totalElems * sizeof(T) + 31U) / 32U * 32U);
            pipe->InitBuffer(labelsBuf, (totalLabels * 4U + 31U) / 32U * 32U);
            pipe->InitBuffer(outBuf, (yCount * sizeof(T) + 31U) / 32U * 32U);

            auto vals = xBuf.Get<T>();
            auto ids = labelsBuf.Get<int32_t>();
            auto cnt = countsBuf.Get<int32_t>();
            auto out32 = outBuf.Get<float>();
            auto out16 = outBuf.Get<uint16_t>();

            const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
            const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
            const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
            const DataCopyExtParams rdL{1, static_cast<uint32_t>(totalLabels * 4U), 0, 0, 0};
            DataCopyPad(vals, x, rdX, padX);
            DataCopyPad(ids, labels, rdL, padL);
            Wait<HardEvent::MTE2_S>();

            float totalSum = 0.0f;
            bool needExactAll = false;
            auto ids64 = ids.template ReinterpretCast<uint64_t>();
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            auto vals64 = vals.template ReinterpretCast<uint64_t>();

            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t base = row * classes;
                const uint32_t lbase = row * labelCount;
                int32_t cReg[16];
                for (uint32_t j = 0; j < classes; ++j) cReg[j] = 0;
                uint8_t uniq[16];
                uint32_t numT = 0;
                uint32_t j = 0;
                if ((lbase & 1U) != 0U && j < labelCount) {
                    const int32_t label = ids.GetValue(lbase);
                    if (label < 0) j = labelCount;
                    else {
                        const uint32_t ul = static_cast<uint32_t>(label);
                        if (ul < classes) {
                            if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                            cReg[ul] += 1;
                        }
                        j = 1U;
                    }
                }
                for (; j + 2U <= labelCount; j += 2U) {
                    const uint64_t p01 = ids64.GetValue((lbase + j) >> 1);
                    const int32_t k0 = static_cast<int32_t>(p01);
                    if (k0 < 0) { j = labelCount; break; }
                    const uint32_t u0 = static_cast<uint32_t>(k0);
                    if (u0 < classes) {
                        if (cReg[u0] == 0) uniq[numT++] = static_cast<uint8_t>(u0);
                        cReg[u0] += 1;
                    }
                    const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                    if (k1 < 0) { j = labelCount; break; }
                    const uint32_t u1 = static_cast<uint32_t>(k1);
                    if (u1 < classes) {
                        if (cReg[u1] == 0) uniq[numT++] = static_cast<uint8_t>(u1);
                        cReg[u1] += 1;
                    }
                }
                if (j < labelCount) {
                    const int32_t label = ids.GetValue(lbase + j);
                    if (label >= 0) {
                        const uint32_t ul = static_cast<uint32_t>(label);
                        if (ul < classes) {
                            if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                            cReg[ul] += 1;
                        }
                    }
                }
                if (((base & 1U) == 0U) && ((classes & 1U) == 0U)) {
                    for (uint32_t ci = 0; ci < classes; ci += 2U) {
                        const uint64_t p01 = static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci])) |
                                             (static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci + 1U])) << 32);
                        cnt64.SetValue((base + ci) >> 1, p01);
                    }
                } else {
                    for (uint32_t ci = 0; ci < classes; ++ci) cnt.SetValue(base + ci, cReg[ci]);
                }

                float rowSum = 0.0f;
                bool rowFinite = true;
                if (numT > 0 && numT < classes) {
                    float xReg[16];
                    if constexpr (sizeof(T) == 4) {
                        uint32_t xi = 0;
                        if ((base & 1U) != 0U) { xReg[0] = InputValue<T>::Read(vals.GetValue(base)); xi = 1U; }
                        for (; xi + 2U <= classes; xi += 2U) {
                            const uint64_t pack = vals64.GetValue((base + xi) >> 1);
                            FloatWord w0, w1;
                            w0.u = static_cast<uint32_t>(pack);
                            w1.u = static_cast<uint32_t>(pack >> 32);
                            xReg[xi] = w0.f;
                            xReg[xi + 1U] = w1.f;
                        }
                        if (xi < classes) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                    } else {
                        for (uint32_t xi = 0; xi < classes; ++xi) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                    }
                    float otherReg[16];
                    uint32_t n = 0;
                    for (uint32_t ci = 0; ci < classes; ++ci) {
                        if (cReg[ci] == 0) {
                            const float sh = xReg[ci] + 1.0f;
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
                    if (!rowFinite || !Finite(val)) {
                        MarginSum one{};
                        ExactRange(vals, cnt, row, row + 1U, classes, classes, one);
                        StoreOut(out32, out16, row, Result(one, classes));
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
                if (needExactAll || !Finite(val)) {
                    MarginSum total{};
                    ExactRange(vals, cnt, 0U, rows, classes, classes, total);
                    StoreOut(out32, out16, 0U, Result(total, div));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(0U, val);
                    else out16.SetValue(0U, static_cast<uint16_t>(Narrow(val)));
                }
            }

            Wait<HardEvent::S_MTE3>();
            const DataCopyExtParams wrC{1, static_cast<uint32_t>(totalElems * 4U), 0, 0, 0};
            DataCopyPad(counts, cnt, wrC);
            const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};
            if constexpr (sizeof(T) == 4) DataCopyPad(y32, out32, wrY);
            else DataCopyPad(y16, out16, wrY);
            Wait<HardEvent::MTE3_S>();
            return;
        }

        // Branch B: 16 <= classes <= 256, rows <= 64, rows * classes <= 2048, rows * labels <= 2048.
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t cStride = (classes <= 64U)
            ? ((classes + blockElems - 1U) / blockElems * blockElems)
            : ((classes + 63U) / 64U * 64U);
        const uint32_t totalStride = rows * cStride;
        const uint32_t totalStridePad = (totalStride + 7U) & ~7U;
        const uint32_t rowsPad = (rows + 7U) & ~7U;
        const uint32_t chunks64 = (cStride > 64U) ? (cStride >> 6) : 1U;
        const uint32_t rowSumElems = ((rows * chunks64 + 63U) & ~63U);

        pipe->InitBuffer(countsBuf, (totalElems * 4U + 31U) / 32U * 32U);
        pipe->InitBuffer(xBuf, (totalStride * sizeof(T) + 31U) / 32U * 32U);
        if constexpr (sizeof(T) == 2) pipe->InitBuffer(x32Buf, totalStridePad * 4U);
        pipe->InitBuffer(labelsBuf, (totalLabels * 4U + 31U) / 32U * 32U);
        pipe->InitBuffer(workBuf, (totalStridePad * 4U + rowSumElems * 2U) * 4U);
        if (rows > 1U && cStride <= 64U) pipe->InitBuffer(brcBuf, (rowsPad * 16U + 64U * rowsPad * 2U) * 4U);
        pipe->InitBuffer(outBuf, (yCount * sizeof(T) + 31U) / 32U * 32U);

        auto vals = xBuf.Get<T>();
        auto ids = labelsBuf.Get<int32_t>();
        auto cnt = countsBuf.Get<int32_t>();
        auto out32 = outBuf.Get<float>();
        auto out16 = outBuf.Get<uint16_t>();
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) x32 = vals.template ReinterpretCast<float>();
        else x32 = x32Buf.Get<float>();

        auto shifted = workBuf.Get<float>();
        auto mask = shifted[totalStridePad];
        auto acc = shifted[totalStridePad * 2U];
        auto work = shifted[totalStridePad * 3U];
        auto rowSumVec = shifted[totalStridePad * 4U];
        auto finSumVec = shifted[totalStridePad * 4U + rowSumElems];

        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        if (classes == cStride) {
            const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
            DataCopyPad(vals, x, rdX, padX);
        } else {
            const uint32_t rowBlkElems = (classes + blockElems - 1U) / blockElems * blockElems;
            const uint32_t dstStrideBlk = ((cStride - rowBlkElems) * sizeof(T)) >> 5;
            const DataCopyExtParams rdX2{static_cast<uint16_t>(rows), static_cast<uint32_t>(classes * sizeof(T)), 0, dstStrideBlk, 0};
            DataCopyPad(vals, x, rdX2, padX);
        }
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(totalLabels * 4U), 0, 0, 0};
        DataCopyPad(ids, labels, rdL, padL);

        Duplicate(cnt, int32_t(0), totalElems);
        Duplicate(mask, 1.0f, totalStridePad);
        Duplicate(acc, 0.0f, totalStridePad);
        Wait<HardEvent::MTE2_V>();
        if constexpr (sizeof(T) == 2) {
            CastXToFp32Small(x32, vals, totalStride);
            PipeBarrier<PIPE_V>();
        }
        Adds(shifted, x32, 1.0f, totalStride);
        Wait<HardEvent::MTE2_S>();
        Wait<HardEvent::V_S>();

        uint8_t uniq[2048];
        uint16_t rowOff[64];
        uint8_t rowNumT[64];
        uint32_t uniqTotal = 0;
        uint32_t maxNumT = 0;
        bool anyActive = false;
        auto ids64 = ids.template ReinterpretCast<uint64_t>();

        for (uint32_t row = 0; row < rows; ++row) {
            rowOff[row] = static_cast<uint16_t>(uniqTotal);
            const uint32_t base = row * classes;
            const uint32_t lbase = row * labelCount;
            const uint32_t xbase = row * cStride;
            uint32_t numT = 0;
            uint32_t j = 0;
            if ((lbase & 1U) != 0U && j < labelCount) {
                const int32_t k = ids.GetValue(lbase);
                if (k < 0) j = labelCount;
                else {
                    const uint32_t u = static_cast<uint32_t>(k);
                    if (u < classes) {
                        const int32_t prev = cnt.GetValue(base + u);
                        if (prev == 0) {
                            uniq[uniqTotal++] = static_cast<uint8_t>(u);
                            ++numT;
                            mask.SetValue(xbase + u, 0.0f);
                        }
                        cnt.SetValue(base + u, prev + 1);
                    }
                    j = 1U;
                }
            }
            for (; j + 2U <= labelCount; j += 2U) {
                const uint64_t p01 = ids64.GetValue((lbase + j) >> 1);
                const int32_t k0 = static_cast<int32_t>(p01);
                if (k0 < 0) { j = labelCount; break; }
                const uint32_t u0 = static_cast<uint32_t>(k0);
                if (u0 < classes) {
                    const int32_t prev = cnt.GetValue(base + u0);
                    if (prev == 0) {
                        uniq[uniqTotal++] = static_cast<uint8_t>(u0);
                        ++numT;
                        mask.SetValue(xbase + u0, 0.0f);
                    }
                    cnt.SetValue(base + u0, prev + 1);
                }
                const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                if (k1 < 0) { j = labelCount; break; }
                const uint32_t u1 = static_cast<uint32_t>(k1);
                if (u1 < classes) {
                    const int32_t prev = cnt.GetValue(base + u1);
                    if (prev == 0) {
                        uniq[uniqTotal++] = static_cast<uint8_t>(u1);
                        ++numT;
                        mask.SetValue(xbase + u1, 0.0f);
                    }
                    cnt.SetValue(base + u1, prev + 1);
                }
            }
            if (j < labelCount) {
                const int32_t k = ids.GetValue(lbase + j);
                if (k >= 0) {
                    const uint32_t u = static_cast<uint32_t>(k);
                    if (u < classes) {
                        const int32_t prev = cnt.GetValue(base + u);
                        if (prev == 0) {
                            uniq[uniqTotal++] = static_cast<uint8_t>(u);
                            ++numT;
                            mask.SetValue(xbase + u, 0.0f);
                        }
                        cnt.SetValue(base + u, prev + 1);
                    }
                }
            }
            if (classes < cStride) {
                for (uint32_t ci = classes; ci < cStride; ++ci) {
                    mask.SetValue(xbase + ci, 0.0f);
                    shifted.SetValue(xbase + ci, 0.0f);
                }
            }
            if (numT == classes) numT = 0;
            rowNumT[row] = static_cast<uint8_t>(numT);
            if (numT > 0) {
                anyActive = true;
                if (numT > maxNumT) maxNumT = numT;
            }
        }

        // Overlap counts MTE3 store with PIPE_V compute!
        Wait<HardEvent::S_MTE3>();
        const DataCopyExtParams wrC{1, static_cast<uint32_t>(totalElems * 4U), 0, 0, 0};
        DataCopyPad(counts, cnt, wrC);

        bool finiteRows[64];
        for (uint32_t r = 0; r < rows; ++r) finiteRows[r] = true;

        if (anyActive) {
            Wait<HardEvent::S_V>();
            // Overlap masked non-target finiteness sum with target loop; read at single end V_S!
            Mul(work, shifted, mask, totalStride);
            PipeBarrier<PIPE_V>();
            if (chunks64 == 1U) {
                WholeReduceSum(finSumVec, work, static_cast<int32_t>(cStride), static_cast<int32_t>(rows),
                               1, 1, static_cast<int32_t>(cStride >> 3));
            } else {
                WholeReduceSum(finSumVec, work, 64, static_cast<int32_t>(rows * chunks64), 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            if (rows == 1U || cStride > 64U || maxNumT > 64U) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t nT = rowNumT[r];
                    if (nT == 0 || !finiteRows[r]) continue;
                    const uint32_t off = rowOff[r];
                    const uint32_t base = r * classes;
                    const uint32_t xbase = r * cStride;
                    for (uint32_t t = 0; t < nT; ++t) {
                        const uint32_t u = uniq[off + t];
                        const float score = x32.GetValue(xbase + u);
                        if (!Finite(score)) { finiteRows[r] = false; break; }
                        const int32_t wu = cnt.GetValue(base + u);
                        Adds(work[xbase], shifted[xbase], -score, classes);
                        PipeBarrier<PIPE_V>();
                        Maxs(work[xbase], work[xbase], 0.0f, classes);
                        PipeBarrier<PIPE_V>();
                        if (wu != 1) {
                            const float wf = static_cast<float>(wu);
                            Muls(work[xbase], work[xbase], wf, classes);
                            PipeBarrier<PIPE_V>();
                        }
                        Add(acc[xbase], acc[xbase], work[xbase], classes);
                        PipeBarrier<PIPE_V>();
                    }
                }
            } else {
                auto brcS = brcBuf.Get<float>();
                auto brcW = brcS[rowsPad * 8U];
                auto srcSAll = brcS[rowsPad * 16U];
                auto srcWAll = srcSAll[64U * rowsPad];
                bool allW1[64];
                for (uint32_t t = 0; t < maxNumT; ++t) {
                    bool w1 = true;
                    const uint32_t slot = t * rowsPad;
                    for (uint32_t r = 0; r < rows; ++r) {
                        if (t < rowNumT[r]) {
                            const uint32_t u = uniq[rowOff[r] + t];
                            const float score = x32.GetValue(r * cStride + u);
                            if (!Finite(score)) {
                                finiteRows[r] = false;
                                srcSAll.SetValue(slot + r, 0.0f);
                                srcWAll.SetValue(slot + r, 0.0f);
                                w1 = false;
                            } else {
                                srcSAll.SetValue(slot + r, -score);
                                const int32_t wu = cnt.GetValue(r * classes + u);
                                if (wu != 1) w1 = false;
                                srcWAll.SetValue(slot + r, static_cast<float>(wu));
                            }
                        } else {
                            srcSAll.SetValue(slot + r, 0.0f);
                            srcWAll.SetValue(slot + r, 0.0f);
                            w1 = false;
                        }
                    }
                    allW1[t] = w1;
                }
                Wait<HardEvent::S_V>();
                const uint8_t bRep = static_cast<uint8_t>(rowsPad >> 3);
                const uint8_t rowBlk = static_cast<uint8_t>(cStride >> 3);
                const BinaryRepeatParams brcAddP{1, 1, 0, rowBlk, rowBlk, 1};
                for (uint32_t t = 0; t < maxNumT; ++t) {
                    const uint32_t slot = t * rowsPad;
                    Brcb(brcS, srcSAll[slot], bRep, BrcbRepeatParams{1, 8});
                    if (!allW1[t]) Brcb(brcW, srcWAll[slot], bRep, BrcbRepeatParams{1, 8});
                    PipeBarrier<PIPE_V>();
                    Add(work, shifted, brcS, cStride, static_cast<uint8_t>(rows), brcAddP);
                    PipeBarrier<PIPE_V>();
                    Maxs(work, work, 0.0f, totalStride);
                    PipeBarrier<PIPE_V>();
                    if (!allW1[t]) {
                        Mul(work, work, brcW, cStride, static_cast<uint8_t>(rows), brcAddP);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(acc, acc, work, totalStride);
                    PipeBarrier<PIPE_V>();
                }
            }
            Mul(acc, acc, mask, totalStride);
            PipeBarrier<PIPE_V>();
            if (chunks64 == 1U) {
                WholeReduceSum(rowSumVec, acc, static_cast<int32_t>(cStride), static_cast<int32_t>(rows),
                               1, 1, static_cast<int32_t>(cStride >> 3));
            } else {
                WholeReduceSum(rowSumVec, acc, 64, static_cast<int32_t>(rows * chunks64), 1, 1, 8);
            }
            Wait<HardEvent::V_S>();
        }

        float totalSum = 0.0f;
        bool needExactAll = false;
        for (uint32_t r = 0; r < rows; ++r) {
            float rSum = 0.0f;
            if (anyActive && rowNumT[r] > 0) {
                float fSum = 0.0f;
                for (uint32_t c64 = 0; c64 < chunks64; ++c64) {
                    fSum += finSumVec.GetValue(r * chunks64 + c64);
                    rSum += rowSumVec.GetValue(r * chunks64 + c64);
                }
                if (!Finite(fSum)) finiteRows[r] = false;
            }
            const bool rOk = finiteRows[r] && Finite(rSum);
            if (!rOk) needExactAll = true;
            if (!p->reduction) {
                const float val = rSum * invC;
                if (!rOk || !Finite(val)) {
                    MarginSum one{};
                    ExactRange(vals, cnt, r, r + 1U, classes, cStride, one);
                    StoreOut(out32, out16, r, Result(one, classes));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(r, val);
                    else out16.SetValue(r, static_cast<uint16_t>(Narrow(val)));
                }
            } else {
                totalSum += rSum;
            }
        }
        if (p->reduction) {
            const uint64_t div = p->reduction == 1 ? uint64_t(rows) * classes : uint64_t(classes);
            const float val = totalSum / static_cast<float>(static_cast<int64_t>(div));
            if (needExactAll || !Finite(val)) {
                MarginSum total{};
                ExactRange(vals, cnt, 0U, rows, classes, cStride, total);
                StoreOut(out32, out16, 0U, Result(total, div));
            } else {
                if constexpr (sizeof(T) == 4) out32.SetValue(0U, val);
                else out16.SetValue(0U, static_cast<uint16_t>(Narrow(val)));
            }
        }

        Wait<HardEvent::MTE3_S>();
        Wait<HardEvent::S_MTE3>();
        const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};
        if constexpr (sizeof(T) == 4) DataCopyPad(y32, out32, wrY);
        else DataCopyPad(y16, out16, wrY);
        Wait<HardEvent::MTE3_S>();
    }
};

}
template<uint32_t schMode>
__global__ __aicore__ void kernelPB(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                                   GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, p, tiling);
    AscendC::TPipe pipe;
    if constexpr (schMode == 3) {
        NSPB::SmallTinyLoss<float> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == 4) {
        NSPB::SmallTinyLoss<half> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == 5) {
        NSPB::SmallTinyLoss<uint16_t> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == 6) {
        NSPB::MultilabelMarginLoss<float, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 7) {
        NSPB::MultilabelMarginLoss<half, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 8) {
        NSPB::MultilabelMarginLoss<uint16_t, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 9) {
        NSPB::MultilabelMarginLoss<float, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 10) {
        NSPB::MultilabelMarginLoss<half, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 11) {
        NSPB::MultilabelMarginLoss<uint16_t, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 1) {
        NSPB::MultilabelMarginLoss<float, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 2) {
        NSPB::MultilabelMarginLoss<uint16_t, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else {
        NSPB::MultilabelMarginLoss<half, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    }
}

namespace hostA{static uint64_t Gcd64(uint64_t a, uint64_t b)
{
    while (b) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}
Plan run(uint64_t n,uint64_t c,uint64_t k,int mode,uint64_t elemSize,uint32_t cores){
 uint64_t ub=196608;
    const uint64_t capacity = std::min<uint64_t>(4096, (ub > 8192 ? ub - 8192 : ub / 2) / 32 / 8 * 8);
    const uint64_t tile = std::max<uint64_t>(8, std::min<uint64_t>(capacity, (static_cast<uint64_t>(c) + 7) / 8 * 8));

    const uint64_t un = static_cast<uint64_t>(n);
    const uint64_t uc = static_cast<uint64_t>(c);
    const uint64_t uk = static_cast<uint64_t>(k);
    const uint64_t yRowUnit = 32ULL / elemSize;
    uint64_t workers = 1;
    uint64_t wsSize = 0;
    uint64_t maxRowsHost = un;

    if (un > 0 && uc > 0 && ((un >= 8ULL && uc >= 32ULL && un * uc >= 512ULL) || un * uc > 2048ULL || (un >= 2ULL && uc >= 256ULL) || (un >= 4ULL && uc >= 32ULL && un * uc >= 1024ULL) || (mode == 0 && uc < 32ULL && un >= 2ULL * yRowUnit && un * uc >= 512ULL))) {
        const uint64_t countRowBytes = uc * 4ULL;
        const uint64_t rawCountRowUnit = 32ULL / Gcd64(32ULL, countRowBytes);
        const uint64_t rawGroups = (un + rawCountRowUnit - 1ULL) / rawCountRowUnit;
        const uint64_t workDiv = (mode == 0) ? ((uc >= 128ULL) ? 256ULL : 128ULL) : 64ULL;
        const uint64_t maxByWork = std::max<uint64_t>(1ULL, (un * uc) / workDiv);
        const uint64_t targetWorkers = std::min<uint64_t>({static_cast<uint64_t>(cores), un, maxByWork});
        const uint64_t groupsY = (un + yRowUnit - 1ULL) / yRowUnit;
        const bool useDirectYUnit = (mode == 0) && (un >= 2ULL * yRowUnit) &&
            ((uc >= 32ULL && uc <= 512ULL && groupsY * 2ULL >= targetWorkers) || groupsY >= targetWorkers || (groupsY >= 24ULL && groupsY * 2ULL >= targetWorkers) ||
             (groupsY >= 16ULL && un * uc <= 65536ULL) ||
             (groupsY >= 4ULL && uc < 32ULL && un * uc <= 4096ULL));

        uint64_t effRowUnit = rawCountRowUnit;
        if (useDirectYUnit) {
            effRowUnit = yRowUnit;
            workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groupsY, maxByWork});
        } else {
            const bool rawLimitsParallel = (rawCountRowUnit > 1ULL) &&
                ((un < cores && uc >= 512ULL) || (rawGroups * 2ULL <= targetWorkers));
            effRowUnit = rawLimitsParallel ? 1ULL : rawCountRowUnit;
            if (un < cores && (uc > 4096ULL || (un == 1ULL && uc >= 512ULL)) && effRowUnit == 1ULL) {
                const uint64_t subWorkers = std::min<uint64_t>(cores / un, std::max<uint64_t>(1ULL, uc / 128ULL));
                workers = un * subWorkers;
            } else if (un > effRowUnit) {
                const uint64_t groups = (un + effRowUnit - 1ULL) / effRowUnit;
                workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groups, maxByWork});
            }
        }

        if (mode != 0 && un >= 8ULL && uc >= 32ULL && uc <= 512ULL && !(uc % 4ULL)) {
            effRowUnit = rawCountRowUnit;
            const uint64_t workCores = std::max<uint64_t>(2ULL, (un * uc) / 64ULL);
            workers = std::min<uint64_t>({static_cast<uint64_t>(cores),rawGroups,workCores});
        }
        if (workers > 1ULL) {
            if (workers <= un) {
                const uint64_t groupsH = (un + effRowUnit - 1ULL) / effRowUnit;
                maxRowsHost = ((groupsH + workers - 1ULL) / workers) * effRowUnit;
            } else {
                maxRowsHost = 1ULL;
            }
            const bool intraRow = (workers > un);
            const bool hostDirectY = (mode == 0 && !intraRow && un >= 2ULL * yRowUnit && workers <= groupsY);
            uint64_t sortWsBytes = 0ULL;
            if (uc > 4096ULL && uc <= 16384ULL) {
                const uint64_t nTilesWs = (uc + 4095ULL) / 4096ULL;
                const uint64_t sortWriters = intraRow ? un : workers;
                sortWsBytes = sortWriters * nTilesWs * 32768ULL;
            }
            if (mode == 0 && !hostDirectY && !intraRow && uc >= 32ULL && uc <= 512ULL && !(uc % 8ULL)) {
                wsSize = workers * ((maxRowsHost * elemSize + 31ULL) / 32ULL * 32ULL);
            } else if (mode != 0 && !intraRow && uc >= 32ULL && uc <= 4096ULL &&
                (!(uc % 8ULL) || (un >= 8ULL && uc <= 512ULL && !(uc % 4ULL)))) {
                wsSize = workers * 32ULL;
            } else if (hostDirectY) {
                wsSize = sortWsBytes;
            } else {
                const uint64_t minWorkerElems = intraRow ? uc : ((un / workers) * uc);
                const bool useFullSlotted = (un * uc <= 1048576ULL && minWorkerElems < 768ULL);
                uint64_t yWsBytes = workers * 512ULL;
                uint64_t maxRowsPerCore = 1ULL;
                if (!intraRow) {
                    const uint64_t groups = (un + effRowUnit - 1ULL) / effRowUnit;
                    maxRowsPerCore = ((groups + workers - 1ULL) / workers) * effRowUnit;
                    if (mode == 0) {
                        const uint64_t ySlotBytes = ((maxRowsPerCore * elemSize) + 511ULL) / 512ULL * 512ULL;
                        yWsBytes = workers * ySlotBytes;
                    }
                }
                uint64_t countsStageBytes = 0ULL;
                if (useFullSlotted) {
                    if (intraRow) {
                        const uint64_t rowSlotBytes = ((uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                        countsStageBytes = un * rowSlotBytes;
                    } else {
                        const uint64_t workerSlotBytes = ((maxRowsPerCore * uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                        countsStageBytes = workers * workerSlotBytes;
                    }
                } else {
                    countsStageBytes = workers * 1536ULL;
                }
                uint64_t histWsBytes = 0ULL;
                if (intraRow && (workers / un) >= 4ULL && uc >= 64ULL && uc <= 4096ULL && uk >= 1024ULL) {
                    const uint64_t histSlotBytes = ((uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                    histWsBytes = workers * histSlotBytes + workers * 512ULL;
                }
                wsSize = yWsBytes + countsStageBytes + sortWsBytes + histWsBytes;
            }
        }
    }
    if (workers == 1ULL && uc > 4096ULL && uc <= 16384ULL) {
        const uint64_t nTilesWs = (uc + 4095ULL) / 4096ULL;
        wsSize = nTilesWs * 32768ULL;
    }

    const bool useTinySmallKey = (workers == 1ULL && un >= 1ULL && uc > 0ULL && k > 0 &&
                                  ((uc < 16ULL && un * uc <= 2048ULL && un * uk <= 2048ULL) ||
                                   (uc >= 16ULL && uc <= 256ULL && un <= 64ULL &&
                                    un * uc <= 2048ULL && un * uk <= 2048ULL)));
    bool useFastBatchKey = false;
    if (!useTinySmallKey && un >= 1ULL && uc >= 16ULL && uc <= 512ULL && uk > 0ULL && uk <= 2048ULL && workers <= un) {
        if (workers == 1ULL && un <= 255ULL && un * uc <= 2048ULL && un * uk <= 2048ULL) {
            useFastBatchKey = true;
        } else {
            const uint64_t blockElemsH = 32ULL / elemSize;
            const uint64_t cStrideH = (uc + blockElemsH - 1ULL) / blockElemsH * blockElemsH;
            uint64_t capBH = 2048ULL / cStrideH;
            if (2048ULL / uk < capBH) capBH = 2048ULL / uk;
            if (maxRowsHost < capBH) capBH = maxRowsHost;
            if (128ULL < capBH) capBH = 128ULL;
            if (capBH >= 2ULL) useFastBatchKey = true;
        }
    }
    const bool hostHasParHist = (workers > 1ULL && workers > un && (workers / un) >= 4ULL &&
                                 uc >= 64ULL && uc <= 4096ULL && uk >= 1024ULL);
    const bool useSingleTileRowKey = (!useTinySmallKey && !useFastBatchKey && !hostHasParHist &&
                                      uc >= 16ULL && uc <= tile);
return {workers,wsSize,tile,useTinySmallKey?3:useFastBatchKey?1:useSingleTileRowKey?2:0};}}
namespace NSA {
using namespace AscendC;
union FloatWord { float f; uint32_t u; };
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
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
__aicore__ inline bool RawFinite(float x) {
    FloatWord f; f.f = x;
    return (f.u & 0x7f800000U) != 0x7f800000U;
}
template<class T>
__aicore__ inline void RawStore(__ubuf__ uint8_t* out, uint32_t index, float val, bool bf) {
    if constexpr (sizeof(T) == 4) {
        ((__ubuf__ float*)out)[index] = val;
    } else if (bf) {
        FloatWord f; f.f = val;
        ((__ubuf__ uint16_t*)out)[index] = static_cast<uint16_t>((f.u + 0x7fffU + ((f.u >> 16) & 1U)) >> 16);
    } else {
        ((__ubuf__ half*)out)[index] = static_cast<half>(val);
    }
}
template<class T>
__aicore__ inline bool RawSmallTiny(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,
                                   const MultilabelMarginLossTilingData& p) {
    if (GetBlockIdx() != 0U) return true;
    if (p.cores != 1ULL || !p.rows || p.rows > 16ULL || !p.classes || p.classes > 32ULL ||
        !p.labels || p.labels > 512ULL || p.rows * p.labels > 512ULL || p.rows * p.classes > 256ULL)
        return false;
    const uint32_t rows = static_cast<uint32_t>(p.rows);
    const uint32_t c = static_cast<uint32_t>(p.classes);
    const uint32_t k = static_cast<uint32_t>(p.labels);
    auto x = (__ubuf__ uint8_t*)(arena+256U);
    auto labels = (__ubuf__ uint8_t*)(arena+2304U);
    auto counts = (__ubuf__ uint8_t*)(arena+4352U);
    auto out = (__ubuf__ uint8_t*)(arena+6400U);
    auto ids = (__ubuf__ int32_t*)labels;
    auto cnt = (__ubuf__ int32_t*)counts;
    auto vals = (__ubuf__ T*)x;
    const uint32_t nx = rows * c * static_cast<uint32_t>(sizeof(T));
    const uint32_t ny = (p.reduction ? 1U : rows) * static_cast<uint32_t>(sizeof(T));
    copy_gm_to_ubuf_align_b8(x, (__gm__ uint8_t*)xp, 0, 1, nx, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(labels, (__gm__ uint8_t*)tp, 0, 1, rows * k * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float sum = 0.0f;
    const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(c));
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t base = r * c;
        uint32_t order[16];
        uint32_t used = 0;
        uint32_t clear = 0;
        if (base & 1U) { cnt[base] = 0; ++clear; }
        for (; clear + 1U < c; clear += 2U) ((__ubuf__ uint64_t*)counts)[(base + clear) >> 1] = 0ULL;
        if (clear < c) cnt[base + clear] = 0;
        uint64_t pair = 0ULL;
        for (uint32_t i = 0; i < k; ++i) {
            const uint32_t off = r * k + i;
            int32_t label;
            if (!(off & 1U) && i + 1U < k) {
                pair = ((__ubuf__ uint64_t*)labels)[off >> 1];
                label = static_cast<int32_t>(pair);
            } else if ((off & 1U) && i) label = static_cast<int32_t>(pair >> 32);
            else label = ids[off];
            if (label < 0) break;
            const uint32_t t = static_cast<uint32_t>(label);
            if (t >= c) continue;
            const int32_t w = cnt[base + t];
            if (!w) {
                if (used == 16U) return false;
                order[used++] = t;
            }
            cnt[base + t] = w + 1;
        }
        float loss = 0.0f;
        if (used && used < c) {
            float score[16], weight[16];
            for (uint32_t i = 0; i < used; ++i) {
                score[i] = InputValue<T>::Read(vals[base + order[i]]);
                weight[i] = static_cast<float>(cnt[base + order[i]]);
                if (!RawFinite(score[i])) return false;
            }
            if (c < 16U) {
                float other[16];
                uint32_t n = 0;
                for (uint32_t j = 0; j < c; ++j) {
                    if (cnt[base + j]) continue;
                    const float v = InputValue<T>::Read(vals[base+j]) + 1.0f;
                    if (!RawFinite(v)) return false;
                    other[n++] = v;
                }
                for (uint32_t i = 0; i < used; ++i)
                    for (uint32_t j = 0; j < n; ++j) {
                        const float d = other[j] - score[i];
                        if (d > 0.0f) loss += d * weight[i];
                    }
            } else {
                for (uint32_t start = 0; start < c; start += 64U) {
                    float partial = 0.0f;
                    uint64_t packedX = 0ULL;
                    for (uint32_t j = start; j < c && j < start + 64U; ++j) {
                        float v;
                        if constexpr (sizeof(T) == 4) {
                            if (!(c & 1U)) {
                                if (!(j & 1U)) packedX = ((__ubuf__ uint64_t*)x)[(base + j) >> 1];
                                FloatWord word;
                                word.u = static_cast<uint32_t>(packedX >> ((j & 1U) * 32U));
                                v = word.f + 1.0f;
                            } else v = InputValue<T>::Read(vals[base+j]) + 1.0f;
                        } else if (p.bf16 && !(c & 3U)) {
                            if (!(j & 3U)) packedX = ((__ubuf__ uint64_t*)x)[(base + j) >> 2];
                            v = InputValue<uint16_t>::Read(static_cast<uint16_t>(packedX >> ((j & 3U) * 16U))) + 1.0f;
                        } else v = InputValue<T>::Read(vals[base+j]) + 1.0f;
                        if (cnt[base+j]) continue;
                        if (!RawFinite(v)) return false;
                        float acc = 0.0f;
                        for (uint32_t i = 0; i < used; ++i) {
                            const float d = v - score[i];
                            if (d > 0.0f) acc += d * weight[i];
                        }
                        partial += acc;
                    }
                    loss += partial;
                }
            }
        }
        if (!RawFinite(loss)) return false;
        if (!p.reduction) RawStore<T>(out, r, loss * invC, p.bf16 != 0U);
        else sum += loss;
    }
    if (p.reduction) {
        if (!RawFinite(sum)) return false;
        const int32_t div = static_cast<int32_t>(p.reduction == 1ULL ? rows * c : c);
        RawStore<T>(out, 0U, sum / static_cast<float>(div), p.bf16 != 0U);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)cp, counts, 0, 1, rows * c * 4U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)yp, out, 0, 1, ny, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return true;
}
#endif
template<class T, uint32_t kPath = 0U>
class MultilabelMarginLoss {
    static constexpr uint32_t kLabelChunk = 1024;
    template<class A, class B> struct IsSameType { static constexpr bool k = false; };
    template<class A> struct IsSameType<A, A> { static constexpr bool k = true; };
    TPipe* pipe;
    TBuf<TPosition::VECCALC> countsBuf, labelsBuf, xBuf, x32Buf, pairBufA, pairBufB, sumWorkBuf, outBuf, brcBuf, scanOffBuf;
    GlobalTensor<T> x;
    GlobalTensor<int32_t> labels, counts, wsCounts;
    GlobalTensor<float> wsSort;
    GlobalTensor<int32_t> wsHist, wsHistMeta;
    bool hasHistWs = false;
    uint64_t histSlotElems = 0;
    bool cntZeroed = false;
    bool hasSortWs;
    uint64_t mySortSlot;
    GlobalTensor<uint16_t> y16, wsY16;
    GlobalTensor<float> y32, wsY32;
    GlobalTensor<uint32_t> wsSlots;
    const MultilabelMarginLossTilingData* p;
    uint32_t tile;
    uint32_t pairStride;
    uint32_t rowFastProbe = 256U;
    bool rowFastMte3Pending = false;
    bool batchCntZeroed = false;
    uint8_t scanOffLevel = 0U;
    uint32_t scanOffStride = 1024U;
    __aicore__ inline void DrainRowFastMte3() {
        if (rowFastMte3Pending) {
            Wait<HardEvent::MTE3_S>();
            rowFastMte3Pending = false;
        }
    }
    uint32_t slotWords = 128U;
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
        auto id = pipe->FetchEventID(e); SetFlag<e>(id); WaitFlag<e>(id);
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
        headElems = (headElems + 7ULL) & ~7ULL;
        if (eStart + headElems + tailElems >= eEnd) {
            intStart = eEnd;
            intEnd = eStart;
        } else {
            intStart = eStart + headElems;
            intEnd = eEnd - tailElems;
        }
    }
    __aicore__ inline void ComputeWriterSpan(uint32_t w, bool intraRow, uint64_t baseG, uint64_t extraG,
                                             uint64_t countRowUnit, uint64_t& eStart, uint64_t& eEnd) const {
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
    }
    __aicore__ inline void FlushBoundaryCounts(uint32_t id, uint32_t workers, GM_ADDR cp,
                                               bool intraRow, uint64_t baseG, uint64_t extraG, uint64_t countRowUnit) {
        const uint64_t cpAddr = reinterpret_cast<uint64_t>(cp);
        const uint32_t numWriters = intraRow ? static_cast<uint32_t>(p->rows) : workers;
        uint32_t activeW = 0U;
        bool canParallel = (numWriters > 1U && numWriters <= workers);
        for (uint32_t w = 0U; w < numWriters; ++w) {
            uint64_t eStart = 0, eEnd = 0;
            ComputeWriterSpan(w, intraRow, baseG, extraG, countRowUnit, eStart, eEnd);
            if (eStart >= eEnd) break;
            activeW = w + 1U;
            if (canParallel) {
                uint64_t iStart = 0, iEnd = 0;
                ComputeBoundaryRange(cpAddr, eStart, eEnd, iStart, iEnd);
                if (iStart >= iEnd) {
                    canParallel = false;
                } else if (iStart > eStart && eEnd > iEnd) {
                    const uint64_t headLastBlk = (cpAddr + (iStart - 1ULL) * 4ULL) >> 9;
                    const uint64_t tailFirstBlk = (cpAddr + iEnd * 4ULL) >> 9;
                    if (headLastBlk >= tailFirstBlk) {
                        canParallel = false;
                    }
                }
            }
        }
        auto buf = labelsBuf.Get<int32_t>();
        if (canParallel && activeW > 0U) {
            if (id >= activeW) return;
            uint64_t eStart = 0, eEnd = 0, iStart = 0, iEnd = 0;
            ComputeWriterSpan(id, intraRow, baseG, extraG, countRowUnit, eStart, eEnd);
            ComputeBoundaryRange(cpAddr, eStart, eEnd, iStart, iEnd);
            const uint64_t slot = uint64_t(id) * 384ULL;
            if (id == 0U && iStart > eStart) {
                const uint32_t hLen = static_cast<uint32_t>(iStart - eStart);
                Read(buf, wsCounts[slot], hLen);
                Write(counts[eStart], buf, hLen);
            }
            uint32_t tLen = (eEnd > iEnd) ? static_cast<uint32_t>(eEnd - iEnd) : 0U;
            uint32_t nhLen = 0U;
            uint64_t neStart = 0ULL;
            if (id + 1U < activeW) {
                uint64_t neEnd = 0, niStart = 0, niEnd = 0;
                ComputeWriterSpan(id + 1U, intraRow, baseG, extraG, countRowUnit, neStart, neEnd);
                ComputeBoundaryRange(cpAddr, neStart, neEnd, niStart, niEnd);
                if (niStart > neStart) nhLen = static_cast<uint32_t>(niStart - neStart);
            }
            if (tLen > 0U && nhLen > 0U) {
                const DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
                const DataCopyExtParams rdT{1, static_cast<uint32_t>(tLen * 4U), 0, 0, 0};
                const DataCopyExtParams rdH{1, static_cast<uint32_t>(nhLen * 4U), 0, 0, 0};
                const DataCopyExtParams wrT{1, static_cast<uint32_t>(tLen * 4U), 0, 0, 0};
                const DataCopyExtParams wrH{1, static_cast<uint32_t>(nhLen * 4U), 0, 0, 0};
                Wait<HardEvent::S_MTE2>();
                DataCopyPad(buf, wsCounts[slot + 192ULL], rdT, padI);
                DataCopyPad(buf[256U], wsCounts[uint64_t(id + 1U) * 384ULL], rdH, padI);
                Wait<HardEvent::MTE2_MTE3>();
                DataCopyPad(counts[iEnd], buf, wrT);
                DataCopyPad(counts[neStart], buf[256U], wrH);
                Wait<HardEvent::MTE3_S>();
            } else if (tLen > 0U) {
                Read(buf, wsCounts[slot + 192ULL], tLen);
                Write(counts[iEnd], buf, tLen);
            } else if (nhLen > 0U) {
                Read(buf, wsCounts[uint64_t(id + 1U) * 384ULL], nhLen);
                Write(counts[neStart], buf, nhLen);
            }
            return;
        }
        if (id != 0U) return;
        for (uint32_t w = 0; w < numWriters; ++w) {
            uint64_t eStart = 0, eEnd = 0;
            ComputeWriterSpan(w, intraRow, baseG, extraG, countRowUnit, eStart, eEnd);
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
    __aicore__ inline float VecSum1D(LocalTensor<float> src, LocalTensor<float> work, uint32_t n) {
        if (n == 0) return 0.0f;
        if (n <= 64U) {
            WholeReduceSum(work, src, static_cast<int32_t>(n), 1, 1, 1, 0);
            Wait<HardEvent::V_S>();
            return work.GetValue(0);
        }
        const uint32_t full = n >> 6;  // 1..64 (since tile <= 4096)
        const uint32_t tail = n & 63U;
        if (full <= 8U) {
            BlockReduceSum<float>(work[64], src, static_cast<int32_t>(full), 64, 1, 1, 8);
            if (tail) WholeReduceSum(work[192], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work, work[64], static_cast<int32_t>(full << 3), 1, 1, 1, 0);
            Wait<HardEvent::V_S>();
            return tail ? (work.GetValue(0) + work.GetValue(192)) : work.GetValue(0);
        }
        if (full <= 16U) {
            BlockReduceSum<float>(work[64], src, static_cast<int32_t>(full), 64, 1, 1, 8);
            if (tail) WholeReduceSum(work[192], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            const uint32_t n1 = full << 3;  // 72..128 floats at work[64..191]
            const uint32_t full2 = n1 >> 6; // 1..2
            const uint32_t tail2 = n1 & 63U;
            BlockReduceSum<float>(work[200], work[64], static_cast<int32_t>(full2), 64, 1, 1, 8);
            if (tail2) WholeReduceSum(work[224], work[64U + (full2 << 6)], static_cast<int32_t>(tail2), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work, work[200], static_cast<int32_t>(full2 << 3), 1, 1, 1, 0);
            Wait<HardEvent::V_S>();
            float res = work.GetValue(0);
            if (tail2) res += work.GetValue(224);
            if (tail) res += work.GetValue(192);
            return res;
        }
        BlockReduceSum<float>(work, src, 16, 64, 1, 1, 8);
        for (uint32_t off = 16U; off < full; off += 16U) {
            const uint32_t c = (full - off < 16U) ? (full - off) : 16U;
            PipeBarrier<PIPE_V>();
            BlockReduceSum<float>(work[128], src[off * 64U], static_cast<int32_t>(c), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Add(work, work, work[128], c << 3);
        }
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float>(work[128], work, 2, 64, 1, 1, 8);
        if (tail) WholeReduceSum(work[192], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(work, work[128], 16, 1, 1, 1, 0);
        Wait<HardEvent::V_S>();
        return tail ? (work.GetValue(0) + work.GetValue(192)) : work.GetValue(0);
    }
    __aicore__ inline float VecMax1D(LocalTensor<float> src, LocalTensor<float> work, uint32_t n) {
        if (n == 0) return -3.4028234e38f;
        ReduceMax<float>(work, src, work[64], static_cast<int32_t>(n), false);
        Wait<HardEvent::V_S>();
        return work.GetValue(0);
    }
    __aicore__ inline float NonTargetMax(LocalTensor<float> shifted, LocalTensor<int32_t> hist,
                                         LocalTensor<float> mask, LocalTensor<float> work,
                                         LocalTensor<float> scratch, uint32_t n) {
        Cast(mask, hist, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Mins(mask, mask, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Muls(work, mask, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Adds(work, work, 1.0f, n);
        Muls(mask, mask, -3.402823466e38f, n);
        PipeBarrier<PIPE_V>();
        Mul(work, shifted, work, n);
        PipeBarrier<PIPE_V>();
        Add(work, work, mask, n);
        PipeBarrier<PIPE_V>();
        return VecMax1D(work, scratch, n);
    }
    __aicore__ inline void Histogram(uint64_t row, uint32_t start, uint32_t size, uint32_t& end, bool resident = false) {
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
            if (!resident) Read(buf, labels[row * p->labels + pos], n);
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
    __aicore__ inline void RowExact(uint64_t row, MarginSum& sum, bool emit) {
        DrainRowFastMte3();
        const uint64_t base = row * p->classes;
        uint32_t end = static_cast<uint32_t>(p->labels);
        auto cnt = countsBuf.Get<int32_t>();
        auto vals = xBuf.Get<T>();
        auto other = GetOthers();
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
    __aicore__ inline void LoadWsSortSub(LocalTensor<float> dst, uint32_t tIdx, uint32_t off, uint32_t len) {
        const DataCopyPadExtParams<float> padS{false, 0, 0, 0};
        const uint32_t padLen = (len + 31U) & ~31U;
        if (len > 0U) {
            Wait<HardEvent::S_MTE2>();
            const DataCopyExtParams rd{1, static_cast<uint32_t>(len * 8U), 0, 0, 0};
            DataCopyPad(dst, wsSort[mySortSlot + uint64_t(tIdx) * 8192ULL + uint64_t(off) * 2ULL], rd, padS);
            Wait<HardEvent::MTE2_S>();
        }
        if (len < padLen) {
            auto dstU = dst.template ReinterpretCast<uint32_t>();
            for (uint32_t i = len; i < padLen; ++i) {
                dst.SetValue(i * 2U, -3.402823466e38f);
                dstU.SetValue(i * 2U + 1U, 0U);
            }
        }
    }
    __aicore__ inline uint32_t PackedHist(LocalTensor<int32_t> ids, LocalTensor<int32_t> cnt,
                                          uint32_t k, uint32_t c, uint16_t* order,
                                          LocalTensor<int32_t> padded, bool mirror) {
        uint64_t bins[256];
        uint64_t live[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        auto src = ids.template ReinterpretCast<uint64_t>();
        auto dst = cnt.template ReinterpretCast<uint64_t>();
        auto pad = padded.template ReinterpretCast<uint64_t>();
        uint32_t count = 0;
        uint64_t pair = 0ULL;
        for (uint32_t j = 0; j < k; ++j) {
            if (!(j & 1U)) pair = src.GetValue(j >> 1);
            const int32_t label = static_cast<int32_t>(pair >> ((j & 1U) * 32U));
            if (label < 0) break;
            const uint32_t u = static_cast<uint32_t>(label);
            if (u >= c) continue;
            const uint32_t i = u >> 1;
            const uint64_t bit = 1ULL << (i & 63U);
            if (!(live[i >> 6] & bit)) {
                bins[i] = 0ULL;
                live[i >> 6] |= bit;
            }
            const uint32_t shift = (u & 1U) * 32U;
            if (!static_cast<uint32_t>(bins[i] >> shift)) {
                if (count < 64U) order[count] = static_cast<uint16_t>(u);
                ++count;
            }
            bins[i] += 1ULL << shift;
        }
        for (uint32_t g = 0; g < 4U; ++g) {
            uint64_t used = live[g];
            for (uint32_t i = g * 64U; used; used >>= 1U, ++i) {
                if (!(used & 1ULL)) continue;
                dst.SetValue(i, bins[i]);
                if (mirror) pad.SetValue(i, bins[i]);
            }
        }
        return count;
    }
    __aicore__ inline void CarryBlocks(LocalTensor<float> a, LocalTensor<float> b,
                                       LocalTensor<float> ns, LocalTensor<float> sums,
                                       LocalTensor<float> bn, LocalTensor<float> bs,
                                       uint32_t blocks, uint32_t perRow) {
        Wait<HardEvent::V_S>();
        float n = 0.0f, s = 0.0f;
        const uint32_t padded = (blocks + 7U) & ~7U;
        for (uint32_t i = 0; i < padded; ++i) {
            if (i >= blocks || !(i % perRow)) { n = 0.0f; s = 0.0f; }
            else { n += ns.GetValue(i - 1U); s += sums.GetValue(i - 1U); }
            ns.SetValue(32U+i, n);
            sums.SetValue(32U+i, s);
        }
        Wait<HardEvent::S_V>();
        Brcb(bn, ns[32U], static_cast<uint8_t>(padded >> 3), BrcbRepeatParams{1, 8});
        Brcb(bs, sums[32U], static_cast<uint8_t>(padded >> 3), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams rep{1, 1, 0, 8, 8, 1};
        Add(a, a, bn, 64, static_cast<uint8_t>(blocks), rep);
        Add(b, b, bs, 64, static_cast<uint8_t>(blocks), rep);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void DenseChunk(uint64_t row, uint32_t rows, uint32_t c, uint32_t k, uint32_t stride,
                                       LocalTensor<float> scores, float& workerSum, bool& exact) {
        auto s = sumWorkBuf.Get<float>();
        auto cnt = countsBuf.Get<int32_t>();
        auto ids = labelsBuf.Get<int32_t>();
        auto key = s;
        auto weights = s[2048];
        auto payload = weights.template ReinterpretCast<int32_t>();
        auto tmp = s[4096];
        auto tmp2 = s[6144];
        auto a = pairBufA.Get<float>();
        auto b = pairBufB.Get<float>();
        const uint32_t width = (c + 63U) & ~63U;
        const uint32_t len = rows * width;
        const uint32_t blocks = len >> 6;
        const bool mirror = c != width;
        if (mirror) {
            Duplicate(payload, int32_t(0), len);
            Wait<HardEvent::V_S>();
        }
        uint16_t order[64];
        for (uint32_t r = 0; r < rows; ++r)
            PackedHist(ids[r*k], cnt[r*c], k, c, order, payload[r*width], mirror);
        Wait<HardEvent::S_MTE3>();
        EmitCountsRange(row, 0, cnt, rows*c);
        Wait<HardEvent::S_V>();
        for (uint32_t r = 0; r < rows; ++r) {
            if (!Finite(VecSum1D(scores[r*stride], s[8192], c))) {
                exact = true;
                Wait<HardEvent::MTE3_S>();
                return;
            }
        }
        Wait<HardEvent::S_V>();
        auto hist = mirror ? payload : cnt;
        Cast(tmp2, hist, RoundMode::CAST_NONE, len);
        if (!mirror) Adds(tmp, scores, 1.0f, len);
        else {
            Duplicate(tmp, -3.402823466e38f, len);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < rows; ++r) Adds(tmp[r*width], scores[r*stride], 1.0f, c);
        }
        PipeBarrier<PIPE_V>();
        Mins(tmp2, tmp2, 1.0f, len);
        PipeBarrier<PIPE_V>();
        Sub(tmp, tmp, tmp2, len);
        PipeBarrier<PIPE_V>();
        auto hu = hist.template ReinterpretCast<uint32_t>();
        auto wu = weights.template ReinterpretCast<uint32_t>();
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t off = r * width;
            const bool inA = SortPairs32(a, b, tmp[off], hu[off], width);
            Extract(key[off], wu[off], inA ? a : b, width >> 5);
            PipeBarrier<PIPE_V>();
        }
        if (mirror) {
            Wait<HardEvent::V_S>();
            auto packed = key.template ReinterpretCast<uint64_t>();
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t j = c; j < width; j += 2U) {
                    if (payload.template ReinterpretCast<uint64_t>().GetValue((r*width+j)>>1)) exact = true;
                    packed.SetValue((r*width+j)>>1, 0ULL);
                }
            Wait<HardEvent::S_V>();
        }
        Cast(a, payload, RoundMode::CAST_NONE, len);
        Duplicate(tmp2, 1.0f, len);
        PipeBarrier<PIPE_V>();
        Mins(tmp, a, 1.0f, len);
        Adds(weights, a, 0.0f, len);
        PipeBarrier<PIPE_V>();
        Sub(tmp, tmp2, tmp, len);
        PipeBarrier<PIPE_V>();
        Mul(tmp2, tmp, key, len);
        auto nt = s[8192];
        auto sums = s[8256];
        WholeReduceSum(nt, tmp, 64, static_cast<int32_t>(blocks), 1, 1, 8);
        EnsureScanOffsets(blocks);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sums, tmp2, 64, static_cast<int32_t>(blocks), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        PrefixSum64Dual(a, b, tmp, tmp2, blocks);
        CarryBlocks(a, b, nt, sums, s[8320], s[8576], blocks, width >> 6);
        Mul(tmp, a, key, len);
        PipeBarrier<PIPE_V>();
        Sub(tmp, b, tmp, len);
        PipeBarrier<PIPE_V>();
        Maxs(tmp, tmp, 0.0f, len);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, weights, len);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(nt, tmp, 64, static_cast<int32_t>(blocks), 1, 1, 8);
        Wait<HardEvent::V_S>();
        Wait<HardEvent::MTE3_S>();
        for (uint32_t j = 0; j < blocks; ++j) {
            const float val = nt.GetValue(j);
            if (!Finite(val)) exact = true;
            else workerSum += val;
        }
    }
    __aicore__ inline bool RowFastMultiTile(uint64_t row, float& outRowSum, bool emit,
                                            uint32_t subId = 0, uint32_t subWorkers = 1) {
        const uint64_t base = row * p->classes;
        auto cnt = countsBuf.Get<int32_t>();
        if (hasSortWs && tile == 4096U && p->classes > 4096ULL && p->classes <= 16384ULL && pairStride >= 4096U) {
            auto lbuf0 = labelsBuf.Get<int32_t>();
            const uint32_t probeN = (p->labels < 512ULL) ? static_cast<uint32_t>(p->labels) : 512U;
            const uint32_t gateRaw = (subWorkers > 1U) ? (96U * subWorkers) : 128U;
            const uint32_t gate = (gateRaw < 512U) ? gateRaw : 512U;
            uint32_t probeValid = 0U;
            if (probeN >= gate) {
                Read(lbuf0, labels[row * p->labels], probeN);
                uint32_t pi = 0U;
                for (; pi + 3U < probeN; pi += 4U) {
                    const int32_t k0 = lbuf0.GetValue(pi);
                    const int32_t k1 = lbuf0.GetValue(pi + 1U);
                    const int32_t k2 = lbuf0.GetValue(pi + 2U);
                    const int32_t k3 = lbuf0.GetValue(pi + 3U);
                    if ((k0 | k1 | k2 | k3) < 0) break;
                    if (static_cast<uint64_t>(k0) < p->classes) ++probeValid;
                    if (static_cast<uint64_t>(k1) < p->classes) ++probeValid;
                    if (static_cast<uint64_t>(k2) < p->classes) ++probeValid;
                    if (static_cast<uint64_t>(k3) < p->classes) ++probeValid;
                    if (probeValid >= gate) break;
                }
                if (probeValid < gate) {
                    for (; pi < probeN; ++pi) {
                        const int32_t k = lbuf0.GetValue(pi);
                        if (k < 0) break;
                        if (static_cast<uint64_t>(k) < p->classes) {
                            ++probeValid;
                            if (probeValid >= gate) break;
                        }
                    }
                }
            }
            if (probeValid >= gate) {
                if (subWorkers > 1U && subId > 0U) {
                    outRowSum = 0.0f;
                    return true;
                }
                const uint32_t nTiles = static_cast<uint32_t>((p->classes + 4095ULL) / 4096ULL);
                auto vals = xBuf.Get<T>();
                LocalTensor<float> x32 = (sizeof(T) == 4) ? vals.template ReinterpretCast<float>() : x32Buf.Get<float>();
                auto swork = sumWorkBuf.Get<float>();
                auto sortA = pairBufA.Get<float>();
                auto sortB = pairBufB.Get<float>();
                auto x32Reuse = x32;
                uint32_t sz[4] = {0U, 0U, 0U, 0U};
                uint32_t szPad[4] = {0U, 0U, 0U, 0U};
                float selfLoss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t totalU = 0U;
                bool sortFailed = false;
                for (uint32_t t = 0U; t < nTiles; ++t) {
                    const uint32_t start = t * 4096U;
                    const uint32_t size = Size(start);
                    const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
                    sz[t] = size;
                    szPad[t] = sizePad64;
                    Wait<HardEvent::S_V>();
                    Duplicate(cnt, int32_t(0), size);
                    Wait<HardEvent::S_MTE2>();
                    const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
                    const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
                    DataCopyPad(vals, x[base + start], rdX, padX);
                    Wait<HardEvent::MTE2_V>();
                    if constexpr (sizeof(T) != 4) {
                        CastXToFp32(x32, vals, size);
                        PipeBarrier<PIPE_V>();
                    }
                    Wait<HardEvent::V_S>();
                    const uint32_t end = static_cast<uint32_t>(p->labels);
                    for (uint32_t pos = 0U; pos < end;) {
                        const uint32_t n = (end - pos < kLabelChunk) ? (end - pos) : kLabelChunk;
                        if (!(t == 0U && pos == 0U && n <= probeN)) {
                            Read(lbuf0, labels[row * p->labels + pos], n);
                        }
                        bool hitNeg = false;
                        uint32_t i = 0U;
                        for (; i + 4U <= n; i += 4U) {
                            const int32_t k0 = lbuf0.GetValue(i);
                            const int32_t k1 = lbuf0.GetValue(i + 1U);
                            const int32_t k2 = lbuf0.GetValue(i + 2U);
                            const int32_t k3 = lbuf0.GetValue(i + 3U);
                            if ((k0 | k1 | k2 | k3) < 0) break;
                            const uint32_t u0 = static_cast<uint32_t>(k0) - start;
                            if (u0 < size) { const int32_t p0 = cnt.GetValue(u0); cnt.SetValue(u0, p0 + 1); if (p0 == 0) ++totalU; }
                            const uint32_t u1 = static_cast<uint32_t>(k1) - start;
                            if (u1 < size) { const int32_t p1 = cnt.GetValue(u1); cnt.SetValue(u1, p1 + 1); if (p1 == 0) ++totalU; }
                            const uint32_t u2 = static_cast<uint32_t>(k2) - start;
                            if (u2 < size) { const int32_t p2 = cnt.GetValue(u2); cnt.SetValue(u2, p2 + 1); if (p2 == 0) ++totalU; }
                            const uint32_t u3 = static_cast<uint32_t>(k3) - start;
                            if (u3 < size) { const int32_t p3 = cnt.GetValue(u3); cnt.SetValue(u3, p3 + 1); if (p3 == 0) ++totalU; }
                        }
                        for (; i < n; ++i) {
                            const int32_t k = lbuf0.GetValue(i);
                            if (k < 0) { hitNeg = true; break; }
                            const uint32_t u = static_cast<uint32_t>(k) - start;
                            if (u < size) { const int32_t prev = cnt.GetValue(u); cnt.SetValue(u, prev + 1); if (prev == 0) ++totalU; }
                        }
                        if (hitNeg) break;
                        pos += n;
                    }
                    if (emit) {
                        Wait<HardEvent::S_MTE3>();
                        EmitCountsRange(row, start, cnt, size);
                        Wait<HardEvent::MTE3_S>();
                    }
                    if (sortFailed) continue;
                    auto keyBuf = sortB;
                    auto wfTmp = sortA;
                    Wait<HardEvent::S_V>();
                    Cast(wfTmp, cnt, RoundMode::CAST_NONE, size);
                    PipeBarrier<PIPE_V>();
                    Mins(keyBuf, wfTmp, 1.0f, size);
                    PipeBarrier<PIPE_V>();
                    Adds(wfTmp, x32, 1.0f, size);
                    PipeBarrier<PIPE_V>();
                    Sub(keyBuf, wfTmp, keyBuf, size);
                    PipeBarrier<PIPE_V>();
                    auto wU32 = cnt.template ReinterpretCast<uint32_t>();
                    if (size < sizePad64) {
                        Wait<HardEvent::V_S>();
                        for (uint32_t i = size; i < sizePad64; ++i) {
                            keyBuf.SetValue(i, -3.402823466e38f);
                            wU32.SetValue(i, 0U);
                        }
                        Wait<HardEvent::S_V>();
                    }
                    const bool inA = SortPairs32(sortA, sortB, keyBuf, wU32, sizePad64);
                    auto sortedF = inA ? sortA : sortB;
                    auto otherP = inA ? sortB : sortA;
                    Wait<HardEvent::V_MTE3>();
                    const DataCopyExtParams wrS{1, static_cast<uint32_t>(sizePad64 * 8U), 0, 0, 0};
                    DataCopyPad(wsSort[mySortSlot + uint64_t(t) * 8192ULL], sortedF, wrS);
                    Wait<HardEvent::MTE3_S>();
                    Wait<HardEvent::S_V>();
                    if (nTiles > 2U) {
                        if (!EvalSortedRowVec(sortedF, otherP, cnt, x32Reuse, swork, size, sizePad64, selfLoss[t])) {
                            sortFailed = true;
                        }
                    }
                }
                if (sortFailed) return false;
                if (totalU == 0U || totalU >= static_cast<uint32_t>(p->classes)) {
                    outRowSum = 0.0f;
                    return true;
                }
                const DataCopyPadExtParams<float> padS{false, 0, 0, 0};
                float total = 0.0f;
                for (uint32_t t = 0U; t < nTiles; ++t) total += selfLoss[t];
                for (uint32_t ta = 0U; ta < nTiles; ++ta) {
                    for (uint32_t tb = ta + 1U; tb < nTiles; ++tb) {
                        const uint32_t n0 = sz[ta];
                        const uint32_t n1 = sz[tb];
                        Wait<HardEvent::S_MTE2>();
                        const DataCopyExtParams rdS0{1, static_cast<uint32_t>(szPad[ta] * 8U), 0, 0, 0};
                        const DataCopyExtParams rdS1{1, static_cast<uint32_t>(szPad[tb] * 8U), 0, 0, 0};
                        DataCopyPad(sortA, wsSort[mySortSlot + uint64_t(ta) * 8192ULL], rdS0, padS);
                        DataCopyPad(sortB, wsSort[mySortSlot + uint64_t(tb) * 8192ULL], rdS1, padS);
                        Wait<HardEvent::MTE2_S>();
                        const uint32_t kTop = 4096U;
                        uint32_t lo = (kTop > n1) ? (kTop - n1) : 0U;
                        uint32_t hi = (kTop < n0) ? kTop : n0;
                        while (lo < hi) {
                            const uint32_t mid = (lo + hi) >> 1;
                            const uint32_t j = kTop - mid;
                            const float aMid = sortA.GetValue(mid * 2U);
                            const float bPrev = sortB.GetValue((j - 1U) * 2U);
                            if (aMid > bPrev) lo = mid + 1U;
                            else hi = mid;
                        }
                        const uint32_t p0 = lo;
                        const uint32_t p1 = kTop - p0;
                        float pivot = 3.402823466e38f;
                        if (p0 > 0U) { const float v = sortA.GetValue((p0 - 1U) * 2U); if (v < pivot) pivot = v; }
                        if (p1 > 0U) { const float v = sortB.GetValue((p1 - 1U) * 2U); if (v < pivot) pivot = v; }
                        if (!Finite(pivot)) return false;
                        float topSum = 0.0f, topNneg = 0.0f, topSumDiff = 0.0f;
                        float botSum = 0.0f, botWpos = 0.0f, botSumDiff = 0.0f;
                        const uint32_t b0 = n0 - p0;
                        const uint32_t b1 = n1 - p1;
                        const uint32_t kBot = b0 + b1;
                        for (uint32_t h = 0U; h < 2U; ++h) {
                            const uint32_t l0 = (h == 0U) ? p0 : b0;
                            const uint32_t l1 = (h == 0U) ? p1 : b1;
                            const uint32_t o0 = (h == 0U) ? 0U : p0;
                            const uint32_t o1 = (h == 0U) ? 0U : p1;
                            const uint32_t kCur = (h == 0U) ? kTop : kBot;
                            if (kCur == 0U) continue;
                            const uint32_t kPad64 = (kCur + 63U) / 64U * 64U;
                            LocalTensor<float> curSorted = sortA;
                            LocalTensor<float> curOther = sortB;
                            if (l0 == 0U || l1 == 0U) {
                                const uint32_t tOnly = (l0 > 0U) ? ta : tb;
                                const uint32_t offOnly = (l0 > 0U) ? o0 : o1;
                                LoadWsSortSub(sortA, tOnly, offOnly, kCur);
                                if (kCur < kPad64) {
                                    auto dstU = sortA.template ReinterpretCast<uint32_t>();
                                    for (uint32_t i = kCur; i < kPad64; ++i) {
                                        sortA.SetValue(i * 2U, -3.402823466e38f);
                                        dstU.SetValue(i * 2U + 1U, 0U);
                                    }
                                }
                                Wait<HardEvent::S_V>();
                            } else {
                                const bool aLarger = (l0 >= l1);
                                const uint32_t lgT = aLarger ? ta : tb;
                                const uint32_t smT = aLarger ? tb : ta;
                                const uint32_t lgOff = aLarger ? o0 : o1;
                                const uint32_t smOff = aLarger ? o1 : o0;
                                const uint32_t lgLen = aLarger ? l0 : l1;
                                const uint32_t smLen = aLarger ? l1 : l0;
                                auto smBuf = cnt.template ReinterpretCast<float>();
                                LoadWsSortSub(sortA, lgT, lgOff, lgLen);
                                LoadWsSortSub(smBuf, smT, smOff, smLen);
                                Wait<HardEvent::S_V>();
                                MrgSortSrcList<float> srcH(sortA, smBuf, sortA, sortA);
                                MrgSort4Info infoH;
                                infoH.elementLengths[0] = static_cast<uint16_t>(lgLen);
                                infoH.elementLengths[1] = static_cast<uint16_t>(smLen);
                                infoH.elementLengths[2] = 0;
                                infoH.elementLengths[3] = 0;
                                infoH.ifExhaustedSuspension = false;
                                infoH.validBit = 0x3;
                                infoH.repeatTimes = 1;
                                MrgSort<float>(sortB, srcH, infoH);
                                curSorted = sortB;
                                curOther = sortA;
                                if (kCur < kPad64) {
                                    Wait<HardEvent::V_S>();
                                    auto dstU = sortB.template ReinterpretCast<uint32_t>();
                                    for (uint32_t i = kCur; i < kPad64; ++i) {
                                        sortB.SetValue(i * 2U, -3.402823466e38f);
                                        dstU.SetValue(i * 2U + 1U, 0U);
                                    }
                                    Wait<HardEvent::S_V>();
                                } else {
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                            float hSum = 0.0f, hStat1 = 0.0f, hStat2 = 0.0f;
                            if (!EvalSortedRowVecExt(curSorted, curOther, cnt, x32Reuse, swork, kCur, kPad64, pivot, h == 0U,
                                                     hSum, hStat1, hStat2)) return false;
                            if (h == 0U) { topSum = hSum; topNneg = hStat1; topSumDiff = hStat2; }
                            else { botSum = hSum; botWpos = hStat1; botSumDiff = hStat2; }
                        }
                        const float pairSum = topSum + botSum + botWpos * topSumDiff + topNneg * botSumDiff;
                        if (!Finite(pairSum)) return false;
                        const float cross = pairSum - selfLoss[ta] - selfLoss[tb];
                        if (cross > 0.0f) total += cross;
                    }
                }
                if (!Finite(total)) return false;
                outRowSum = total;
                return true;
            }
        }
        auto vals = xBuf.Get<T>();
        auto lbuf = labelsBuf.Get<int32_t>();
        auto shifted = GetOthers();
        auto mask = GetMask();
        auto work = GetWork();
        auto acc = GetAcc();
        auto swork = sumWorkBuf.Get<float>();
        auto iswork = sumWorkBuf.Get<int32_t>();
        uint32_t end = static_cast<uint32_t>(p->labels);
        bool nonFinite = false;
        const bool doEmitTile = emit && (subId == 0);
        const bool canReadBack = emit && (subId == 0) && !boundaryStage;
        float rowTotal = 0.0f;
        bool labelsResident = false;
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
                        if (!labelsResident) Read(lbuf, labels[row * p->labels + pos], n);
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
                    labelsResident = (!boundaryStage || !doEmitTile) && (end < kLabelChunk || p->labels <= kLabelChunk);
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
                    Histogram(row, start, size, tmpEnd, labelsResident);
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
                bool useTilePrune = false;
                float tileMaxShifted = 0.0f;
                if (myUnique >= 4U && size >= 64U) {
                    tileMaxShifted = NonTargetMax(shifted, cnt, mask, work, swork, size);
                    useTilePrune = Finite(tileMaxShifted);
                    Wait<HardEvent::S_V>();
                }
                bool tileActive = false;
                for (uint32_t i = 0; i < myUnique; ++i) {
                    const float score = swork.GetValue(256U + i);
                    if (useTilePrune && score >= tileMaxShifted) {++m.prune; continue;}
                    tileActive = true;
                    const int32_t w = iswork.GetValue(768U + i);
                    Adds(work, shifted, -score, size);
                    PipeBarrier<PIPE_V>();
                    Maxs(work, work, 0.0f, size);
                    PipeBarrier<PIPE_V>();
                    if (w != 1) {
                        Axpy(acc, work, static_cast<float>(w), static_cast<int32_t>(size));
                    } else {
                        Add(acc, acc, work, size);
                    }
                    PipeBarrier<PIPE_V>();
                }
                if (!tileActive) {
                    const float xCheck = VecSum1D(x32, swork, size);
                    if (!Finite(xCheck)) return false;
                    continue;
                }
                Cast(mask, cnt, RoundMode::CAST_NONE, size);
                Duplicate(work, 1.0f, size);
                PipeBarrier<PIPE_V>();
                Mins(mask, mask, 1.0f, size);
                PipeBarrier<PIPE_V>();
                Sub(mask, work, mask, size);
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
    __aicore__ inline void EnsureScanOffsets(uint32_t needB) {
        const uint32_t maxChunkB = scanOffStride >> 6;
        const uint32_t effB = (needB < maxChunkB) ? needB : maxChunkB;
        const uint8_t targetLevel = (effB > 8U) ? 3U : ((effB > 1U) ? 2U : 1U);
        if (scanOffLevel >= targetLevel) return;
        const uint32_t s1 = scanOffStride;
        const uint32_t s2 = scanOffStride << 1;
        if (scanOffLevel == 0U) {
            auto off64 = scanOffBuf.Get<uint64_t>();
            const uint32_t h2 = s2 >> 1;
            for (uint32_t i = 0; i < 64U; i += 2U) {
                const uint32_t a4 = (i > 3U) ? ((i - 4U) << 2) : 0U;
                const uint32_t b4 = (i > 2U) ? ((i - 3U) << 2) : 0U;
                off64.SetValue(h2 + (i >> 1), static_cast<uint64_t>(a4) | (static_cast<uint64_t>(b4) << 32));
            }
            Wait<HardEvent::S_V>();
            auto table = scanOffBuf.Get<int32_t>();
            Adds(table, table[s2], int32_t(12), 64U);
            Adds(table[s1], table[s2], int32_t(8), 64U);
            Wait<HardEvent::V_S>();
            off64.SetValue(0, 0ULL);
            off64.SetValue(1, 4ULL | (8ULL << 32));
            off64.SetValue(s1 >> 1, 0ULL);
            off64.SetValue((s1 >> 1) + 1U, 4ULL << 32);
            Wait<HardEvent::S_V>();
            scanOffLevel = 1U;
        }
        auto offI32 = scanOffBuf.Get<int32_t>();
        auto o1 = offI32;
        auto o2 = offI32[s1];
        auto o4 = offI32[s2];
        if (targetLevel >= 2U && scanOffLevel < 2U) {
            Adds(o1[64U], o1, int32_t(256), 64U);
            Adds(o2[64U], o2, int32_t(256), 64U);
            Adds(o4[64U], o4, int32_t(256), 64U);
            PipeBarrier<PIPE_V>();
            Adds(o1[128U], o1, int32_t(512), 128U);
            Adds(o2[128U], o2, int32_t(512), 128U);
            Adds(o4[128U], o4, int32_t(512), 128U);
            PipeBarrier<PIPE_V>();
            Adds(o1[256U], o1, int32_t(1024), 256U);
            Adds(o2[256U], o2, int32_t(1024), 256U);
            Adds(o4[256U], o4, int32_t(1024), 256U);
            PipeBarrier<PIPE_V>();
            scanOffLevel = 2U;
        }
        if (targetLevel >= 3U && scanOffLevel < 3U) {
            Adds(o1[512U], o1, int32_t(2048), 512U);
            Adds(o2[512U], o2, int32_t(2048), 512U);
            Adds(o4[512U], o4, int32_t(2048), 512U);
            PipeBarrier<PIPE_V>();
            scanOffLevel = 3U;
        }
    }
    __aicore__ inline void PrefixSum64Dual(LocalTensor<float> dst0, LocalTensor<float> dst1,
                                           LocalTensor<float> src0, LocalTensor<float> src1, uint32_t B,
                                           uint32_t validInner = 64U) {
        auto offAll = scanOffBuf.Get<uint32_t>();
        auto off1 = offAll;
        auto off2 = offAll[scanOffStride];
        auto off4 = offAll[scanOffStride << 1];
        const uint32_t chunkB = scanOffStride >> 6;
        uint64_t m1[2] = {0xFFFFFFFFFFFFFFFEULL, 0ULL};
        uint64_t m2[2] = {0xFFFFFFFFFFFFFFFCULL, 0ULL};
        uint64_t m4[2] = {0xFFFFFFFFFFFFFFF0ULL, 0ULL};
        const BinaryRepeatParams rp{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams up{1, 1, 8, 8};
        const uint8_t repB = static_cast<uint8_t>(B);
        for (uint32_t b0 = 0; b0 < B; b0 += chunkB) {
            const uint32_t cN = ((B - b0 < chunkB) ? (B - b0) : chunkB) * 64U;
            Gather(dst0[b0 * 64U], src0[b0 * 64U], off1, 0U, cN);
            Gather(dst1[b0 * 64U], src1[b0 * 64U], off1, 0U, cN);
        }
        PipeBarrier<PIPE_V>();
        Add(src0, src0, dst0, m1, repB, rp);
        Add(src1, src1, dst1, m1, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 2U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }
        for (uint32_t b0 = 0; b0 < B; b0 += chunkB) {
            const uint32_t cN = ((B - b0 < chunkB) ? (B - b0) : chunkB) * 64U;
            Gather(dst0[b0 * 64U], src0[b0 * 64U], off2, 0U, cN);
            Gather(dst1[b0 * 64U], src1[b0 * 64U], off2, 0U, cN);
        }
        PipeBarrier<PIPE_V>();
        Add(src0, src0, dst0, m2, repB, rp);
        Add(src1, src1, dst1, m2, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 4U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }
        for (uint32_t b0 = 0; b0 < B; b0 += chunkB) {
            const uint32_t cN = ((B - b0 < chunkB) ? (B - b0) : chunkB) * 64U;
            Gather(dst0[b0 * 64U], src0[b0 * 64U], off4, 0U, cN);
            Gather(dst1[b0 * 64U], src1[b0 * 64U], off4, 0U, cN);
        }
        PipeBarrier<PIPE_V>();
        Add(src0, src0, dst0, m4, repB, rp);
        Add(src1, src1, dst1, m4, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 8U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }
        Adds(dst0, src0, 0.0f, 8ULL, repB, up);
        Add(dst0[8U], src0[8U], src0, 56ULL, repB, rp);
        Adds(dst1, src1, 0.0f, 8ULL, repB, up);
        Add(dst1[8U], src1[8U], src1, 56ULL, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 16U) return;
        Adds(src0, dst0, 0.0f, 16ULL, repB, up);
        Add(src0[16U], dst0[16U], dst0, 48ULL, repB, rp);
        Adds(src1, dst1, 0.0f, 16ULL, repB, up);
        Add(src1[16U], dst1[16U], dst1, 48ULL, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 32U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }
        Adds(dst0, src0, 0.0f, 32ULL, repB, up);
        Add(dst0[32U], src0[32U], src0, 32ULL, repB, rp);
        Adds(dst1, src1, 0.0f, 32ULL, repB, up);
        Add(dst1[32U], src1[32U], src1, 32ULL, repB, rp);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline bool EvalSortedRowVecCore(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                                LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                                LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                                bool useExt, float pivot, bool isTop,
                                                float& outRowSum, float& outStat0, float& outStat1) {
        auto keyVec = otherPair;
        auto wf = otherPair[pairStride];
        auto wU32 = cntBuf.template ReinterpretCast<uint32_t>();
        Extract(keyVec, wU32, sortedF, sizePad64 >> 5);
        if (size < sizePad64) {
            Wait<HardEvent::V_S>();
            auto wU64 = cntBuf.template ReinterpretCast<uint64_t>();
            auto keyVec64 = keyVec.template ReinterpretCast<uint64_t>();
            uint32_t i = size;
            if ((i & 1U) != 0U) {
                if (wU32.GetValue(i) != 0U) return false;
                keyVec.SetValue(i, 0.0f);
                ++i;
            }
            for (; i + 2U <= sizePad64; i += 2U) {
                if (wU64.GetValue(i >> 1) != 0ULL) return false;
                keyVec64.SetValue(i >> 1, 0ULL);
            }
            Wait<HardEvent::S_V>();
        } else {
            PipeBarrier<PIPE_V>();
        }
        auto s0 = sortedF;
        auto s1 = sortedF[pairStride];
        Cast(wf, cntBuf, RoundMode::CAST_NONE, sizePad64);
        Duplicate(s1, 1.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Mins(s0, wf, 1.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Sub(s0, s1, s0, sizePad64);
        PipeBarrier<PIPE_V>();
        if (useExt) {
            if (size < sizePad64) {
                Wait<HardEvent::V_S>();
                for (uint32_t i = size; i < sizePad64; ++i) s0.SetValue(i, 0.0f);
                Wait<HardEvent::S_V>();
            }
            if (isTop) {
                outStat0 = VecSum1D(s0, swork, size);
                Adds(s1, keyVec, -pivot, size);
                PipeBarrier<PIPE_V>();
                Mul(s1, s1, s0, size);
                PipeBarrier<PIPE_V>();
                outStat1 = VecSum1D(s1, swork, size);
            } else {
                outStat0 = VecSum1D(wf, swork, size);
                Adds(s1, keyVec, -pivot, size);
                PipeBarrier<PIPE_V>();
                Muls(s1, s1, -1.0f, size);
                PipeBarrier<PIPE_V>();
                Mul(s1, s1, wf, size);
                PipeBarrier<PIPE_V>();
                outStat1 = VecSum1D(s1, swork, size);
            }
            if (!Finite(outStat0) || !Finite(outStat1)) return false;
        }
        const uint32_t B = sizePad64 >> 6;
        auto prefNT = cntBuf.template ReinterpretCast<float>();
        auto prefSumA = x32Reuse;
        Mul(s1, keyVec, s0, sizePad64);
        if (B > 1U) {
            WholeReduceSum(swork, s0, 64, static_cast<int32_t>(B), 1, 1, 8);
        }
        EnsureScanOffsets(B);
        PipeBarrier<PIPE_V>();
        if (B > 1U) {
            WholeReduceSum(swork[64U], s1, 64, static_cast<int32_t>(B), 1, 1, 8);
        }
        PrefixSum64Dual(prefNT, prefSumA, s0, s1, B);
        if (B > 1U && B <= 8U) {
            CarryBlocks(prefNT, prefSumA, swork, swork[64U], swork[128U], swork[640U], B, B);
        } else if (B > 1U) {
            auto blkNT = swork;
            auto blkSumA = swork[64U];
            auto brcTmp0 = swork[128U];
            auto brcTmp1 = swork[640U];
            auto blkTmp0 = swork[1216U];
            auto blkTmp1 = swork[1280U];
            auto exNT = swork[1344U];
            auto exSumA = swork[1408U];
            Adds(blkTmp0, blkNT, 0.0f, 64U);
            Adds(blkTmp1, blkSumA, 0.0f, 64U);
            PipeBarrier<PIPE_V>();
            PrefixSum64Dual(exNT, exSumA, blkTmp0, blkTmp1, 1U, B);
            Sub(exNT, exNT, blkNT, B);
            Sub(exSumA, exSumA, blkSumA, B);
            PipeBarrier<PIPE_V>();
            const uint32_t bPad = (B + 7U) & ~7U;
            const uint8_t bRep = static_cast<uint8_t>(bPad >> 3);
            BinaryRepeatParams addP{1, 1, 0, 8, 8, 1};
            Brcb(brcTmp0, exNT, bRep, BrcbRepeatParams{1, 8});
            Brcb(brcTmp1, exSumA, bRep, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            Add(prefNT, prefNT, brcTmp0, 64, static_cast<uint8_t>(B), addP);
            Add(prefSumA, prefSumA, brcTmp1, 64, static_cast<uint8_t>(B), addP);
            PipeBarrier<PIPE_V>();
        }
        Mul(s0, prefNT, keyVec, sizePad64);
        PipeBarrier<PIPE_V>();
        Sub(s0, prefSumA, s0, sizePad64);
        PipeBarrier<PIPE_V>();
        Maxs(s0, s0, 0.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Mul(s0, s0, wf, sizePad64);
        PipeBarrier<PIPE_V>();
        const float total = VecSum1D(s0, swork, useExt ? size : sizePad64);
        if (!Finite(total)) return false;
        outRowSum = total;
        return true;
    }
    __aicore__ inline bool EvalSortedRowVec(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                            LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                            LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                            float& outRowSum) {
        float d0 = 0.0f, d1 = 0.0f;
        return EvalSortedRowVecCore(sortedF, otherPair, cntBuf, x32Reuse, swork, size, sizePad64,
                                    false, 0.0f, false, outRowSum, d0, d1);
    }
    __aicore__ inline bool EvalSortedRowVecExt(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                               LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                               LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                               float pivot, bool isTop,
                                               float& outHalfSum, float& outStat0, float& outStat1) {
        return EvalSortedRowVecCore(sortedF, otherPair, cntBuf, x32Reuse, swork, size, sizePad64,
                                    true, pivot, isTop, outHalfSum, outStat0, outStat1);
    }
    __aicore__ inline bool RowFast(uint64_t row, float& outRowSum, bool emit,
                                   uint32_t subId = 0, uint32_t subWorkers = 1) {
        const uint64_t base = row * p->classes;
        const uint32_t size = static_cast<uint32_t>(p->classes);
        if constexpr (kPath != 2U) {
            if (size > tile) {
                return RowFastMultiTile(row, outRowSum, emit, subId, subWorkers);
            }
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
        const uint32_t probeLen = rowFastProbe;
        const uint32_t firstLabels = static_cast<uint32_t>(p->labels) < probeLen
                                         ? static_cast<uint32_t>(p->labels)
                                         : probeLen;
        if (!cntZeroed) {
            DrainRowFastMte3();
            Wait<HardEvent::S_V>();
            Duplicate(cnt, int32_t(0), size);
        }
        if (firstLabels > 0) {
            const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
            const DataCopyExtParams rdL{1, static_cast<uint32_t>(firstLabels * 4), 0, 0, 0};
            Wait<HardEvent::S_MTE2>();
            DataCopyPad(lbuf, labels[row * p->labels], rdL, padL);
            Wait<HardEvent::MTE2_S>();
        }
        if (!cntZeroed) {
            Wait<HardEvent::V_S>();
            cntZeroed = true;
        }
        if (firstLabels == 0 || lbuf.GetValue(0) < 0) {
            rowFastProbe = 32U;
            if (emit && (subId == 0)) {
                if (!rowFastMte3Pending) Wait<HardEvent::S_MTE3>();
                EmitCountsRange(row, 0, cnt, size);
                rowFastMte3Pending = true;
            }
            outRowSum = 0.0f;
            return true;
        }
        DrainRowFastMte3();
        cntZeroed = false;
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[base], rdX, padX);
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) {
            x32 = vals.template ReinterpretCast<float>();
        } else {
            x32 = x32Buf.Get<float>();
        }
        uint16_t uniqStack[64];
        uint32_t numUnique = 0;
        uint32_t totalUnique = 0;
        bool listComplete = true;
        const uint32_t minTrack = (16U * subWorkers + 4U > 64U) ? (16U * subWorkers + 4U) : 64U;
        const uint32_t trackCap = (size >= 64U) ? minTrack : 512U;
        const uint32_t effCap = (trackCap < 512U) ? trackCap : 512U;
        uint32_t end = static_cast<uint32_t>(p->labels);
        if (size >= 128U && size <= 512U && !(size & 1U) && end <= kLabelChunk && !(end & 1U) && firstLabels >= 32U && lbuf.GetValue(7U) >= 0) {
            if (firstLabels < end && lbuf.GetValue(firstLabels - 1U) >= 0) Read(lbuf, labels[row * p->labels], end);
            else if (firstLabels < end) end = firstLabels;
            totalUnique = PackedHist(lbuf, cnt, end, size, uniqStack, cnt, false);
            numUnique = totalUnique > 64U ? 64U : totalUnique;
            listComplete = totalUnique <= 64U;
        } else for (uint32_t pos = 0; pos < end;) {
            const uint32_t n = (pos == 0) ? firstLabels : ((end - pos < kLabelChunk) ? (end - pos) : kLabelChunk);
            if (pos > 0) Read(lbuf, labels[row * p->labels + pos], n);
            bool hitNeg = false;
            uint32_t i = 0;
            auto lbuf64 = lbuf.template ReinterpretCast<uint64_t>();
            if (listComplete) {
                for (; i + 4U <= n; i += 4U) {
                    const uint64_t p01 = lbuf64.GetValue(i >> 1);
                    const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                    const int32_t k0 = static_cast<int32_t>(p01);
                    const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                    const int32_t k2 = static_cast<int32_t>(p23);
                    const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                    if ((k0 | k1 | k2 | k3) < 0) break;
                    const uint32_t u0 = static_cast<uint32_t>(k0);
                    if (u0 < size) {
                        const int32_t p0 = cnt.GetValue(u0);
                        cnt.SetValue(u0, p0 + 1);
                        if (p0 == 0) {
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
                            ++totalUnique;
                            if (numUnique < 64U) uniqStack[numUnique++] = static_cast<uint16_t>(u3);
                            else if (numUnique < effCap) iswork.SetValue(256U + numUnique++, static_cast<int32_t>(u3));
                            else listComplete = false;
                        }
                    }
                    if (!listComplete) { i += 4U; break; }
                }
            }
            if (!listComplete) {
                for (; i + 4U <= n; i += 4U) {
                    const uint64_t p01 = lbuf64.GetValue(i >> 1);
                    const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                    const int32_t k0 = static_cast<int32_t>(p01);
                    const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                    const int32_t k2 = static_cast<int32_t>(p23);
                    const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                    if ((k0 | k1 | k2 | k3) < 0) break;
                    const uint32_t u0 = static_cast<uint32_t>(k0);
                    if (u0 < size) {
                        const int32_t p0 = cnt.GetValue(u0);
                        cnt.SetValue(u0, p0 + 1);
                        if (p0 == 0) ++totalUnique;
                    }
                    const uint32_t u1 = static_cast<uint32_t>(k1);
                    if (u1 < size) {
                        const int32_t p1 = cnt.GetValue(u1);
                        cnt.SetValue(u1, p1 + 1);
                        if (p1 == 0) ++totalUnique;
                    }
                    const uint32_t u2 = static_cast<uint32_t>(k2);
                    if (u2 < size) {
                        const int32_t p2 = cnt.GetValue(u2);
                        cnt.SetValue(u2, p2 + 1);
                        if (p2 == 0) ++totalUnique;
                    }
                    const uint32_t u3 = static_cast<uint32_t>(k3);
                    if (u3 < size) {
                        const int32_t p3 = cnt.GetValue(u3);
                        cnt.SetValue(u3, p3 + 1);
                        if (p3 == 0) ++totalUnique;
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
        rowFastProbe = (end <= 128U) ? 128U : ((end <= 256U) ? 256U : kLabelChunk);
        const uint32_t nonTargets = size - totalUnique;
        const uint32_t minUT = (totalUnique < nonTargets) ? totalUnique : nonTargets;
        const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
        const uint32_t sortThresh = (subWorkers == 1U && size >= 1024U) ? 10U : ((size == 512U ? 32U : 16U) * subWorkers);
        const bool useSortPath = (totalUnique > 0U && nonTargets > 0U &&
                                  size >= 64U && sizePad64 <= 4096U && sizePad64 <= pairStride &&
                                  minUT > sortThresh);
        if (useSortPath && subId == 0 && size < sizePad64) {
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            uint32_t i = size;
            if ((i & 1U) != 0U) { cnt.SetValue(i, 0); ++i; }
            for (; i + 2U <= sizePad64; i += 2U) cnt64.SetValue(i >> 1, 0ULL);
        }
        const bool doEmit = emit && (subId == 0);
        if (doEmit) {
            Wait<HardEvent::S_MTE3>();
            EmitCountsRange(row, 0, cnt, size);
        }
        if (totalUnique == 0 || totalUnique == size) {
            if (totalUnique == 0) cntZeroed = true;
            Wait<HardEvent::MTE2_S>();
            outRowSum = 0.0f;
            if (doEmit) Wait<HardEvent::MTE3_S>();
            return true;
        }
        if (useSortPath && subWorkers > 1U && subId > 0U) {
            Wait<HardEvent::MTE2_S>();
            outRowSum = 0.0f;
            return true;
        }
        const bool sortScalarKey = (useSortPath && listComplete && numUnique <= 64U && (numUnique * 48U <= size));
        if constexpr (sizeof(T) == 4) {
            Wait<HardEvent::MTE2_V>();
            if (!useSortPath || sortScalarKey) Wait<HardEvent::MTE2_S>();
        } else {
            Wait<HardEvent::MTE2_V>();
            CastXToFp32(x32, vals, size);
            PipeBarrier<PIPE_V>();
            if (!useSortPath) Wait<HardEvent::V_S>();
        }
        if (useSortPath) {
            auto sortA = pairBufA.Get<float>();
            auto sortB = pairBufB.Get<float>();
            Wait<HardEvent::S_V>();
            const uint32_t full64 = size >> 6;
            const uint32_t tail64 = size & 63U;
            const uint32_t nPart = full64 + (tail64 > 0U ? 1U : 0U);
            if (sortScalarKey) {
                Adds(sortB, x32, 1.0f, size);
                const float xFinSum = VecSum1D(x32, swork, size);
                if (!Finite(xFinSum)) {
                    if (doEmit) Wait<HardEvent::MTE3_S>();
                    return false;
                }
                for (uint32_t i = 0; i < numUnique; ++i) {
                    const uint32_t u = static_cast<uint32_t>(uniqStack[i]);
                    sortB.SetValue(u, x32.GetValue(u));
                }
                for (uint32_t i = size; i < sizePad64; ++i) {
                    sortB.SetValue(i, -3.4028234e38f);
                }
                Wait<HardEvent::S_V>();
            } else {
                Cast(mask, cnt, RoundMode::CAST_NONE, size);
                Adds(sortB, x32, 1.0f, size);
                if (full64 > 0U) WholeReduceSum(swork[1536U], x32, 64, static_cast<int32_t>(full64), 1, 1, 8);
                if (tail64 > 0U) WholeReduceSum(swork[1536U + full64], x32[full64 * 64U], static_cast<int32_t>(tail64), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Mins(mask, mask, 1.0f, size);
                if (nPart > 1U) WholeReduceSum(swork[1536U], swork[1536U], static_cast<int32_t>(nPart), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Sub(sortB, sortB, mask, size);
                if (size < sizePad64) {
                    Wait<HardEvent::V_S>();
                    if (!Finite(swork.GetValue(1536U))) {
                        if (doEmit) Wait<HardEvent::MTE3_S>();
                        return false;
                    }
                    auto sortB64 = sortB.template ReinterpretCast<uint64_t>();
                    FloatWord nf; nf.f = -3.4028234e38f;
                    const uint64_t nfPair = static_cast<uint64_t>(nf.u) | (static_cast<uint64_t>(nf.u) << 32);
                    uint32_t i = size;
                    if ((i & 1U) != 0U) { sortB.SetValue(i, -3.4028234e38f); ++i; }
                    for (; i + 2U <= sizePad64; i += 2U) sortB64.SetValue(i >> 1, nfPair);
                    Wait<HardEvent::S_V>();
                } else {
                    PipeBarrier<PIPE_V>();
                }
            }
            auto cntU32 = cnt.template ReinterpretCast<uint32_t>();
            const bool inA = SortPairs32(sortA, sortB, sortB, cntU32, sizePad64);
            if (doEmit) {
                Wait<HardEvent::MTE3_S>(); Wait<HardEvent::S_V>();
            }
            const bool okEval = EvalSortedRowVec(inA ? sortA : sortB, inA ? sortB : sortA,
                                                 cnt, x32, swork, size, sizePad64, outRowSum);
            if (!sortScalarKey && size == sizePad64 && !Finite(swork.GetValue(1536U))) return false;
            return okEval;
        }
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
            uint32_t activeNtCount = myNtCount;
            if (myNtCount >= 4U && size >= 64U && resumeJ == size) {
                const float negMinX = VecMax1D(shifted, swork, size);
                if (Finite(negMinX)) {
                    const float minX = -negMinX;
                    uint32_t wIdx = 0U;
                    for (uint32_t i = 0; i < myNtCount; ++i) {
                        const float sh = (i < 64U) ? ntShiftedStack[i] : swork.GetValue(768U + i);
                        if (sh > minX) {
                            if (wIdx < 64U) ntShiftedStack[wIdx] = sh;
                            else swork.SetValue(768U + wIdx, sh);
                            ++wIdx;
                        }
                    }
                    activeNtCount = wIdx;
                    if (activeNtCount == 0U) {
                        Wait<HardEvent::S_V>();
                        const float xCheck = VecSum1D(x32, swork, size);
                        if (doEmit) Wait<HardEvent::MTE3_S>();
                        if (!Finite(xCheck)) return false;
                        outRowSum = 0.0f;
                        return true;
                    }
                }
                Wait<HardEvent::S_V>();
            }
            for (uint32_t i = 0; i < activeNtCount; ++i) {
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
            uint32_t activeCount = myCount;
            if (myCount >= 4U && size >= 64U) {
                const float maxShifted = NonTargetMax(shifted, cnt, mask, work, swork, size);
                if (Finite(maxShifted)) {
                    uint32_t wIdx = 0U;
                    for (uint32_t k = 0; k < myCount; ++k) {
                        const float sc = (k < 64U) ? cachedScores[k] : swork.GetValue(768U + k);
                        if (sc < maxShifted) {
                            const int32_t wv = (k < 64U) ? cachedWeights[k] : iswork.GetValue(1280U + k);
                            if (wIdx < 64U) {
                                cachedScores[wIdx] = sc;
                                cachedWeights[wIdx] = wv;
                            } else {
                                swork.SetValue(768U + wIdx, sc);
                                iswork.SetValue(1280U + wIdx, wv);
                            }
                            ++wIdx;
                        }
                    }
                    m.prune += activeCount-wIdx; activeCount = wIdx;
                    if (activeCount == 0U) { ++m.zero;
                        Wait<HardEvent::S_V>();
                        const float xCheck = VecSum1D(x32, swork, size);
                        if (doEmit) Wait<HardEvent::MTE3_S>();
                        if (!Finite(xCheck)) return false;
                        outRowSum = 0.0f;
                        return true;
                    }
                }
                Wait<HardEvent::S_V>();
            }
            auto work1 = mask;
            const bool useDualAcc = (activeCount >= 6U && size <= kLabelChunk);
            auto acc1 = lbuf.template ReinterpretCast<float>();
            if (useDualAcc) {
                Duplicate(acc1, 0.0f, size);
                PipeBarrier<PIPE_V>();
            }
            uint32_t i = 0;
            for (; i + 1U < activeCount; i += 2U) {
                const float score0 = (i < 64U) ? cachedScores[i] : swork.GetValue(768U + i);
                const int32_t w0 = (i < 64U) ? cachedWeights[i] : iswork.GetValue(1280U + i);
                const float score1 = (i + 1U < 64U) ? cachedScores[i + 1U] : swork.GetValue(768U + i + 1U);
                const int32_t w1 = (i + 1U < 64U) ? cachedWeights[i + 1U] : iswork.GetValue(1280U + i + 1U);
                Adds(work, shifted, -score0, size);
                Adds(work1, shifted, -score1, size);
                PipeBarrier<PIPE_V>();
                Maxs(work, work, 0.0f, size);
                Maxs(work1, work1, 0.0f, size);
                PipeBarrier<PIPE_V>();
                if (useDualAcc) {
                    if (w0 != 1) Axpy(acc, work, static_cast<float>(w0), static_cast<int32_t>(size));
                    else Add(acc, acc, work, size);
                    if (w1 != 1) Axpy(acc1, work1, static_cast<float>(w1), static_cast<int32_t>(size));
                    else Add(acc1, acc1, work1, size);
                    PipeBarrier<PIPE_V>();
                } else {
                    if (w0 != 1 || w1 != 1) {
                        if (w0 != 1) Muls(work, work, static_cast<float>(w0), size);
                        if (w1 != 1) Muls(work1, work1, static_cast<float>(w1), size);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(work, work, work1, size);
                    PipeBarrier<PIPE_V>();
                    Add(acc, acc, work, size);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (useDualAcc) {
                Add(acc, acc, acc1, size);
                PipeBarrier<PIPE_V>();
            }
            if (i < activeCount) {
                const float score = (i < 64U) ? cachedScores[i] : swork.GetValue(768U + i);
                const int32_t w = (i < 64U) ? cachedWeights[i] : iswork.GetValue(1280U + i);
                Adds(work, shifted, -score, size);
                PipeBarrier<PIPE_V>();
                Maxs(work, work, 0.0f, size);
                PipeBarrier<PIPE_V>();
                if (w != 1) {
                    Axpy(acc, work, static_cast<float>(w), static_cast<int32_t>(size));
                } else {
                    Add(acc, acc, work, size);
                }
                PipeBarrier<PIPE_V>();
            }
        } else {
            bool useRangePrune = false;
            float maxShifted = 0.0f;
            if (size >= 64U) {
                maxShifted = NonTargetMax(shifted, cnt, mask, work, swork, size);
                useRangePrune = Finite(maxShifted);
                Wait<HardEvent::S_V>();
            }
            bool anyUsed = false;
            uint32_t targetIdx = 0;
            for (uint32_t l = 0; l < size; ++l) {
                const int32_t w = cnt.GetValue(l);
                if (!w) continue;
                if (subWorkers == 1 || (targetIdx % subWorkers == subId)) {
                    const float score = x32.GetValue(l);
                    if (!Finite(score)) { anyNonFinite = true; break; }
                    if (!useRangePrune || score < maxShifted) {
                        anyUsed = true;
                        Adds(work, shifted, -score, size);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, size);
                        PipeBarrier<PIPE_V>();
                        if (w != 1) {
                            Axpy(acc, work, static_cast<float>(w), static_cast<int32_t>(size));
                        } else {
                            Add(acc, acc, work, size);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
                ++targetIdx;
            }
            if (!anyNonFinite && !anyUsed) {
                const float xCheck = VecSum1D(x32, swork, size);
                if (doEmit) Wait<HardEvent::MTE3_S>();
                if (!Finite(xCheck)) return false;
                outRowSum = 0.0f;
                return true;
            }
        }
        if (doEmit) Wait<HardEvent::MTE3_S>();
        if (anyNonFinite) return false;
        if (listComplete && numUnique <= 64U) {
            Wait<HardEvent::V_S>();
            for (uint32_t i = 0; i < numUnique; ++i) {
                acc.SetValue(static_cast<uint32_t>(uniqStack[i]), 0.0f);
            }
            Wait<HardEvent::S_V>();
        } else {
            Cast(mask, cnt, RoundMode::CAST_NONE, size);
            Duplicate(work, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Mins(mask, mask, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Sub(mask, work, mask, size);
            PipeBarrier<PIPE_V>();
            Mul(acc, acc, mask, size);
            PipeBarrier<PIPE_V>();
        }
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
    __aicore__ inline bool Near16Tie(float) const {
        return false;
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
        auto words64 = buf.template ReinterpretCast<uint64_t>();
        words64.SetValue(1, 0ULL);
        words64.SetValue(2, 0ULL);
        words64.SetValue(3, 0ULL);
        FloatWord fw; fw.f = sumVal;
        buf.template ReinterpretCast<uint64_t>().SetValue(
            0, static_cast<uint64_t>(fw.u) | (static_cast<uint64_t>(needExact ? 1U : 0U) << 32));
        Write(wsSlots[uint64_t(slotId) * slotWords], buf, kFastPayloadWords);
    }
    static constexpr uint32_t kFastPayloadWords = 8U;
    __aicore__ inline void ReadFastSlots(LocalTensor<uint32_t> dst, uint32_t firstSlot, uint32_t count) {
        constexpr uint32_t blockBytes = kFastPayloadWords * sizeof(uint32_t);
        const uint32_t gapBytes = (slotWords - kFastPayloadWords) * sizeof(uint32_t);
        const DataCopyExtParams copy{static_cast<uint16_t>(count), blockBytes, gapBytes, 0, 0};
        const DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(dst, wsSlots[uint64_t(firstSlot) * slotWords], copy, pad);
        Wait<HardEvent::MTE2_S>();
    }
    __aicore__ inline void SumFastSlots(LocalTensor<uint32_t> src, uint32_t count,
                                       float& sum, bool& needExact) {
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t hdr = src.template ReinterpretCast<uint64_t>().GetValue((i * kFastPayloadWords) >> 1);
            FloatWord value;
            value.u = static_cast<uint32_t>(hdr);
            sum += value.f;
            needExact |= static_cast<uint32_t>(hdr >> 32) != 0U;
        }
    }
    __aicore__ inline void GatherFastSlots(uint32_t firstSlot, uint32_t count, float& sum, bool& needExact) {
        const uint32_t pairWords = pairStride * 2U;
        const bool usePairBuf = (pairWords > 1792U);
        auto buf = usePairBuf ? pairBufA.Get<uint32_t>() : sumWorkBuf.Get<uint32_t>();
        const uint32_t slotsPerRead = (usePairBuf ? pairWords : 1792U) / kFastPayloadWords;
        sum = 0.0f;
        needExact = false;
        for (uint32_t off = 0; off < count; off += slotsPerRead) {
            const uint32_t chunk = count - off < slotsPerRead ? count - off : slotsPerRead;
            ReadFastSlots(buf, firstSlot + off, chunk);
            SumFastSlots(buf, chunk, sum, needExact);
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
    __aicore__ inline void CopyLocalF32(LocalTensor<float> dst, uint32_t dOff,
                                        LocalTensor<float> src, uint32_t sOff, uint32_t cnt) {
        if (cnt == 0U) return;
        auto dst64 = dst.template ReinterpretCast<uint64_t>();
        auto src64 = src.template ReinterpretCast<uint64_t>();
        auto dst32 = dst.template ReinterpretCast<uint32_t>();
        auto src32 = src.template ReinterpretCast<uint32_t>();
        uint32_t k = 0U;
        if (((dOff ^ sOff) & 1U) == 0U) {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            for (; k + 2U <= cnt; k += 2U) {
                dst64.SetValue((dOff + k) >> 1, src64.GetValue((sOff + k) >> 1));
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        } else {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            if (k + 2U <= cnt) {
                uint32_t carry = src32.GetValue(sOff + k);
                for (; k + 3U <= cnt; k += 2U) {
                    const uint64_t sPair = src64.GetValue((sOff + k + 1U) >> 1);
                    const uint64_t outP = static_cast<uint64_t>(carry) | ((sPair & 0xffffffffULL) << 32);
                    dst64.SetValue((dOff + k) >> 1, outP);
                    carry = static_cast<uint32_t>(sPair >> 32);
                }
                if (k + 2U <= cnt) {
                    const uint32_t nextW = src32.GetValue(sOff + k + 1U);
                    dst64.SetValue((dOff + k) >> 1, static_cast<uint64_t>(carry) | (static_cast<uint64_t>(nextW) << 32));
                    k += 2U;
                } else if (k < cnt) {
                    dst32.SetValue(dOff + k, carry);
                    ++k;
                }
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        }
    }
    __aicore__ inline void CopyLocalU16(LocalTensor<uint16_t> dst, uint32_t dOff,
                                        LocalTensor<uint16_t> src, uint32_t sOff, uint32_t cnt) {
        if (cnt == 0U) return;
        auto dst64 = dst.template ReinterpretCast<uint64_t>();
        auto src64 = src.template ReinterpretCast<uint64_t>();
        auto dst32 = dst.template ReinterpretCast<uint32_t>();
        auto src32 = src.template ReinterpretCast<uint32_t>();
        uint32_t k = 0U;
        if (((dOff ^ sOff) & 3U) == 0U) {
            while (k < cnt && (((dOff + k) & 3U) != 0U)) {
                dst.SetValue(dOff + k, src.GetValue(sOff + k));
                ++k;
            }
            for (; k + 4U <= cnt; k += 4U) {
                dst64.SetValue((dOff + k) >> 2, src64.GetValue((sOff + k) >> 2));
            }
            for (; k + 2U <= cnt; k += 2U) {
                dst32.SetValue((dOff + k) >> 1, src32.GetValue((sOff + k) >> 1));
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        } else if (((dOff ^ sOff) & 1U) == 0U) {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            for (; k + 2U <= cnt; k += 2U) {
                dst32.SetValue((dOff + k) >> 1, src32.GetValue((sOff + k) >> 1));
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        } else {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            if (k + 2U <= cnt) {
                uint16_t carry = src.GetValue(sOff + k);
                for (; k + 3U <= cnt; k += 2U) {
                    const uint32_t sPair = src32.GetValue((sOff + k + 1U) >> 1);
                    const uint32_t outP = static_cast<uint32_t>(carry) | ((sPair & 0xffffU) << 16);
                    dst32.SetValue((dOff + k) >> 1, outP);
                    carry = static_cast<uint16_t>(sPair >> 16);
                }
                if (k + 2U <= cnt) {
                    const uint16_t nextW = src.GetValue(sOff + k + 1U);
                    dst32.SetValue((dOff + k) >> 1, static_cast<uint32_t>(carry) | (static_cast<uint32_t>(nextW) << 16));
                    k += 2U;
                } else if (k < cnt) {
                    dst.SetValue(dOff + k, carry);
                    ++k;
                }
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        }
    }
    __aicore__ inline void ParallelGatherYFromWs(uint32_t id, uint32_t workers, GM_ADDR yp,
                                                 uint64_t ySlotElems, uint64_t baseG, uint64_t extraG,
                                                 uint64_t rowUnit, uint32_t bufElems, uint32_t sworkFloats) {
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
            const uint64_t g0 = pos / rowUnit;
            const uint64_t g1 = (pos + n - 1ULL) / rowUnit;
            const uint32_t wFirst = static_cast<uint32_t>(
                (g0 < splitThresholdG) ? (g0 / (baseG + 1ULL)) : (extraG + (g0 - splitThresholdG) / baseG));
            uint32_t wLast = static_cast<uint32_t>(
                (g1 < splitThresholdG) ? (g1 / (baseG + 1ULL)) : (extraG + (g1 - splitThresholdG) / baseG));
            if (wLast >= workers) wLast = workers - 1U;
            const uint32_t wn = wLast - wFirst + 1U;
            const uint32_t swPkOff = (sworkFloats >= 2560U) ? (sworkFloats - 1280U) : 1024U;
            const uint32_t swRdCap = swPkOff * (4U / sizeof(T));
            const uint32_t swPkCap = (sworkFloats - swPkOff) * (4U / sizeof(T));
            if (uint64_t(wn) * ySlotElems <= swRdCap && n <= swPkCap) {
                if constexpr (sizeof(T) == 4) {
                    auto rdB = sumWorkBuf.Get<float>();
                    auto pkB = sumWorkBuf.Get<float>()[swPkOff];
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
                        CopyLocalF32(pkB, dOff, rdB, sOff, cnt);
                    }
                    Write(y32[pos], pkB, n);
                } else {
                    auto rdB = sumWorkBuf.Get<uint16_t>();
                    auto pkB = sumWorkBuf.Get<uint16_t>()[swPkOff * 2U];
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
                        CopyLocalU16(pkB, dOff, rdB, sOff, cnt);
                    }
                    Write(y16[pos], pkB, n);
                }
            } else if (uint64_t(wn) * ySlotElems <= capElems) {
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
                        CopyLocalF32(pkB, dOff, rdB, sOff, cnt);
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
                        CopyLocalU16(pkB, dOff, rdB, sOff, cnt);
                    }
                    Write(y16[pos], pkB, n);
                }
            } else {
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
                                CopyLocalF32(pkB, dOff, rdB, sOff, cnt);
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
                            CopyLocalF32(pkB, dOff, rdB, 0U, cnt);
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
                                CopyLocalU16(pkB, dOff, rdB, sOff, cnt);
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
                            CopyLocalU16(pkB, dOff, rdB, 0U, cnt);
                        }
                    }
                    Write(y16[pos], pkB, n);
                }
            }
        }
    }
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
                    CopyLocalF32(wrBuf.template ReinterpretCast<float>(), filled, rdBuf.template ReinterpretCast<float>(), 0U, take);
                    filled += take;
                    if (filled == n) {
                        Write(counts[pos], wrBuf, n);
                    }
                }
            }
        }
    }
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
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(chunkRows * labelCount * 4), 0, 0, 0};
        if (!batchCntZeroed) Duplicate(cnt, int32_t(0), cntAligned);
        DataCopyPad(ids, labels[r0 * labelCount], rdL, padL);
        Wait<HardEvent::MTE2_S>();
        bool anyLabelActive = false;
        for (uint32_t row = 0; row < chunkRows; ++row) {
            if (ids.GetValue(row * labelCount) >= 0) { anyLabelActive = true; break; }
        }
        if (!anyLabelActive) {
            if (!batchCntZeroed) {
                Wait<HardEvent::V_S>();
                batchCntZeroed = true;
            }
            Wait<HardEvent::S_MTE3>();
            EmitCountsRange(r0, 0, cnt, totalElems);
            if (!p->reduction) {
                if constexpr (sizeof(T) == 4) {
                    auto out64 = out32.template ReinterpretCast<uint64_t>();
                    uint32_t row = 0U;
                    for (; row + 2U <= chunkRows; row += 2U) out64.SetValue(row >> 1, 0ULL);
                    if (row < chunkRows) out32.SetValue(row, 0.0f);
                } else {
                    auto out64 = out16.template ReinterpretCast<uint64_t>();
                    uint32_t row = 0U;
                    for (; row + 4U <= chunkRows; row += 4U) out64.SetValue(row >> 2, 0ULL);
                    for (; row < chunkRows; ++row) out16.SetValue(row, static_cast<uint16_t>(0U));
                }
                const DataCopyExtParams wrY{1, static_cast<uint32_t>(chunkRows * sizeof(T)), 0, 0, 0};
                if (writeYWs) {
                    if constexpr (sizeof(T) == 4) DataCopyPad(wsY32[wsYFlatOff], out32, wrY);
                    else DataCopyPad(wsY16[wsYFlatOff], out16, wrY);
                } else {
                    if constexpr (sizeof(T) == 4) DataCopyPad(y32[r0], out32, wrY);
                    else DataCopyPad(y16[r0], out16, wrY);
                }
            } else if (directOutput) {
                if constexpr (sizeof(T) == 4) { out32.SetValue(0, 0.0f); Write(y32, out32, 1); }
                else { out16.SetValue(0, static_cast<uint16_t>(0U)); Write(y16, out16, 1); }
            }
            Wait<HardEvent::MTE3_S>();
            return;
        }
        batchCntZeroed = false;
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{(classes == cStride || chunkRows == 1) ? uint16_t(1) : static_cast<uint16_t>(chunkRows),
                                    static_cast<uint32_t>(((classes == cStride || chunkRows == 1) ? totalElems : classes) * sizeof(T)),
                                    0, 0, 0};
        if (!vecMask) Duplicate(maskAll, 1.0f, strideElems);
        Duplicate(accAll, 0.0f, strideElems);
        if (useBrcb) {
            Duplicate(swork[4224U], 0.0f, 2048U);
        }
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[r0 * classes], rdX, padX);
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
        const uint32_t denseWidth = (classes + 63U) & ~63U;
        if (!directOutput && p->reduction && !boundaryStage && classes >= 128U && classes <= 512U &&
            !(classes & 1U) && !(labelCount & 1U) && labelCount >= 32U && chunkRows * denseWidth <= 2048U &&
            pairStride >= denseWidth && ids.GetValue(31U) >= 0) {
            DenseChunk(r0, chunkRows, classes, labelCount, cStride, x32All, workerSum, workerExact);
            return;
        }
        auto imeta = sumWorkBuf.Get<int32_t>();
        uint16_t rowOff[256];
        uint16_t rowNumT[256];
        uint8_t rowNonFin[256];
        uint8_t rowHasDup[256];
        uint16_t stepActiveCnt[128];
        uint8_t stepHasDup[128];
        uint16_t curUniq[128];
        if (useBrcb) {
            for (uint32_t k = 0; k < tiBatch; ++k) { stepActiveCnt[k] = 0U; stepHasDup[k] = 0U; }
        }
        uint32_t uniqCursor = 0;
        bool directOverflow = false;
        const uint32_t cPad64Pre = (classes + 63U) / 64U * 64U;
        const uint32_t sortThreshPre = (classes >= 64U)
            ? ((vecMask && classes == cPad64Pre) ? (useBrcb ? 12U : 8U) : (useBrcb ? 24U : 16U))
            : ((vecMask && classes == cPad64Pre) ? (useBrcb ? 24U : 12U) : (useBrcb ? 48U : 28U));
        const bool canSortChunk = (classes >= 32U && cPad64Pre <= 512U && 2U * cPad64Pre <= pairStride);
        bool chunkHitSort = false;
        auto ids64 = ids.template ReinterpretCast<uint64_t>();
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t sBase = row * cStride;
            const uint32_t lbase = row * labelCount;
            if (!vecMask && !chunkHitSort) {
                for (uint32_t j = classes; j < cStride; ++j) maskAll.SetValue(sBase + j, 0.0f);
            }
            rowOff[row] = static_cast<uint16_t>(uniqCursor);
            uint32_t numT = 0;
            bool nonFin = false;
            bool hasDup = false;
            uint64_t cachedPair = 0ULL;
            bool hasCachedPair = false;
            for (uint32_t j = 0; j < labelCount; ++j) {
                int32_t label;
                if (hasCachedPair) {
                    label = static_cast<int32_t>(cachedPair >> 32);
                    hasCachedPair = false;
                } else if (((lbase + j) & 1U) == 0U && j + 1U < labelCount) {
                    cachedPair = ids64.GetValue((lbase + j) >> 1);
                    label = static_cast<int32_t>(cachedPair);
                    hasCachedPair = true;
                } else {
                    label = ids.GetValue(lbase + j);
                }
                if (label < 0) break;
                const uint32_t ul = static_cast<uint32_t>(label);
                if (ul < classes) {
                    const uint32_t pos = base + ul;
                    const int32_t prev = cnt.GetValue(pos);
                    if (prev == 0) {
                        if (canSortChunk && (chunkHitSort || numT > sortThreshPre)) {
                            ++numT;
                        } else {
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
                        }
                    } else {
                        hasDup = true;
                        if (useBrcb && !directOverflow && !(canSortChunk && (chunkHitSort || numT > sortThreshPre))) {
                            for (uint32_t dt = 0; dt < numT; ++dt) {
                                if (curUniq[dt] == static_cast<uint16_t>(ul)) {
                                    swork.SetValue(5248U + dt * rowsPad + row, static_cast<float>(prev + 1));
                                    stepHasDup[dt] = 1U;
                                    break;
                                }
                            }
                        }
                    }
                    cnt.SetValue(pos, prev + 1);
                }
            }
            rowNumT[row] = static_cast<uint16_t>(numT);
            rowNonFin[row] = nonFin ? 1U : 0U;
            rowHasDup[row] = hasDup ? 1U : 0U;
            if (canSortChunk && numT > sortThreshPre && numT < classes && !nonFin) {
                chunkHitSort = true;
            }
            if (useBrcb && !directOverflow && !chunkHitSort) {
                if (numT > 0 && numT < classes && !nonFin) {
                    for (uint32_t t = 0; t < numT; ++t) ++stepActiveCnt[t];
                } else if (numT > 0) {
                    for (uint32_t t = 0; t < numT; ++t) swork.SetValue(5248U + t * rowsPad + row, 0.0f);
                }
            }
        }
        Wait<HardEvent::S_MTE3>();
        EmitCountsRange(r0, 0, cnt, totalElems);
        uint32_t maxNumT = 0;
        uint32_t sumActiveT = 0;
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t numT = rowNumT[row];
            if (numT > 0 && numT < classes && rowNonFin[row] == 0U) {
                if (numT > maxNumT) maxNumT = numT;
                sumActiveT += numT;
            }
        }
        const bool anyActive = (maxNumT > 0U);
        const bool fastReduce64 = (cStride > 64U && (cStride & 63U) == 0U && classes == cStride);
        const uint32_t full64Reduce = classes / 64U;
        const uint32_t cPad64 = (classes + 63U) / 64U * 64U;
        const uint32_t sortThresh = (classes >= 64U)
            ? ((vecMask && classes == cPad64) ? (useBrcb ? 12U : 8U) : (useBrcb ? 24U : 16U))
            : ((vecMask && classes == cPad64) ? (useBrcb ? 24U : 12U) : (useBrcb ? 48U : 28U));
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
            bool chunkAllFinite = false;
            if (vecMask) {
                const float allXSum = VecSum1D(x32All, swork, strideElems);
                chunkAllFinite = Finite(allXSum);
                Wait<HardEvent::S_V>();
            }
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            auto rowW64 = rowW32.template ReinterpretCast<uint64_t>();
            auto x32All64 = x32All.template ReinterpretCast<uint64_t>();
            float totalSum = 0.0f;
            bool needExactAll = false;
            uint32_t sortPrevBits = 0U;
            auto out64S = out32.template ReinterpretCast<uint64_t>();
            auto out16_32S = out16.template ReinterpretCast<uint32_t>();
            for (uint32_t row = 0; row < chunkRows; ++row) {
                const uint32_t numT = rowNumT[row];
                const uint32_t base = row * classes;
                const uint32_t sBase = row * cStride;
                float rSum = 0.0f;
                bool ok = true;
                if (rowNonFin[row] != 0U) {
                    ok = false;
                } else if (numT > 0U && numT < classes) {
                    bool rowFin = chunkAllFinite;
                    if (!rowFin) {
                        const float xRowSum = VecSum1D(x32All[sBase], swork, classes);
                        rowFin = Finite(xRowSum);
                        if (rowFin) Wait<HardEvent::S_V>();
                    }
                    if (!rowFin) {
                        ok = false;
                    } else {
                        LocalTensor<uint32_t> sortW = rowWU32;
                        if (vecMask && (classes == cPad64)) {
                            Cast(rowX32, cnt[base], RoundMode::CAST_NONE, classes);
                            Adds(rowKey, x32All[sBase], 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Mins(rowX32, rowX32, 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Sub(rowKey, rowKey, rowX32, classes);
                            PipeBarrier<PIPE_V>();
                            sortW = cnt.template ReinterpretCast<uint32_t>()[base];
                        } else if ((base & 7U) == 0U) {
                            Cast(rowX32, cnt[base], RoundMode::CAST_NONE, classes);
                            Adds(rowKey, x32All[sBase], 1.0f, classes);
                            Adds(rowW32, cnt[base], int32_t(0), classes);
                            PipeBarrier<PIPE_V>();
                            Mins(rowX32, rowX32, 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Sub(rowKey, rowKey, rowX32, classes);
                            Wait<HardEvent::V_S>();
                            for (uint32_t j = classes; j < cPad64; ++j) {
                                rowW32.SetValue(j, 0);
                                rowKey.SetValue(j, -3.4028234e38f);
                            }
                            Wait<HardEvent::S_V>();
                        } else {
                            uint32_t j = 0U;
                            if (((base & 1U) == 0U) && ((sBase & 1U) == 0U)) {
                                for (; j + 1U < classes; j += 2U) {
                                    const uint64_t wp = cnt64.GetValue((base + j) >> 1);
                                    rowW64.SetValue(j >> 1, wp);
                                    const int32_t w0 = static_cast<int32_t>(wp);
                                    const int32_t w1 = static_cast<int32_t>(wp >> 32);
                                    const uint64_t xp = x32All64.GetValue((sBase + j) >> 1);
                                    FloatWord f0, f1;
                                    f0.u = static_cast<uint32_t>(xp);
                                    f1.u = static_cast<uint32_t>(xp >> 32);
                                    FloatWord k0, k1;
                                    k0.f = (w0 == 0) ? (f0.f + 1.0f) : f0.f;
                                    k1.f = (w1 == 0) ? (f1.f + 1.0f) : f1.f;
                                    rowKey.template ReinterpretCast<uint64_t>().SetValue(
                                        j >> 1, static_cast<uint64_t>(k0.u) | (static_cast<uint64_t>(k1.u) << 32));
                                }
                            }
                            for (; j < classes; ++j) {
                                const int32_t wv = cnt.GetValue(base + j);
                                rowW32.SetValue(j, wv);
                                const float xv = x32All.GetValue(sBase + j);
                                rowKey.SetValue(j, wv == 0 ? (xv + 1.0f) : xv);
                            }
                            for (uint32_t jp = classes; jp < cPad64; ++jp) {
                                rowW32.SetValue(jp, 0);
                                rowKey.SetValue(jp, -3.4028234e38f);
                            }
                            Wait<HardEvent::S_V>();
                        }
                        const bool inA = SortPairs32(sortA, sortB, rowKey, sortW, cPad64);
                        ok = EvalSortedRowVec(inA ? sortA : sortB, inA ? sortB : sortA,
                                              rowW32, rowX32, swork, classes, cPad64, rSum);
                        if (row + 1U < chunkRows && !(vecMask && (classes == cPad64))) Wait<HardEvent::S_V>();
                    }
                }
                if (!p->reduction) {
                    uint32_t bits = 0;
                    const float val = ok ? (rSum * invC) : 0.0f;
                    if (ok && Finite(val) && !Near16Tie(val)) {
                        bits = FloatToOutBits(val);
                    } else {
                        MarginSum one{};
                        EvalBatchRowExact(row, classes, cStride, cnt, x32All, sortA, one);
                        bits = Result(one, divisor);
                    }
                    if constexpr (sizeof(T) == 4) {
                        if ((row & 1U) == 0U) {
                            sortPrevBits = bits;
                            if (row + 1U == chunkRows) { FloatWord v; v.u = bits; out32.SetValue(row, v.f); }
                        } else {
                            out64S.SetValue(row >> 1, static_cast<uint64_t>(sortPrevBits) | (static_cast<uint64_t>(bits) << 32));
                        }
                    } else {
                        const uint32_t b16 = bits & 0xffffU;
                        if ((row & 1U) == 0U) {
                            sortPrevBits = b16;
                            if (row + 1U == chunkRows) out16.SetValue(row, static_cast<uint16_t>(b16));
                        } else {
                            out16_32S.SetValue(row >> 1, sortPrevBits | (b16 << 16));
                        }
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
        const bool brcbSparsePrimal = (useBrcb && !directOverflow && cStride >= 256U && sumActiveT * 5U < maxNumT * chunkRows * 3U);
        if (anyActive && useBrcb && !directOverflow && !brcbSparsePrimal) {
            auto brc = brcBuf.Get<float>();
            const uint8_t rCnt = static_cast<uint8_t>(chunkRows);
            const uint8_t repStride = static_cast<uint8_t>(cStride / 8U);
            const BinaryRepeatParams rep{1, 1, 0, repStride, repStride, 1};
            bool allW1[128];
            {
                for (uint32_t dt = 0; dt < maxNumT; ++dt) {
                    allW1[dt] = (stepActiveCnt[dt] == chunkRows) && (stepHasDup[dt] == 0U);
                }
                Wait<HardEvent::S_V>();
                if (vecMask) {
                    auto work1 = maskAll;
                    auto brc1 = brc[rowsPad * 8U];
                    const uint8_t brcRep = static_cast<uint8_t>(rowsPad / 8U);
                    uint32_t dt = 0;
                    bool brcPrefetched = false;
                    const bool useSworkAcc = (strideElems <= 4224U);
                    const bool useDualAcc = (maxNumT >= 4U) && (useSworkAcc || (chunkRows * labelCount >= strideElems));
                    auto accAll1 = useSworkAcc ? swork : ids.template ReinterpretCast<float>();
                    if (maxNumT >= 2U) {
                        if (useDualAcc) Duplicate(accAll1, 0.0f, strideElems);
                        Brcb(brc, swork[4224U], brcRep, BrcbRepeatParams{1, 8});
                        Brcb(brc1, swork[4224U + rowsPad], brcRep, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();
                        brcPrefetched = true;
                    }
                    for (; dt + 1U < maxNumT; dt += 2U) {
                        for (uint32_t c = 0; c < full64; ++c) {
                            Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                            Sub(work1[c * 64U], shiftedAll[c * 64U], brc1, 64, rCnt, rep);
                        }
                        if (tail64) {
                            Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                            Sub(work1[full64 * 64U], shiftedAll[full64 * 64U], brc1, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, strideElems);
                        Maxs(work1, work1, 0.0f, strideElems);
                        if (!allW1[dt] || !allW1[dt + 1U]) {
                            if (!allW1[dt]) Brcb(brc, swork[5248U + dt * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            if (!allW1[dt + 1U]) Brcb(brc1, swork[5248U + (dt + 1U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                            if (!allW1[dt]) {
                                for (uint32_t c = 0; c < full64; ++c) Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                                if (tail64) Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                            }
                            if (!allW1[dt + 1U]) {
                                for (uint32_t c = 0; c < full64; ++c) Mul(work1[c * 64U], work1[c * 64U], brc1, 64, rCnt, rep);
                                if (tail64) Mul(work1[full64 * 64U], work1[full64 * 64U], brc1, tail64, rCnt, rep);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        if (useDualAcc) {
                            Add(accAll, accAll, work, strideElems);
                            Add(accAll1, accAll1, work1, strideElems);
                            if (dt + 3U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                                Brcb(brc1, swork[4224U + (dt + 3U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            } else if (dt + 2U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            }
                            PipeBarrier<PIPE_V>();
                        } else {
                            Add(work, work, work1, strideElems);
                            if (dt + 3U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                                Brcb(brc1, swork[4224U + (dt + 3U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            } else if (dt + 2U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            }
                            PipeBarrier<PIPE_V>();
                            Add(accAll, accAll, work, strideElems);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    if (useDualAcc) {
                        Add(accAll, accAll, accAll1, strideElems);
                        PipeBarrier<PIPE_V>();
                    }
                    if (dt < maxNumT) {
                        if (!brcPrefetched) {
                            Brcb(brc, swork[4224U + dt * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t c = 0; c < full64; ++c) Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                        if (tail64) Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, strideElems);
                        if (!allW1[dt]) {
                            Brcb(brc, swork[5248U + dt * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t c = 0; c < full64; ++c) Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                            if (tail64) Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                        Add(accAll, accAll, work, strideElems);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    const uint8_t brcRepN = static_cast<uint8_t>(rowsPad / 8U);
                    if (maxNumT > 0U) {
                        Brcb(brc, swork[4224U], brcRepN, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t dt = 0; dt < maxNumT; ++dt) {
                        for (uint32_t c = 0; c < full64; ++c) Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                        if (tail64) Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, strideElems);
                        if (!allW1[dt]) {
                            Brcb(brc, swork[5248U + dt * rowsPad], brcRepN, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t c = 0; c < full64; ++c) Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                            if (tail64) Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                        Add(accAll, accAll, work, strideElems);
                        if (dt + 1U < maxNumT) {
                            Brcb(brc, swork[4224U + (dt + 1U) * rowsPad], brcRepN, BrcbRepeatParams{1, 8});
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
        } else {
            uint8_t tiHasDup[128];
            if (anyActive) {
                const uint32_t dupLim = (maxNumT < 128U) ? maxNumT : 128U;
                for (uint32_t ti = 0; ti < dupLim; ++ti) tiHasDup[ti] = brcbSparsePrimal ? stepHasDup[ti] : 0U;
                if (useBrcb && directOverflow) {
                    uint32_t cursor = 0U;
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t base = row * classes;
                        const uint32_t sBase = row * cStride;
                        rowOff[row] = static_cast<uint16_t>(cursor);
                        uint32_t nt = 0U;
                        uint8_t rDup = 0U;
                        for (uint32_t ul = 0; ul < classes; ++ul) {
                            const int32_t wv = cnt.GetValue(base + ul);
                            if (wv > 0) {
                                swork.SetValue(2176U + cursor, x32All.GetValue(sBase + ul));
                                imeta.SetValue(4224U + cursor, wv);
                                if (wv != 1) { rDup = 1U; if (nt < 128U) tiHasDup[nt] = 1U; }
                                ++cursor;
                                ++nt;
                            }
                        }
                        rowNumT[row] = static_cast<uint16_t>(nt);
                        rowHasDup[row] = rDup;
                    }
                } else if (!brcbSparsePrimal) {
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t base = row * classes;
                        if (rowHasDup[row] == 0U) continue;
                        const uint32_t off = rowOff[row];
                        const uint32_t numT = rowNumT[row];
                        for (uint32_t ti = 0; ti < numT; ++ti) {
                            const uint32_t ul = static_cast<uint32_t>(imeta.GetValue(6272U + off + ti));
                            const int32_t wv = cnt.GetValue(base + ul);
                            imeta.SetValue(4224U + off + ti, wv);
                            if (wv != 1 && ti < 128U) tiHasDup[ti] = 1U;
                        }
                    }
                }
            }
            Wait<HardEvent::S_V>();
            if (anyActive) {
                const bool canUnroll2 = (maxNumT >= 2U) && (vecMask || (!brcbSparsePrimal && strideElems <= 2048U));
                const bool useSworkAcc = brcbSparsePrimal && vecMask && (strideElems <= 4224U);
                const bool useDualAcc = canUnroll2 && (maxNumT >= 4U) && (useSworkAcc || (!directOutput && strideElems <= kLabelChunk) || chunkRows * labelCount >= strideElems);
                auto work1 = vecMask ? maskAll : swork;
                auto accAll1 = useSworkAcc ? swork : ids.template ReinterpretCast<float>();
                if (useDualAcc) {
                    Duplicate(accAll1, 0.0f, strideElems);
                    PipeBarrier<PIPE_V>();
                }
                uint32_t ti = 0;
                if (canUnroll2) {
                    for (; ti + 1U < maxNumT; ti += 2U) {
                        const bool needMul0 = (ti >= 128U) || (tiHasDup[ti] != 0U);
                        const bool needMul1 = (ti + 1U >= 128U) || (tiHasDup[ti + 1U] != 0U);
                        for (uint32_t row = 0; row < chunkRows; ++row) {
                            const uint32_t numT = rowNumT[row];
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                            const uint32_t off = rowOff[row];
                            const uint32_t sBase = row * cStride;
                            const float sc0 = brcbSparsePrimal ? swork.GetValue(4224U + ti * rowsPad + row) : swork.GetValue(2176U + off + ti);
                            Adds(work[sBase], shiftedAll[sBase], -sc0, cStride);
                            if (ti + 1U < numT) {
                                const float sc1 = brcbSparsePrimal ? swork.GetValue(4224U + (ti + 1U) * rowsPad + row) : swork.GetValue(2176U + off + ti + 1U);
                                Adds(work1[sBase], shiftedAll[sBase], -sc1, cStride);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        for (uint32_t row = 0; row < chunkRows; ++row) {
                            const uint32_t numT = rowNumT[row];
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                            const uint32_t sBase = row * cStride;
                            Maxs(work[sBase], work[sBase], 0.0f, cStride);
                            if (ti + 1U < numT) Maxs(work1[sBase], work1[sBase], 0.0f, cStride);
                        }
                        PipeBarrier<PIPE_V>();
                        if (needMul0 || needMul1) {
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                                const uint32_t off = rowOff[row];
                                const uint32_t sBase = row * cStride;
                                if (rowHasDup[row] == 0U) continue;
                                if (needMul0) {
                                    const float wf0 = brcbSparsePrimal ? swork.GetValue(5248U + ti * rowsPad + row) : static_cast<float>(static_cast<int32_t>(imeta.GetValue(4224U + off + ti)));
                                    if (wf0 != 1.0f) Muls(work[sBase], work[sBase], wf0, cStride);
                                }
                                if (needMul1 && ti + 1U < numT) {
                                    const float wf1 = brcbSparsePrimal ? swork.GetValue(5248U + (ti + 1U) * rowsPad + row) : static_cast<float>(static_cast<int32_t>(imeta.GetValue(4224U + off + ti + 1U)));
                                    if (wf1 != 1.0f) Muls(work1[sBase], work1[sBase], wf1, cStride);
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        if (useDualAcc) {
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                                const uint32_t sBase = row * cStride;
                                Add(accAll[sBase], accAll[sBase], work[sBase], cStride);
                                if (ti + 1U < numT) Add(accAll1[sBase], accAll1[sBase], work1[sBase], cStride);
                            }
                            PipeBarrier<PIPE_V>();
                        } else {
                            bool anyPair = false;
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti + 1U < numT && numT < classes && rowNonFin[row] == 0U) {
                                    const uint32_t sBase = row * cStride;
                                    Add(work[sBase], work[sBase], work1[sBase], cStride);
                                    anyPair = true;
                                }
                            }
                            if (anyPair) PipeBarrier<PIPE_V>();
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                                const uint32_t sBase = row * cStride;
                                Add(accAll[sBase], accAll[sBase], work[sBase], cStride);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    if (useDualAcc) {
                        Add(accAll, accAll, accAll1, strideElems);
                        PipeBarrier<PIPE_V>();
                    }
                }
                for (; ti < maxNumT; ++ti) {
                    const bool needMul = (ti >= 128U) || (tiHasDup[ti] != 0U);
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t numT = rowNumT[row];
                        if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                        const uint32_t off = rowOff[row];
                        const uint32_t sBase = row * cStride;
                        const float score = brcbSparsePrimal ? swork.GetValue(4224U + ti * rowsPad + row) : swork.GetValue(2176U + off + ti);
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
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U || rowHasDup[row] == 0U) continue;
                            const uint32_t off = rowOff[row];
                            const float wf = brcbSparsePrimal ? swork.GetValue(5248U + ti * rowsPad + row) : static_cast<float>(static_cast<int32_t>(imeta.GetValue(4224U + off + ti)));
                            if (wf != 1.0f) {
                                const uint32_t sBase = row * cStride;
                                Muls(work[sBase], work[sBase], wf, cStride);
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
                Duplicate(work, 1.0f, strideElems);
                PipeBarrier<PIPE_V>();
                Mins(maskAll, maskAll, 1.0f, strideElems);
                PipeBarrier<PIPE_V>();
                Sub(maskAll, work, maskAll, strideElems);
                PipeBarrier<PIPE_V>();
            }
            Mul(accAll, accAll, maskAll, strideElems);
            PipeBarrier<PIPE_V>();
            if (cStride <= 64U) {
                WholeReduceSum(swork, accAll, static_cast<int32_t>(classes), static_cast<int32_t>(chunkRows),
                               1, 1, static_cast<int32_t>(cStride / 8U));
            } else if (fastReduce64 && classes == 128U) {
                WholeReduceSum(swork[2048], accAll, 64, static_cast<int32_t>(chunkRows * full64Reduce), 1, 1, 8);
            } else if (fastReduce64) {
                const int32_t nRep = static_cast<int32_t>(chunkRows * full64Reduce);
                BlockReduceSum<float>(work, accAll, nRep, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(swork[2048], work, 8, nRep, 1, 1, 1);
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
                        BlockReduceSum<float>(swork[2048], accAll[sBase], static_cast<int32_t>(full), 64, 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        WholeReduceSum(swork[sOff], swork[2048], static_cast<int32_t>(full << 3), 1, 1, 1, 0);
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
        Wait<HardEvent::S_V>();
        Duplicate(cnt, int32_t(0), totalElems);
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[r0 * classes], rdX, padX);
        DataCopyPad(ids, labels[r0 * labelCount], rdL, padL);
        Wait<HardEvent::V_S>();
        Wait<HardEvent::MTE2_S>();
        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        float chunkSum = 0.0f;
        bool chunkNeedExact = false;
        auto ids64 = ids.template ReinterpretCast<uint64_t>();
        auto vals64 = vals.template ReinterpretCast<uint64_t>();
        auto vals32 = vals.template ReinterpretCast<uint32_t>();
        auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
        auto out64 = out32.template ReinterpretCast<uint64_t>();
        uint32_t prevOutBits = 0U;
        auto out16_32 = out16.template ReinterpretCast<uint32_t>();
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t lbase = row * labelCount;
            int32_t cReg[16];
            for (uint32_t j = 0; j < classes; ++j) cReg[j] = 0;
            uint8_t uniq[16];
            uint32_t numT = 0;
            uint32_t j = 0;
            if ((lbase & 1U) != 0U && j < labelCount) {
                const int32_t label = ids.GetValue(lbase);
                if (label < 0) j = labelCount;
                else {
                    const uint32_t ul = static_cast<uint32_t>(label);
                    if (ul < classes) {
                        if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                        cReg[ul] += 1;
                    }
                    j = 1U;
                }
            }
            for (; j + 2U <= labelCount; j += 2U) {
                const uint64_t p01 = ids64.GetValue((lbase + j) >> 1);
                const int32_t k0 = static_cast<int32_t>(p01);
                if (k0 < 0) { j = labelCount; break; }
                const uint32_t u0 = static_cast<uint32_t>(k0);
                if (u0 < classes) {
                    if (cReg[u0] == 0) uniq[numT++] = static_cast<uint8_t>(u0);
                    cReg[u0] += 1;
                }
                const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                if (k1 < 0) { j = labelCount; break; }
                const uint32_t u1 = static_cast<uint32_t>(k1);
                if (u1 < classes) {
                    if (cReg[u1] == 0) uniq[numT++] = static_cast<uint8_t>(u1);
                    cReg[u1] += 1;
                }
            }
            if (j < labelCount) {
                const int32_t label = ids.GetValue(lbase + j);
                if (label >= 0) {
                    const uint32_t ul = static_cast<uint32_t>(label);
                    if (ul < classes) {
                        if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                        cReg[ul] += 1;
                    }
                }
            }
            if (numT > (classes >> 1) && ((base & 1U) == 0U) && ((classes & 1U) == 0U)) {
                for (uint32_t ci = 0; ci < classes; ci += 2U) {
                    const uint64_t p01 = static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci])) |
                                         (static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci + 1U])) << 32);
                    cnt64.SetValue((base + ci) >> 1, p01);
                }
            } else {
                for (uint32_t ti = 0; ti < numT; ++ti) cnt.SetValue(base + uniq[ti], cReg[uniq[ti]]);
            }
            float rowSum = 0.0f;
            bool rowFinite = true;
            if (numT > 0 && numT < classes) {
                float xReg[16];
                if constexpr (sizeof(T) == 4) {
                    uint32_t xi = 0;
                    if ((base & 1U) != 0U) { xReg[0] = InputValue<T>::Read(vals.GetValue(base)); xi = 1U; }
                    for (; xi + 2U <= classes; xi += 2U) {
                        const uint64_t pack = vals64.GetValue((base + xi) >> 1);
                        FloatWord w0, w1;
                        w0.u = static_cast<uint32_t>(pack);
                        w1.u = static_cast<uint32_t>(pack >> 32);
                        xReg[xi] = w0.f;
                        xReg[xi + 1U] = w1.f;
                    }
                    if (xi < classes) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                } else {
                    union HalfBits { uint16_t u; T t; };
                    uint32_t xi = 0;
                    while (xi < classes && (((base + xi) & 3U) != 0U)) {
                        if ((((base + xi) & 1U) == 0U) && (xi + 2U <= classes)) {
                            const uint32_t p2 = vals32.GetValue((base + xi) >> 1);
                            HalfBits h0, h1;
                            h0.u = static_cast<uint16_t>(p2);
                            h1.u = static_cast<uint16_t>(p2 >> 16);
                            xReg[xi] = InputValue<T>::Read(h0.t);
                            xReg[xi + 1U] = InputValue<T>::Read(h1.t);
                            xi += 2U;
                        } else {
                            xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                            ++xi;
                        }
                    }
                    for (; xi + 4U <= classes; xi += 4U) {
                        const uint64_t p4 = vals64.GetValue((base + xi) >> 2);
                        HalfBits h0, h1, h2, h3;
                        h0.u = static_cast<uint16_t>(p4);
                        h1.u = static_cast<uint16_t>(p4 >> 16);
                        h2.u = static_cast<uint16_t>(p4 >> 32);
                        h3.u = static_cast<uint16_t>(p4 >> 48);
                        xReg[xi] = InputValue<T>::Read(h0.t);
                        xReg[xi + 1U] = InputValue<T>::Read(h1.t);
                        xReg[xi + 2U] = InputValue<T>::Read(h2.t);
                        xReg[xi + 3U] = InputValue<T>::Read(h3.t);
                    }
                    if (xi + 2U <= classes) {
                        const uint32_t p2 = vals32.GetValue((base + xi) >> 1);
                        HalfBits h0, h1;
                        h0.u = static_cast<uint16_t>(p2);
                        h1.u = static_cast<uint16_t>(p2 >> 16);
                        xReg[xi] = InputValue<T>::Read(h0.t);
                        xReg[xi + 1U] = InputValue<T>::Read(h1.t);
                        xi += 2U;
                    }
                    if (xi < classes) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                }
                float otherReg[16];
                uint32_t n = 0;
                for (uint32_t k = 0; k < classes; ++k) {
                    if (cReg[k] == 0) {
                        const float sh = xReg[k] + 1.0f;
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
                    if constexpr (sizeof(T) == 4) {
                        if ((row & 1U) == 0U) {
                            prevOutBits = bits;
                            if (row + 1U == chunkRows) { FloatWord v; v.u = bits; out32.SetValue(row, v.f); }
                        } else {
                            out64.SetValue(row >> 1, static_cast<uint64_t>(prevOutBits) | (static_cast<uint64_t>(bits) << 32));
                        }
                    } else {
                        const uint32_t b16 = bits & 0xffffU;
                        if ((row & 1U) == 0U) {
                            prevOutBits = b16;
                            if (row + 1U == chunkRows) out16.SetValue(row, static_cast<uint16_t>(b16));
                        } else {
                            out16_32.SetValue(row >> 1, prevOutBits | (b16 << 16));
                        }
                    }
                } else {
                    if constexpr (sizeof(T) == 4) {
                        FloatWord v; v.f = val;
                        if ((row & 1U) == 0U) {
                            prevOutBits = v.u;
                            if (row + 1U == chunkRows) out32.SetValue(row, val);
                        } else {
                            out64.SetValue(row >> 1, static_cast<uint64_t>(prevOutBits) | (static_cast<uint64_t>(v.u) << 32));
                        }
                    } else {
                        const uint32_t b16 = static_cast<uint32_t>(Narrow(val)) & 0xffffU;
                        if ((row & 1U) == 0U) {
                            prevOutBits = b16;
                            if (row + 1U == chunkRows) out16.SetValue(row, static_cast<uint16_t>(b16));
                        } else {
                            out16_32.SetValue(row >> 1, prevOutBits | (b16 << 16));
                        }
                    }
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
public:
    __aicore__ inline bool RunParHistIntraRow(uint32_t id, uint64_t myRow, uint32_t subId,
                                              uint32_t subWorkers, float& outPartSum, bool& handled) {
        handled = false;
        const uint32_t size = static_cast<uint32_t>(p->classes);
        if (!hasHistWs) return false;
        const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
        if (size > tile || sizePad64 > 4096U || sizePad64 > pairStride) {
            return false;
        }
        auto lbuf = labelsBuf.Get<int32_t>();
        auto cnt = countsBuf.Get<int32_t>();
        const uint32_t probeN = 256U;
        Read(lbuf, labels[myRow * p->labels], probeN);
        bool hitNegP = false;
        auto lbuf64P = lbuf.template ReinterpretCast<uint64_t>();
        for (uint32_t pi = 0U; pi < probeN; pi += 4U) {
            const uint64_t p01 = lbuf64P.GetValue(pi >> 1);
            const uint64_t p23 = lbuf64P.GetValue((pi >> 1) + 1U);
            if (((static_cast<int32_t>(p01) | static_cast<int32_t>(p01 >> 32)) |
                 (static_cast<int32_t>(p23) | static_cast<int32_t>(p23 >> 32))) < 0) { hitNegP = true; break; }
        }
        const uint32_t histW = (subWorkers < 8U) ? subWorkers : 8U;
        if (!hitNegP) {
            handled = true;
            if (subId < histW) {
                const uint32_t totalK = static_cast<uint32_t>(p->labels);
                const uint32_t baseK = totalK / histW;
                const uint32_t extraK = totalK % histW;
                const uint32_t sStart = subId * baseK + (subId < extraK ? subId : extraK);
                const uint32_t sLen = baseK + (subId < extraK ? 1U : 0U);
                const uint32_t sEnd = sStart + sLen;
                Wait<HardEvent::S_V>();
                Duplicate(cnt, int32_t(0), size);
                Wait<HardEvent::V_S>();
                int32_t localHitNeg = 0;
                for (uint32_t pos = sStart; pos < sEnd;) {
                    const uint32_t n = (sEnd - pos < kLabelChunk) ? (sEnd - pos) : kLabelChunk;
                    if (!(subId == 0U && pos == 0U && n <= probeN)) {
                        Read(lbuf, labels[myRow * p->labels + pos], n);
                    }
                    bool hitNeg = false;
                    uint32_t i = 0U;
                    auto lbuf64 = lbuf.template ReinterpretCast<uint64_t>();
                    for (; i + 4U <= n; i += 4U) {
                        const uint64_t p01 = lbuf64.GetValue(i >> 1);
                        const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                        const int32_t k0 = static_cast<int32_t>(p01);
                        const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                        const int32_t k2 = static_cast<int32_t>(p23);
                        const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                        if ((k0 | k1 | k2 | k3) < 0) break;
                        const uint32_t u0 = static_cast<uint32_t>(k0);
                        if (u0 < size) cnt.SetValue(u0, cnt.GetValue(u0) + 1);
                        const uint32_t u1 = static_cast<uint32_t>(k1);
                        if (u1 < size) cnt.SetValue(u1, cnt.GetValue(u1) + 1);
                        const uint32_t u2 = static_cast<uint32_t>(k2);
                        if (u2 < size) cnt.SetValue(u2, cnt.GetValue(u2) + 1);
                        const uint32_t u3 = static_cast<uint32_t>(k3);
                        if (u3 < size) cnt.SetValue(u3, cnt.GetValue(u3) + 1);
                    }
                    for (; i < n; ++i) {
                        const int32_t k = lbuf.GetValue(i);
                        if (k < 0) { hitNeg = true; break; }
                        const uint32_t u = static_cast<uint32_t>(k);
                        if (u < size) cnt.SetValue(u, cnt.GetValue(u) + 1);
                    }
                    if (hitNeg) { localHitNeg = 1; break; }
                    pos += n;
                }
                if (subId > 0U) {
                    Wait<HardEvent::S_MTE3>();
                    const DataCopyExtParams wrH{1, static_cast<uint32_t>(size * 4U), 0, 0, 0};
                    DataCopyPad(wsHist[uint64_t(id) * histSlotElems], cnt, wrH);
                    Wait<HardEvent::MTE3_S>();
                }
                lbuf.SetValue(0, localHitNeg);
                Wait<HardEvent::S_MTE3>();
                const DataCopyExtParams wrM{1, 4U, 0, 0, 0};
                DataCopyPad(wsHistMeta[uint64_t(id) * 128ULL], lbuf, wrM);
                Wait<HardEvent::MTE3_S>();
            }
        }
        SyncAll<true>();
        if (!handled) return false;
        if (subId > 0U) {
            outPartSum = 0.0f;
            return true;
        }
        auto metaBuf = pairBufA.Get<int32_t>();
        const uint64_t rowFirstId = myRow * uint64_t(subWorkers);
        Read(metaBuf, wsHistMeta[rowFirstId * 128ULL], histW * 128U);
        uint32_t kStop = histW - 1U;
        for (uint32_t w = 0U; w < histW; ++w) {
            if (metaBuf.GetValue(w * 128U) != 0) {
                kStop = w;
                break;
            }
        }
        auto vals = xBuf.Get<T>();
        auto tmpCnt = pairBufA.Get<int32_t>();
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padH{false, 0, 0, 0};
        const DataCopyExtParams rdH{1, static_cast<uint32_t>(size * 4U), 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[myRow * p->classes], rdX, padX);
        Wait<HardEvent::MTE2_V>();
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) {
            x32 = vals.template ReinterpretCast<float>();
        } else {
            x32 = x32Buf.Get<float>();
            CastXToFp32(x32, vals, size);
            PipeBarrier<PIPE_V>();
        }
        auto tmpCntB = pairBufB.Get<int32_t>();
        uint32_t w = 1U;
        for (; w + 1U <= kStop; w += 2U) {
            Wait<HardEvent::V_MTE2>();
            DataCopyPad(tmpCnt, wsHist[(rowFirstId + uint64_t(w)) * histSlotElems], rdH, padH);
            DataCopyPad(tmpCntB, wsHist[(rowFirstId + uint64_t(w + 1U)) * histSlotElems], rdH, padH);
            Wait<HardEvent::MTE2_V>();
            Add(tmpCnt, tmpCnt, tmpCntB, size);
            PipeBarrier<PIPE_V>();
            Add(cnt, cnt, tmpCnt, size);
            PipeBarrier<PIPE_V>();
        }
        if (w <= kStop) {
            Wait<HardEvent::V_MTE2>();
            DataCopyPad(tmpCnt, wsHist[(rowFirstId + uint64_t(w)) * histSlotElems], rdH, padH);
            Wait<HardEvent::MTE2_V>();
            Add(cnt, cnt, tmpCnt, size);
            PipeBarrier<PIPE_V>();
        }
        Wait<HardEvent::V_MTE3>();
        EmitCountsRange(myRow, 0ULL, cnt, size);
        auto sortA = pairBufA.Get<float>();
        auto sortB = pairBufB.Get<float>();
        auto swork = sumWorkBuf.Get<float>();
        auto maskTmp = GetMask();
        auto keyBuf = sortB;
        Cast(maskTmp, cnt, RoundMode::CAST_NONE, size);
        Adds(keyBuf, x32, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Mins(maskTmp, maskTmp, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Sub(keyBuf, keyBuf, maskTmp, size);
        auto wU32 = cnt.template ReinterpretCast<uint32_t>();
        if (size < sizePad64) {
            Wait<HardEvent::V_S>();
            for (uint32_t i = size; i < sizePad64; ++i) {
                keyBuf.SetValue(i, -3.4028234e38f);
                wU32.SetValue(i, 0U);
            }
            Wait<HardEvent::S_V>();
        } else {
            PipeBarrier<PIPE_V>();
        }
        const bool inA = SortPairs32(sortA, sortB, keyBuf, wU32, sizePad64);
        Wait<HardEvent::MTE3_S>();
        Wait<HardEvent::S_V>();
        auto sortedF = inA ? sortA : sortB;
        auto otherP = inA ? sortB : sortA;
        return EvalSortedRowVec(sortedF, otherP, cnt, x32, swork, size, sizePad64, outPartSum);
    }
    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp, GM_ADDR wp,
                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn) {
        pipe = pipeIn;
        p = plan;
        const uint32_t id = GetBlockIdx();
        uint32_t workers = static_cast<uint32_t>(p->cores);
        if (id >= workers) return;
        tile = static_cast<uint32_t>(p->tile);
        pairStride = tile;
        stageCounts = false;
        slottedStage = false;
        boundaryStage = false;
        hasSortWs = false;
        mySortSlot = 0;
        myCountStageBase = 0;
        myRowStart = 0;
        countSlotElems = 0;
        x.SetGlobalBuffer((__gm__ T*)xp);
        labels.SetGlobalBuffer((__gm__ int32_t*)tp);
        counts.SetGlobalBuffer((__gm__ int32_t*)cp);
        if constexpr (sizeof(T) == 4) y32.SetGlobalBuffer((__gm__ float*)yp);
        else y16.SetGlobalBuffer((__gm__ uint16_t*)yp);
        bool earlyDirectBatch = false;
        if (workers == 1 && p->rows >= 1 && p->rows <= 255 && p->classes >= 16 && p->classes <= 2048 &&
            p->labels > 0 && p->rows * p->classes <= 2048 && p->rows * p->labels <= 2048) {
            earlyDirectBatch = true;
        }
        const bool cpUnaligned = (workers > 1) ? ((reinterpret_cast<uint64_t>(cp) & 31ULL) != 0ULL) : false;
        const bool compactY = !p->reduction && workers > 1U && workers <= p->rows &&
            p->classes >= 32ULL && p->classes <= 512ULL && !(p->classes % 8ULL);
        const bool compact = compactY || (workers > 1U && workers <= p->rows && p->reduction &&
            p->classes >= 32ULL && p->classes <= 4096ULL && (!(p->classes % 8ULL) ||
            (p->rows >= 8ULL && p->classes <= 512ULL && !(p->classes % 4ULL))));
        if (compact) {
            slotWords = 8U;
            if (cpUnaligned || (!compactY && wp == nullptr)) {
                if (id != 0U) return;
                workers = 1U;
            }
        }
        const bool ypUnaligned = (workers > 1 && !p->reduction) ? ((reinterpret_cast<uint64_t>(yp) & 31ULL) != 0ULL) : false;
        constexpr uint64_t yRowUnit = 32ULL / sizeof(T);
        const uint64_t groupsY = (p->rows + yRowUnit - 1ULL) / yRowUnit;
        const bool hostDirectY = (workers > 1 && !p->reduction && uint64_t(workers) <= p->rows &&
                                  p->rows >= 2ULL * yRowUnit && uint64_t(workers) <= groupsY);
        uint64_t countRowUnit = 1ULL;
        bool useFullSlotted = false;
        bool needSlottedStage = false;
        if (workers > 1) {
            if (hostDirectY) {
                if (cpUnaligned || ypUnaligned) {
                    workers = 1;
                    if (id >= workers) return;
                } else {
                    countRowUnit = yRowUnit;
                }
            } else {
                const uint64_t rawCountRowUnit = 32ULL / Gcd64(32ULL, p->classes * 4ULL);
                const uint64_t rawGroups = (p->rows + rawCountRowUnit - 1ULL) / rawCountRowUnit;
                const uint64_t workDiv = (p->reduction == 0) ? ((p->classes >= 128ULL) ? 256ULL : 128ULL) : 64ULL;
                const uint64_t maxByWork = ((p->rows * p->classes) / workDiv > 1ULL) ? ((p->rows * p->classes) / workDiv) : 1ULL;
                uint64_t targetW = static_cast<uint64_t>(workers);
                if (p->rows < targetW) targetW = p->rows;
                if (maxByWork < targetW) targetW = maxByWork;
                const bool canStageCounts = (wp != nullptr);
                const uint64_t minWorkerElems = (uint64_t(workers) > p->rows) ? p->classes : ((p->rows / uint64_t(workers)) * p->classes);
                useFullSlotted = (p->rows * p->classes <= 1048576ULL && minWorkerElems < 768ULL);
                const bool rawLimitsParallel = !compact && (rawCountRowUnit > 1ULL) &&
                    ((workers > p->rows) || (rawGroups * 2ULL <= targetW));
                needSlottedStage = (canStageCounts && (rawLimitsParallel || cpUnaligned));
                if (wp == nullptr || (cpUnaligned && !canStageCounts)) {
                    workers = 1;
                }
                if (id >= workers) return;
                countRowUnit = (canStageCounts && rawLimitsParallel) ? 1ULL : rawCountRowUnit;
            }
        }
        const bool intraRow = (workers > 1 && workers > p->rows);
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
        if (earlyDirectBatch) {
            maxB = static_cast<uint32_t>(p->rows);
        } else if (!intraRow && p->classes >= 16 && p->classes <= 512 && p->labels > 0 && p->labels <= 2048) {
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
        const bool useBatchRows = (maxB >= 2U) || earlyDirectBatch;
        const bool useTinyBatch = (!earlyDirectBatch) && (maxTinyB >= 1U);
        uint32_t bufElems = 0U;
        if (earlyDirectBatch) {
            const uint32_t rows = static_cast<uint32_t>(p->rows);
            const uint32_t count = rows * classes32;
            const uint32_t labelsCount = rows * label32;
            const uint32_t strideElems = rows * cStride32;
            const uint32_t stridePad32 = (strideElems + 31U) / 32U * 32U;
            bufElems = stridePad32;
            pairStride = stridePad32;
            pipe->InitBuffer(countsBuf, (count * 4 + 31) / 32 * 32);
            pipe->InitBuffer(xBuf, strideElems * sizeof(T));
            if constexpr (sizeof(T) == 2) pipe->InitBuffer(x32Buf, strideElems * 4);
            pipe->InitBuffer(labelsBuf, (labelsCount * 4 + 31) / 32 * 32);
            pipe->InitBuffer(pairBufA, stridePad32 * 2U * 4U);
            pipe->InitBuffer(pairBufB, stridePad32 * 2U * 4U);
            pipe->InitBuffer(sumWorkBuf, 9088 * 4);
            pipe->InitBuffer(outBuf, (rows * sizeof(T) + 31) / 32 * 32);
            if (cStride32 <= 2040U && rows >= 2U) {
                const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
                pipe->InitBuffer(brcBuf, rowsPad * 16U * 4U);
            }
            if (classes32 >= 32U) { scanOffStride = 512U; pipe->InitBuffer(scanOffBuf, scanOffStride * 3U * 4U); }
        } else {
            const uint32_t batchElems = useBatchRows ? (maxB * cStride32) : (useTinyBatch ? (maxTinyB * classes32) : 0U);
            const uint32_t rawBufElems = (batchElems > tile) ? batchElems : tile;
            bufElems = (rawBufElems >= 64U) ? ((rawBufElems + 63U) / 64U * 64U) : ((rawBufElems >= 32U) ? ((rawBufElems + 31U) / 32U * 32U) : rawBufElems);
            pairStride = bufElems;
            const uint32_t effB = useBatchRows ? maxB : maxTinyB;
            const uint32_t labelElems = ((useBatchRows || useTinyBatch) && effB * label32 > kLabelChunk) ? (effB * label32) : kLabelChunk;
            pipe->InitBuffer(countsBuf, bufElems * 4);
            pipe->InitBuffer(xBuf, (bufElems * sizeof(T) + 31) / 32 * 32);
            if constexpr (sizeof(T) == 2) pipe->InitBuffer(x32Buf, bufElems * 4);
            pipe->InitBuffer(labelsBuf, (labelElems * 4U + 31U) & ~31U);
            pipe->InitBuffer(pairBufA, (bufElems + 8U) * 2U * 4U);
            pipe->InitBuffer(pairBufB, bufElems * 2U * 4U);
            pipe->InitBuffer(sumWorkBuf, (useBatchRows ? 9088U : 1792U) * 4);
            const uint32_t outBytes = ((useBatchRows || useTinyBatch) && effB * sizeof(T) > 512U) ? ((effB * sizeof(T) + 31U) / 32U * 32U) : 512U;
            pipe->InitBuffer(outBuf, outBytes);
            if (useBatchRows && cStride32 <= 2040U) {
                const uint32_t rowsPad = (maxB + 7U) / 8U * 8U;
                pipe->InitBuffer(brcBuf, rowsPad * 16U * 4U);
            }
            if (classes32 >= 32U) { scanOffStride = (classes32 > 512U) ? 1024U : 512U; pipe->InitBuffer(scanOffBuf, scanOffStride * 3U * 4U); }
        }
        const uint64_t divisor = p->classes ? p->classes : 1;
        const float invDiv = 1.0f / static_cast<float>(static_cast<int32_t>(divisor));
        uint64_t ySlotElems = 0;
        uint64_t baseG = 1, extraG = 0;
        uint64_t rStart = 0, rEnd = p->rows;
        uint32_t subWorkers = 1, subId = 0;
        bool directYNoSync = (workers == 1);
        if (workers > 1) {
            uint64_t yWsBytes = 0ULL;
            uint64_t countsStageBytes = 0ULL;
            if (!hostDirectY) {
                yWsBytes = uint64_t(workers) * slotWords * 4ULL;
                if (!p->reduction && !intraRow) {
                    const uint64_t alignY = compactY ? 32ULL : 512ULL;
                    const uint64_t ySlotBytes = ((maxRowsPerCore * sizeof(T)) + alignY - 1ULL) / alignY * alignY;
                    ySlotElems = ySlotBytes / sizeof(T);
                    yWsBytes = uint64_t(workers) * ySlotBytes;
                }
                wsSlots.SetGlobalBuffer((__gm__ uint32_t*)wp);
                if constexpr (sizeof(T) == 4) wsY32.SetGlobalBuffer((__gm__ float*)wp);
                else wsY16.SetGlobalBuffer((__gm__ uint16_t*)wp);
                if (useFullSlotted) {
                    if (intraRow) countsStageBytes = p->rows * (((p->classes * 4ULL + 511ULL) / 512ULL) * 512ULL);
                    else countsStageBytes = uint64_t(workers) * (((maxRowsPerCore * p->classes * 4ULL + 511ULL) / 512ULL) * 512ULL);
                } else {
                    countsStageBytes = uint64_t(workers) * 1536ULL;
                }
                if (compact) countsStageBytes = 0ULL;
                if (needSlottedStage) {
                    stageCounts = true;
                    wsCounts.SetGlobalBuffer((__gm__ int32_t*)(wp + yWsBytes));
                    if (useFullSlotted) {
                        slottedStage = true;
                        if (intraRow) countSlotElems = ((p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                        else countSlotElems = ((maxRowsPerCore * p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                    } else {
                        boundaryStage = true;
                    }
                }
                if (intraRow && (uint64_t(workers) / p->rows) >= 4ULL && p->classes >= 64ULL &&
                    p->classes <= 4096ULL && p->labels >= 1024ULL && wp != nullptr) {
                    hasHistWs = true;
                    histSlotElems = ((p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                    uint64_t sortWsBytesLoc = 0ULL;
                    if (p->classes > 4096ULL && p->classes <= 16384ULL) {
                        const uint64_t nTilesWs = (p->classes + 4095ULL) / 4096ULL;
                        sortWsBytesLoc = p->rows * nTilesWs * 32768ULL;
                    }
                    const uint64_t histBaseBytes = yWsBytes + countsStageBytes + sortWsBytesLoc;
                    wsHist.SetGlobalBuffer((__gm__ int32_t*)(wp + histBaseBytes));
                    wsHistMeta.SetGlobalBuffer((__gm__ int32_t*)(wp + histBaseBytes + uint64_t(workers) * histSlotElems * 4ULL));
                }
            }
            if (p->classes > 4096ULL && p->classes <= 16384ULL && wp != nullptr) {
                hasSortWs = true;
                const uint64_t nTilesWs = (p->classes + 4095ULL) / 4096ULL;
                const uint64_t sortBaseBytes = hostDirectY ? 0ULL : (yWsBytes + countsStageBytes);
                wsSort.SetGlobalBuffer((__gm__ float*)(wp + sortBaseBytes));
                const uint64_t writerIdx = intraRow ? (uint64_t(id) / (workers / p->rows)) : uint64_t(id);
                mySortSlot = writerIdx * nTilesWs * 8192ULL;
            }
            if (intraRow) {
                subWorkers = workers / static_cast<uint32_t>(p->rows);
                const uint64_t myRow = id / subWorkers;
                subId = id % subWorkers;
                rStart = myRow;
                rEnd = myRow + 1ULL;
                myRowStart = myRow;
                myCountStageBase = myRow * countSlotElems;
                myEStart = myRow * p->classes;
                myEEnd = myEStart + p->classes;
                myBoundSlot = myRow * 384ULL;
                if (boundaryStage) ComputeBoundaryRange(reinterpret_cast<uint64_t>(cp), myEStart, myEEnd, myIntStart, myIntEnd);
            } else {
                const uint64_t totalGroups = (p->rows + countRowUnit - 1) / countRowUnit;
                baseG = totalGroups / workers;
                extraG = totalGroups % workers;
                const uint64_t gStart = id * baseG + (id < extraG ? id : extraG);
                const uint64_t gCount = baseG + (id < extraG ? 1 : 0);
                rStart = gStart * countRowUnit;
                rEnd = (gStart + gCount) * countRowUnit;
                if (rStart > p->rows) rStart = p->rows;
                if (rEnd > p->rows) rEnd = p->rows;
                myRowStart = rStart;
                myCountStageBase = uint64_t(id) * countSlotElems;
                myEStart = rStart * p->classes;
                myEEnd = rEnd * p->classes;
                myBoundSlot = uint64_t(id) * 384ULL;
                if (boundaryStage) ComputeBoundaryRange(reinterpret_cast<uint64_t>(cp), myEStart, myEEnd, myIntStart, myIntEnd);
                const bool ypAligned = (reinterpret_cast<uint64_t>(yp) & 31ULL) == 0ULL;
                const bool ySplitAligned = ((baseG * countRowUnit) % yRowUnit == 0ULL) &&
                                           (extraG == 0ULL || (((baseG + 1ULL) * countRowUnit) % yRowUnit == 0ULL));
                directYNoSync = (!p->reduction && !stageCounts && ypAligned && ySplitAligned);
            }
        } else if (p->classes > 4096ULL && p->classes <= 16384ULL && wp != nullptr) {
            hasSortWs = true;
            wsSort.SetGlobalBuffer((__gm__ float*)wp);
            mySortSlot = 0ULL;
        }
        float workerSum = 0.0f;
        bool workerExact = false;
        if constexpr (kPath == 1U) {
            const bool writeYWs = (workers > 1) && (!directYNoSync);
            for (uint64_t r0 = rStart; r0 < rEnd; r0 += maxB) {
                const uint32_t cr = (rEnd - r0 < maxB) ? static_cast<uint32_t>(rEnd - r0) : maxB;
                ProcessBatchChunk(r0, cr, classes32, label32, cStride32, earlyDirectBatch, writeYWs,
                                  writeYWs ? (uint64_t(id) * ySlotElems + (r0 - rStart)) : 0ULL,
                                  workerSum, workerExact);
            }
            if (earlyDirectBatch) return;
            if (workers > 1 && p->reduction) WriteFastSlot(id, workerSum, workerExact);
        } else {
            bool ranTiny = false;
            if constexpr (kPath == 0U) {
                if (useTinyBatch) {
                    const bool writeYWs = (workers > 1) && (!directYNoSync);
                    for (uint64_t r0 = rStart; r0 < rEnd; r0 += maxTinyB) {
                        const uint32_t cr = (rEnd - r0 < maxTinyB) ? static_cast<uint32_t>(rEnd - r0) : maxTinyB;
                        ProcessTinyClassChunk(r0, cr, classes32, label32, writeYWs,
                                              writeYWs ? (uint64_t(id) * ySlotElems + (r0 - rStart)) : 0ULL,
                                              workerSum, workerExact);
                    }
                    if (workers > 1 && p->reduction) WriteFastSlot(id, workerSum, workerExact);
                    ranTiny = true;
                }
            }
            if (!ranTiny) {
            bool handledParHist = false;
            if constexpr (kPath == 0U) {
                if (intraRow && hasHistWs) {
                    float partSum = 0.0f;
                    const bool okH = RunParHistIntraRow(id, rStart, subId, subWorkers, partSum, handledParHist);
                    if (handledParHist) {
                        workerSum = okH ? partSum : 0.0f;
                        workerExact = !okH;
                    }
                }
            }
            if (!handledParHist) {
                constexpr uint32_t outCap = 512U / sizeof(T);
                const bool packWsY = (!intraRow && !p->reduction && (workers > 1U || (rEnd - rStart) > 1ULL));
                uint32_t buffered = 0;
                uint64_t bufOffset = 0;
                uint32_t pendingBits = 0U;
                auto outF32 = outBuf.Get<float>();
                auto outU16 = outBuf.Get<uint16_t>();
                auto outU64 = outBuf.Get<uint64_t>();
                auto outU32 = outBuf.Get<uint32_t>();
                for (uint64_t r = rStart; r < rEnd; ++r) {
                    float rSum = 0.0f;
                    const bool ok = RowFast(r, rSum, true, subId, subWorkers);
                    if (intraRow) {
                        workerSum = ok ? rSum : 0.0f;
                        workerExact = !ok;
                    } else if (!p->reduction) {
                        uint32_t bits = 0;
                        const float val = ok ? (rSum * invDiv) : 0.0f;
                        if (ok && Finite(val) && !Near16Tie(val)) {
                            bits = FloatToOutBits(val);
                        } else {
                            MarginSum one{};
                            RowExact(r, one, !ok);
                            bits = Result(one, divisor);
                        }
                        if (!packWsY) {
                            StoreBits(r, bits);
                        } else {
                            if constexpr (sizeof(T) == 4) {
                                if ((buffered & 1U) == 0U) {
                                    pendingBits = bits;
                                    ++buffered;
                                    if (r + 1ULL == rEnd || buffered == outCap) {
                                        FloatWord v; v.u = bits;
                                        outF32.SetValue(buffered - 1U, v.f);
                                    }
                                } else {
                                    outU64.SetValue(buffered >> 1, static_cast<uint64_t>(pendingBits) | (static_cast<uint64_t>(bits) << 32));
                                    ++buffered;
                                }
                            } else {
                                const uint32_t b16 = bits & 0xffffU;
                                if ((buffered & 1U) == 0U) {
                                    pendingBits = b16;
                                    ++buffered;
                                    if (r + 1ULL == rEnd || buffered == outCap) {
                                        outU16.SetValue(buffered - 1U, static_cast<uint16_t>(b16));
                                    }
                                } else {
                                    outU32.SetValue(buffered >> 1, pendingBits | (b16 << 16));
                                    ++buffered;
                                }
                            }
                            if (buffered == outCap) {
                                if (directYNoSync) {
                                    if constexpr (sizeof(T) == 4) Write(y32[rStart + bufOffset], outF32, buffered);
                                    else Write(y16[rStart + bufOffset], outU16, buffered);
                                } else {
                                    if constexpr (sizeof(T) == 4) Write(wsY32[uint64_t(id) * ySlotElems + bufOffset], outF32, buffered);
                                    else Write(wsY16[uint64_t(id) * ySlotElems + bufOffset], outU16, buffered);
                                }
                                bufOffset += buffered;
                                buffered = 0;
                            }
                        }
                    } else {
                        if (ok) workerSum += rSum;
                        else {
                            workerExact = true;
                            MarginSum dummy{};
                            RowExact(r, dummy, true);
                        }
                    }
                }
                DrainRowFastMte3();
                if (packWsY && buffered) {
                    if (directYNoSync) {
                        if constexpr (sizeof(T) == 4) Write(y32[rStart + bufOffset], outF32, buffered);
                        else Write(y16[rStart + bufOffset], outU16, buffered);
                    } else {
                        if constexpr (sizeof(T) == 4) Write(wsY32[uint64_t(id) * ySlotElems + bufOffset], outF32, buffered);
                        else Write(wsY16[uint64_t(id) * ySlotElems + bufOffset], outU16, buffered);
                    }
                }
            }
            if (workers > 1 && (intraRow || p->reduction)) {
                WriteFastSlot(id, workerSum, workerExact);
            }
            }
        }
        if (workers == 1) {
            if (p->reduction) {
                const uint64_t finalDiv = p->reduction == 1 ? divisor * p->rows : divisor;
                const float val = finalDiv ? (workerSum / static_cast<float>(static_cast<int64_t>(finalDiv))) : 0.0f;
                if (!workerExact && p->rows > 0 && p->classes > 0 && Finite(val) && !Near16Tie(val)) {
                    StoreBits(0, FloatToOutBits(val));
                } else {
                    MarginSum exact{};
                    for (uint64_t r = 0; r < p->rows; ++r) RowExact(r, exact, false);
                    StoreBits(0, Result(exact, finalDiv));
                }
            }
            return;
        }
        if (!intraRow && directYNoSync) return;
        SyncAll<true>();
        const uint64_t fBase = intraRow ? 1ULL : baseG;
        const uint64_t fExtra = intraRow ? 0ULL : extraG;
        const uint64_t fUnit = intraRow ? 1ULL : countRowUnit;
        if (boundaryStage) FlushBoundaryCounts(id, workers, cp, intraRow, fBase, fExtra, fUnit);
        else if (stageCounts) CopyStagedCountsSlotted(id, workers, cp, intraRow, fBase, fExtra, fUnit);
        if (!p->reduction) {
            if (!intraRow) {
                ParallelGatherYFromWs(id, workers, yp, ySlotElems, baseG, extraG, countRowUnit, bufElems, useBatchRows ? 9088U : 1792U);
            } else if (id == 0) {
                const bool readAllSlots = workers <= tile / kFastPayloadWords;
                auto slots = pairBufB.Get<uint32_t>();
                if (readAllSlots) ReadFastSlots(slots, 0, workers);
                for (uint64_t r = 0; r < p->rows; ++r) {
                    const uint32_t firstSlot = static_cast<uint32_t>(r) * subWorkers;
                    float rSum = 0.0f;
                    bool exactNeeded = false;
                    if (readAllSlots) SumFastSlots(slots[firstSlot * kFastPayloadWords], subWorkers, rSum, exactNeeded);
                    else GatherFastSlots(firstSlot, subWorkers, rSum, exactNeeded);
                    const float val = rSum * invDiv;
                    if (!exactNeeded && Finite(val) && !Near16Tie(val)) {
                        StoreBits(r, FloatToOutBits(val));
                    } else {
                        const bool saved = stageCounts; stageCounts = false;
                        MarginSum one{}; RowExact(r, one, false); stageCounts = saved;
                        StoreBits(r, Result(one, divisor));
                    }
                }
            }
        } else if (id == 0) {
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
};
template<class T>
class SmallTinyLoss {
    TPipe* pipe;
    TBuf<TPosition::VECCALC> countsBuf, xBuf, x32Buf, labelsBuf, workBuf, brcBuf, outBuf;
    GlobalTensor<T> x;
    GlobalTensor<int32_t> labels, counts;
    GlobalTensor<float> y32;
    GlobalTensor<uint16_t> y16;
    const MultilabelMarginLossTilingData* p;
    template<HardEvent e> __aicore__ inline void Wait() {
        const auto id = pipe->FetchEventID(e);
        SetFlag<e>(id);
        WaitFlag<e>(id);
    }
    __aicore__ inline bool Finite(float xval) const {
        FloatWord v; v.f = xval;
        return (v.u & 0x7f800000U) != 0x7f800000U;
    }
    __aicore__ inline uint32_t Result(const MarginSum& s, uint64_t divisor) const {
        if constexpr (sizeof(T) == 4) return s.Rounded(divisor, 23, 127);
        return p->bf16 ? s.Rounded(divisor, 7, 127) : s.Rounded(divisor, 10, 15);
    }
    __aicore__ inline uint32_t Narrow(float val) const {
        if (p->bf16) { FloatWord v; v.f = val; return (v.u + 0x7fffU + ((v.u >> 16) & 1U)) >> 16; }
        half h = static_cast<half>(val);
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h));
    }
    __aicore__ inline void StoreOut(LocalTensor<float> out32, LocalTensor<uint16_t> out16, uint32_t idx, uint32_t bits) const {
        if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(idx, v.f); }
        else out16.SetValue(idx, static_cast<uint16_t>(bits));
    }
    __aicore__ inline void ExactRange(LocalTensor<T> vals, LocalTensor<int32_t> cnt,
                                      uint32_t rBegin, uint32_t rEnd, uint32_t classes, uint32_t cStride,
                                      MarginSum& sum) const {
        float otherReg[256];
        for (uint32_t r = rBegin; r < rEnd; ++r) {
            const uint32_t cBase = r * classes;
            const uint32_t xBase = r * cStride;
            uint32_t n = 0;
            for (uint32_t ci = 0; ci < classes; ++ci) {
                if (cnt.GetValue(cBase + ci) == 0) {
                    otherReg[n++] = InputValue<T>::Read(vals.GetValue(xBase + ci)) + 1.0f;
                }
            }
            for (uint32_t ci = 0; ci < classes; ++ci) {
                const int32_t w = cnt.GetValue(cBase + ci);
                if (w > 0) {
                    const float score = InputValue<T>::Read(vals.GetValue(xBase + ci));
                    for (uint32_t j = 0; j < n; ++j) {
                        const float d = otherReg[j] - score;
                        if (d > 0.0f) {
                            for (int32_t k = 0; k < w; ++k) sum.AddTerm(d);
                        } else if (d != d) {
                            sum.nan = true;
                        }
                    }
                }
            }
        }
    }
    __aicore__ inline void CastXToFp32Small(LocalTensor<float> dst, LocalTensor<T> src, uint32_t count) const {
        if constexpr (sizeof(T) == 4) {
            (void)dst; (void)src; (void)count;
        } else if (p->bf16) {
            Cast(dst, src.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, count);
        } else {
            Cast(dst, src.template ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
        }
    }
public:
    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,
                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn) {
        pipe = pipeIn;
        p = plan;
        if (GetBlockIdx() != 0U) return;
        const uint32_t rows = static_cast<uint32_t>(p->rows);
        const uint32_t classes = static_cast<uint32_t>(p->classes);
        const uint32_t labelCount = static_cast<uint32_t>(p->labels);
        const uint32_t totalElems = rows * classes;
        const uint32_t totalLabels = rows * labelCount;
        const uint32_t yCount = p->reduction ? 1U : rows;
        x.SetGlobalBuffer((__gm__ T*)xp);
        labels.SetGlobalBuffer((__gm__ int32_t*)tp);
        counts.SetGlobalBuffer((__gm__ int32_t*)cp);
        if constexpr (sizeof(T) == 4) y32.SetGlobalBuffer((__gm__ float*)yp);
        else y16.SetGlobalBuffer((__gm__ uint16_t*)yp);
        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        if (classes < 16U) {
            const uint32_t cntBytes = (totalElems * 4U + 31U) & ~31U;
            const uint32_t xBytes = (totalElems * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;
            const uint32_t lBytes = (totalLabels * 4U + 31U) & ~31U;
            const uint32_t oBytes = (yCount * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;
            pipe->InitBuffer(workBuf, cntBytes + xBytes + lBytes + oBytes);
            auto rawU8 = workBuf.Get<uint8_t>();
            auto cnt = rawU8.template ReinterpretCast<int32_t>();
            auto vals = rawU8[cntBytes].template ReinterpretCast<T>();
            auto ids = rawU8[cntBytes + xBytes].template ReinterpretCast<int32_t>();
            auto out32 = rawU8[cntBytes + xBytes + lBytes].template ReinterpretCast<float>();
            auto out16 = rawU8[cntBytes + xBytes + lBytes].template ReinterpretCast<uint16_t>();
            const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
            const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
            const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
            const DataCopyExtParams rdL{1, static_cast<uint32_t>(totalLabels * 4U), 0, 0, 0};
            DataCopyPad(vals, x, rdX, padX);
            DataCopyPad(ids, labels, rdL, padL);
            Wait<HardEvent::MTE2_S>();
            float totalSum = 0.0f;
            bool needExactAll = false;
            auto ids64 = ids.template ReinterpretCast<uint64_t>();
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            auto vals64 = vals.template ReinterpretCast<uint64_t>();
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t base = row * classes;
                const uint32_t lbase = row * labelCount;
                int32_t cReg[16];
                for (uint32_t j = 0; j < classes; ++j) cReg[j] = 0;
                uint8_t uniq[16];
                uint32_t numT = 0;
                uint32_t j = 0;
                if ((lbase & 1U) != 0U && j < labelCount) {
                    const int32_t label = ids.GetValue(lbase);
                    if (label < 0) j = labelCount;
                    else {
                        const uint32_t ul = static_cast<uint32_t>(label);
                        if (ul < classes) {
                            if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                            cReg[ul] += 1;
                        }
                        j = 1U;
                    }
                }
                for (; j + 2U <= labelCount; j += 2U) {
                    const uint64_t p01 = ids64.GetValue((lbase + j) >> 1);
                    const int32_t k0 = static_cast<int32_t>(p01);
                    if (k0 < 0) { j = labelCount; break; }
                    const uint32_t u0 = static_cast<uint32_t>(k0);
                    if (u0 < classes) {
                        if (cReg[u0] == 0) uniq[numT++] = static_cast<uint8_t>(u0);
                        cReg[u0] += 1;
                    }
                    const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                    if (k1 < 0) { j = labelCount; break; }
                    const uint32_t u1 = static_cast<uint32_t>(k1);
                    if (u1 < classes) {
                        if (cReg[u1] == 0) uniq[numT++] = static_cast<uint8_t>(u1);
                        cReg[u1] += 1;
                    }
                }
                if (j < labelCount) {
                    const int32_t label = ids.GetValue(lbase + j);
                    if (label >= 0) {
                        const uint32_t ul = static_cast<uint32_t>(label);
                        if (ul < classes) {
                            if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                            cReg[ul] += 1;
                        }
                    }
                }
                if (((base & 1U) == 0U) && ((classes & 1U) == 0U)) {
                    for (uint32_t ci = 0; ci < classes; ci += 2U) {
                        const uint64_t p01 = static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci])) |
                                             (static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci + 1U])) << 32);
                        cnt64.SetValue((base + ci) >> 1, p01);
                    }
                } else {
                    for (uint32_t ci = 0; ci < classes; ++ci) cnt.SetValue(base + ci, cReg[ci]);
                }
                float rowSum = 0.0f;
                bool rowFinite = true;
                if (numT > 0 && numT < classes) {
                    float xReg[16];
                    if constexpr (sizeof(T) == 4) {
                        uint32_t xi = 0;
                        if ((base & 1U) != 0U) { xReg[0] = InputValue<T>::Read(vals.GetValue(base)); xi = 1U; }
                        for (; xi + 2U <= classes; xi += 2U) {
                            const uint64_t pack = vals64.GetValue((base + xi) >> 1);
                            FloatWord w0, w1;
                            w0.u = static_cast<uint32_t>(pack);
                            w1.u = static_cast<uint32_t>(pack >> 32);
                            xReg[xi] = w0.f;
                            xReg[xi + 1U] = w1.f;
                        }
                        if (xi < classes) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                    } else {
                        for (uint32_t xi = 0; xi < classes; ++xi) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                    }
                    float otherReg[16];
                    uint32_t n = 0;
                    for (uint32_t ci = 0; ci < classes; ++ci) {
                        if (cReg[ci] == 0) {
                            const float sh = xReg[ci] + 1.0f;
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
                    if (!rowFinite || !Finite(val)) {
                        MarginSum one{};
                        ExactRange(vals, cnt, row, row + 1U, classes, classes, one);
                        StoreOut(out32, out16, row, Result(one, classes));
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
                if (needExactAll || !Finite(val)) {
                    MarginSum total{};
                    ExactRange(vals, cnt, 0U, rows, classes, classes, total);
                    StoreOut(out32, out16, 0U, Result(total, div));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(0U, val);
                    else out16.SetValue(0U, static_cast<uint16_t>(Narrow(val)));
                }
            }
            Wait<HardEvent::S_MTE3>();
            const DataCopyExtParams wrC{1, static_cast<uint32_t>(totalElems * 4U), 0, 0, 0};
            DataCopyPad(counts, cnt, wrC);
            const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};
            if constexpr (sizeof(T) == 4) DataCopyPad(y32, out32, wrY);
            else DataCopyPad(y16, out16, wrY);
            Wait<HardEvent::MTE3_S>();
            return;
        }
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t cStride = (classes <= 64U)
            ? ((classes + blockElems - 1U) / blockElems * blockElems)
            : ((classes + 63U) / 64U * 64U);
        const uint32_t totalStride = rows * cStride;
        const uint32_t totalStridePad = (totalStride + 7U) & ~7U;
        const uint32_t rowsPad = (rows + 7U) & ~7U;
        const uint32_t chunks64 = (cStride > 64U) ? (cStride >> 6) : 1U;
        const uint32_t rowSumElems = ((rows * chunks64 + 63U) & ~63U);
        const uint32_t cntBytes = (totalElems * 4U + 31U) & ~31U;
        const uint32_t xBytes = (totalStride * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;
        const uint32_t x32Bytes = (sizeof(T) == 2) ? (totalStridePad * 4U) : 0U;
        const uint32_t lBytes = (totalLabels * 4U + 31U) & ~31U;
        const uint32_t wBytes = (totalStridePad * 4U + rowSumElems * 2U) * 4U;
        const uint32_t brcBytes = (rows > 1U && cStride <= 64U) ? ((rowsPad * 16U + 64U * rowsPad * 2U) * 4U) : 0U;
        const uint32_t oBytes = (yCount * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;
        pipe->InitBuffer(workBuf, cntBytes + xBytes + x32Bytes + lBytes + wBytes + brcBytes + oBytes);
        auto rawU8 = workBuf.Get<uint8_t>();
        auto cnt = rawU8.template ReinterpretCast<int32_t>();
        auto vals = rawU8[cntBytes].template ReinterpretCast<T>();
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) x32 = vals.template ReinterpretCast<float>();
        else x32 = rawU8[cntBytes + xBytes].template ReinterpretCast<float>();
        const uint32_t offL = cntBytes + xBytes + x32Bytes;
        auto ids = rawU8[offL].template ReinterpretCast<int32_t>();
        const uint32_t offW = offL + lBytes;
        auto shifted = rawU8[offW].template ReinterpretCast<float>();
        const uint32_t offBrc = offW + wBytes;
        const uint32_t offOut = offBrc + brcBytes;
        auto out32 = rawU8[offOut].template ReinterpretCast<float>();
        auto out16 = rawU8[offOut].template ReinterpretCast<uint16_t>();
        auto mask = shifted[totalStridePad];
        auto acc = shifted[totalStridePad * 2U];
        auto work = shifted[totalStridePad * 3U];
        auto rowSumVec = shifted[totalStridePad * 4U];
        auto finSumVec = shifted[totalStridePad * 4U + rowSumElems];
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        if (classes == cStride) {
            const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
            DataCopyPad(vals, x, rdX, padX);
        } else {
            const uint32_t rowBlkElems = (classes + blockElems - 1U) / blockElems * blockElems;
            const uint32_t dstStrideBlk = ((cStride - rowBlkElems) * sizeof(T)) >> 5;
            const DataCopyExtParams rdX2{static_cast<uint16_t>(rows), static_cast<uint32_t>(classes * sizeof(T)), 0, dstStrideBlk, 0};
            DataCopyPad(vals, x, rdX2, padX);
        }
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(totalLabels * 4U), 0, 0, 0};
        DataCopyPad(ids, labels, rdL, padL);
        Duplicate(cnt, int32_t(0), totalElems);
        Duplicate(mask, 1.0f, totalStridePad);
        Duplicate(acc, 0.0f, totalStridePad);
        Wait<HardEvent::MTE2_V>();
        if constexpr (sizeof(T) == 2) {
            CastXToFp32Small(x32, vals, totalStride);
            PipeBarrier<PIPE_V>();
        }
        Adds(shifted, x32, 1.0f, totalStride);
        Wait<HardEvent::MTE2_S>();
        Wait<HardEvent::V_S>();
        uint8_t uniq[2048];
        uint16_t rowOff[64];
        uint8_t rowNumT[64];
        uint32_t uniqTotal = 0;
        uint32_t maxNumT = 0;
        bool anyActive = false;
        auto ids64 = ids.template ReinterpretCast<uint64_t>();
        for (uint32_t row = 0; row < rows; ++row) {
            rowOff[row] = static_cast<uint16_t>(uniqTotal);
            const uint32_t base = row * classes;
            const uint32_t lbase = row * labelCount;
            const uint32_t xbase = row * cStride;
            uint32_t numT = 0;
            uint32_t j = 0;
            if ((lbase & 1U) != 0U && j < labelCount) {
                const int32_t k = ids.GetValue(lbase);
                if (k < 0) j = labelCount;
                else {
                    const uint32_t u = static_cast<uint32_t>(k);
                    if (u < classes) {
                        const int32_t prev = cnt.GetValue(base + u);
                        if (prev == 0) {
                            uniq[uniqTotal++] = static_cast<uint8_t>(u);
                            ++numT;
                            mask.SetValue(xbase + u, 0.0f);
                        }
                        cnt.SetValue(base + u, prev + 1);
                    }
                    j = 1U;
                }
            }
            for (; j + 2U <= labelCount; j += 2U) {
                const uint64_t p01 = ids64.GetValue((lbase + j) >> 1);
                const int32_t k0 = static_cast<int32_t>(p01);
                if (k0 < 0) { j = labelCount; break; }
                const uint32_t u0 = static_cast<uint32_t>(k0);
                if (u0 < classes) {
                    const int32_t prev = cnt.GetValue(base + u0);
                    if (prev == 0) {
                        uniq[uniqTotal++] = static_cast<uint8_t>(u0);
                        ++numT;
                        mask.SetValue(xbase + u0, 0.0f);
                    }
                    cnt.SetValue(base + u0, prev + 1);
                }
                const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                if (k1 < 0) { j = labelCount; break; }
                const uint32_t u1 = static_cast<uint32_t>(k1);
                if (u1 < classes) {
                    const int32_t prev = cnt.GetValue(base + u1);
                    if (prev == 0) {
                        uniq[uniqTotal++] = static_cast<uint8_t>(u1);
                        ++numT;
                        mask.SetValue(xbase + u1, 0.0f);
                    }
                    cnt.SetValue(base + u1, prev + 1);
                }
            }
            if (j < labelCount) {
                const int32_t k = ids.GetValue(lbase + j);
                if (k >= 0) {
                    const uint32_t u = static_cast<uint32_t>(k);
                    if (u < classes) {
                        const int32_t prev = cnt.GetValue(base + u);
                        if (prev == 0) {
                            uniq[uniqTotal++] = static_cast<uint8_t>(u);
                            ++numT;
                            mask.SetValue(xbase + u, 0.0f);
                        }
                        cnt.SetValue(base + u, prev + 1);
                    }
                }
            }
            if (classes < cStride) {
                for (uint32_t ci = classes; ci < cStride; ++ci) {
                    mask.SetValue(xbase + ci, 0.0f);
                    shifted.SetValue(xbase + ci, 0.0f);
                }
            }
            if (numT == classes) numT = 0;
            rowNumT[row] = static_cast<uint8_t>(numT);
            if (numT > 0) {
                anyActive = true;
                if (numT > maxNumT) maxNumT = numT;
            }
        }
        Wait<HardEvent::S_MTE3>();
        const DataCopyExtParams wrC{1, static_cast<uint32_t>(totalElems * 4U), 0, 0, 0};
        DataCopyPad(counts, cnt, wrC);
        bool finiteRows[64];
        for (uint32_t r = 0; r < rows; ++r) finiteRows[r] = true;
        if (anyActive) {
            Wait<HardEvent::S_V>();
            Mul(work, shifted, mask, totalStride);
            PipeBarrier<PIPE_V>();
            if (chunks64 == 1U) {
                WholeReduceSum(finSumVec, work, static_cast<int32_t>(cStride), static_cast<int32_t>(rows),
                               1, 1, static_cast<int32_t>(cStride >> 3));
            } else {
                WholeReduceSum(finSumVec, work, 64, static_cast<int32_t>(rows * chunks64), 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            bool grouped = rows >= 2U && rows <= 8U && cStride > 64U && maxNumT <= 16U;
            for (uint32_t r = 0; grouped && r < rows; ++r) grouped = rowNumT[r] == maxNumT;
            if (grouped) {
                int32_t weights[8];
                for (uint32_t t = 0; t < maxNumT; ++t) {
                    bool weighted = false;
                    for (uint32_t r = 0; r < rows; ++r) {
                        const uint32_t u = uniq[rowOff[r] + t];
                        const uint32_t xbase = r * cStride;
                        const float score = x32.GetValue(xbase + u);
                        if (!Finite(score)) finiteRows[r] = false;
                        weights[r] = cnt.GetValue(r * classes + u);
                        if (weights[r] != 1) weighted = true;
                        Adds(work[xbase], shifted[xbase], Finite(score) ? -score : 0.0f, cStride);
                    }
                    PipeBarrier<PIPE_V>();
                    if (t == 0U && !weighted) {
                        Maxs(acc, work, 0.0f, totalStride);
                        PipeBarrier<PIPE_V>();
                        continue;
                    }
                    Maxs(work, work, 0.0f, totalStride);
                    PipeBarrier<PIPE_V>();
                    if (weighted) {
                        for (uint32_t r = 0; r < rows; ++r) {
                            if (weights[r] == 1) continue;
                            const uint32_t xbase = r * cStride;
                            Muls(work[xbase], work[xbase], static_cast<float>(weights[r]), cStride);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    Add(acc, acc, work, totalStride);
                    PipeBarrier<PIPE_V>();
                }
            } else if (rows == 1U || cStride > 64U || maxNumT > 64U) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t nT = rowNumT[r];
                    if (nT == 0 || !finiteRows[r]) continue;
                    const uint32_t off = rowOff[r];
                    const uint32_t base = r * classes;
                    const uint32_t xbase = r * cStride;
                    for (uint32_t t = 0; t < nT; ++t) {
                        const uint32_t u = uniq[off + t];
                        const float score = x32.GetValue(xbase + u);
                        if (!Finite(score)) { finiteRows[r] = false; break; }
                        const int32_t wu = cnt.GetValue(base + u);
                        Adds(work[xbase], shifted[xbase], -score, classes);
                        PipeBarrier<PIPE_V>();
                        if (t == 0U && wu == 1) {
                            Maxs(acc[xbase], work[xbase], 0.0f, classes);
                            PipeBarrier<PIPE_V>();
                            continue;
                        }
                        Maxs(work[xbase], work[xbase], 0.0f, classes);
                        PipeBarrier<PIPE_V>();
                        if (wu != 1) {
                            const float wf = static_cast<float>(wu);
                            Muls(work[xbase], work[xbase], wf, classes);
                            PipeBarrier<PIPE_V>();
                        }
                        Add(acc[xbase], acc[xbase], work[xbase], classes);
                        PipeBarrier<PIPE_V>();
                    }
                }
            } else {
                auto brcS = rawU8[offBrc].template ReinterpretCast<float>();
                auto brcW = brcS[rowsPad * 8U];
                auto srcSAll = brcS[rowsPad * 16U];
                auto srcWAll = srcSAll[64U * rowsPad];
                bool allW1[64];
                for (uint32_t t = 0; t < maxNumT; ++t) {
                    bool w1 = true;
                    const uint32_t slot = t * rowsPad;
                    for (uint32_t r = 0; r < rows; ++r) {
                        if (t < rowNumT[r]) {
                            const uint32_t u = uniq[rowOff[r] + t];
                            const float score = x32.GetValue(r * cStride + u);
                            if (!Finite(score)) {
                                finiteRows[r] = false;
                                srcSAll.SetValue(slot + r, 0.0f);
                                srcWAll.SetValue(slot + r, 0.0f);
                                w1 = false;
                            } else {
                                srcSAll.SetValue(slot + r, -score);
                                const int32_t wu = cnt.GetValue(r * classes + u);
                                if (wu != 1) w1 = false;
                                srcWAll.SetValue(slot + r, static_cast<float>(wu));
                            }
                        } else {
                            srcSAll.SetValue(slot + r, 0.0f);
                            srcWAll.SetValue(slot + r, 0.0f);
                            w1 = false;
                        }
                    }
                    allW1[t] = w1;
                }
                Wait<HardEvent::S_V>();
                const uint8_t bRep = static_cast<uint8_t>(rowsPad >> 3);
                const uint8_t rowBlk = static_cast<uint8_t>(cStride >> 3);
                const BinaryRepeatParams brcAddP{1, 1, 0, rowBlk, rowBlk, 1};
                for (uint32_t t = 0; t < maxNumT; ++t) {
                    const uint32_t slot = t * rowsPad;
                    Brcb(brcS, srcSAll[slot], bRep, BrcbRepeatParams{1, 8});
                    if (!allW1[t]) Brcb(brcW, srcWAll[slot], bRep, BrcbRepeatParams{1, 8});
                    PipeBarrier<PIPE_V>();
                    Add(work, shifted, brcS, cStride, static_cast<uint8_t>(rows), brcAddP);
                    PipeBarrier<PIPE_V>();
                    if (t == 0U && allW1[t]) {
                        Maxs(acc, work, 0.0f, totalStride);
                        PipeBarrier<PIPE_V>();
                        continue;
                    }
                    Maxs(work, work, 0.0f, totalStride);
                    PipeBarrier<PIPE_V>();
                    if (!allW1[t]) {
                        Mul(work, work, brcW, cStride, static_cast<uint8_t>(rows), brcAddP);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(acc, acc, work, totalStride);
                    PipeBarrier<PIPE_V>();
                }
            }
            Mul(acc, acc, mask, totalStride);
            PipeBarrier<PIPE_V>();
            if (chunks64 == 1U) {
                WholeReduceSum(rowSumVec, acc, static_cast<int32_t>(cStride), static_cast<int32_t>(rows),
                               1, 1, static_cast<int32_t>(cStride >> 3));
            } else {
                WholeReduceSum(rowSumVec, acc, 64, static_cast<int32_t>(rows * chunks64), 1, 1, 8);
            }
            Wait<HardEvent::V_S>();
        }
        float totalSum = 0.0f;
        bool needExactAll = false;
        for (uint32_t r = 0; r < rows; ++r) {
            float rSum = 0.0f;
            if (anyActive && rowNumT[r] > 0) {
                float fSum = 0.0f;
                for (uint32_t c64 = 0; c64 < chunks64; ++c64) {
                    fSum += finSumVec.GetValue(r * chunks64 + c64);
                    rSum += rowSumVec.GetValue(r * chunks64 + c64);
                }
                if (!Finite(fSum)) finiteRows[r] = false;
            }
            const bool rOk = finiteRows[r] && Finite(rSum);
            if (!rOk) needExactAll = true;
            if (!p->reduction) {
                const float val = rSum * invC;
                if (!rOk || !Finite(val)) {
                    MarginSum one{};
                    ExactRange(vals, cnt, r, r + 1U, classes, cStride, one);
                    StoreOut(out32, out16, r, Result(one, classes));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(r, val);
                    else out16.SetValue(r, static_cast<uint16_t>(Narrow(val)));
                }
            } else {
                totalSum += rSum;
            }
        }
        if (p->reduction) {
            const uint64_t div = p->reduction == 1 ? uint64_t(rows) * classes : uint64_t(classes);
            const float val = totalSum / static_cast<float>(static_cast<int64_t>(div));
            if (needExactAll || !Finite(val)) {
                MarginSum total{};
                ExactRange(vals, cnt, 0U, rows, classes, cStride, total);
                StoreOut(out32, out16, 0U, Result(total, div));
            } else {
                if constexpr (sizeof(T) == 4) out32.SetValue(0U, val);
                else out16.SetValue(0U, static_cast<uint16_t>(Narrow(val)));
            }
        }
        Wait<HardEvent::MTE3_S>();
        Wait<HardEvent::S_MTE3>();
        const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};
        if constexpr (sizeof(T) == 4) DataCopyPad(y32, out32, wrY);
        else DataCopyPad(y16, out16, wrY);
        Wait<HardEvent::MTE3_S>();
    }
};
}
template<uint32_t schMode>
__global__ __aicore__ void kernelA(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                                   GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, p, tiling);
    if constexpr (schMode == 3) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        if (NSA::RawSmallTiny<float>(x, target, y, is_target, p)) return;
#endif
        AscendC::TPipe pipe;
        NSA::SmallTinyLoss<float> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == 4) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        if (NSA::RawSmallTiny<half>(x, target, y, is_target, p)) return;
#endif
        AscendC::TPipe pipe;
        NSA::SmallTinyLoss<half> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == 5) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        if (NSA::RawSmallTiny<uint16_t>(x, target, y, is_target, p)) return;
#endif
        AscendC::TPipe pipe;
        NSA::SmallTinyLoss<uint16_t> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == 6) {
        AscendC::TPipe pipe;
        NSA::MultilabelMarginLoss<float, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 7) {
        AscendC::TPipe pipe;
        NSA::MultilabelMarginLoss<half, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 8) {
        AscendC::TPipe pipe;
        NSA::MultilabelMarginLoss<uint16_t, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 9) {
        AscendC::TPipe pipe;
        NSA::MultilabelMarginLoss<float, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 10) {
        AscendC::TPipe pipe;
        NSA::MultilabelMarginLoss<half, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 11) {
        AscendC::TPipe pipe;
        NSA::MultilabelMarginLoss<uint16_t, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 1) {
        AscendC::TPipe pipe;
        NSA::MultilabelMarginLoss<float, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 2) {
        AscendC::TPipe pipe;
        NSA::MultilabelMarginLoss<uint16_t, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else {
        AscendC::TPipe pipe;
        NSA::MultilabelMarginLoss<half, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    }
}

namespace hostB{static uint64_t Gcd64(uint64_t a, uint64_t b)
{
    while (b) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}
Plan run(uint64_t n,uint64_t c,uint64_t k,int mode,uint64_t elemSize,uint32_t cores){
 uint64_t ub=196608;
    const uint64_t capacity = std::min<uint64_t>(4096, (ub > 8192 ? ub - 8192 : ub / 2) / 32 / 8 * 8);
    const uint64_t tile = std::max<uint64_t>(8, std::min<uint64_t>(capacity, (static_cast<uint64_t>(c) + 7) / 8 * 8));

    const uint64_t un = static_cast<uint64_t>(n);
    const uint64_t uc = static_cast<uint64_t>(c);
    const uint64_t uk = static_cast<uint64_t>(k);
    const uint64_t yRowUnit = 32ULL / elemSize;
    uint64_t workers = 1;
    uint64_t wsSize = 0;
    uint64_t maxRowsHost = un;

    if (un > 0 && uc > 0 && ((un >= 8ULL && uc >= 32ULL && un * uc >= 512ULL) || un * uc > 2048ULL || (un >= 2ULL && uc >= 256ULL) || (un >= 4ULL && uc >= 32ULL && un * uc >= 1024ULL) || (mode == 0 && uc < 32ULL && un >= 2ULL * yRowUnit && un * uc >= 512ULL))) {
        const uint64_t countRowBytes = uc * 4ULL;
        const uint64_t rawCountRowUnit = 32ULL / Gcd64(32ULL, countRowBytes);
        const uint64_t rawGroups = (un + rawCountRowUnit - 1ULL) / rawCountRowUnit;
        const uint64_t workDiv = (mode == 0) ? ((uc >= 128ULL) ? 256ULL : 128ULL) : 64ULL;
        const uint64_t maxByWork = std::max<uint64_t>(1ULL, (un * uc) / workDiv);
        const uint64_t targetWorkers = std::min<uint64_t>({static_cast<uint64_t>(cores), un, maxByWork});
        const uint64_t groupsY = (un + yRowUnit - 1ULL) / yRowUnit;
        const bool useDirectYUnit = (mode == 0) && (un >= 2ULL * yRowUnit) &&
            ((uc >= 32ULL && uc <= 512ULL && groupsY * 2ULL >= targetWorkers) || groupsY >= targetWorkers || (groupsY >= 24ULL && groupsY * 2ULL >= targetWorkers) ||
             (groupsY >= 16ULL && un * uc <= 65536ULL) ||
             (groupsY >= 4ULL && uc < 32ULL && un * uc <= 4096ULL));

        uint64_t effRowUnit = rawCountRowUnit;
        if (useDirectYUnit) {
            effRowUnit = yRowUnit;
            workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groupsY, maxByWork});
        } else {
            const bool rawLimitsParallel = (rawCountRowUnit > 1ULL) &&
                ((un < cores && uc >= 512ULL) || (rawGroups * 2ULL <= targetWorkers));
            effRowUnit = rawLimitsParallel ? 1ULL : rawCountRowUnit;
            if (un < cores && (uc > 4096ULL || (un == 1ULL && uc >= 512ULL)) && effRowUnit == 1ULL) {
                const uint64_t subWorkers = std::min<uint64_t>(cores / un, std::max<uint64_t>(1ULL, uc / 128ULL));
                workers = un * subWorkers;
            } else if (un > effRowUnit) {
                const uint64_t groups = (un + effRowUnit - 1ULL) / effRowUnit;
                workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groups, maxByWork});
            }
        }

        if (mode != 0 && un >= 8ULL && uc >= 32ULL && uc <= 512ULL && !(uc % 4ULL)) {
            effRowUnit = rawCountRowUnit;
            const uint64_t workCores = std::max<uint64_t>(2ULL, (un * uc) / 64ULL);
            workers = std::min<uint64_t>({static_cast<uint64_t>(cores),rawGroups,workCores});
        }
        if (workers > 1ULL) {
            if (workers <= un) {
                const uint64_t groupsH = (un + effRowUnit - 1ULL) / effRowUnit;
                maxRowsHost = ((groupsH + workers - 1ULL) / workers) * effRowUnit;
            } else {
                maxRowsHost = 1ULL;
            }
            const bool intraRow = (workers > un);
            const bool hostDirectY = (mode == 0 && !intraRow && un >= 2ULL * yRowUnit && workers <= groupsY);
            uint64_t sortWsBytes = 0ULL;
            if (uc > 4096ULL && uc <= 16384ULL) {
                const uint64_t nTilesWs = (uc + 4095ULL) / 4096ULL;
                const uint64_t sortWriters = intraRow ? un : workers;
                sortWsBytes = sortWriters * nTilesWs * 32768ULL;
            }
            if (mode == 0 && !hostDirectY && !intraRow && uc >= 32ULL && uc <= 512ULL && !(uc % 8ULL)) {
                wsSize = workers * ((maxRowsHost * elemSize + 31ULL) / 32ULL * 32ULL);
            } else if (mode != 0 && !intraRow && uc >= 32ULL && uc <= 4096ULL &&
                (!(uc % 8ULL) || (un >= 8ULL && uc <= 512ULL && !(uc % 4ULL)))) {
                wsSize = workers * 32ULL;
            } else if (hostDirectY) {
                wsSize = sortWsBytes;
            } else {
                const uint64_t minWorkerElems = intraRow ? uc : ((un / workers) * uc);
                const bool useFullSlotted = (un * uc <= 1048576ULL && minWorkerElems < 768ULL);
                uint64_t yWsBytes = workers * 512ULL;
                uint64_t maxRowsPerCore = 1ULL;
                if (!intraRow) {
                    const uint64_t groups = (un + effRowUnit - 1ULL) / effRowUnit;
                    maxRowsPerCore = ((groups + workers - 1ULL) / workers) * effRowUnit;
                    if (mode == 0) {
                        const uint64_t ySlotBytes = ((maxRowsPerCore * elemSize) + 511ULL) / 512ULL * 512ULL;
                        yWsBytes = workers * ySlotBytes;
                    }
                }
                uint64_t countsStageBytes = 0ULL;
                if (useFullSlotted) {
                    if (intraRow) {
                        const uint64_t rowSlotBytes = ((uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                        countsStageBytes = un * rowSlotBytes;
                    } else {
                        const uint64_t workerSlotBytes = ((maxRowsPerCore * uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                        countsStageBytes = workers * workerSlotBytes;
                    }
                } else {
                    countsStageBytes = workers * 1536ULL;
                }
                uint64_t histWsBytes = 0ULL;
                if (intraRow && (workers / un) >= 4ULL && uc >= 64ULL && uc <= 4096ULL && uk >= 1024ULL) {
                    const uint64_t histSlotBytes = ((uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                    histWsBytes = workers * histSlotBytes + workers * 512ULL;
                }
                wsSize = yWsBytes + countsStageBytes + sortWsBytes + histWsBytes;
            }
        }
    }
    if (workers == 1ULL && uc > 4096ULL && uc <= 16384ULL) {
        const uint64_t nTilesWs = (uc + 4095ULL) / 4096ULL;
        wsSize = nTilesWs * 32768ULL;
    }

    const bool useTinySmallKey = (workers == 1ULL && un >= 1ULL && uc > 0ULL && k > 0 &&
                                  ((uc < 16ULL && un * uc <= 2048ULL && un * uk <= 2048ULL) ||
                                   (uc >= 16ULL && uc <= 256ULL && un <= 64ULL &&
                                    un * uc <= 2048ULL && un * uk <= 2048ULL)));
    bool useFastBatchKey = false;
    if (!useTinySmallKey && un >= 1ULL && uc >= 16ULL && uc <= 512ULL && uk > 0ULL && uk <= 2048ULL && workers <= un) {
        if (workers == 1ULL && un <= 255ULL && un * uc <= 2048ULL && un * uk <= 2048ULL) {
            useFastBatchKey = true;
        } else {
            const uint64_t blockElemsH = 32ULL / elemSize;
            const uint64_t cStrideH = (uc + blockElemsH - 1ULL) / blockElemsH * blockElemsH;
            uint64_t capBH = 2048ULL / cStrideH;
            if (2048ULL / uk < capBH) capBH = 2048ULL / uk;
            if (maxRowsHost < capBH) capBH = maxRowsHost;
            if (128ULL < capBH) capBH = 128ULL;
            if (capBH >= 2ULL) useFastBatchKey = true;
        }
    }
    const bool hostHasParHist = (workers > 1ULL && workers > un && (workers / un) >= 4ULL &&
                                 uc >= 64ULL && uc <= 4096ULL && uk >= 1024ULL);
    const bool useSingleTileRowKey = (!useTinySmallKey && !useFastBatchKey && !hostHasParHist &&
                                      uc >= 16ULL && uc <= tile);
return {workers,wsSize,tile,useTinySmallKey?3:useFastBatchKey?1:useSingleTileRowKey?2:0};}}
namespace NSB {
using namespace AscendC;
union FloatWord { float f; uint32_t u; };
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
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
__aicore__ inline bool RawFinite(float x) {
    FloatWord f; f.f = x;
    return (f.u & 0x7f800000U) != 0x7f800000U;
}
template<class T>
__aicore__ inline void RawStore(__ubuf__ uint8_t* out, uint32_t index, float val, bool bf) {
    if constexpr (sizeof(T) == 4) {
        ((__ubuf__ float*)out)[index] = val;
    } else if (bf) {
        FloatWord f; f.f = val;
        ((__ubuf__ uint16_t*)out)[index] = static_cast<uint16_t>((f.u + 0x7fffU + ((f.u >> 16) & 1U)) >> 16);
    } else {
        ((__ubuf__ half*)out)[index] = static_cast<half>(val);
    }
}
template<class T>
__aicore__ inline bool RawSmallTiny(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,
                                   const MultilabelMarginLossTilingData& p) {
    if (GetBlockIdx() != 0U) return true;
    if (p.cores != 1ULL || !p.rows || p.rows > 16ULL || !p.classes || p.classes > 128ULL ||
        !p.labels || p.labels > 512ULL || p.rows * p.labels > 512ULL || p.rows * p.classes > 512ULL)
        return false;
    const uint32_t rows = static_cast<uint32_t>(p.rows);
    const uint32_t c = static_cast<uint32_t>(p.classes);
    const uint32_t k = static_cast<uint32_t>(p.labels);
    auto x = (__ubuf__ uint8_t*)(arena+256U);
    auto labels = (__ubuf__ uint8_t*)(arena+2304U);
    auto counts = (__ubuf__ uint8_t*)(arena+4352U);
    auto out = (__ubuf__ uint8_t*)(arena+6400U);
    auto ids = (__ubuf__ int32_t*)labels;
    auto cnt = (__ubuf__ int32_t*)counts;
    auto vals = (__ubuf__ T*)x;
    const uint32_t nx = rows * c * static_cast<uint32_t>(sizeof(T));
    const uint32_t ny = (p.reduction ? 1U : rows) * static_cast<uint32_t>(sizeof(T));
    copy_gm_to_ubuf_align_b8(x, (__gm__ uint8_t*)xp, 0, 1, nx, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(labels, (__gm__ uint8_t*)tp, 0, 1, rows * k * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float sum = 0.0f;
    const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(c));
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t base = r * c;
        uint32_t order[16];
        uint32_t used = 0;
        uint32_t clear = 0;
        if (base & 1U) { cnt[base] = 0; ++clear; }
        for (; clear + 1U < c; clear += 2U) ((__ubuf__ uint64_t*)counts)[(base + clear) >> 1] = 0ULL;
        if (clear < c) cnt[base + clear] = 0;
        uint64_t pair = 0ULL;
        for (uint32_t i = 0; i < k; ++i) {
            const uint32_t off = r * k + i;
            int32_t label;
            if (!(off & 1U) && i + 1U < k) {
                pair = ((__ubuf__ uint64_t*)labels)[off >> 1];
                label = static_cast<int32_t>(pair);
            } else if ((off & 1U) && i) label = static_cast<int32_t>(pair >> 32);
            else label = ids[off];
            if (label < 0) break;
            const uint32_t t = static_cast<uint32_t>(label);
            if (t >= c) continue;
            const int32_t w = cnt[base + t];
            if (!w) {
                if (used == 16U) return false;
                order[used++] = t;
            }
            cnt[base + t] = w + 1;
        }
        float loss = 0.0f;
        if (used && used < c) {
            float score[16], weight[16];
            for (uint32_t i = 0; i < used; ++i) {
                score[i] = InputValue<T>::Read(vals[base + order[i]]);
                weight[i] = static_cast<float>(cnt[base + order[i]]);
                if (!RawFinite(score[i])) return false;
            }
            if (c < 16U) {
                float other[16];
                uint32_t n = 0;
                for (uint32_t j = 0; j < c; ++j) {
                    if (cnt[base + j]) continue;
                    const float v = InputValue<T>::Read(vals[base+j]) + 1.0f;
                    if (!RawFinite(v)) return false;
                    other[n++] = v;
                }
                for (uint32_t i = 0; i < used; ++i)
                    for (uint32_t j = 0; j < n; ++j) {
                        const float d = other[j] - score[i];
                        if (d > 0.0f) loss += d * weight[i];
                    }
            } else {
                for (uint32_t start = 0; start < c; start += 64U) {
                    float partial = 0.0f;
                    uint64_t packedX = 0ULL;
                    for (uint32_t j = start; j < c && j < start + 64U; ++j) {
                        float v;
                        if constexpr (sizeof(T) == 4) {
                            if (!(c & 1U)) {
                                if (!(j & 1U)) packedX = ((__ubuf__ uint64_t*)x)[(base + j) >> 1];
                                FloatWord word;
                                word.u = static_cast<uint32_t>(packedX >> ((j & 1U) * 32U));
                                v = word.f + 1.0f;
                            } else v = InputValue<T>::Read(vals[base+j]) + 1.0f;
                        } else if (p.bf16 && !(c & 3U)) {
                            if (!(j & 3U)) packedX = ((__ubuf__ uint64_t*)x)[(base + j) >> 2];
                            v = InputValue<uint16_t>::Read(static_cast<uint16_t>(packedX >> ((j & 3U) * 16U))) + 1.0f;
                        } else v = InputValue<T>::Read(vals[base+j]) + 1.0f;
                        if (cnt[base+j]) continue;
                        if (!RawFinite(v)) return false;
                        float acc = 0.0f;
                        for (uint32_t i = 0; i < used; ++i) {
                            const float d = v - score[i];
                            if (d > 0.0f) acc += d * weight[i];
                        }
                        partial += acc;
                    }
                    loss += partial;
                }
            }
        }
        if (!RawFinite(loss)) return false;
        if (!p.reduction) RawStore<T>(out, r, loss * invC, p.bf16 != 0U);
        else sum += loss;
    }
    if (p.reduction) {
        if (!RawFinite(sum)) return false;
        const int32_t div = static_cast<int32_t>(p.reduction == 1ULL ? rows * c : c);
        RawStore<T>(out, 0U, sum / static_cast<float>(div), p.bf16 != 0U);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)cp, counts, 0, 1, rows * c * 4U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)yp, out, 0, 1, ny, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return true;
}
#endif
template<class T, uint32_t kPath = 0U>
class MultilabelMarginLoss {
    static constexpr uint32_t kLabelChunk = 1024;
    template<class A, class B> struct IsSameType { static constexpr bool k = false; };
    template<class A> struct IsSameType<A, A> { static constexpr bool k = true; };
    TPipe* pipe;
    TBuf<TPosition::VECCALC> countsBuf, labelsBuf, xBuf, x32Buf, pairBufA, pairBufB, sumWorkBuf, outBuf, brcBuf, scanOffBuf;
    GlobalTensor<T> x;
    GlobalTensor<int32_t> labels, counts, wsCounts;
    GlobalTensor<float> wsSort;
    GlobalTensor<int32_t> wsHist, wsHistMeta;
    bool hasHistWs = false;
    uint64_t histSlotElems = 0;
    bool cntZeroed = false;
    bool hasSortWs;
    uint64_t mySortSlot;
    GlobalTensor<uint16_t> y16, wsY16;
    GlobalTensor<float> y32, wsY32;
    GlobalTensor<uint32_t> wsSlots;
    const MultilabelMarginLossTilingData* p;
    uint32_t tile;
    uint32_t pairStride;
    uint32_t rowFastProbe = 256U;
    bool rowFastMte3Pending = false;
    bool batchCntZeroed = false;
    uint8_t scanOffLevel = 0U;
    uint32_t scanOffStride = 1024U;
    __aicore__ inline void DrainRowFastMte3() {
        if (rowFastMte3Pending) {
            Wait<HardEvent::MTE3_S>();
            rowFastMte3Pending = false;
        }
    }
    uint32_t slotWords = 128U;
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
        auto id = pipe->FetchEventID(e); SetFlag<e>(id); WaitFlag<e>(id);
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
        headElems = (headElems + 7ULL) & ~7ULL;
        if (eStart + headElems + tailElems >= eEnd) {
            intStart = eEnd;
            intEnd = eStart;
        } else {
            intStart = eStart + headElems;
            intEnd = eEnd - tailElems;
        }
    }
    __aicore__ inline void ComputeWriterSpan(uint32_t w, bool intraRow, uint64_t baseG, uint64_t extraG,
                                             uint64_t countRowUnit, uint64_t& eStart, uint64_t& eEnd) const {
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
    }
    __aicore__ inline void FlushBoundaryCounts(uint32_t id, uint32_t workers, GM_ADDR cp,
                                               bool intraRow, uint64_t baseG, uint64_t extraG, uint64_t countRowUnit) {
        const uint64_t cpAddr = reinterpret_cast<uint64_t>(cp);
        const uint32_t numWriters = intraRow ? static_cast<uint32_t>(p->rows) : workers;
        uint32_t activeW = 0U;
        bool canParallel = (numWriters > 1U && numWriters <= workers);
        for (uint32_t w = 0U; w < numWriters; ++w) {
            uint64_t eStart = 0, eEnd = 0;
            ComputeWriterSpan(w, intraRow, baseG, extraG, countRowUnit, eStart, eEnd);
            if (eStart >= eEnd) break;
            activeW = w + 1U;
            if (canParallel) {
                uint64_t iStart = 0, iEnd = 0;
                ComputeBoundaryRange(cpAddr, eStart, eEnd, iStart, iEnd);
                if (iStart >= iEnd) {
                    canParallel = false;
                } else if (iStart > eStart && eEnd > iEnd) {
                    const uint64_t headLastBlk = (cpAddr + (iStart - 1ULL) * 4ULL) >> 9;
                    const uint64_t tailFirstBlk = (cpAddr + iEnd * 4ULL) >> 9;
                    if (headLastBlk >= tailFirstBlk) {
                        canParallel = false;
                    }
                }
            }
        }
        auto buf = labelsBuf.Get<int32_t>();
        if (canParallel && activeW > 0U) {
            if (id >= activeW) return;
            uint64_t eStart = 0, eEnd = 0, iStart = 0, iEnd = 0;
            ComputeWriterSpan(id, intraRow, baseG, extraG, countRowUnit, eStart, eEnd);
            ComputeBoundaryRange(cpAddr, eStart, eEnd, iStart, iEnd);
            const uint64_t slot = uint64_t(id) * 384ULL;
            if (id == 0U && iStart > eStart) {
                const uint32_t hLen = static_cast<uint32_t>(iStart - eStart);
                Read(buf, wsCounts[slot], hLen);
                Write(counts[eStart], buf, hLen);
            }
            uint32_t tLen = (eEnd > iEnd) ? static_cast<uint32_t>(eEnd - iEnd) : 0U;
            uint32_t nhLen = 0U;
            uint64_t neStart = 0ULL;
            if (id + 1U < activeW) {
                uint64_t neEnd = 0, niStart = 0, niEnd = 0;
                ComputeWriterSpan(id + 1U, intraRow, baseG, extraG, countRowUnit, neStart, neEnd);
                ComputeBoundaryRange(cpAddr, neStart, neEnd, niStart, niEnd);
                if (niStart > neStart) nhLen = static_cast<uint32_t>(niStart - neStart);
            }
            if (tLen > 0U && nhLen > 0U) {
                const DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
                const DataCopyExtParams rdT{1, static_cast<uint32_t>(tLen * 4U), 0, 0, 0};
                const DataCopyExtParams rdH{1, static_cast<uint32_t>(nhLen * 4U), 0, 0, 0};
                const DataCopyExtParams wrT{1, static_cast<uint32_t>(tLen * 4U), 0, 0, 0};
                const DataCopyExtParams wrH{1, static_cast<uint32_t>(nhLen * 4U), 0, 0, 0};
                Wait<HardEvent::S_MTE2>();
                DataCopyPad(buf, wsCounts[slot + 192ULL], rdT, padI);
                DataCopyPad(buf[256U], wsCounts[uint64_t(id + 1U) * 384ULL], rdH, padI);
                Wait<HardEvent::MTE2_MTE3>();
                DataCopyPad(counts[iEnd], buf, wrT);
                DataCopyPad(counts[neStart], buf[256U], wrH);
                Wait<HardEvent::MTE3_S>();
            } else if (tLen > 0U) {
                Read(buf, wsCounts[slot + 192ULL], tLen);
                Write(counts[iEnd], buf, tLen);
            } else if (nhLen > 0U) {
                Read(buf, wsCounts[uint64_t(id + 1U) * 384ULL], nhLen);
                Write(counts[neStart], buf, nhLen);
            }
            return;
        }
        if (id != 0U) return;
        for (uint32_t w = 0; w < numWriters; ++w) {
            uint64_t eStart = 0, eEnd = 0;
            ComputeWriterSpan(w, intraRow, baseG, extraG, countRowUnit, eStart, eEnd);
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
    __aicore__ inline float VecSum1D(LocalTensor<float> src, LocalTensor<float> work, uint32_t n) {
        if (n == 0) return 0.0f;
        if (n <= 64U) {
            WholeReduceSum(work, src, static_cast<int32_t>(n), 1, 1, 1, 0);
            Wait<HardEvent::V_S>();
            return work.GetValue(0);
        }
        const uint32_t full = n >> 6;  // 1..64 (since tile <= 4096)
        const uint32_t tail = n & 63U;
        if (full <= 8U) {
            BlockReduceSum<float>(work[64], src, static_cast<int32_t>(full), 64, 1, 1, 8);
            if (tail) WholeReduceSum(work[192], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work, work[64], static_cast<int32_t>(full << 3), 1, 1, 1, 0);
            Wait<HardEvent::V_S>();
            return tail ? (work.GetValue(0) + work.GetValue(192)) : work.GetValue(0);
        }
        if (full <= 16U) {
            BlockReduceSum<float>(work[64], src, static_cast<int32_t>(full), 64, 1, 1, 8);
            if (tail) WholeReduceSum(work[192], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            const uint32_t n1 = full << 3;  // 72..128 floats at work[64..191]
            const uint32_t full2 = n1 >> 6; // 1..2
            const uint32_t tail2 = n1 & 63U;
            BlockReduceSum<float>(work[200], work[64], static_cast<int32_t>(full2), 64, 1, 1, 8);
            if (tail2) WholeReduceSum(work[224], work[64U + (full2 << 6)], static_cast<int32_t>(tail2), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work, work[200], static_cast<int32_t>(full2 << 3), 1, 1, 1, 0);
            Wait<HardEvent::V_S>();
            float res = work.GetValue(0);
            if (tail2) res += work.GetValue(224);
            if (tail) res += work.GetValue(192);
            return res;
        }
        BlockReduceSum<float>(work, src, 16, 64, 1, 1, 8);
        for (uint32_t off = 16U; off < full; off += 16U) {
            const uint32_t c = (full - off < 16U) ? (full - off) : 16U;
            PipeBarrier<PIPE_V>();
            BlockReduceSum<float>(work[128], src[off * 64U], static_cast<int32_t>(c), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Add(work, work, work[128], c << 3);
        }
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float>(work[128], work, 2, 64, 1, 1, 8);
        if (tail) WholeReduceSum(work[192], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(work, work[128], 16, 1, 1, 1, 0);
        Wait<HardEvent::V_S>();
        return tail ? (work.GetValue(0) + work.GetValue(192)) : work.GetValue(0);
    }
    __aicore__ inline float VecMax1D(LocalTensor<float> src, LocalTensor<float> work, uint32_t n) {
        if (n == 0) return -3.4028234e38f;
        ReduceMax<float>(work, src, work[64], static_cast<int32_t>(n), false);
        Wait<HardEvent::V_S>();
        return work.GetValue(0);
    }
    __aicore__ inline float NonTargetMax(LocalTensor<float> shifted, LocalTensor<int32_t> hist,
                                         LocalTensor<float> mask, LocalTensor<float> work,
                                         LocalTensor<float> scratch, uint32_t n) {
        Cast(mask, hist, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Mins(mask, mask, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Muls(work, mask, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Adds(work, work, 1.0f, n);
        Muls(mask, mask, -3.402823466e38f, n);
        PipeBarrier<PIPE_V>();
        Mul(work, shifted, work, n);
        PipeBarrier<PIPE_V>();
        Add(work, work, mask, n);
        PipeBarrier<PIPE_V>();
        return VecMax1D(work, scratch, n);
    }
    __aicore__ inline void Histogram(uint64_t row, uint32_t start, uint32_t size, uint32_t& end, bool resident = false) {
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
            if (!resident) Read(buf, labels[row * p->labels + pos], n);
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
    __aicore__ inline void RowExact(uint64_t row, MarginSum& sum, bool emit) {
        DrainRowFastMte3();
        const uint64_t base = row * p->classes;
        uint32_t end = static_cast<uint32_t>(p->labels);
        auto cnt = countsBuf.Get<int32_t>();
        auto vals = xBuf.Get<T>();
        auto other = GetOthers();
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
    __aicore__ inline void LoadWsSortSub(LocalTensor<float> dst, uint32_t tIdx, uint32_t off, uint32_t len) {
        const DataCopyPadExtParams<float> padS{false, 0, 0, 0};
        const uint32_t padLen = (len + 31U) & ~31U;
        if (len > 0U) {
            Wait<HardEvent::S_MTE2>();
            const DataCopyExtParams rd{1, static_cast<uint32_t>(len * 8U), 0, 0, 0};
            DataCopyPad(dst, wsSort[mySortSlot + uint64_t(tIdx) * 8192ULL + uint64_t(off) * 2ULL], rd, padS);
            Wait<HardEvent::MTE2_S>();
        }
        if (len < padLen) {
            auto dstU = dst.template ReinterpretCast<uint32_t>();
            for (uint32_t i = len; i < padLen; ++i) {
                dst.SetValue(i * 2U, -3.402823466e38f);
                dstU.SetValue(i * 2U + 1U, 0U);
            }
        }
    }
    __aicore__ inline uint32_t PackedHist(LocalTensor<int32_t> ids, LocalTensor<int32_t> cnt,
                                          uint32_t k, uint32_t c, uint16_t* order,
                                          LocalTensor<int32_t> padded, bool mirror) {
        uint64_t bins[256];
        uint64_t live[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        auto src = ids.template ReinterpretCast<uint64_t>();
        auto dst = cnt.template ReinterpretCast<uint64_t>();
        auto pad = padded.template ReinterpretCast<uint64_t>();
        uint32_t count = 0;
        uint64_t pair = 0ULL;
        for (uint32_t j = 0; j < k; ++j) {
            if (!(j & 1U)) pair = src.GetValue(j >> 1);
            const int32_t label = static_cast<int32_t>(pair >> ((j & 1U) * 32U));
            if (label < 0) break;
            const uint32_t u = static_cast<uint32_t>(label);
            if (u >= c) continue;
            const uint32_t i = u >> 1;
            const uint64_t bit = 1ULL << (i & 63U);
            if (!(live[i >> 6] & bit)) {
                bins[i] = 0ULL;
                live[i >> 6] |= bit;
            }
            const uint32_t shift = (u & 1U) * 32U;
            if (!static_cast<uint32_t>(bins[i] >> shift)) {
                if (count < 64U) order[count] = static_cast<uint16_t>(u);
                ++count;
            }
            bins[i] += 1ULL << shift;
        }
        for (uint32_t g = 0; g < 4U; ++g) {
            uint64_t used = live[g];
            for (uint32_t i = g * 64U; used; used >>= 1U, ++i) {
                if (!(used & 1ULL)) continue;
                dst.SetValue(i, bins[i]);
                if (mirror) pad.SetValue(i, bins[i]);
            }
        }
        return count;
    }
    __aicore__ inline void CarryBlocks(LocalTensor<float> a, LocalTensor<float> b,
                                       LocalTensor<float> ns, LocalTensor<float> sums,
                                       LocalTensor<float> bn, LocalTensor<float> bs,
                                       uint32_t blocks, uint32_t perRow) {
        Wait<HardEvent::V_S>();
        float n = 0.0f, s = 0.0f;
        const uint32_t padded = (blocks + 7U) & ~7U;
        for (uint32_t i = 0; i < padded; ++i) {
            if (i >= blocks || !(i % perRow)) { n = 0.0f; s = 0.0f; }
            else { n += ns.GetValue(i - 1U); s += sums.GetValue(i - 1U); }
            ns.SetValue(32U+i, n);
            sums.SetValue(32U+i, s);
        }
        Wait<HardEvent::S_V>();
        Brcb(bn, ns[32U], static_cast<uint8_t>(padded >> 3), BrcbRepeatParams{1, 8});
        Brcb(bs, sums[32U], static_cast<uint8_t>(padded >> 3), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams rep{1, 1, 0, 8, 8, 1};
        Add(a, a, bn, 64, static_cast<uint8_t>(blocks), rep);
        Add(b, b, bs, 64, static_cast<uint8_t>(blocks), rep);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void DenseChunk(uint64_t row, uint32_t rows, uint32_t c, uint32_t k, uint32_t stride,
                                       LocalTensor<float> scores, float& workerSum, bool& exact) {
        auto s = sumWorkBuf.Get<float>();
        auto cnt = countsBuf.Get<int32_t>();
        auto ids = labelsBuf.Get<int32_t>();
        auto key = s;
        auto weights = s[2048];
        auto payload = weights.template ReinterpretCast<int32_t>();
        auto tmp = s[4096];
        auto tmp2 = s[6144];
        auto a = pairBufA.Get<float>();
        auto b = pairBufB.Get<float>();
        const uint32_t width = (c + 63U) & ~63U;
        const uint32_t len = rows * width;
        const uint32_t blocks = len >> 6;
        const bool mirror = c != width;
        if (mirror) {
            Duplicate(payload, int32_t(0), len);
            Wait<HardEvent::V_S>();
        }
        uint16_t order[64];
        for (uint32_t r = 0; r < rows; ++r)
            PackedHist(ids[r*k], cnt[r*c], k, c, order, payload[r*width], mirror);
        Wait<HardEvent::S_MTE3>();
        EmitCountsRange(row, 0, cnt, rows*c);
        Wait<HardEvent::S_V>();
        for (uint32_t r = 0; r < rows; ++r) {
            if (!Finite(VecSum1D(scores[r*stride], s[8192], c))) {
                exact = true;
                Wait<HardEvent::MTE3_S>();
                return;
            }
        }
        Wait<HardEvent::S_V>();
        auto hist = mirror ? payload : cnt;
        Cast(tmp2, hist, RoundMode::CAST_NONE, len);
        if (!mirror) Adds(tmp, scores, 1.0f, len);
        else {
            Duplicate(tmp, -3.402823466e38f, len);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < rows; ++r) Adds(tmp[r*width], scores[r*stride], 1.0f, c);
        }
        PipeBarrier<PIPE_V>();
        Mins(tmp2, tmp2, 1.0f, len);
        PipeBarrier<PIPE_V>();
        Sub(tmp, tmp, tmp2, len);
        PipeBarrier<PIPE_V>();
        auto hu = hist.template ReinterpretCast<uint32_t>();
        auto wu = weights.template ReinterpretCast<uint32_t>();
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t off = r * width;
            const bool inA = SortPairs32(a, b, tmp[off], hu[off], width);
            Extract(key[off], wu[off], inA ? a : b, width >> 5);
            PipeBarrier<PIPE_V>();
        }
        if (mirror) {
            Wait<HardEvent::V_S>();
            auto packed = key.template ReinterpretCast<uint64_t>();
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t j = c; j < width; j += 2U) {
                    if (payload.template ReinterpretCast<uint64_t>().GetValue((r*width+j)>>1)) exact = true;
                    packed.SetValue((r*width+j)>>1, 0ULL);
                }
            Wait<HardEvent::S_V>();
        }
        Cast(a, payload, RoundMode::CAST_NONE, len);
        Duplicate(tmp2, 1.0f, len);
        PipeBarrier<PIPE_V>();
        Mins(tmp, a, 1.0f, len);
        Adds(weights, a, 0.0f, len);
        PipeBarrier<PIPE_V>();
        Sub(tmp, tmp2, tmp, len);
        PipeBarrier<PIPE_V>();
        Mul(tmp2, tmp, key, len);
        auto nt = s[8192];
        auto sums = s[8256];
        WholeReduceSum(nt, tmp, 64, static_cast<int32_t>(blocks), 1, 1, 8);
        EnsureScanOffsets(blocks);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sums, tmp2, 64, static_cast<int32_t>(blocks), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        PrefixSum64Dual(a, b, tmp, tmp2, blocks);
        CarryBlocks(a, b, nt, sums, s[8320], s[8576], blocks, width >> 6);
        Mul(tmp, a, key, len);
        PipeBarrier<PIPE_V>();
        Sub(tmp, b, tmp, len);
        PipeBarrier<PIPE_V>();
        Maxs(tmp, tmp, 0.0f, len);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, weights, len);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(nt, tmp, 64, static_cast<int32_t>(blocks), 1, 1, 8);
        Wait<HardEvent::V_S>();
        Wait<HardEvent::MTE3_S>();
        for (uint32_t j = 0; j < blocks; ++j) {
            const float val = nt.GetValue(j);
            if (!Finite(val)) exact = true;
            else workerSum += val;
        }
    }
    __aicore__ inline bool RowFastMultiTile(uint64_t row, float& outRowSum, bool emit,
                                            uint32_t subId = 0, uint32_t subWorkers = 1) {
        const uint64_t base = row * p->classes;
        auto cnt = countsBuf.Get<int32_t>();
        if (hasSortWs && tile == 4096U && p->classes > 4096ULL && p->classes <= 16384ULL && pairStride >= 4096U) {
            auto lbuf0 = labelsBuf.Get<int32_t>();
            const uint32_t probeN = (p->labels < 512ULL) ? static_cast<uint32_t>(p->labels) : 512U;
            const uint32_t gateRaw = (subWorkers > 1U) ? (96U * subWorkers) : 128U;
            const uint32_t gate = (gateRaw < 512U) ? gateRaw : 512U;
            uint32_t probeValid = 0U;
            if (probeN >= gate) {
                Read(lbuf0, labels[row * p->labels], probeN);
                uint32_t pi = 0U;
                for (; pi + 3U < probeN; pi += 4U) {
                    const int32_t k0 = lbuf0.GetValue(pi);
                    const int32_t k1 = lbuf0.GetValue(pi + 1U);
                    const int32_t k2 = lbuf0.GetValue(pi + 2U);
                    const int32_t k3 = lbuf0.GetValue(pi + 3U);
                    if ((k0 | k1 | k2 | k3) < 0) break;
                    if (static_cast<uint64_t>(k0) < p->classes) ++probeValid;
                    if (static_cast<uint64_t>(k1) < p->classes) ++probeValid;
                    if (static_cast<uint64_t>(k2) < p->classes) ++probeValid;
                    if (static_cast<uint64_t>(k3) < p->classes) ++probeValid;
                    if (probeValid >= gate) break;
                }
                if (probeValid < gate) {
                    for (; pi < probeN; ++pi) {
                        const int32_t k = lbuf0.GetValue(pi);
                        if (k < 0) break;
                        if (static_cast<uint64_t>(k) < p->classes) {
                            ++probeValid;
                            if (probeValid >= gate) break;
                        }
                    }
                }
            }
            if (probeValid >= gate) {
                if (subWorkers > 1U && subId > 0U) {
                    outRowSum = 0.0f;
                    return true;
                }
                const uint32_t nTiles = static_cast<uint32_t>((p->classes + 4095ULL) / 4096ULL);
                auto vals = xBuf.Get<T>();
                LocalTensor<float> x32 = (sizeof(T) == 4) ? vals.template ReinterpretCast<float>() : x32Buf.Get<float>();
                auto swork = sumWorkBuf.Get<float>();
                auto sortA = pairBufA.Get<float>();
                auto sortB = pairBufB.Get<float>();
                auto x32Reuse = x32;
                uint32_t sz[4] = {0U, 0U, 0U, 0U};
                uint32_t szPad[4] = {0U, 0U, 0U, 0U};
                float selfLoss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t totalU = 0U;
                bool sortFailed = false;
                for (uint32_t t = 0U; t < nTiles; ++t) {
                    const uint32_t start = t * 4096U;
                    const uint32_t size = Size(start);
                    const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
                    sz[t] = size;
                    szPad[t] = sizePad64;
                    Wait<HardEvent::S_V>();
                    Duplicate(cnt, int32_t(0), size);
                    Wait<HardEvent::S_MTE2>();
                    const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
                    const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
                    DataCopyPad(vals, x[base + start], rdX, padX);
                    Wait<HardEvent::MTE2_V>();
                    if constexpr (sizeof(T) != 4) {
                        CastXToFp32(x32, vals, size);
                        PipeBarrier<PIPE_V>();
                    }
                    Wait<HardEvent::V_S>();
                    const uint32_t end = static_cast<uint32_t>(p->labels);
                    for (uint32_t pos = 0U; pos < end;) {
                        const uint32_t n = (end - pos < kLabelChunk) ? (end - pos) : kLabelChunk;
                        if (!(t == 0U && pos == 0U && n <= probeN)) {
                            Read(lbuf0, labels[row * p->labels + pos], n);
                        }
                        bool hitNeg = false;
                        uint32_t i = 0U;
                        for (; i + 4U <= n; i += 4U) {
                            const int32_t k0 = lbuf0.GetValue(i);
                            const int32_t k1 = lbuf0.GetValue(i + 1U);
                            const int32_t k2 = lbuf0.GetValue(i + 2U);
                            const int32_t k3 = lbuf0.GetValue(i + 3U);
                            if ((k0 | k1 | k2 | k3) < 0) break;
                            const uint32_t u0 = static_cast<uint32_t>(k0) - start;
                            if (u0 < size) { const int32_t p0 = cnt.GetValue(u0); cnt.SetValue(u0, p0 + 1); if (p0 == 0) ++totalU; }
                            const uint32_t u1 = static_cast<uint32_t>(k1) - start;
                            if (u1 < size) { const int32_t p1 = cnt.GetValue(u1); cnt.SetValue(u1, p1 + 1); if (p1 == 0) ++totalU; }
                            const uint32_t u2 = static_cast<uint32_t>(k2) - start;
                            if (u2 < size) { const int32_t p2 = cnt.GetValue(u2); cnt.SetValue(u2, p2 + 1); if (p2 == 0) ++totalU; }
                            const uint32_t u3 = static_cast<uint32_t>(k3) - start;
                            if (u3 < size) { const int32_t p3 = cnt.GetValue(u3); cnt.SetValue(u3, p3 + 1); if (p3 == 0) ++totalU; }
                        }
                        for (; i < n; ++i) {
                            const int32_t k = lbuf0.GetValue(i);
                            if (k < 0) { hitNeg = true; break; }
                            const uint32_t u = static_cast<uint32_t>(k) - start;
                            if (u < size) { const int32_t prev = cnt.GetValue(u); cnt.SetValue(u, prev + 1); if (prev == 0) ++totalU; }
                        }
                        if (hitNeg) break;
                        pos += n;
                    }
                    if (emit) {
                        Wait<HardEvent::S_MTE3>();
                        EmitCountsRange(row, start, cnt, size);
                        Wait<HardEvent::MTE3_S>();
                    }
                    if (sortFailed) continue;
                    auto keyBuf = sortB;
                    auto wfTmp = sortA;
                    Wait<HardEvent::S_V>();
                    Cast(wfTmp, cnt, RoundMode::CAST_NONE, size);
                    PipeBarrier<PIPE_V>();
                    Mins(keyBuf, wfTmp, 1.0f, size);
                    PipeBarrier<PIPE_V>();
                    Adds(wfTmp, x32, 1.0f, size);
                    PipeBarrier<PIPE_V>();
                    Sub(keyBuf, wfTmp, keyBuf, size);
                    PipeBarrier<PIPE_V>();
                    auto wU32 = cnt.template ReinterpretCast<uint32_t>();
                    if (size < sizePad64) {
                        Wait<HardEvent::V_S>();
                        for (uint32_t i = size; i < sizePad64; ++i) {
                            keyBuf.SetValue(i, -3.402823466e38f);
                            wU32.SetValue(i, 0U);
                        }
                        Wait<HardEvent::S_V>();
                    }
                    const bool inA = SortPairs32(sortA, sortB, keyBuf, wU32, sizePad64);
                    auto sortedF = inA ? sortA : sortB;
                    auto otherP = inA ? sortB : sortA;
                    Wait<HardEvent::V_MTE3>();
                    const DataCopyExtParams wrS{1, static_cast<uint32_t>(sizePad64 * 8U), 0, 0, 0};
                    DataCopyPad(wsSort[mySortSlot + uint64_t(t) * 8192ULL], sortedF, wrS);
                    Wait<HardEvent::MTE3_S>();
                    Wait<HardEvent::S_V>();
                    if (nTiles > 2U) {
                        if (!EvalSortedRowVec(sortedF, otherP, cnt, x32Reuse, swork, size, sizePad64, selfLoss[t])) {
                            sortFailed = true;
                        }
                    }
                }
                if (sortFailed) return false;
                if (totalU == 0U || totalU >= static_cast<uint32_t>(p->classes)) {
                    outRowSum = 0.0f;
                    return true;
                }
                const DataCopyPadExtParams<float> padS{false, 0, 0, 0};
                float total = 0.0f;
                for (uint32_t t = 0U; t < nTiles; ++t) total += selfLoss[t];
                for (uint32_t ta = 0U; ta < nTiles; ++ta) {
                    for (uint32_t tb = ta + 1U; tb < nTiles; ++tb) {
                        const uint32_t n0 = sz[ta];
                        const uint32_t n1 = sz[tb];
                        Wait<HardEvent::S_MTE2>();
                        const DataCopyExtParams rdS0{1, static_cast<uint32_t>(szPad[ta] * 8U), 0, 0, 0};
                        const DataCopyExtParams rdS1{1, static_cast<uint32_t>(szPad[tb] * 8U), 0, 0, 0};
                        DataCopyPad(sortA, wsSort[mySortSlot + uint64_t(ta) * 8192ULL], rdS0, padS);
                        DataCopyPad(sortB, wsSort[mySortSlot + uint64_t(tb) * 8192ULL], rdS1, padS);
                        Wait<HardEvent::MTE2_S>();
                        const uint32_t kTop = 4096U;
                        uint32_t lo = (kTop > n1) ? (kTop - n1) : 0U;
                        uint32_t hi = (kTop < n0) ? kTop : n0;
                        while (lo < hi) {
                            const uint32_t mid = (lo + hi) >> 1;
                            const uint32_t j = kTop - mid;
                            const float aMid = sortA.GetValue(mid * 2U);
                            const float bPrev = sortB.GetValue((j - 1U) * 2U);
                            if (aMid > bPrev) lo = mid + 1U;
                            else hi = mid;
                        }
                        const uint32_t p0 = lo;
                        const uint32_t p1 = kTop - p0;
                        float pivot = 3.402823466e38f;
                        if (p0 > 0U) { const float v = sortA.GetValue((p0 - 1U) * 2U); if (v < pivot) pivot = v; }
                        if (p1 > 0U) { const float v = sortB.GetValue((p1 - 1U) * 2U); if (v < pivot) pivot = v; }
                        if (!Finite(pivot)) return false;
                        float topSum = 0.0f, topNneg = 0.0f, topSumDiff = 0.0f;
                        float botSum = 0.0f, botWpos = 0.0f, botSumDiff = 0.0f;
                        const uint32_t b0 = n0 - p0;
                        const uint32_t b1 = n1 - p1;
                        const uint32_t kBot = b0 + b1;
                        for (uint32_t h = 0U; h < 2U; ++h) {
                            const uint32_t l0 = (h == 0U) ? p0 : b0;
                            const uint32_t l1 = (h == 0U) ? p1 : b1;
                            const uint32_t o0 = (h == 0U) ? 0U : p0;
                            const uint32_t o1 = (h == 0U) ? 0U : p1;
                            const uint32_t kCur = (h == 0U) ? kTop : kBot;
                            if (kCur == 0U) continue;
                            const uint32_t kPad64 = (kCur + 63U) / 64U * 64U;
                            LocalTensor<float> curSorted = sortA;
                            LocalTensor<float> curOther = sortB;
                            if (l0 == 0U || l1 == 0U) {
                                const uint32_t tOnly = (l0 > 0U) ? ta : tb;
                                const uint32_t offOnly = (l0 > 0U) ? o0 : o1;
                                LoadWsSortSub(sortA, tOnly, offOnly, kCur);
                                if (kCur < kPad64) {
                                    auto dstU = sortA.template ReinterpretCast<uint32_t>();
                                    for (uint32_t i = kCur; i < kPad64; ++i) {
                                        sortA.SetValue(i * 2U, -3.402823466e38f);
                                        dstU.SetValue(i * 2U + 1U, 0U);
                                    }
                                }
                                Wait<HardEvent::S_V>();
                            } else {
                                const bool aLarger = (l0 >= l1);
                                const uint32_t lgT = aLarger ? ta : tb;
                                const uint32_t smT = aLarger ? tb : ta;
                                const uint32_t lgOff = aLarger ? o0 : o1;
                                const uint32_t smOff = aLarger ? o1 : o0;
                                const uint32_t lgLen = aLarger ? l0 : l1;
                                const uint32_t smLen = aLarger ? l1 : l0;
                                auto smBuf = cnt.template ReinterpretCast<float>();
                                LoadWsSortSub(sortA, lgT, lgOff, lgLen);
                                LoadWsSortSub(smBuf, smT, smOff, smLen);
                                Wait<HardEvent::S_V>();
                                MrgSortSrcList<float> srcH(sortA, smBuf, sortA, sortA);
                                MrgSort4Info infoH;
                                infoH.elementLengths[0] = static_cast<uint16_t>(lgLen);
                                infoH.elementLengths[1] = static_cast<uint16_t>(smLen);
                                infoH.elementLengths[2] = 0;
                                infoH.elementLengths[3] = 0;
                                infoH.ifExhaustedSuspension = false;
                                infoH.validBit = 0x3;
                                infoH.repeatTimes = 1;
                                MrgSort<float>(sortB, srcH, infoH);
                                curSorted = sortB;
                                curOther = sortA;
                                if (kCur < kPad64) {
                                    Wait<HardEvent::V_S>();
                                    auto dstU = sortB.template ReinterpretCast<uint32_t>();
                                    for (uint32_t i = kCur; i < kPad64; ++i) {
                                        sortB.SetValue(i * 2U, -3.402823466e38f);
                                        dstU.SetValue(i * 2U + 1U, 0U);
                                    }
                                    Wait<HardEvent::S_V>();
                                } else {
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                            float hSum = 0.0f, hStat1 = 0.0f, hStat2 = 0.0f;
                            if (!EvalSortedRowVecExt(curSorted, curOther, cnt, x32Reuse, swork, kCur, kPad64, pivot, h == 0U,
                                                     hSum, hStat1, hStat2)) return false;
                            if (h == 0U) { topSum = hSum; topNneg = hStat1; topSumDiff = hStat2; }
                            else { botSum = hSum; botWpos = hStat1; botSumDiff = hStat2; }
                        }
                        const float pairSum = topSum + botSum + botWpos * topSumDiff + topNneg * botSumDiff;
                        if (!Finite(pairSum)) return false;
                        const float cross = pairSum - selfLoss[ta] - selfLoss[tb];
                        if (cross > 0.0f) total += cross;
                    }
                }
                if (!Finite(total)) return false;
                outRowSum = total;
                return true;
            }
        }
        auto vals = xBuf.Get<T>();
        auto lbuf = labelsBuf.Get<int32_t>();
        auto shifted = GetOthers();
        auto mask = GetMask();
        auto work = GetWork();
        auto acc = GetAcc();
        auto swork = sumWorkBuf.Get<float>();
        auto iswork = sumWorkBuf.Get<int32_t>();
        uint32_t end = static_cast<uint32_t>(p->labels);
        bool nonFinite = false;
        const bool doEmitTile = emit && (subId == 0);
        const bool canReadBack = emit && (subId == 0) && !boundaryStage;
        float rowTotal = 0.0f;
        bool labelsResident = false;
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
                        if (!labelsResident) Read(lbuf, labels[row * p->labels + pos], n);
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
                    labelsResident = (!boundaryStage || !doEmitTile) && (end < kLabelChunk || p->labels <= kLabelChunk);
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
                    Histogram(row, start, size, tmpEnd, labelsResident);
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
                bool useTilePrune = false;
                float tileMaxShifted = 0.0f;
                if (myUnique >= 4U && size >= 64U) {
                    tileMaxShifted = NonTargetMax(shifted, cnt, mask, work, swork, size);
                    useTilePrune = Finite(tileMaxShifted);
                    Wait<HardEvent::S_V>();
                }
                bool tileActive = false;
                for (uint32_t i = 0; i < myUnique; ++i) {
                    const float score = swork.GetValue(256U + i);
                    if (useTilePrune && score >= tileMaxShifted) {++m.prune; continue;}
                    tileActive = true;
                    const int32_t w = iswork.GetValue(768U + i);
                    Adds(work, shifted, -score, size);
                    PipeBarrier<PIPE_V>();
                    Maxs(work, work, 0.0f, size);
                    PipeBarrier<PIPE_V>();
                    if (w != 1) {
                        Axpy(acc, work, static_cast<float>(w), static_cast<int32_t>(size));
                    } else {
                        Add(acc, acc, work, size);
                    }
                    PipeBarrier<PIPE_V>();
                }
                if (!tileActive) {
                    const float xCheck = VecSum1D(x32, swork, size);
                    if (!Finite(xCheck)) return false;
                    continue;
                }
                Cast(mask, cnt, RoundMode::CAST_NONE, size);
                Duplicate(work, 1.0f, size);
                PipeBarrier<PIPE_V>();
                Mins(mask, mask, 1.0f, size);
                PipeBarrier<PIPE_V>();
                Sub(mask, work, mask, size);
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
    __aicore__ inline void EnsureScanOffsets(uint32_t needB) {
        const uint32_t maxChunkB = scanOffStride >> 6;
        const uint32_t effB = (needB < maxChunkB) ? needB : maxChunkB;
        const uint8_t targetLevel = (effB > 8U) ? 3U : ((effB > 1U) ? 2U : 1U);
        if (scanOffLevel >= targetLevel) return;
        const uint32_t s1 = scanOffStride;
        const uint32_t s2 = scanOffStride << 1;
        if (scanOffLevel == 0U) {
            auto off64 = scanOffBuf.Get<uint64_t>();
            const uint32_t h2 = s2 >> 1;
            for (uint32_t i = 0; i < 64U; i += 2U) {
                const uint32_t a4 = (i > 3U) ? ((i - 4U) << 2) : 0U;
                const uint32_t b4 = (i > 2U) ? ((i - 3U) << 2) : 0U;
                off64.SetValue(h2 + (i >> 1), static_cast<uint64_t>(a4) | (static_cast<uint64_t>(b4) << 32));
            }
            Wait<HardEvent::S_V>();
            auto table = scanOffBuf.Get<int32_t>();
            Adds(table, table[s2], int32_t(12), 64U);
            Adds(table[s1], table[s2], int32_t(8), 64U);
            Wait<HardEvent::V_S>();
            off64.SetValue(0, 0ULL);
            off64.SetValue(1, 4ULL | (8ULL << 32));
            off64.SetValue(s1 >> 1, 0ULL);
            off64.SetValue((s1 >> 1) + 1U, 4ULL << 32);
            Wait<HardEvent::S_V>();
            scanOffLevel = 1U;
        }
        auto offI32 = scanOffBuf.Get<int32_t>();
        auto o1 = offI32;
        auto o2 = offI32[s1];
        auto o4 = offI32[s2];
        if (targetLevel >= 2U && scanOffLevel < 2U) {
            Adds(o1[64U], o1, int32_t(256), 64U);
            Adds(o2[64U], o2, int32_t(256), 64U);
            Adds(o4[64U], o4, int32_t(256), 64U);
            PipeBarrier<PIPE_V>();
            Adds(o1[128U], o1, int32_t(512), 128U);
            Adds(o2[128U], o2, int32_t(512), 128U);
            Adds(o4[128U], o4, int32_t(512), 128U);
            PipeBarrier<PIPE_V>();
            Adds(o1[256U], o1, int32_t(1024), 256U);
            Adds(o2[256U], o2, int32_t(1024), 256U);
            Adds(o4[256U], o4, int32_t(1024), 256U);
            PipeBarrier<PIPE_V>();
            scanOffLevel = 2U;
        }
        if (targetLevel >= 3U && scanOffLevel < 3U) {
            Adds(o1[512U], o1, int32_t(2048), 512U);
            Adds(o2[512U], o2, int32_t(2048), 512U);
            Adds(o4[512U], o4, int32_t(2048), 512U);
            PipeBarrier<PIPE_V>();
            scanOffLevel = 3U;
        }
    }
    __aicore__ inline void PrefixSum64Dual(LocalTensor<float> dst0, LocalTensor<float> dst1,
                                           LocalTensor<float> src0, LocalTensor<float> src1, uint32_t B,
                                           uint32_t validInner = 64U) {
        auto offAll = scanOffBuf.Get<uint32_t>();
        auto off1 = offAll;
        auto off2 = offAll[scanOffStride];
        auto off4 = offAll[scanOffStride << 1];
        const uint32_t chunkB = scanOffStride >> 6;
        uint64_t m1[2] = {0xFFFFFFFFFFFFFFFEULL, 0ULL};
        uint64_t m2[2] = {0xFFFFFFFFFFFFFFFCULL, 0ULL};
        uint64_t m4[2] = {0xFFFFFFFFFFFFFFF0ULL, 0ULL};
        const BinaryRepeatParams rp{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams up{1, 1, 8, 8};
        const uint8_t repB = static_cast<uint8_t>(B);
        for (uint32_t b0 = 0; b0 < B; b0 += chunkB) {
            const uint32_t cN = ((B - b0 < chunkB) ? (B - b0) : chunkB) * 64U;
            Gather(dst0[b0 * 64U], src0[b0 * 64U], off1, 0U, cN);
            Gather(dst1[b0 * 64U], src1[b0 * 64U], off1, 0U, cN);
        }
        PipeBarrier<PIPE_V>();
        Add(src0, src0, dst0, m1, repB, rp);
        Add(src1, src1, dst1, m1, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 2U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }
        for (uint32_t b0 = 0; b0 < B; b0 += chunkB) {
            const uint32_t cN = ((B - b0 < chunkB) ? (B - b0) : chunkB) * 64U;
            Gather(dst0[b0 * 64U], src0[b0 * 64U], off2, 0U, cN);
            Gather(dst1[b0 * 64U], src1[b0 * 64U], off2, 0U, cN);
        }
        PipeBarrier<PIPE_V>();
        Add(src0, src0, dst0, m2, repB, rp);
        Add(src1, src1, dst1, m2, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 4U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }
        for (uint32_t b0 = 0; b0 < B; b0 += chunkB) {
            const uint32_t cN = ((B - b0 < chunkB) ? (B - b0) : chunkB) * 64U;
            Gather(dst0[b0 * 64U], src0[b0 * 64U], off4, 0U, cN);
            Gather(dst1[b0 * 64U], src1[b0 * 64U], off4, 0U, cN);
        }
        PipeBarrier<PIPE_V>();
        Add(src0, src0, dst0, m4, repB, rp);
        Add(src1, src1, dst1, m4, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 8U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }
        Adds(dst0, src0, 0.0f, 8ULL, repB, up);
        Add(dst0[8U], src0[8U], src0, 56ULL, repB, rp);
        Adds(dst1, src1, 0.0f, 8ULL, repB, up);
        Add(dst1[8U], src1[8U], src1, 56ULL, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 16U) return;
        Adds(src0, dst0, 0.0f, 16ULL, repB, up);
        Add(src0[16U], dst0[16U], dst0, 48ULL, repB, rp);
        Adds(src1, dst1, 0.0f, 16ULL, repB, up);
        Add(src1[16U], dst1[16U], dst1, 48ULL, repB, rp);
        PipeBarrier<PIPE_V>();
        if (validInner <= 32U) {
            Adds(dst0, src0, 0.0f, 64U * B);
            Adds(dst1, src1, 0.0f, 64U * B);
            PipeBarrier<PIPE_V>();
            return;
        }
        Adds(dst0, src0, 0.0f, 32ULL, repB, up);
        Add(dst0[32U], src0[32U], src0, 32ULL, repB, rp);
        Adds(dst1, src1, 0.0f, 32ULL, repB, up);
        Add(dst1[32U], src1[32U], src1, 32ULL, repB, rp);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline bool EvalSortedRowVecCore(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                                LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                                LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                                bool useExt, float pivot, bool isTop,
                                                float& outRowSum, float& outStat0, float& outStat1) {
        auto keyVec = otherPair;
        auto wf = otherPair[pairStride];
        auto wU32 = cntBuf.template ReinterpretCast<uint32_t>();
        Extract(keyVec, wU32, sortedF, sizePad64 >> 5);
        if (size < sizePad64) {
            Wait<HardEvent::V_S>();
            auto wU64 = cntBuf.template ReinterpretCast<uint64_t>();
            auto keyVec64 = keyVec.template ReinterpretCast<uint64_t>();
            uint32_t i = size;
            if ((i & 1U) != 0U) {
                if (wU32.GetValue(i) != 0U) return false;
                keyVec.SetValue(i, 0.0f);
                ++i;
            }
            for (; i + 2U <= sizePad64; i += 2U) {
                if (wU64.GetValue(i >> 1) != 0ULL) return false;
                keyVec64.SetValue(i >> 1, 0ULL);
            }
            Wait<HardEvent::S_V>();
        } else {
            PipeBarrier<PIPE_V>();
        }
        auto s0 = sortedF;
        auto s1 = sortedF[pairStride];
        Cast(wf, cntBuf, RoundMode::CAST_NONE, sizePad64);
        Duplicate(s1, 1.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Mins(s0, wf, 1.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Sub(s0, s1, s0, sizePad64);
        PipeBarrier<PIPE_V>();
        if (useExt) {
            if (size < sizePad64) {
                Wait<HardEvent::V_S>();
                for (uint32_t i = size; i < sizePad64; ++i) s0.SetValue(i, 0.0f);
                Wait<HardEvent::S_V>();
            }
            if (isTop) {
                outStat0 = VecSum1D(s0, swork, size);
                Adds(s1, keyVec, -pivot, size);
                PipeBarrier<PIPE_V>();
                Mul(s1, s1, s0, size);
                PipeBarrier<PIPE_V>();
                outStat1 = VecSum1D(s1, swork, size);
            } else {
                outStat0 = VecSum1D(wf, swork, size);
                Adds(s1, keyVec, -pivot, size);
                PipeBarrier<PIPE_V>();
                Muls(s1, s1, -1.0f, size);
                PipeBarrier<PIPE_V>();
                Mul(s1, s1, wf, size);
                PipeBarrier<PIPE_V>();
                outStat1 = VecSum1D(s1, swork, size);
            }
            if (!Finite(outStat0) || !Finite(outStat1)) return false;
        }
        const uint32_t B = sizePad64 >> 6;
        auto prefNT = cntBuf.template ReinterpretCast<float>();
        auto prefSumA = x32Reuse;
        Mul(s1, keyVec, s0, sizePad64);
        if (B > 1U) {
            WholeReduceSum(swork, s0, 64, static_cast<int32_t>(B), 1, 1, 8);
        }
        EnsureScanOffsets(B);
        PipeBarrier<PIPE_V>();
        if (B > 1U) {
            WholeReduceSum(swork[64U], s1, 64, static_cast<int32_t>(B), 1, 1, 8);
        }
        PrefixSum64Dual(prefNT, prefSumA, s0, s1, B);
        if (B > 1U && B <= 8U) {
            CarryBlocks(prefNT, prefSumA, swork, swork[64U], swork[128U], swork[640U], B, B);
        } else if (B > 1U) {
            auto blkNT = swork;
            auto blkSumA = swork[64U];
            auto brcTmp0 = swork[128U];
            auto brcTmp1 = swork[640U];
            auto blkTmp0 = swork[1216U];
            auto blkTmp1 = swork[1280U];
            auto exNT = swork[1344U];
            auto exSumA = swork[1408U];
            Adds(blkTmp0, blkNT, 0.0f, 64U);
            Adds(blkTmp1, blkSumA, 0.0f, 64U);
            PipeBarrier<PIPE_V>();
            PrefixSum64Dual(exNT, exSumA, blkTmp0, blkTmp1, 1U, B);
            Sub(exNT, exNT, blkNT, B);
            Sub(exSumA, exSumA, blkSumA, B);
            PipeBarrier<PIPE_V>();
            const uint32_t bPad = (B + 7U) & ~7U;
            const uint8_t bRep = static_cast<uint8_t>(bPad >> 3);
            BinaryRepeatParams addP{1, 1, 0, 8, 8, 1};
            Brcb(brcTmp0, exNT, bRep, BrcbRepeatParams{1, 8});
            Brcb(brcTmp1, exSumA, bRep, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            Add(prefNT, prefNT, brcTmp0, 64, static_cast<uint8_t>(B), addP);
            Add(prefSumA, prefSumA, brcTmp1, 64, static_cast<uint8_t>(B), addP);
            PipeBarrier<PIPE_V>();
        }
        Mul(s0, prefNT, keyVec, sizePad64);
        PipeBarrier<PIPE_V>();
        Sub(s0, prefSumA, s0, sizePad64);
        PipeBarrier<PIPE_V>();
        Maxs(s0, s0, 0.0f, sizePad64);
        PipeBarrier<PIPE_V>();
        Mul(s0, s0, wf, sizePad64);
        PipeBarrier<PIPE_V>();
        const float total = VecSum1D(s0, swork, useExt ? size : sizePad64);
        if (!Finite(total)) return false;
        outRowSum = total;
        return true;
    }
    __aicore__ inline bool EvalSortedRowVec(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                            LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                            LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                            float& outRowSum) {
        float d0 = 0.0f, d1 = 0.0f;
        return EvalSortedRowVecCore(sortedF, otherPair, cntBuf, x32Reuse, swork, size, sizePad64,
                                    false, 0.0f, false, outRowSum, d0, d1);
    }
    __aicore__ inline bool EvalSortedRowVecExt(LocalTensor<float> sortedF, LocalTensor<float> otherPair,
                                               LocalTensor<int32_t> cntBuf, LocalTensor<float> x32Reuse,
                                               LocalTensor<float> swork, uint32_t size, uint32_t sizePad64,
                                               float pivot, bool isTop,
                                               float& outHalfSum, float& outStat0, float& outStat1) {
        return EvalSortedRowVecCore(sortedF, otherPair, cntBuf, x32Reuse, swork, size, sizePad64,
                                    true, pivot, isTop, outHalfSum, outStat0, outStat1);
    }
    __aicore__ inline bool RowFast(uint64_t row, float& outRowSum, bool emit,
                                   uint32_t subId = 0, uint32_t subWorkers = 1) {
        const uint64_t base = row * p->classes;
        const uint32_t size = static_cast<uint32_t>(p->classes);
        if constexpr (kPath != 2U) {
            if (size > tile) {
                return RowFastMultiTile(row, outRowSum, emit, subId, subWorkers);
            }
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
        const uint32_t probeLen = rowFastProbe;
        const uint32_t firstLabels = static_cast<uint32_t>(p->labels) < probeLen
                                         ? static_cast<uint32_t>(p->labels)
                                         : probeLen;
        if (!cntZeroed) {
            DrainRowFastMte3();
            Wait<HardEvent::S_V>();
            Duplicate(cnt, int32_t(0), size);
        }
        if (firstLabels > 0) {
            const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
            const DataCopyExtParams rdL{1, static_cast<uint32_t>(firstLabels * 4), 0, 0, 0};
            Wait<HardEvent::S_MTE2>();
            DataCopyPad(lbuf, labels[row * p->labels], rdL, padL);
            Wait<HardEvent::MTE2_S>();
        }
        if (!cntZeroed) {
            Wait<HardEvent::V_S>();
            cntZeroed = true;
        }
        if (firstLabels == 0 || lbuf.GetValue(0) < 0) {
            rowFastProbe = 32U;
            if (emit && (subId == 0)) {
                if (!rowFastMte3Pending) Wait<HardEvent::S_MTE3>();
                EmitCountsRange(row, 0, cnt, size);
                rowFastMte3Pending = true;
            }
            outRowSum = 0.0f;
            return true;
        }
        DrainRowFastMte3();
        cntZeroed = false;
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[base], rdX, padX);
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) {
            x32 = vals.template ReinterpretCast<float>();
        } else {
            x32 = x32Buf.Get<float>();
        }
        uint16_t uniqStack[64];
        uint32_t numUnique = 0;
        uint32_t totalUnique = 0;
        bool listComplete = true;
        const uint32_t minTrack = (16U * subWorkers + 4U > 64U) ? (16U * subWorkers + 4U) : 64U;
        const uint32_t trackCap = (size >= 64U) ? minTrack : 512U;
        const uint32_t effCap = (trackCap < 512U) ? trackCap : 512U;
        uint32_t end = static_cast<uint32_t>(p->labels);
        if (size >= 128U && size <= 512U && !(size & 1U) && end <= kLabelChunk && !(end & 1U) && firstLabels >= 32U && lbuf.GetValue(7U) >= 0) {
            if (firstLabels < end && lbuf.GetValue(firstLabels - 1U) >= 0) Read(lbuf, labels[row * p->labels], end);
            else if (firstLabels < end) end = firstLabels;
            totalUnique = PackedHist(lbuf, cnt, end, size, uniqStack, cnt, false);
            numUnique = totalUnique > 64U ? 64U : totalUnique;
            listComplete = totalUnique <= 64U;
        } else for (uint32_t pos = 0; pos < end;) {
            const uint32_t n = (pos == 0) ? firstLabels : ((end - pos < kLabelChunk) ? (end - pos) : kLabelChunk);
            if (pos > 0) Read(lbuf, labels[row * p->labels + pos], n);
            bool hitNeg = false;
            uint32_t i = 0;
            auto lbuf64 = lbuf.template ReinterpretCast<uint64_t>();
            if (listComplete) {
                for (; i + 4U <= n; i += 4U) {
                    const uint64_t p01 = lbuf64.GetValue(i >> 1);
                    const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                    const int32_t k0 = static_cast<int32_t>(p01);
                    const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                    const int32_t k2 = static_cast<int32_t>(p23);
                    const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                    if ((k0 | k1 | k2 | k3) < 0) break;
                    const uint32_t u0 = static_cast<uint32_t>(k0);
                    if (u0 < size) {
                        const int32_t p0 = cnt.GetValue(u0);
                        cnt.SetValue(u0, p0 + 1);
                        if (p0 == 0) {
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
                            ++totalUnique;
                            if (numUnique < 64U) uniqStack[numUnique++] = static_cast<uint16_t>(u3);
                            else if (numUnique < effCap) iswork.SetValue(256U + numUnique++, static_cast<int32_t>(u3));
                            else listComplete = false;
                        }
                    }
                    if (!listComplete) { i += 4U; break; }
                }
            }
            if (!listComplete) {
                for (; i + 4U <= n; i += 4U) {
                    const uint64_t p01 = lbuf64.GetValue(i >> 1);
                    const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                    const int32_t k0 = static_cast<int32_t>(p01);
                    const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                    const int32_t k2 = static_cast<int32_t>(p23);
                    const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                    if ((k0 | k1 | k2 | k3) < 0) break;
                    const uint32_t u0 = static_cast<uint32_t>(k0);
                    if (u0 < size) {
                        const int32_t p0 = cnt.GetValue(u0);
                        cnt.SetValue(u0, p0 + 1);
                        if (p0 == 0) ++totalUnique;
                    }
                    const uint32_t u1 = static_cast<uint32_t>(k1);
                    if (u1 < size) {
                        const int32_t p1 = cnt.GetValue(u1);
                        cnt.SetValue(u1, p1 + 1);
                        if (p1 == 0) ++totalUnique;
                    }
                    const uint32_t u2 = static_cast<uint32_t>(k2);
                    if (u2 < size) {
                        const int32_t p2 = cnt.GetValue(u2);
                        cnt.SetValue(u2, p2 + 1);
                        if (p2 == 0) ++totalUnique;
                    }
                    const uint32_t u3 = static_cast<uint32_t>(k3);
                    if (u3 < size) {
                        const int32_t p3 = cnt.GetValue(u3);
                        cnt.SetValue(u3, p3 + 1);
                        if (p3 == 0) ++totalUnique;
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
        rowFastProbe = (end <= 128U) ? 128U : ((end <= 256U) ? 256U : kLabelChunk);
        const uint32_t nonTargets = size - totalUnique;
        const uint32_t minUT = (totalUnique < nonTargets) ? totalUnique : nonTargets;
        const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
        const uint32_t sortThresh = (subWorkers == 1U && size >= 1024U) ? 10U : ((size == 512U ? 32U : 16U) * subWorkers);
        const bool useSortPath = (totalUnique > 0U && nonTargets > 0U &&
                                  size >= 64U && sizePad64 <= 4096U && sizePad64 <= pairStride &&
                                  minUT > sortThresh);
        if (useSortPath && subId == 0 && size < sizePad64) {
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            uint32_t i = size;
            if ((i & 1U) != 0U) { cnt.SetValue(i, 0); ++i; }
            for (; i + 2U <= sizePad64; i += 2U) cnt64.SetValue(i >> 1, 0ULL);
        }
        const bool doEmit = emit && (subId == 0);
        if (doEmit) {
            Wait<HardEvent::S_MTE3>();
            EmitCountsRange(row, 0, cnt, size);
        }
        if (totalUnique == 0 || totalUnique == size) {
            if (totalUnique == 0) cntZeroed = true;
            Wait<HardEvent::MTE2_S>();
            outRowSum = 0.0f;
            if (doEmit) Wait<HardEvent::MTE3_S>();
            return true;
        }
        if (useSortPath && subWorkers > 1U && subId > 0U) {
            Wait<HardEvent::MTE2_S>();
            outRowSum = 0.0f;
            return true;
        }
        const bool sortScalarKey = (useSortPath && listComplete && numUnique <= 64U && (numUnique * 48U <= size));
        if constexpr (sizeof(T) == 4) {
            Wait<HardEvent::MTE2_V>();
            if (!useSortPath || sortScalarKey) Wait<HardEvent::MTE2_S>();
        } else {
            Wait<HardEvent::MTE2_V>();
            CastXToFp32(x32, vals, size);
            PipeBarrier<PIPE_V>();
            if (!useSortPath) Wait<HardEvent::V_S>();
        }
        if (useSortPath) {
            auto sortA = pairBufA.Get<float>();
            auto sortB = pairBufB.Get<float>();
            Wait<HardEvent::S_V>();
            const uint32_t full64 = size >> 6;
            const uint32_t tail64 = size & 63U;
            const uint32_t nPart = full64 + (tail64 > 0U ? 1U : 0U);
            if (sortScalarKey) {
                Adds(sortB, x32, 1.0f, size);
                const float xFinSum = VecSum1D(x32, swork, size);
                if (!Finite(xFinSum)) {
                    if (doEmit) Wait<HardEvent::MTE3_S>();
                    return false;
                }
                for (uint32_t i = 0; i < numUnique; ++i) {
                    const uint32_t u = static_cast<uint32_t>(uniqStack[i]);
                    sortB.SetValue(u, x32.GetValue(u));
                }
                for (uint32_t i = size; i < sizePad64; ++i) {
                    sortB.SetValue(i, -3.4028234e38f);
                }
                Wait<HardEvent::S_V>();
            } else {
                Cast(mask, cnt, RoundMode::CAST_NONE, size);
                Adds(sortB, x32, 1.0f, size);
                if (full64 > 0U) WholeReduceSum(swork[1536U], x32, 64, static_cast<int32_t>(full64), 1, 1, 8);
                if (tail64 > 0U) WholeReduceSum(swork[1536U + full64], x32[full64 * 64U], static_cast<int32_t>(tail64), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Mins(mask, mask, 1.0f, size);
                if (nPart > 1U) WholeReduceSum(swork[1536U], swork[1536U], static_cast<int32_t>(nPart), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Sub(sortB, sortB, mask, size);
                if (size < sizePad64) {
                    Wait<HardEvent::V_S>();
                    if (!Finite(swork.GetValue(1536U))) {
                        if (doEmit) Wait<HardEvent::MTE3_S>();
                        return false;
                    }
                    auto sortB64 = sortB.template ReinterpretCast<uint64_t>();
                    FloatWord nf; nf.f = -3.4028234e38f;
                    const uint64_t nfPair = static_cast<uint64_t>(nf.u) | (static_cast<uint64_t>(nf.u) << 32);
                    uint32_t i = size;
                    if ((i & 1U) != 0U) { sortB.SetValue(i, -3.4028234e38f); ++i; }
                    for (; i + 2U <= sizePad64; i += 2U) sortB64.SetValue(i >> 1, nfPair);
                    Wait<HardEvent::S_V>();
                } else {
                    PipeBarrier<PIPE_V>();
                }
            }
            auto cntU32 = cnt.template ReinterpretCast<uint32_t>();
            const bool inA = SortPairs32(sortA, sortB, sortB, cntU32, sizePad64);
            if (doEmit) {
                Wait<HardEvent::MTE3_S>(); Wait<HardEvent::S_V>();
            }
            const bool okEval = EvalSortedRowVec(inA ? sortA : sortB, inA ? sortB : sortA,
                                                 cnt, x32, swork, size, sizePad64, outRowSum);
            if (!sortScalarKey && size == sizePad64 && !Finite(swork.GetValue(1536U))) return false;
            return okEval;
        }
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
            uint32_t activeNtCount = myNtCount;
            if (myNtCount >= 4U && size >= 64U && resumeJ == size) {
                const float negMinX = VecMax1D(shifted, swork, size);
                if (Finite(negMinX)) {
                    const float minX = -negMinX;
                    uint32_t wIdx = 0U;
                    for (uint32_t i = 0; i < myNtCount; ++i) {
                        const float sh = (i < 64U) ? ntShiftedStack[i] : swork.GetValue(768U + i);
                        if (sh > minX) {
                            if (wIdx < 64U) ntShiftedStack[wIdx] = sh;
                            else swork.SetValue(768U + wIdx, sh);
                            ++wIdx;
                        }
                    }
                    activeNtCount = wIdx;
                    if (activeNtCount == 0U) {
                        Wait<HardEvent::S_V>();
                        const float xCheck = VecSum1D(x32, swork, size);
                        if (doEmit) Wait<HardEvent::MTE3_S>();
                        if (!Finite(xCheck)) return false;
                        outRowSum = 0.0f;
                        return true;
                    }
                }
                Wait<HardEvent::S_V>();
            }
            for (uint32_t i = 0; i < activeNtCount; ++i) {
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
            uint32_t activeCount = myCount;
            if (myCount >= 4U && size >= 64U) {
                const float maxShifted = NonTargetMax(shifted, cnt, mask, work, swork, size);
                if (Finite(maxShifted)) {
                    uint32_t wIdx = 0U;
                    for (uint32_t k = 0; k < myCount; ++k) {
                        const float sc = (k < 64U) ? cachedScores[k] : swork.GetValue(768U + k);
                        if (sc < maxShifted) {
                            const int32_t wv = (k < 64U) ? cachedWeights[k] : iswork.GetValue(1280U + k);
                            if (wIdx < 64U) {
                                cachedScores[wIdx] = sc;
                                cachedWeights[wIdx] = wv;
                            } else {
                                swork.SetValue(768U + wIdx, sc);
                                iswork.SetValue(1280U + wIdx, wv);
                            }
                            ++wIdx;
                        }
                    }
                    m.prune += activeCount-wIdx; activeCount = wIdx;
                    if (activeCount == 0U) { ++m.zero;
                        Wait<HardEvent::S_V>();
                        const float xCheck = VecSum1D(x32, swork, size);
                        if (doEmit) Wait<HardEvent::MTE3_S>();
                        if (!Finite(xCheck)) return false;
                        outRowSum = 0.0f;
                        return true;
                    }
                }
                Wait<HardEvent::S_V>();
            }
            auto work1 = mask;
            const bool useDualAcc = (activeCount >= 6U && size <= kLabelChunk);
            auto acc1 = lbuf.template ReinterpretCast<float>();
            if (useDualAcc) {
                Duplicate(acc1, 0.0f, size);
                PipeBarrier<PIPE_V>();
            }
            uint32_t i = 0;
            for (; i + 1U < activeCount; i += 2U) {
                const float score0 = (i < 64U) ? cachedScores[i] : swork.GetValue(768U + i);
                const int32_t w0 = (i < 64U) ? cachedWeights[i] : iswork.GetValue(1280U + i);
                const float score1 = (i + 1U < 64U) ? cachedScores[i + 1U] : swork.GetValue(768U + i + 1U);
                const int32_t w1 = (i + 1U < 64U) ? cachedWeights[i + 1U] : iswork.GetValue(1280U + i + 1U);
                Adds(work, shifted, -score0, size);
                Adds(work1, shifted, -score1, size);
                PipeBarrier<PIPE_V>();
                Maxs(work, work, 0.0f, size);
                Maxs(work1, work1, 0.0f, size);
                PipeBarrier<PIPE_V>();
                if (useDualAcc) {
                    if (w0 != 1) Axpy(acc, work, static_cast<float>(w0), static_cast<int32_t>(size));
                    else Add(acc, acc, work, size);
                    if (w1 != 1) Axpy(acc1, work1, static_cast<float>(w1), static_cast<int32_t>(size));
                    else Add(acc1, acc1, work1, size);
                    PipeBarrier<PIPE_V>();
                } else {
                    if (w0 != 1 || w1 != 1) {
                        if (w0 != 1) Muls(work, work, static_cast<float>(w0), size);
                        if (w1 != 1) Muls(work1, work1, static_cast<float>(w1), size);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(work, work, work1, size);
                    PipeBarrier<PIPE_V>();
                    Add(acc, acc, work, size);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (useDualAcc) {
                Add(acc, acc, acc1, size);
                PipeBarrier<PIPE_V>();
            }
            if (i < activeCount) {
                const float score = (i < 64U) ? cachedScores[i] : swork.GetValue(768U + i);
                const int32_t w = (i < 64U) ? cachedWeights[i] : iswork.GetValue(1280U + i);
                Adds(work, shifted, -score, size);
                PipeBarrier<PIPE_V>();
                Maxs(work, work, 0.0f, size);
                PipeBarrier<PIPE_V>();
                if (w != 1) {
                    Axpy(acc, work, static_cast<float>(w), static_cast<int32_t>(size));
                } else {
                    Add(acc, acc, work, size);
                }
                PipeBarrier<PIPE_V>();
            }
        } else {
            bool useRangePrune = false;
            float maxShifted = 0.0f;
            if (size >= 64U) {
                maxShifted = NonTargetMax(shifted, cnt, mask, work, swork, size);
                useRangePrune = Finite(maxShifted);
                Wait<HardEvent::S_V>();
            }
            bool anyUsed = false;
            uint32_t targetIdx = 0;
            for (uint32_t l = 0; l < size; ++l) {
                const int32_t w = cnt.GetValue(l);
                if (!w) continue;
                if (subWorkers == 1 || (targetIdx % subWorkers == subId)) {
                    const float score = x32.GetValue(l);
                    if (!Finite(score)) { anyNonFinite = true; break; }
                    if (!useRangePrune || score < maxShifted) {
                        anyUsed = true;
                        Adds(work, shifted, -score, size);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, size);
                        PipeBarrier<PIPE_V>();
                        if (w != 1) {
                            Axpy(acc, work, static_cast<float>(w), static_cast<int32_t>(size));
                        } else {
                            Add(acc, acc, work, size);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
                ++targetIdx;
            }
            if (!anyNonFinite && !anyUsed) {
                const float xCheck = VecSum1D(x32, swork, size);
                if (doEmit) Wait<HardEvent::MTE3_S>();
                if (!Finite(xCheck)) return false;
                outRowSum = 0.0f;
                return true;
            }
        }
        if (doEmit) Wait<HardEvent::MTE3_S>();
        if (anyNonFinite) return false;
        if (listComplete && numUnique <= 64U) {
            Wait<HardEvent::V_S>();
            for (uint32_t i = 0; i < numUnique; ++i) {
                acc.SetValue(static_cast<uint32_t>(uniqStack[i]), 0.0f);
            }
            Wait<HardEvent::S_V>();
        } else {
            Cast(mask, cnt, RoundMode::CAST_NONE, size);
            Duplicate(work, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Mins(mask, mask, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Sub(mask, work, mask, size);
            PipeBarrier<PIPE_V>();
            Mul(acc, acc, mask, size);
            PipeBarrier<PIPE_V>();
        }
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
    __aicore__ inline bool Near16Tie(float) const {
        return false;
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
        auto words64 = buf.template ReinterpretCast<uint64_t>();
        words64.SetValue(1, 0ULL);
        words64.SetValue(2, 0ULL);
        words64.SetValue(3, 0ULL);
        FloatWord fw; fw.f = sumVal;
        buf.template ReinterpretCast<uint64_t>().SetValue(
            0, static_cast<uint64_t>(fw.u) | (static_cast<uint64_t>(needExact ? 1U : 0U) << 32));
        Write(wsSlots[uint64_t(slotId) * slotWords], buf, kFastPayloadWords);
    }
    static constexpr uint32_t kFastPayloadWords = 8U;
    __aicore__ inline void ReadFastSlots(LocalTensor<uint32_t> dst, uint32_t firstSlot, uint32_t count) {
        constexpr uint32_t blockBytes = kFastPayloadWords * sizeof(uint32_t);
        const uint32_t gapBytes = (slotWords - kFastPayloadWords) * sizeof(uint32_t);
        const DataCopyExtParams copy{static_cast<uint16_t>(count), blockBytes, gapBytes, 0, 0};
        const DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(dst, wsSlots[uint64_t(firstSlot) * slotWords], copy, pad);
        Wait<HardEvent::MTE2_S>();
    }
    __aicore__ inline void SumFastSlots(LocalTensor<uint32_t> src, uint32_t count,
                                       float& sum, bool& needExact) {
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t hdr = src.template ReinterpretCast<uint64_t>().GetValue((i * kFastPayloadWords) >> 1);
            FloatWord value;
            value.u = static_cast<uint32_t>(hdr);
            sum += value.f;
            needExact |= static_cast<uint32_t>(hdr >> 32) != 0U;
        }
    }
    __aicore__ inline void GatherFastSlots(uint32_t firstSlot, uint32_t count, float& sum, bool& needExact) {
        const uint32_t pairWords = pairStride * 2U;
        const bool usePairBuf = (pairWords > 1792U);
        auto buf = usePairBuf ? pairBufA.Get<uint32_t>() : sumWorkBuf.Get<uint32_t>();
        const uint32_t slotsPerRead = (usePairBuf ? pairWords : 1792U) / kFastPayloadWords;
        sum = 0.0f;
        needExact = false;
        for (uint32_t off = 0; off < count; off += slotsPerRead) {
            const uint32_t chunk = count - off < slotsPerRead ? count - off : slotsPerRead;
            ReadFastSlots(buf, firstSlot + off, chunk);
            SumFastSlots(buf, chunk, sum, needExact);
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
    __aicore__ inline void CopyLocalF32(LocalTensor<float> dst, uint32_t dOff,
                                        LocalTensor<float> src, uint32_t sOff, uint32_t cnt) {
        if (cnt == 0U) return;
        auto dst64 = dst.template ReinterpretCast<uint64_t>();
        auto src64 = src.template ReinterpretCast<uint64_t>();
        auto dst32 = dst.template ReinterpretCast<uint32_t>();
        auto src32 = src.template ReinterpretCast<uint32_t>();
        uint32_t k = 0U;
        if (((dOff ^ sOff) & 1U) == 0U) {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            for (; k + 2U <= cnt; k += 2U) {
                dst64.SetValue((dOff + k) >> 1, src64.GetValue((sOff + k) >> 1));
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        } else {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            if (k + 2U <= cnt) {
                uint32_t carry = src32.GetValue(sOff + k);
                for (; k + 3U <= cnt; k += 2U) {
                    const uint64_t sPair = src64.GetValue((sOff + k + 1U) >> 1);
                    const uint64_t outP = static_cast<uint64_t>(carry) | ((sPair & 0xffffffffULL) << 32);
                    dst64.SetValue((dOff + k) >> 1, outP);
                    carry = static_cast<uint32_t>(sPair >> 32);
                }
                if (k + 2U <= cnt) {
                    const uint32_t nextW = src32.GetValue(sOff + k + 1U);
                    dst64.SetValue((dOff + k) >> 1, static_cast<uint64_t>(carry) | (static_cast<uint64_t>(nextW) << 32));
                    k += 2U;
                } else if (k < cnt) {
                    dst32.SetValue(dOff + k, carry);
                    ++k;
                }
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        }
    }
    __aicore__ inline void CopyLocalU16(LocalTensor<uint16_t> dst, uint32_t dOff,
                                        LocalTensor<uint16_t> src, uint32_t sOff, uint32_t cnt) {
        if (cnt == 0U) return;
        auto dst64 = dst.template ReinterpretCast<uint64_t>();
        auto src64 = src.template ReinterpretCast<uint64_t>();
        auto dst32 = dst.template ReinterpretCast<uint32_t>();
        auto src32 = src.template ReinterpretCast<uint32_t>();
        uint32_t k = 0U;
        if (((dOff ^ sOff) & 3U) == 0U) {
            while (k < cnt && (((dOff + k) & 3U) != 0U)) {
                dst.SetValue(dOff + k, src.GetValue(sOff + k));
                ++k;
            }
            for (; k + 4U <= cnt; k += 4U) {
                dst64.SetValue((dOff + k) >> 2, src64.GetValue((sOff + k) >> 2));
            }
            for (; k + 2U <= cnt; k += 2U) {
                dst32.SetValue((dOff + k) >> 1, src32.GetValue((sOff + k) >> 1));
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        } else if (((dOff ^ sOff) & 1U) == 0U) {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            for (; k + 2U <= cnt; k += 2U) {
                dst32.SetValue((dOff + k) >> 1, src32.GetValue((sOff + k) >> 1));
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        } else {
            if ((dOff & 1U) != 0U) { dst.SetValue(dOff, src.GetValue(sOff)); k = 1U; }
            if (k + 2U <= cnt) {
                uint16_t carry = src.GetValue(sOff + k);
                for (; k + 3U <= cnt; k += 2U) {
                    const uint32_t sPair = src32.GetValue((sOff + k + 1U) >> 1);
                    const uint32_t outP = static_cast<uint32_t>(carry) | ((sPair & 0xffffU) << 16);
                    dst32.SetValue((dOff + k) >> 1, outP);
                    carry = static_cast<uint16_t>(sPair >> 16);
                }
                if (k + 2U <= cnt) {
                    const uint16_t nextW = src.GetValue(sOff + k + 1U);
                    dst32.SetValue((dOff + k) >> 1, static_cast<uint32_t>(carry) | (static_cast<uint32_t>(nextW) << 16));
                    k += 2U;
                } else if (k < cnt) {
                    dst.SetValue(dOff + k, carry);
                    ++k;
                }
            }
            if (k < cnt) dst.SetValue(dOff + k, src.GetValue(sOff + k));
        }
    }
    __aicore__ inline void ParallelGatherYFromWs(uint32_t id, uint32_t workers, GM_ADDR yp,
                                                 uint64_t ySlotElems, uint64_t baseG, uint64_t extraG,
                                                 uint64_t rowUnit, uint32_t bufElems, uint32_t sworkFloats) {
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
            const uint64_t g0 = pos / rowUnit;
            const uint64_t g1 = (pos + n - 1ULL) / rowUnit;
            const uint32_t wFirst = static_cast<uint32_t>(
                (g0 < splitThresholdG) ? (g0 / (baseG + 1ULL)) : (extraG + (g0 - splitThresholdG) / baseG));
            uint32_t wLast = static_cast<uint32_t>(
                (g1 < splitThresholdG) ? (g1 / (baseG + 1ULL)) : (extraG + (g1 - splitThresholdG) / baseG));
            if (wLast >= workers) wLast = workers - 1U;
            const uint32_t wn = wLast - wFirst + 1U;
            const uint32_t swPkOff = (sworkFloats >= 2560U) ? (sworkFloats - 1280U) : 1024U;
            const uint32_t swRdCap = swPkOff * (4U / sizeof(T));
            const uint32_t swPkCap = (sworkFloats - swPkOff) * (4U / sizeof(T));
            if (uint64_t(wn) * ySlotElems <= swRdCap && n <= swPkCap) {
                if constexpr (sizeof(T) == 4) {
                    auto rdB = sumWorkBuf.Get<float>();
                    auto pkB = sumWorkBuf.Get<float>()[swPkOff];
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
                        CopyLocalF32(pkB, dOff, rdB, sOff, cnt);
                    }
                    Write(y32[pos], pkB, n);
                } else {
                    auto rdB = sumWorkBuf.Get<uint16_t>();
                    auto pkB = sumWorkBuf.Get<uint16_t>()[swPkOff * 2U];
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
                        CopyLocalU16(pkB, dOff, rdB, sOff, cnt);
                    }
                    Write(y16[pos], pkB, n);
                }
            } else if (uint64_t(wn) * ySlotElems <= capElems) {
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
                        CopyLocalF32(pkB, dOff, rdB, sOff, cnt);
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
                        CopyLocalU16(pkB, dOff, rdB, sOff, cnt);
                    }
                    Write(y16[pos], pkB, n);
                }
            } else {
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
                                CopyLocalF32(pkB, dOff, rdB, sOff, cnt);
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
                            CopyLocalF32(pkB, dOff, rdB, 0U, cnt);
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
                                CopyLocalU16(pkB, dOff, rdB, sOff, cnt);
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
                            CopyLocalU16(pkB, dOff, rdB, 0U, cnt);
                        }
                    }
                    Write(y16[pos], pkB, n);
                }
            }
        }
    }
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
                    CopyLocalF32(wrBuf.template ReinterpretCast<float>(), filled, rdBuf.template ReinterpretCast<float>(), 0U, take);
                    filled += take;
                    if (filled == n) {
                        Write(counts[pos], wrBuf, n);
                    }
                }
            }
        }
    }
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
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(chunkRows * labelCount * 4), 0, 0, 0};
        if (!batchCntZeroed) Duplicate(cnt, int32_t(0), cntAligned);
        DataCopyPad(ids, labels[r0 * labelCount], rdL, padL);
        Wait<HardEvent::MTE2_S>();
        bool anyLabelActive = false;
        for (uint32_t row = 0; row < chunkRows; ++row) {
            if (ids.GetValue(row * labelCount) >= 0) { anyLabelActive = true; break; }
        }
        if (!anyLabelActive) {
            if (!batchCntZeroed) {
                Wait<HardEvent::V_S>();
                batchCntZeroed = true;
            }
            Wait<HardEvent::S_MTE3>();
            EmitCountsRange(r0, 0, cnt, totalElems);
            if (!p->reduction) {
                if constexpr (sizeof(T) == 4) {
                    auto out64 = out32.template ReinterpretCast<uint64_t>();
                    uint32_t row = 0U;
                    for (; row + 2U <= chunkRows; row += 2U) out64.SetValue(row >> 1, 0ULL);
                    if (row < chunkRows) out32.SetValue(row, 0.0f);
                } else {
                    auto out64 = out16.template ReinterpretCast<uint64_t>();
                    uint32_t row = 0U;
                    for (; row + 4U <= chunkRows; row += 4U) out64.SetValue(row >> 2, 0ULL);
                    for (; row < chunkRows; ++row) out16.SetValue(row, static_cast<uint16_t>(0U));
                }
                const DataCopyExtParams wrY{1, static_cast<uint32_t>(chunkRows * sizeof(T)), 0, 0, 0};
                if (writeYWs) {
                    if constexpr (sizeof(T) == 4) DataCopyPad(wsY32[wsYFlatOff], out32, wrY);
                    else DataCopyPad(wsY16[wsYFlatOff], out16, wrY);
                } else {
                    if constexpr (sizeof(T) == 4) DataCopyPad(y32[r0], out32, wrY);
                    else DataCopyPad(y16[r0], out16, wrY);
                }
            } else if (directOutput) {
                if constexpr (sizeof(T) == 4) { out32.SetValue(0, 0.0f); Write(y32, out32, 1); }
                else { out16.SetValue(0, static_cast<uint16_t>(0U)); Write(y16, out16, 1); }
            }
            Wait<HardEvent::MTE3_S>();
            return;
        }
        batchCntZeroed = false;
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{(classes == cStride || chunkRows == 1) ? uint16_t(1) : static_cast<uint16_t>(chunkRows),
                                    static_cast<uint32_t>(((classes == cStride || chunkRows == 1) ? totalElems : classes) * sizeof(T)),
                                    0, 0, 0};
        if (!vecMask) Duplicate(maskAll, 1.0f, strideElems);
        Duplicate(accAll, 0.0f, strideElems);
        if (useBrcb) {
            Duplicate(swork[4224U], 0.0f, 2048U);
        }
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[r0 * classes], rdX, padX);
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
        const uint32_t denseWidth = (classes + 63U) & ~63U;
        if (!directOutput && p->reduction && !boundaryStage && classes >= 128U && classes <= 512U &&
            !(classes & 1U) && !(labelCount & 1U) && labelCount >= 32U && chunkRows * denseWidth <= 2048U &&
            pairStride >= denseWidth && ids.GetValue(31U) >= 0) {
            DenseChunk(r0, chunkRows, classes, labelCount, cStride, x32All, workerSum, workerExact);
            return;
        }
        auto imeta = sumWorkBuf.Get<int32_t>();
        uint16_t rowOff[256];
        uint16_t rowNumT[256];
        uint8_t rowNonFin[256];
        uint8_t rowHasDup[256];
        uint16_t stepActiveCnt[128];
        uint8_t stepHasDup[128];
        uint16_t curUniq[128];
        if (useBrcb) {
            for (uint32_t k = 0; k < tiBatch; ++k) { stepActiveCnt[k] = 0U; stepHasDup[k] = 0U; }
        }
        uint32_t uniqCursor = 0;
        bool directOverflow = false;
        const uint32_t cPad64Pre = (classes + 63U) / 64U * 64U;
        const uint32_t sortThreshPre = (classes >= 64U)
            ? ((vecMask && classes == cPad64Pre) ? (useBrcb ? 12U : 8U) : (useBrcb ? 24U : 16U))
            : ((vecMask && classes == cPad64Pre) ? (useBrcb ? 24U : 12U) : (useBrcb ? 48U : 28U));
        const bool canSortChunk = (classes >= 32U && cPad64Pre <= 512U && 2U * cPad64Pre <= pairStride);
        bool chunkHitSort = false;
        auto ids64 = ids.template ReinterpretCast<uint64_t>();
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t sBase = row * cStride;
            const uint32_t lbase = row * labelCount;
            if (!vecMask && !chunkHitSort) {
                for (uint32_t j = classes; j < cStride; ++j) maskAll.SetValue(sBase + j, 0.0f);
            }
            rowOff[row] = static_cast<uint16_t>(uniqCursor);
            uint32_t numT = 0;
            bool nonFin = false;
            bool hasDup = false;
            uint64_t cachedPair = 0ULL;
            bool hasCachedPair = false;
            for (uint32_t j = 0; j < labelCount; ++j) {
                int32_t label;
                if (hasCachedPair) {
                    label = static_cast<int32_t>(cachedPair >> 32);
                    hasCachedPair = false;
                } else if (((lbase + j) & 1U) == 0U && j + 1U < labelCount) {
                    cachedPair = ids64.GetValue((lbase + j) >> 1);
                    label = static_cast<int32_t>(cachedPair);
                    hasCachedPair = true;
                } else {
                    label = ids.GetValue(lbase + j);
                }
                if (label < 0) break;
                const uint32_t ul = static_cast<uint32_t>(label);
                if (ul < classes) {
                    const uint32_t pos = base + ul;
                    const int32_t prev = cnt.GetValue(pos);
                    if (prev == 0) {
                        if (canSortChunk && (chunkHitSort || numT > sortThreshPre)) {
                            ++numT;
                        } else {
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
                        }
                    } else {
                        hasDup = true;
                        if (useBrcb && !directOverflow && !(canSortChunk && (chunkHitSort || numT > sortThreshPre))) {
                            for (uint32_t dt = 0; dt < numT; ++dt) {
                                if (curUniq[dt] == static_cast<uint16_t>(ul)) {
                                    swork.SetValue(5248U + dt * rowsPad + row, static_cast<float>(prev + 1));
                                    stepHasDup[dt] = 1U;
                                    break;
                                }
                            }
                        }
                    }
                    cnt.SetValue(pos, prev + 1);
                }
            }
            rowNumT[row] = static_cast<uint16_t>(numT);
            rowNonFin[row] = nonFin ? 1U : 0U;
            rowHasDup[row] = hasDup ? 1U : 0U;
            if (canSortChunk && numT > sortThreshPre && numT < classes && !nonFin) {
                chunkHitSort = true;
            }
            if (useBrcb && !directOverflow && !chunkHitSort) {
                if (numT > 0 && numT < classes && !nonFin) {
                    for (uint32_t t = 0; t < numT; ++t) ++stepActiveCnt[t];
                } else if (numT > 0) {
                    for (uint32_t t = 0; t < numT; ++t) swork.SetValue(5248U + t * rowsPad + row, 0.0f);
                }
            }
        }
        Wait<HardEvent::S_MTE3>();
        EmitCountsRange(r0, 0, cnt, totalElems);
        uint32_t maxNumT = 0;
        uint32_t sumActiveT = 0;
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t numT = rowNumT[row];
            if (numT > 0 && numT < classes && rowNonFin[row] == 0U) {
                if (numT > maxNumT) maxNumT = numT;
                sumActiveT += numT;
            }
        }
        const bool anyActive = (maxNumT > 0U);
        const bool fastReduce64 = (cStride > 64U && (cStride & 63U) == 0U && classes == cStride);
        const uint32_t full64Reduce = classes / 64U;
        const uint32_t cPad64 = (classes + 63U) / 64U * 64U;
        const uint32_t sortThresh = (classes >= 64U)
            ? ((vecMask && classes == cPad64) ? (useBrcb ? 12U : 8U) : (useBrcb ? 24U : 16U))
            : ((vecMask && classes == cPad64) ? (useBrcb ? 24U : 12U) : (useBrcb ? 48U : 28U));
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
            bool chunkAllFinite = false;
            if (vecMask) {
                const float allXSum = VecSum1D(x32All, swork, strideElems);
                chunkAllFinite = Finite(allXSum);
                Wait<HardEvent::S_V>();
            }
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            auto rowW64 = rowW32.template ReinterpretCast<uint64_t>();
            auto x32All64 = x32All.template ReinterpretCast<uint64_t>();
            float totalSum = 0.0f;
            bool needExactAll = false;
            uint32_t sortPrevBits = 0U;
            auto out64S = out32.template ReinterpretCast<uint64_t>();
            auto out16_32S = out16.template ReinterpretCast<uint32_t>();
            for (uint32_t row = 0; row < chunkRows; ++row) {
                const uint32_t numT = rowNumT[row];
                const uint32_t base = row * classes;
                const uint32_t sBase = row * cStride;
                float rSum = 0.0f;
                bool ok = true;
                if (rowNonFin[row] != 0U) {
                    ok = false;
                } else if (numT > 0U && numT < classes) {
                    bool rowFin = chunkAllFinite;
                    if (!rowFin) {
                        const float xRowSum = VecSum1D(x32All[sBase], swork, classes);
                        rowFin = Finite(xRowSum);
                        if (rowFin) Wait<HardEvent::S_V>();
                    }
                    if (!rowFin) {
                        ok = false;
                    } else {
                        LocalTensor<uint32_t> sortW = rowWU32;
                        if (vecMask && (classes == cPad64)) {
                            Cast(rowX32, cnt[base], RoundMode::CAST_NONE, classes);
                            Adds(rowKey, x32All[sBase], 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Mins(rowX32, rowX32, 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Sub(rowKey, rowKey, rowX32, classes);
                            PipeBarrier<PIPE_V>();
                            sortW = cnt.template ReinterpretCast<uint32_t>()[base];
                        } else if ((base & 7U) == 0U) {
                            Cast(rowX32, cnt[base], RoundMode::CAST_NONE, classes);
                            Adds(rowKey, x32All[sBase], 1.0f, classes);
                            Adds(rowW32, cnt[base], int32_t(0), classes);
                            PipeBarrier<PIPE_V>();
                            Mins(rowX32, rowX32, 1.0f, classes);
                            PipeBarrier<PIPE_V>();
                            Sub(rowKey, rowKey, rowX32, classes);
                            Wait<HardEvent::V_S>();
                            for (uint32_t j = classes; j < cPad64; ++j) {
                                rowW32.SetValue(j, 0);
                                rowKey.SetValue(j, -3.4028234e38f);
                            }
                            Wait<HardEvent::S_V>();
                        } else {
                            uint32_t j = 0U;
                            if (((base & 1U) == 0U) && ((sBase & 1U) == 0U)) {
                                for (; j + 1U < classes; j += 2U) {
                                    const uint64_t wp = cnt64.GetValue((base + j) >> 1);
                                    rowW64.SetValue(j >> 1, wp);
                                    const int32_t w0 = static_cast<int32_t>(wp);
                                    const int32_t w1 = static_cast<int32_t>(wp >> 32);
                                    const uint64_t xp = x32All64.GetValue((sBase + j) >> 1);
                                    FloatWord f0, f1;
                                    f0.u = static_cast<uint32_t>(xp);
                                    f1.u = static_cast<uint32_t>(xp >> 32);
                                    FloatWord k0, k1;
                                    k0.f = (w0 == 0) ? (f0.f + 1.0f) : f0.f;
                                    k1.f = (w1 == 0) ? (f1.f + 1.0f) : f1.f;
                                    rowKey.template ReinterpretCast<uint64_t>().SetValue(
                                        j >> 1, static_cast<uint64_t>(k0.u) | (static_cast<uint64_t>(k1.u) << 32));
                                }
                            }
                            for (; j < classes; ++j) {
                                const int32_t wv = cnt.GetValue(base + j);
                                rowW32.SetValue(j, wv);
                                const float xv = x32All.GetValue(sBase + j);
                                rowKey.SetValue(j, wv == 0 ? (xv + 1.0f) : xv);
                            }
                            for (uint32_t jp = classes; jp < cPad64; ++jp) {
                                rowW32.SetValue(jp, 0);
                                rowKey.SetValue(jp, -3.4028234e38f);
                            }
                            Wait<HardEvent::S_V>();
                        }
                        const bool inA = SortPairs32(sortA, sortB, rowKey, sortW, cPad64);
                        ok = EvalSortedRowVec(inA ? sortA : sortB, inA ? sortB : sortA,
                                              rowW32, rowX32, swork, classes, cPad64, rSum);
                        if (row + 1U < chunkRows && !(vecMask && (classes == cPad64))) Wait<HardEvent::S_V>();
                    }
                }
                if (!p->reduction) {
                    uint32_t bits = 0;
                    const float val = ok ? (rSum * invC) : 0.0f;
                    if (ok && Finite(val) && !Near16Tie(val)) {
                        bits = FloatToOutBits(val);
                    } else {
                        MarginSum one{};
                        EvalBatchRowExact(row, classes, cStride, cnt, x32All, sortA, one);
                        bits = Result(one, divisor);
                    }
                    if constexpr (sizeof(T) == 4) {
                        if ((row & 1U) == 0U) {
                            sortPrevBits = bits;
                            if (row + 1U == chunkRows) { FloatWord v; v.u = bits; out32.SetValue(row, v.f); }
                        } else {
                            out64S.SetValue(row >> 1, static_cast<uint64_t>(sortPrevBits) | (static_cast<uint64_t>(bits) << 32));
                        }
                    } else {
                        const uint32_t b16 = bits & 0xffffU;
                        if ((row & 1U) == 0U) {
                            sortPrevBits = b16;
                            if (row + 1U == chunkRows) out16.SetValue(row, static_cast<uint16_t>(b16));
                        } else {
                            out16_32S.SetValue(row >> 1, sortPrevBits | (b16 << 16));
                        }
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
        const bool brcbSparsePrimal = (useBrcb && !directOverflow && cStride >= 256U && sumActiveT * 5U < maxNumT * chunkRows * 3U);
        if (anyActive && useBrcb && !directOverflow && !brcbSparsePrimal) {
            auto brc = brcBuf.Get<float>();
            const uint8_t rCnt = static_cast<uint8_t>(chunkRows);
            const uint8_t repStride = static_cast<uint8_t>(cStride / 8U);
            const BinaryRepeatParams rep{1, 1, 0, repStride, repStride, 1};
            bool allW1[128];
            {
                for (uint32_t dt = 0; dt < maxNumT; ++dt) {
                    allW1[dt] = (stepActiveCnt[dt] == chunkRows) && (stepHasDup[dt] == 0U);
                }
                Wait<HardEvent::S_V>();
                if (vecMask) {
                    auto work1 = maskAll;
                    auto brc1 = brc[rowsPad * 8U];
                    const uint8_t brcRep = static_cast<uint8_t>(rowsPad / 8U);
                    uint32_t dt = 0;
                    bool brcPrefetched = false;
                    const bool useSworkAcc = (strideElems <= 4224U);
                    const bool useDualAcc = (maxNumT >= 4U) && (useSworkAcc || (chunkRows * labelCount >= strideElems));
                    auto accAll1 = useSworkAcc ? swork : ids.template ReinterpretCast<float>();
                    if (maxNumT >= 2U) {
                        if (useDualAcc) Duplicate(accAll1, 0.0f, strideElems);
                        Brcb(brc, swork[4224U], brcRep, BrcbRepeatParams{1, 8});
                        Brcb(brc1, swork[4224U + rowsPad], brcRep, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();
                        brcPrefetched = true;
                    }
                    for (; dt + 1U < maxNumT; dt += 2U) {
                        for (uint32_t c = 0; c < full64; ++c) {
                            Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                            Sub(work1[c * 64U], shiftedAll[c * 64U], brc1, 64, rCnt, rep);
                        }
                        if (tail64) {
                            Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                            Sub(work1[full64 * 64U], shiftedAll[full64 * 64U], brc1, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, strideElems);
                        Maxs(work1, work1, 0.0f, strideElems);
                        if (!allW1[dt] || !allW1[dt + 1U]) {
                            if (!allW1[dt]) Brcb(brc, swork[5248U + dt * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            if (!allW1[dt + 1U]) Brcb(brc1, swork[5248U + (dt + 1U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                            if (!allW1[dt]) {
                                for (uint32_t c = 0; c < full64; ++c) Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                                if (tail64) Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                            }
                            if (!allW1[dt + 1U]) {
                                for (uint32_t c = 0; c < full64; ++c) Mul(work1[c * 64U], work1[c * 64U], brc1, 64, rCnt, rep);
                                if (tail64) Mul(work1[full64 * 64U], work1[full64 * 64U], brc1, tail64, rCnt, rep);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        if (useDualAcc) {
                            Add(accAll, accAll, work, strideElems);
                            Add(accAll1, accAll1, work1, strideElems);
                            if (dt + 3U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                                Brcb(brc1, swork[4224U + (dt + 3U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            } else if (dt + 2U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            }
                            PipeBarrier<PIPE_V>();
                        } else {
                            Add(work, work, work1, strideElems);
                            if (dt + 3U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                                Brcb(brc1, swork[4224U + (dt + 3U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            } else if (dt + 2U < maxNumT) {
                                Brcb(brc, swork[4224U + (dt + 2U) * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            }
                            PipeBarrier<PIPE_V>();
                            Add(accAll, accAll, work, strideElems);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    if (useDualAcc) {
                        Add(accAll, accAll, accAll1, strideElems);
                        PipeBarrier<PIPE_V>();
                    }
                    if (dt < maxNumT) {
                        if (!brcPrefetched) {
                            Brcb(brc, swork[4224U + dt * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t c = 0; c < full64; ++c) Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                        if (tail64) Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, strideElems);
                        if (!allW1[dt]) {
                            Brcb(brc, swork[5248U + dt * rowsPad], brcRep, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t c = 0; c < full64; ++c) Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                            if (tail64) Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                        Add(accAll, accAll, work, strideElems);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    const uint8_t brcRepN = static_cast<uint8_t>(rowsPad / 8U);
                    if (maxNumT > 0U) {
                        Brcb(brc, swork[4224U], brcRepN, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t dt = 0; dt < maxNumT; ++dt) {
                        for (uint32_t c = 0; c < full64; ++c) Sub(work[c * 64U], shiftedAll[c * 64U], brc, 64, rCnt, rep);
                        if (tail64) Sub(work[full64 * 64U], shiftedAll[full64 * 64U], brc, tail64, rCnt, rep);
                        PipeBarrier<PIPE_V>();
                        Maxs(work, work, 0.0f, strideElems);
                        if (!allW1[dt]) {
                            Brcb(brc, swork[5248U + dt * rowsPad], brcRepN, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t c = 0; c < full64; ++c) Mul(work[c * 64U], work[c * 64U], brc, 64, rCnt, rep);
                            if (tail64) Mul(work[full64 * 64U], work[full64 * 64U], brc, tail64, rCnt, rep);
                        }
                        PipeBarrier<PIPE_V>();
                        Add(accAll, accAll, work, strideElems);
                        if (dt + 1U < maxNumT) {
                            Brcb(brc, swork[4224U + (dt + 1U) * rowsPad], brcRepN, BrcbRepeatParams{1, 8});
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
        } else {
            uint8_t tiHasDup[128];
            if (anyActive) {
                const uint32_t dupLim = (maxNumT < 128U) ? maxNumT : 128U;
                for (uint32_t ti = 0; ti < dupLim; ++ti) tiHasDup[ti] = brcbSparsePrimal ? stepHasDup[ti] : 0U;
                if (useBrcb && directOverflow) {
                    uint32_t cursor = 0U;
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t base = row * classes;
                        const uint32_t sBase = row * cStride;
                        rowOff[row] = static_cast<uint16_t>(cursor);
                        uint32_t nt = 0U;
                        uint8_t rDup = 0U;
                        for (uint32_t ul = 0; ul < classes; ++ul) {
                            const int32_t wv = cnt.GetValue(base + ul);
                            if (wv > 0) {
                                swork.SetValue(2176U + cursor, x32All.GetValue(sBase + ul));
                                imeta.SetValue(4224U + cursor, wv);
                                if (wv != 1) { rDup = 1U; if (nt < 128U) tiHasDup[nt] = 1U; }
                                ++cursor;
                                ++nt;
                            }
                        }
                        rowNumT[row] = static_cast<uint16_t>(nt);
                        rowHasDup[row] = rDup;
                    }
                } else if (!brcbSparsePrimal) {
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t base = row * classes;
                        if (rowHasDup[row] == 0U) continue;
                        const uint32_t off = rowOff[row];
                        const uint32_t numT = rowNumT[row];
                        for (uint32_t ti = 0; ti < numT; ++ti) {
                            const uint32_t ul = static_cast<uint32_t>(imeta.GetValue(6272U + off + ti));
                            const int32_t wv = cnt.GetValue(base + ul);
                            imeta.SetValue(4224U + off + ti, wv);
                            if (wv != 1 && ti < 128U) tiHasDup[ti] = 1U;
                        }
                    }
                }
            }
            Wait<HardEvent::S_V>();
            if (anyActive) {
                const bool canUnroll2 = (maxNumT >= 2U) && (vecMask || (!brcbSparsePrimal && strideElems <= 2048U));
                const bool useSworkAcc = brcbSparsePrimal && vecMask && (strideElems <= 4224U);
                const bool useDualAcc = canUnroll2 && (maxNumT >= 4U) && (useSworkAcc || (!directOutput && strideElems <= kLabelChunk) || chunkRows * labelCount >= strideElems);
                auto work1 = vecMask ? maskAll : swork;
                auto accAll1 = useSworkAcc ? swork : ids.template ReinterpretCast<float>();
                if (useDualAcc) {
                    Duplicate(accAll1, 0.0f, strideElems);
                    PipeBarrier<PIPE_V>();
                }
                uint32_t ti = 0;
                if (canUnroll2) {
                    for (; ti + 1U < maxNumT; ti += 2U) {
                        const bool needMul0 = (ti >= 128U) || (tiHasDup[ti] != 0U);
                        const bool needMul1 = (ti + 1U >= 128U) || (tiHasDup[ti + 1U] != 0U);
                        for (uint32_t row = 0; row < chunkRows; ++row) {
                            const uint32_t numT = rowNumT[row];
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                            const uint32_t off = rowOff[row];
                            const uint32_t sBase = row * cStride;
                            const float sc0 = brcbSparsePrimal ? swork.GetValue(4224U + ti * rowsPad + row) : swork.GetValue(2176U + off + ti);
                            Adds(work[sBase], shiftedAll[sBase], -sc0, cStride);
                            if (ti + 1U < numT) {
                                const float sc1 = brcbSparsePrimal ? swork.GetValue(4224U + (ti + 1U) * rowsPad + row) : swork.GetValue(2176U + off + ti + 1U);
                                Adds(work1[sBase], shiftedAll[sBase], -sc1, cStride);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        for (uint32_t row = 0; row < chunkRows; ++row) {
                            const uint32_t numT = rowNumT[row];
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                            const uint32_t sBase = row * cStride;
                            Maxs(work[sBase], work[sBase], 0.0f, cStride);
                            if (ti + 1U < numT) Maxs(work1[sBase], work1[sBase], 0.0f, cStride);
                        }
                        PipeBarrier<PIPE_V>();
                        if (needMul0 || needMul1) {
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                                const uint32_t off = rowOff[row];
                                const uint32_t sBase = row * cStride;
                                if (rowHasDup[row] == 0U) continue;
                                if (needMul0) {
                                    const float wf0 = brcbSparsePrimal ? swork.GetValue(5248U + ti * rowsPad + row) : static_cast<float>(static_cast<int32_t>(imeta.GetValue(4224U + off + ti)));
                                    if (wf0 != 1.0f) Muls(work[sBase], work[sBase], wf0, cStride);
                                }
                                if (needMul1 && ti + 1U < numT) {
                                    const float wf1 = brcbSparsePrimal ? swork.GetValue(5248U + (ti + 1U) * rowsPad + row) : static_cast<float>(static_cast<int32_t>(imeta.GetValue(4224U + off + ti + 1U)));
                                    if (wf1 != 1.0f) Muls(work1[sBase], work1[sBase], wf1, cStride);
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        if (useDualAcc) {
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                                const uint32_t sBase = row * cStride;
                                Add(accAll[sBase], accAll[sBase], work[sBase], cStride);
                                if (ti + 1U < numT) Add(accAll1[sBase], accAll1[sBase], work1[sBase], cStride);
                            }
                            PipeBarrier<PIPE_V>();
                        } else {
                            bool anyPair = false;
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti + 1U < numT && numT < classes && rowNonFin[row] == 0U) {
                                    const uint32_t sBase = row * cStride;
                                    Add(work[sBase], work[sBase], work1[sBase], cStride);
                                    anyPair = true;
                                }
                            }
                            if (anyPair) PipeBarrier<PIPE_V>();
                            for (uint32_t row = 0; row < chunkRows; ++row) {
                                const uint32_t numT = rowNumT[row];
                                if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                                const uint32_t sBase = row * cStride;
                                Add(accAll[sBase], accAll[sBase], work[sBase], cStride);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    if (useDualAcc) {
                        Add(accAll, accAll, accAll1, strideElems);
                        PipeBarrier<PIPE_V>();
                    }
                }
                for (; ti < maxNumT; ++ti) {
                    const bool needMul = (ti >= 128U) || (tiHasDup[ti] != 0U);
                    for (uint32_t row = 0; row < chunkRows; ++row) {
                        const uint32_t numT = rowNumT[row];
                        if (ti >= numT || numT == classes || rowNonFin[row] != 0U) continue;
                        const uint32_t off = rowOff[row];
                        const uint32_t sBase = row * cStride;
                        const float score = brcbSparsePrimal ? swork.GetValue(4224U + ti * rowsPad + row) : swork.GetValue(2176U + off + ti);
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
                            if (ti >= numT || numT == classes || rowNonFin[row] != 0U || rowHasDup[row] == 0U) continue;
                            const uint32_t off = rowOff[row];
                            const float wf = brcbSparsePrimal ? swork.GetValue(5248U + ti * rowsPad + row) : static_cast<float>(static_cast<int32_t>(imeta.GetValue(4224U + off + ti)));
                            if (wf != 1.0f) {
                                const uint32_t sBase = row * cStride;
                                Muls(work[sBase], work[sBase], wf, cStride);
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
                Duplicate(work, 1.0f, strideElems);
                PipeBarrier<PIPE_V>();
                Mins(maskAll, maskAll, 1.0f, strideElems);
                PipeBarrier<PIPE_V>();
                Sub(maskAll, work, maskAll, strideElems);
                PipeBarrier<PIPE_V>();
            }
            Mul(accAll, accAll, maskAll, strideElems);
            PipeBarrier<PIPE_V>();
            if (cStride <= 64U) {
                WholeReduceSum(swork, accAll, static_cast<int32_t>(classes), static_cast<int32_t>(chunkRows),
                               1, 1, static_cast<int32_t>(cStride / 8U));
            } else if (fastReduce64 && classes == 128U) {
                WholeReduceSum(swork[2048], accAll, 64, static_cast<int32_t>(chunkRows * full64Reduce), 1, 1, 8);
            } else if (fastReduce64) {
                const int32_t nRep = static_cast<int32_t>(chunkRows * full64Reduce);
                BlockReduceSum<float>(work, accAll, nRep, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(swork[2048], work, 8, nRep, 1, 1, 1);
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
                        BlockReduceSum<float>(swork[2048], accAll[sBase], static_cast<int32_t>(full), 64, 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        WholeReduceSum(swork[sOff], swork[2048], static_cast<int32_t>(full << 3), 1, 1, 1, 0);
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
        Wait<HardEvent::S_V>();
        Duplicate(cnt, int32_t(0), totalElems);
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[r0 * classes], rdX, padX);
        DataCopyPad(ids, labels[r0 * labelCount], rdL, padL);
        Wait<HardEvent::V_S>();
        Wait<HardEvent::MTE2_S>();
        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        float chunkSum = 0.0f;
        bool chunkNeedExact = false;
        auto ids64 = ids.template ReinterpretCast<uint64_t>();
        auto vals64 = vals.template ReinterpretCast<uint64_t>();
        auto vals32 = vals.template ReinterpretCast<uint32_t>();
        auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
        auto out64 = out32.template ReinterpretCast<uint64_t>();
        uint32_t prevOutBits = 0U;
        auto out16_32 = out16.template ReinterpretCast<uint32_t>();
        for (uint32_t row = 0; row < chunkRows; ++row) {
            const uint32_t base = row * classes;
            const uint32_t lbase = row * labelCount;
            int32_t cReg[16];
            for (uint32_t j = 0; j < classes; ++j) cReg[j] = 0;
            uint8_t uniq[16];
            uint32_t numT = 0;
            uint32_t j = 0;
            if ((lbase & 1U) != 0U && j < labelCount) {
                const int32_t label = ids.GetValue(lbase);
                if (label < 0) j = labelCount;
                else {
                    const uint32_t ul = static_cast<uint32_t>(label);
                    if (ul < classes) {
                        if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                        cReg[ul] += 1;
                    }
                    j = 1U;
                }
            }
            for (; j + 2U <= labelCount; j += 2U) {
                const uint64_t p01 = ids64.GetValue((lbase + j) >> 1);
                const int32_t k0 = static_cast<int32_t>(p01);
                if (k0 < 0) { j = labelCount; break; }
                const uint32_t u0 = static_cast<uint32_t>(k0);
                if (u0 < classes) {
                    if (cReg[u0] == 0) uniq[numT++] = static_cast<uint8_t>(u0);
                    cReg[u0] += 1;
                }
                const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                if (k1 < 0) { j = labelCount; break; }
                const uint32_t u1 = static_cast<uint32_t>(k1);
                if (u1 < classes) {
                    if (cReg[u1] == 0) uniq[numT++] = static_cast<uint8_t>(u1);
                    cReg[u1] += 1;
                }
            }
            if (j < labelCount) {
                const int32_t label = ids.GetValue(lbase + j);
                if (label >= 0) {
                    const uint32_t ul = static_cast<uint32_t>(label);
                    if (ul < classes) {
                        if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                        cReg[ul] += 1;
                    }
                }
            }
            if (numT > (classes >> 1) && ((base & 1U) == 0U) && ((classes & 1U) == 0U)) {
                for (uint32_t ci = 0; ci < classes; ci += 2U) {
                    const uint64_t p01 = static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci])) |
                                         (static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci + 1U])) << 32);
                    cnt64.SetValue((base + ci) >> 1, p01);
                }
            } else {
                for (uint32_t ti = 0; ti < numT; ++ti) cnt.SetValue(base + uniq[ti], cReg[uniq[ti]]);
            }
            float rowSum = 0.0f;
            bool rowFinite = true;
            if (numT > 0 && numT < classes) {
                float xReg[16];
                if constexpr (sizeof(T) == 4) {
                    uint32_t xi = 0;
                    if ((base & 1U) != 0U) { xReg[0] = InputValue<T>::Read(vals.GetValue(base)); xi = 1U; }
                    for (; xi + 2U <= classes; xi += 2U) {
                        const uint64_t pack = vals64.GetValue((base + xi) >> 1);
                        FloatWord w0, w1;
                        w0.u = static_cast<uint32_t>(pack);
                        w1.u = static_cast<uint32_t>(pack >> 32);
                        xReg[xi] = w0.f;
                        xReg[xi + 1U] = w1.f;
                    }
                    if (xi < classes) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                } else {
                    union HalfBits { uint16_t u; T t; };
                    uint32_t xi = 0;
                    while (xi < classes && (((base + xi) & 3U) != 0U)) {
                        if ((((base + xi) & 1U) == 0U) && (xi + 2U <= classes)) {
                            const uint32_t p2 = vals32.GetValue((base + xi) >> 1);
                            HalfBits h0, h1;
                            h0.u = static_cast<uint16_t>(p2);
                            h1.u = static_cast<uint16_t>(p2 >> 16);
                            xReg[xi] = InputValue<T>::Read(h0.t);
                            xReg[xi + 1U] = InputValue<T>::Read(h1.t);
                            xi += 2U;
                        } else {
                            xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                            ++xi;
                        }
                    }
                    for (; xi + 4U <= classes; xi += 4U) {
                        const uint64_t p4 = vals64.GetValue((base + xi) >> 2);
                        HalfBits h0, h1, h2, h3;
                        h0.u = static_cast<uint16_t>(p4);
                        h1.u = static_cast<uint16_t>(p4 >> 16);
                        h2.u = static_cast<uint16_t>(p4 >> 32);
                        h3.u = static_cast<uint16_t>(p4 >> 48);
                        xReg[xi] = InputValue<T>::Read(h0.t);
                        xReg[xi + 1U] = InputValue<T>::Read(h1.t);
                        xReg[xi + 2U] = InputValue<T>::Read(h2.t);
                        xReg[xi + 3U] = InputValue<T>::Read(h3.t);
                    }
                    if (xi + 2U <= classes) {
                        const uint32_t p2 = vals32.GetValue((base + xi) >> 1);
                        HalfBits h0, h1;
                        h0.u = static_cast<uint16_t>(p2);
                        h1.u = static_cast<uint16_t>(p2 >> 16);
                        xReg[xi] = InputValue<T>::Read(h0.t);
                        xReg[xi + 1U] = InputValue<T>::Read(h1.t);
                        xi += 2U;
                    }
                    if (xi < classes) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                }
                float otherReg[16];
                uint32_t n = 0;
                for (uint32_t k = 0; k < classes; ++k) {
                    if (cReg[k] == 0) {
                        const float sh = xReg[k] + 1.0f;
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
                    if constexpr (sizeof(T) == 4) {
                        if ((row & 1U) == 0U) {
                            prevOutBits = bits;
                            if (row + 1U == chunkRows) { FloatWord v; v.u = bits; out32.SetValue(row, v.f); }
                        } else {
                            out64.SetValue(row >> 1, static_cast<uint64_t>(prevOutBits) | (static_cast<uint64_t>(bits) << 32));
                        }
                    } else {
                        const uint32_t b16 = bits & 0xffffU;
                        if ((row & 1U) == 0U) {
                            prevOutBits = b16;
                            if (row + 1U == chunkRows) out16.SetValue(row, static_cast<uint16_t>(b16));
                        } else {
                            out16_32.SetValue(row >> 1, prevOutBits | (b16 << 16));
                        }
                    }
                } else {
                    if constexpr (sizeof(T) == 4) {
                        FloatWord v; v.f = val;
                        if ((row & 1U) == 0U) {
                            prevOutBits = v.u;
                            if (row + 1U == chunkRows) out32.SetValue(row, val);
                        } else {
                            out64.SetValue(row >> 1, static_cast<uint64_t>(prevOutBits) | (static_cast<uint64_t>(v.u) << 32));
                        }
                    } else {
                        const uint32_t b16 = static_cast<uint32_t>(Narrow(val)) & 0xffffU;
                        if ((row & 1U) == 0U) {
                            prevOutBits = b16;
                            if (row + 1U == chunkRows) out16.SetValue(row, static_cast<uint16_t>(b16));
                        } else {
                            out16_32.SetValue(row >> 1, prevOutBits | (b16 << 16));
                        }
                    }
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
public:
    __aicore__ inline bool RunParHistIntraRow(uint32_t id, uint64_t myRow, uint32_t subId,
                                              uint32_t subWorkers, float& outPartSum, bool& handled) {
        handled = false;
        const uint32_t size = static_cast<uint32_t>(p->classes);
        if (!hasHistWs) return false;
        const uint32_t sizePad64 = (size + 63U) / 64U * 64U;
        if (size > tile || sizePad64 > 4096U || sizePad64 > pairStride) {
            return false;
        }
        auto lbuf = labelsBuf.Get<int32_t>();
        auto cnt = countsBuf.Get<int32_t>();
        const uint32_t probeN = 256U;
        Read(lbuf, labels[myRow * p->labels], probeN);
        bool hitNegP = false;
        auto lbuf64P = lbuf.template ReinterpretCast<uint64_t>();
        for (uint32_t pi = 0U; pi < probeN; pi += 4U) {
            const uint64_t p01 = lbuf64P.GetValue(pi >> 1);
            const uint64_t p23 = lbuf64P.GetValue((pi >> 1) + 1U);
            if (((static_cast<int32_t>(p01) | static_cast<int32_t>(p01 >> 32)) |
                 (static_cast<int32_t>(p23) | static_cast<int32_t>(p23 >> 32))) < 0) { hitNegP = true; break; }
        }
        const uint32_t histW = (subWorkers < 8U) ? subWorkers : 8U;
        if (!hitNegP) {
            handled = true;
            if (subId < histW) {
                const uint32_t totalK = static_cast<uint32_t>(p->labels);
                const uint32_t baseK = totalK / histW;
                const uint32_t extraK = totalK % histW;
                const uint32_t sStart = subId * baseK + (subId < extraK ? subId : extraK);
                const uint32_t sLen = baseK + (subId < extraK ? 1U : 0U);
                const uint32_t sEnd = sStart + sLen;
                Wait<HardEvent::S_V>();
                Duplicate(cnt, int32_t(0), size);
                Wait<HardEvent::V_S>();
                int32_t localHitNeg = 0;
                for (uint32_t pos = sStart; pos < sEnd;) {
                    const uint32_t n = (sEnd - pos < kLabelChunk) ? (sEnd - pos) : kLabelChunk;
                    if (!(subId == 0U && pos == 0U && n <= probeN)) {
                        Read(lbuf, labels[myRow * p->labels + pos], n);
                    }
                    bool hitNeg = false;
                    uint32_t i = 0U;
                    auto lbuf64 = lbuf.template ReinterpretCast<uint64_t>();
                    for (; i + 4U <= n; i += 4U) {
                        const uint64_t p01 = lbuf64.GetValue(i >> 1);
                        const uint64_t p23 = lbuf64.GetValue((i >> 1) + 1U);
                        const int32_t k0 = static_cast<int32_t>(p01);
                        const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                        const int32_t k2 = static_cast<int32_t>(p23);
                        const int32_t k3 = static_cast<int32_t>(p23 >> 32);
                        if ((k0 | k1 | k2 | k3) < 0) break;
                        const uint32_t u0 = static_cast<uint32_t>(k0);
                        if (u0 < size) cnt.SetValue(u0, cnt.GetValue(u0) + 1);
                        const uint32_t u1 = static_cast<uint32_t>(k1);
                        if (u1 < size) cnt.SetValue(u1, cnt.GetValue(u1) + 1);
                        const uint32_t u2 = static_cast<uint32_t>(k2);
                        if (u2 < size) cnt.SetValue(u2, cnt.GetValue(u2) + 1);
                        const uint32_t u3 = static_cast<uint32_t>(k3);
                        if (u3 < size) cnt.SetValue(u3, cnt.GetValue(u3) + 1);
                    }
                    for (; i < n; ++i) {
                        const int32_t k = lbuf.GetValue(i);
                        if (k < 0) { hitNeg = true; break; }
                        const uint32_t u = static_cast<uint32_t>(k);
                        if (u < size) cnt.SetValue(u, cnt.GetValue(u) + 1);
                    }
                    if (hitNeg) { localHitNeg = 1; break; }
                    pos += n;
                }
                if (subId > 0U) {
                    Wait<HardEvent::S_MTE3>();
                    const DataCopyExtParams wrH{1, static_cast<uint32_t>(size * 4U), 0, 0, 0};
                    DataCopyPad(wsHist[uint64_t(id) * histSlotElems], cnt, wrH);
                    Wait<HardEvent::MTE3_S>();
                }
                lbuf.SetValue(0, localHitNeg);
                Wait<HardEvent::S_MTE3>();
                const DataCopyExtParams wrM{1, 4U, 0, 0, 0};
                DataCopyPad(wsHistMeta[uint64_t(id) * 128ULL], lbuf, wrM);
                Wait<HardEvent::MTE3_S>();
            }
        }
        SyncAll<true>();
        if (!handled) return false;
        if (subId > 0U) {
            outPartSum = 0.0f;
            return true;
        }
        auto metaBuf = pairBufA.Get<int32_t>();
        const uint64_t rowFirstId = myRow * uint64_t(subWorkers);
        Read(metaBuf, wsHistMeta[rowFirstId * 128ULL], histW * 128U);
        uint32_t kStop = histW - 1U;
        for (uint32_t w = 0U; w < histW; ++w) {
            if (metaBuf.GetValue(w * 128U) != 0) {
                kStop = w;
                break;
            }
        }
        auto vals = xBuf.Get<T>();
        auto tmpCnt = pairBufA.Get<int32_t>();
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyExtParams rdX{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padH{false, 0, 0, 0};
        const DataCopyExtParams rdH{1, static_cast<uint32_t>(size * 4U), 0, 0, 0};
        Wait<HardEvent::S_MTE2>();
        DataCopyPad(vals, x[myRow * p->classes], rdX, padX);
        Wait<HardEvent::MTE2_V>();
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) {
            x32 = vals.template ReinterpretCast<float>();
        } else {
            x32 = x32Buf.Get<float>();
            CastXToFp32(x32, vals, size);
            PipeBarrier<PIPE_V>();
        }
        auto tmpCntB = pairBufB.Get<int32_t>();
        uint32_t w = 1U;
        for (; w + 1U <= kStop; w += 2U) {
            Wait<HardEvent::V_MTE2>();
            DataCopyPad(tmpCnt, wsHist[(rowFirstId + uint64_t(w)) * histSlotElems], rdH, padH);
            DataCopyPad(tmpCntB, wsHist[(rowFirstId + uint64_t(w + 1U)) * histSlotElems], rdH, padH);
            Wait<HardEvent::MTE2_V>();
            Add(tmpCnt, tmpCnt, tmpCntB, size);
            PipeBarrier<PIPE_V>();
            Add(cnt, cnt, tmpCnt, size);
            PipeBarrier<PIPE_V>();
        }
        if (w <= kStop) {
            Wait<HardEvent::V_MTE2>();
            DataCopyPad(tmpCnt, wsHist[(rowFirstId + uint64_t(w)) * histSlotElems], rdH, padH);
            Wait<HardEvent::MTE2_V>();
            Add(cnt, cnt, tmpCnt, size);
            PipeBarrier<PIPE_V>();
        }
        Wait<HardEvent::V_MTE3>();
        EmitCountsRange(myRow, 0ULL, cnt, size);
        auto sortA = pairBufA.Get<float>();
        auto sortB = pairBufB.Get<float>();
        auto swork = sumWorkBuf.Get<float>();
        auto maskTmp = GetMask();
        auto keyBuf = sortB;
        Cast(maskTmp, cnt, RoundMode::CAST_NONE, size);
        Adds(keyBuf, x32, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Mins(maskTmp, maskTmp, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Sub(keyBuf, keyBuf, maskTmp, size);
        auto wU32 = cnt.template ReinterpretCast<uint32_t>();
        if (size < sizePad64) {
            Wait<HardEvent::V_S>();
            for (uint32_t i = size; i < sizePad64; ++i) {
                keyBuf.SetValue(i, -3.4028234e38f);
                wU32.SetValue(i, 0U);
            }
            Wait<HardEvent::S_V>();
        } else {
            PipeBarrier<PIPE_V>();
        }
        const bool inA = SortPairs32(sortA, sortB, keyBuf, wU32, sizePad64);
        Wait<HardEvent::MTE3_S>();
        Wait<HardEvent::S_V>();
        auto sortedF = inA ? sortA : sortB;
        auto otherP = inA ? sortB : sortA;
        return EvalSortedRowVec(sortedF, otherP, cnt, x32, swork, size, sizePad64, outPartSum);
    }
    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp, GM_ADDR wp,
                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn) {
        pipe = pipeIn;
        p = plan;
        const uint32_t id = GetBlockIdx();
        uint32_t workers = static_cast<uint32_t>(p->cores);
        if (id >= workers) return;
        tile = static_cast<uint32_t>(p->tile);
        pairStride = tile;
        stageCounts = false;
        slottedStage = false;
        boundaryStage = false;
        hasSortWs = false;
        mySortSlot = 0;
        myCountStageBase = 0;
        myRowStart = 0;
        countSlotElems = 0;
        x.SetGlobalBuffer((__gm__ T*)xp);
        labels.SetGlobalBuffer((__gm__ int32_t*)tp);
        counts.SetGlobalBuffer((__gm__ int32_t*)cp);
        if constexpr (sizeof(T) == 4) y32.SetGlobalBuffer((__gm__ float*)yp);
        else y16.SetGlobalBuffer((__gm__ uint16_t*)yp);
        bool earlyDirectBatch = false;
        if (workers == 1 && p->rows >= 1 && p->rows <= 255 && p->classes >= 16 && p->classes <= 2048 &&
            p->labels > 0 && p->rows * p->classes <= 2048 && p->rows * p->labels <= 2048) {
            earlyDirectBatch = true;
        }
        const bool cpUnaligned = (workers > 1) ? ((reinterpret_cast<uint64_t>(cp) & 31ULL) != 0ULL) : false;
        const bool compactY = !p->reduction && workers > 1U && workers <= p->rows &&
            p->classes >= 32ULL && p->classes <= 512ULL && !(p->classes % 8ULL);
        const bool compact = compactY || (workers > 1U && workers <= p->rows && p->reduction &&
            p->classes >= 32ULL && p->classes <= 4096ULL && (!(p->classes % 8ULL) ||
            (p->rows >= 8ULL && p->classes <= 512ULL && !(p->classes % 4ULL))));
        if (compact) {
            slotWords = 8U;
            if (cpUnaligned || (!compactY && wp == nullptr)) {
                if (id != 0U) return;
                workers = 1U;
            }
        }
        const bool ypUnaligned = (workers > 1 && !p->reduction) ? ((reinterpret_cast<uint64_t>(yp) & 31ULL) != 0ULL) : false;
        constexpr uint64_t yRowUnit = 32ULL / sizeof(T);
        const uint64_t groupsY = (p->rows + yRowUnit - 1ULL) / yRowUnit;
        const bool hostDirectY = (workers > 1 && !p->reduction && uint64_t(workers) <= p->rows &&
                                  p->rows >= 2ULL * yRowUnit && uint64_t(workers) <= groupsY);
        uint64_t countRowUnit = 1ULL;
        bool useFullSlotted = false;
        bool needSlottedStage = false;
        if (workers > 1) {
            if (hostDirectY) {
                if (cpUnaligned || ypUnaligned) {
                    workers = 1;
                    if (id >= workers) return;
                } else {
                    countRowUnit = yRowUnit;
                }
            } else {
                const uint64_t rawCountRowUnit = 32ULL / Gcd64(32ULL, p->classes * 4ULL);
                const uint64_t rawGroups = (p->rows + rawCountRowUnit - 1ULL) / rawCountRowUnit;
                const uint64_t workDiv = (p->reduction == 0) ? ((p->classes >= 128ULL) ? 256ULL : 128ULL) : 64ULL;
                const uint64_t maxByWork = ((p->rows * p->classes) / workDiv > 1ULL) ? ((p->rows * p->classes) / workDiv) : 1ULL;
                uint64_t targetW = static_cast<uint64_t>(workers);
                if (p->rows < targetW) targetW = p->rows;
                if (maxByWork < targetW) targetW = maxByWork;
                const bool canStageCounts = (wp != nullptr);
                const uint64_t minWorkerElems = (uint64_t(workers) > p->rows) ? p->classes : ((p->rows / uint64_t(workers)) * p->classes);
                useFullSlotted = (p->rows * p->classes <= 1048576ULL && minWorkerElems < 768ULL);
                const bool rawLimitsParallel = !compact && (rawCountRowUnit > 1ULL) &&
                    ((workers > p->rows) || (rawGroups * 2ULL <= targetW));
                needSlottedStage = (canStageCounts && (rawLimitsParallel || cpUnaligned));
                if (wp == nullptr || (cpUnaligned && !canStageCounts)) {
                    workers = 1;
                }
                if (id >= workers) return;
                countRowUnit = (canStageCounts && rawLimitsParallel) ? 1ULL : rawCountRowUnit;
            }
        }
        const bool intraRow = (workers > 1 && workers > p->rows);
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
        if (earlyDirectBatch) {
            maxB = static_cast<uint32_t>(p->rows);
        } else if (!intraRow && p->classes >= 16 && p->classes <= 512 && p->labels > 0 && p->labels <= 2048) {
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
        const bool useBatchRows = (maxB >= 2U) || earlyDirectBatch;
        const bool useTinyBatch = (!earlyDirectBatch) && (maxTinyB >= 1U);
        uint32_t bufElems = 0U;
        if (earlyDirectBatch) {
            const uint32_t rows = static_cast<uint32_t>(p->rows);
            const uint32_t count = rows * classes32;
            const uint32_t labelsCount = rows * label32;
            const uint32_t strideElems = rows * cStride32;
            const uint32_t stridePad32 = (strideElems + 31U) / 32U * 32U;
            bufElems = stridePad32;
            pairStride = stridePad32;
            pipe->InitBuffer(countsBuf, (count * 4 + 31) / 32 * 32);
            pipe->InitBuffer(xBuf, strideElems * sizeof(T));
            if constexpr (sizeof(T) == 2) pipe->InitBuffer(x32Buf, strideElems * 4);
            pipe->InitBuffer(labelsBuf, (labelsCount * 4 + 31) / 32 * 32);
            pipe->InitBuffer(pairBufA, stridePad32 * 2U * 4U);
            pipe->InitBuffer(pairBufB, stridePad32 * 2U * 4U);
            pipe->InitBuffer(sumWorkBuf, 9088 * 4);
            pipe->InitBuffer(outBuf, (rows * sizeof(T) + 31) / 32 * 32);
            if (cStride32 <= 2040U && rows >= 2U) {
                const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
                pipe->InitBuffer(brcBuf, rowsPad * 16U * 4U);
            }
            if (classes32 >= 32U) { scanOffStride = 512U; pipe->InitBuffer(scanOffBuf, scanOffStride * 3U * 4U); }
        } else {
            const uint32_t batchElems = useBatchRows ? (maxB * cStride32) : (useTinyBatch ? (maxTinyB * classes32) : 0U);
            const uint32_t rawBufElems = (batchElems > tile) ? batchElems : tile;
            bufElems = (rawBufElems >= 64U) ? ((rawBufElems + 63U) / 64U * 64U) : ((rawBufElems >= 32U) ? ((rawBufElems + 31U) / 32U * 32U) : rawBufElems);
            pairStride = bufElems;
            const uint32_t effB = useBatchRows ? maxB : maxTinyB;
            const uint32_t labelElems = ((useBatchRows || useTinyBatch) && effB * label32 > kLabelChunk) ? (effB * label32) : kLabelChunk;
            pipe->InitBuffer(countsBuf, bufElems * 4);
            pipe->InitBuffer(xBuf, (bufElems * sizeof(T) + 31) / 32 * 32);
            if constexpr (sizeof(T) == 2) pipe->InitBuffer(x32Buf, bufElems * 4);
            pipe->InitBuffer(labelsBuf, (labelElems * 4U + 31U) & ~31U);
            pipe->InitBuffer(pairBufA, (bufElems + 8U) * 2U * 4U);
            pipe->InitBuffer(pairBufB, bufElems * 2U * 4U);
            pipe->InitBuffer(sumWorkBuf, (useBatchRows ? 9088U : 1792U) * 4);
            const uint32_t outBytes = ((useBatchRows || useTinyBatch) && effB * sizeof(T) > 512U) ? ((effB * sizeof(T) + 31U) / 32U * 32U) : 512U;
            pipe->InitBuffer(outBuf, outBytes);
            if (useBatchRows && cStride32 <= 2040U) {
                const uint32_t rowsPad = (maxB + 7U) / 8U * 8U;
                pipe->InitBuffer(brcBuf, rowsPad * 16U * 4U);
            }
            if (classes32 >= 32U) { scanOffStride = (classes32 > 512U) ? 1024U : 512U; pipe->InitBuffer(scanOffBuf, scanOffStride * 3U * 4U); }
        }
        const uint64_t divisor = p->classes ? p->classes : 1;
        const float invDiv = 1.0f / static_cast<float>(static_cast<int32_t>(divisor));
        uint64_t ySlotElems = 0;
        uint64_t baseG = 1, extraG = 0;
        uint64_t rStart = 0, rEnd = p->rows;
        uint32_t subWorkers = 1, subId = 0;
        bool directYNoSync = (workers == 1);
        if (workers > 1) {
            uint64_t yWsBytes = 0ULL;
            uint64_t countsStageBytes = 0ULL;
            if (!hostDirectY) {
                yWsBytes = uint64_t(workers) * slotWords * 4ULL;
                if (!p->reduction && !intraRow) {
                    const uint64_t alignY = compactY ? 32ULL : 512ULL;
                    const uint64_t ySlotBytes = ((maxRowsPerCore * sizeof(T)) + alignY - 1ULL) / alignY * alignY;
                    ySlotElems = ySlotBytes / sizeof(T);
                    yWsBytes = uint64_t(workers) * ySlotBytes;
                }
                wsSlots.SetGlobalBuffer((__gm__ uint32_t*)wp);
                if constexpr (sizeof(T) == 4) wsY32.SetGlobalBuffer((__gm__ float*)wp);
                else wsY16.SetGlobalBuffer((__gm__ uint16_t*)wp);
                if (useFullSlotted) {
                    if (intraRow) countsStageBytes = p->rows * (((p->classes * 4ULL + 511ULL) / 512ULL) * 512ULL);
                    else countsStageBytes = uint64_t(workers) * (((maxRowsPerCore * p->classes * 4ULL + 511ULL) / 512ULL) * 512ULL);
                } else {
                    countsStageBytes = uint64_t(workers) * 1536ULL;
                }
                if (compact) countsStageBytes = 0ULL;
                if (needSlottedStage) {
                    stageCounts = true;
                    wsCounts.SetGlobalBuffer((__gm__ int32_t*)(wp + yWsBytes));
                    if (useFullSlotted) {
                        slottedStage = true;
                        if (intraRow) countSlotElems = ((p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                        else countSlotElems = ((maxRowsPerCore * p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                    } else {
                        boundaryStage = true;
                    }
                }
                if (intraRow && (uint64_t(workers) / p->rows) >= 4ULL && p->classes >= 64ULL &&
                    p->classes <= 4096ULL && p->labels >= 1024ULL && wp != nullptr) {
                    hasHistWs = true;
                    histSlotElems = ((p->classes * 4ULL + 511ULL) / 512ULL) * 128ULL;
                    uint64_t sortWsBytesLoc = 0ULL;
                    if (p->classes > 4096ULL && p->classes <= 16384ULL) {
                        const uint64_t nTilesWs = (p->classes + 4095ULL) / 4096ULL;
                        sortWsBytesLoc = p->rows * nTilesWs * 32768ULL;
                    }
                    const uint64_t histBaseBytes = yWsBytes + countsStageBytes + sortWsBytesLoc;
                    wsHist.SetGlobalBuffer((__gm__ int32_t*)(wp + histBaseBytes));
                    wsHistMeta.SetGlobalBuffer((__gm__ int32_t*)(wp + histBaseBytes + uint64_t(workers) * histSlotElems * 4ULL));
                }
            }
            if (p->classes > 4096ULL && p->classes <= 16384ULL && wp != nullptr) {
                hasSortWs = true;
                const uint64_t nTilesWs = (p->classes + 4095ULL) / 4096ULL;
                const uint64_t sortBaseBytes = hostDirectY ? 0ULL : (yWsBytes + countsStageBytes);
                wsSort.SetGlobalBuffer((__gm__ float*)(wp + sortBaseBytes));
                const uint64_t writerIdx = intraRow ? (uint64_t(id) / (workers / p->rows)) : uint64_t(id);
                mySortSlot = writerIdx * nTilesWs * 8192ULL;
            }
            if (intraRow) {
                subWorkers = workers / static_cast<uint32_t>(p->rows);
                const uint64_t myRow = id / subWorkers;
                subId = id % subWorkers;
                rStart = myRow;
                rEnd = myRow + 1ULL;
                myRowStart = myRow;
                myCountStageBase = myRow * countSlotElems;
                myEStart = myRow * p->classes;
                myEEnd = myEStart + p->classes;
                myBoundSlot = myRow * 384ULL;
                if (boundaryStage) ComputeBoundaryRange(reinterpret_cast<uint64_t>(cp), myEStart, myEEnd, myIntStart, myIntEnd);
            } else {
                const uint64_t totalGroups = (p->rows + countRowUnit - 1) / countRowUnit;
                baseG = totalGroups / workers;
                extraG = totalGroups % workers;
                const uint64_t gStart = id * baseG + (id < extraG ? id : extraG);
                const uint64_t gCount = baseG + (id < extraG ? 1 : 0);
                rStart = gStart * countRowUnit;
                rEnd = (gStart + gCount) * countRowUnit;
                if (rStart > p->rows) rStart = p->rows;
                if (rEnd > p->rows) rEnd = p->rows;
                myRowStart = rStart;
                myCountStageBase = uint64_t(id) * countSlotElems;
                myEStart = rStart * p->classes;
                myEEnd = rEnd * p->classes;
                myBoundSlot = uint64_t(id) * 384ULL;
                if (boundaryStage) ComputeBoundaryRange(reinterpret_cast<uint64_t>(cp), myEStart, myEEnd, myIntStart, myIntEnd);
                const bool ypAligned = (reinterpret_cast<uint64_t>(yp) & 31ULL) == 0ULL;
                const bool ySplitAligned = ((baseG * countRowUnit) % yRowUnit == 0ULL) &&
                                           (extraG == 0ULL || (((baseG + 1ULL) * countRowUnit) % yRowUnit == 0ULL));
                directYNoSync = (!p->reduction && !stageCounts && ypAligned && ySplitAligned);
            }
        } else if (p->classes > 4096ULL && p->classes <= 16384ULL && wp != nullptr) {
            hasSortWs = true;
            wsSort.SetGlobalBuffer((__gm__ float*)wp);
            mySortSlot = 0ULL;
        }
        float workerSum = 0.0f;
        bool workerExact = false;
        if constexpr (kPath == 1U) {
            const bool writeYWs = (workers > 1) && (!directYNoSync);
            for (uint64_t r0 = rStart; r0 < rEnd; r0 += maxB) {
                const uint32_t cr = (rEnd - r0 < maxB) ? static_cast<uint32_t>(rEnd - r0) : maxB;
                ProcessBatchChunk(r0, cr, classes32, label32, cStride32, earlyDirectBatch, writeYWs,
                                  writeYWs ? (uint64_t(id) * ySlotElems + (r0 - rStart)) : 0ULL,
                                  workerSum, workerExact);
            }
            if (earlyDirectBatch) return;
            if (workers > 1 && p->reduction) WriteFastSlot(id, workerSum, workerExact);
        } else {
            bool ranTiny = false;
            if constexpr (kPath == 0U) {
                if (useTinyBatch) {
                    const bool writeYWs = (workers > 1) && (!directYNoSync);
                    for (uint64_t r0 = rStart; r0 < rEnd; r0 += maxTinyB) {
                        const uint32_t cr = (rEnd - r0 < maxTinyB) ? static_cast<uint32_t>(rEnd - r0) : maxTinyB;
                        ProcessTinyClassChunk(r0, cr, classes32, label32, writeYWs,
                                              writeYWs ? (uint64_t(id) * ySlotElems + (r0 - rStart)) : 0ULL,
                                              workerSum, workerExact);
                    }
                    if (workers > 1 && p->reduction) WriteFastSlot(id, workerSum, workerExact);
                    ranTiny = true;
                }
            }
            if (!ranTiny) {
            bool handledParHist = false;
            if constexpr (kPath == 0U) {
                if (intraRow && hasHistWs) {
                    float partSum = 0.0f;
                    const bool okH = RunParHistIntraRow(id, rStart, subId, subWorkers, partSum, handledParHist);
                    if (handledParHist) {
                        workerSum = okH ? partSum : 0.0f;
                        workerExact = !okH;
                    }
                }
            }
            if (!handledParHist) {
                constexpr uint32_t outCap = 512U / sizeof(T);
                const bool packWsY = (!intraRow && !p->reduction && (workers > 1U || (rEnd - rStart) > 1ULL));
                uint32_t buffered = 0;
                uint64_t bufOffset = 0;
                uint32_t pendingBits = 0U;
                auto outF32 = outBuf.Get<float>();
                auto outU16 = outBuf.Get<uint16_t>();
                auto outU64 = outBuf.Get<uint64_t>();
                auto outU32 = outBuf.Get<uint32_t>();
                for (uint64_t r = rStart; r < rEnd; ++r) {
                    float rSum = 0.0f;
                    const bool ok = RowFast(r, rSum, true, subId, subWorkers);
                    if (intraRow) {
                        workerSum = ok ? rSum : 0.0f;
                        workerExact = !ok;
                    } else if (!p->reduction) {
                        uint32_t bits = 0;
                        const float val = ok ? (rSum * invDiv) : 0.0f;
                        if (ok && Finite(val) && !Near16Tie(val)) {
                            bits = FloatToOutBits(val);
                        } else {
                            MarginSum one{};
                            RowExact(r, one, !ok);
                            bits = Result(one, divisor);
                        }
                        if (!packWsY) {
                            StoreBits(r, bits);
                        } else {
                            if constexpr (sizeof(T) == 4) {
                                if ((buffered & 1U) == 0U) {
                                    pendingBits = bits;
                                    ++buffered;
                                    if (r + 1ULL == rEnd || buffered == outCap) {
                                        FloatWord v; v.u = bits;
                                        outF32.SetValue(buffered - 1U, v.f);
                                    }
                                } else {
                                    outU64.SetValue(buffered >> 1, static_cast<uint64_t>(pendingBits) | (static_cast<uint64_t>(bits) << 32));
                                    ++buffered;
                                }
                            } else {
                                const uint32_t b16 = bits & 0xffffU;
                                if ((buffered & 1U) == 0U) {
                                    pendingBits = b16;
                                    ++buffered;
                                    if (r + 1ULL == rEnd || buffered == outCap) {
                                        outU16.SetValue(buffered - 1U, static_cast<uint16_t>(b16));
                                    }
                                } else {
                                    outU32.SetValue(buffered >> 1, pendingBits | (b16 << 16));
                                    ++buffered;
                                }
                            }
                            if (buffered == outCap) {
                                if (directYNoSync) {
                                    if constexpr (sizeof(T) == 4) Write(y32[rStart + bufOffset], outF32, buffered);
                                    else Write(y16[rStart + bufOffset], outU16, buffered);
                                } else {
                                    if constexpr (sizeof(T) == 4) Write(wsY32[uint64_t(id) * ySlotElems + bufOffset], outF32, buffered);
                                    else Write(wsY16[uint64_t(id) * ySlotElems + bufOffset], outU16, buffered);
                                }
                                bufOffset += buffered;
                                buffered = 0;
                            }
                        }
                    } else {
                        if (ok) workerSum += rSum;
                        else {
                            workerExact = true;
                            MarginSum dummy{};
                            RowExact(r, dummy, true);
                        }
                    }
                }
                DrainRowFastMte3();
                if (packWsY && buffered) {
                    if (directYNoSync) {
                        if constexpr (sizeof(T) == 4) Write(y32[rStart + bufOffset], outF32, buffered);
                        else Write(y16[rStart + bufOffset], outU16, buffered);
                    } else {
                        if constexpr (sizeof(T) == 4) Write(wsY32[uint64_t(id) * ySlotElems + bufOffset], outF32, buffered);
                        else Write(wsY16[uint64_t(id) * ySlotElems + bufOffset], outU16, buffered);
                    }
                }
            }
            if (workers > 1 && (intraRow || p->reduction)) {
                WriteFastSlot(id, workerSum, workerExact);
            }
            }
        }
        if (workers == 1) {
            if (p->reduction) {
                const uint64_t finalDiv = p->reduction == 1 ? divisor * p->rows : divisor;
                const float val = finalDiv ? (workerSum / static_cast<float>(static_cast<int64_t>(finalDiv))) : 0.0f;
                if (!workerExact && p->rows > 0 && p->classes > 0 && Finite(val) && !Near16Tie(val)) {
                    StoreBits(0, FloatToOutBits(val));
                } else {
                    MarginSum exact{};
                    for (uint64_t r = 0; r < p->rows; ++r) RowExact(r, exact, false);
                    StoreBits(0, Result(exact, finalDiv));
                }
            }
            return;
        }
        if (!intraRow && directYNoSync) return;
        SyncAll<true>();
        const uint64_t fBase = intraRow ? 1ULL : baseG;
        const uint64_t fExtra = intraRow ? 0ULL : extraG;
        const uint64_t fUnit = intraRow ? 1ULL : countRowUnit;
        if (boundaryStage) FlushBoundaryCounts(id, workers, cp, intraRow, fBase, fExtra, fUnit);
        else if (stageCounts) CopyStagedCountsSlotted(id, workers, cp, intraRow, fBase, fExtra, fUnit);
        if (!p->reduction) {
            if (!intraRow) {
                ParallelGatherYFromWs(id, workers, yp, ySlotElems, baseG, extraG, countRowUnit, bufElems, useBatchRows ? 9088U : 1792U);
            } else if (id == 0) {
                const bool readAllSlots = workers <= tile / kFastPayloadWords;
                auto slots = pairBufB.Get<uint32_t>();
                if (readAllSlots) ReadFastSlots(slots, 0, workers);
                for (uint64_t r = 0; r < p->rows; ++r) {
                    const uint32_t firstSlot = static_cast<uint32_t>(r) * subWorkers;
                    float rSum = 0.0f;
                    bool exactNeeded = false;
                    if (readAllSlots) SumFastSlots(slots[firstSlot * kFastPayloadWords], subWorkers, rSum, exactNeeded);
                    else GatherFastSlots(firstSlot, subWorkers, rSum, exactNeeded);
                    const float val = rSum * invDiv;
                    if (!exactNeeded && Finite(val) && !Near16Tie(val)) {
                        StoreBits(r, FloatToOutBits(val));
                    } else {
                        const bool saved = stageCounts; stageCounts = false;
                        MarginSum one{}; RowExact(r, one, false); stageCounts = saved;
                        StoreBits(r, Result(one, divisor));
                    }
                }
            }
        } else if (id == 0) {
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
};
template<class T>
class SmallTinyLoss {
    TPipe* pipe;
    TBuf<TPosition::VECCALC> countsBuf, xBuf, x32Buf, labelsBuf, workBuf, brcBuf, outBuf;
    GlobalTensor<T> x;
    GlobalTensor<int32_t> labels, counts;
    GlobalTensor<float> y32;
    GlobalTensor<uint16_t> y16;
    const MultilabelMarginLossTilingData* p;
    template<HardEvent e> __aicore__ inline void Wait() {
        const auto id = pipe->FetchEventID(e);
        SetFlag<e>(id);
        WaitFlag<e>(id);
    }
    __aicore__ inline bool Finite(float xval) const {
        FloatWord v; v.f = xval;
        return (v.u & 0x7f800000U) != 0x7f800000U;
    }
    __aicore__ inline uint32_t Result(const MarginSum& s, uint64_t divisor) const {
        if constexpr (sizeof(T) == 4) return s.Rounded(divisor, 23, 127);
        return p->bf16 ? s.Rounded(divisor, 7, 127) : s.Rounded(divisor, 10, 15);
    }
    __aicore__ inline uint32_t Narrow(float val) const {
        if (p->bf16) { FloatWord v; v.f = val; return (v.u + 0x7fffU + ((v.u >> 16) & 1U)) >> 16; }
        half h = static_cast<half>(val);
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h));
    }
    __aicore__ inline void StoreOut(LocalTensor<float> out32, LocalTensor<uint16_t> out16, uint32_t idx, uint32_t bits) const {
        if constexpr (sizeof(T) == 4) { FloatWord v; v.u = bits; out32.SetValue(idx, v.f); }
        else out16.SetValue(idx, static_cast<uint16_t>(bits));
    }
    __aicore__ inline void ExactRange(LocalTensor<T> vals, LocalTensor<int32_t> cnt,
                                      uint32_t rBegin, uint32_t rEnd, uint32_t classes, uint32_t cStride,
                                      MarginSum& sum) const {
        float otherReg[256];
        for (uint32_t r = rBegin; r < rEnd; ++r) {
            const uint32_t cBase = r * classes;
            const uint32_t xBase = r * cStride;
            uint32_t n = 0;
            for (uint32_t ci = 0; ci < classes; ++ci) {
                if (cnt.GetValue(cBase + ci) == 0) {
                    otherReg[n++] = InputValue<T>::Read(vals.GetValue(xBase + ci)) + 1.0f;
                }
            }
            for (uint32_t ci = 0; ci < classes; ++ci) {
                const int32_t w = cnt.GetValue(cBase + ci);
                if (w > 0) {
                    const float score = InputValue<T>::Read(vals.GetValue(xBase + ci));
                    for (uint32_t j = 0; j < n; ++j) {
                        const float d = otherReg[j] - score;
                        if (d > 0.0f) {
                            for (int32_t k = 0; k < w; ++k) sum.AddTerm(d);
                        } else if (d != d) {
                            sum.nan = true;
                        }
                    }
                }
            }
        }
    }
    __aicore__ inline void CastXToFp32Small(LocalTensor<float> dst, LocalTensor<T> src, uint32_t count) const {
        if constexpr (sizeof(T) == 4) {
            (void)dst; (void)src; (void)count;
        } else if (p->bf16) {
            Cast(dst, src.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, count);
        } else {
            Cast(dst, src.template ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
        }
    }
public:
    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,
                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn) {
        pipe = pipeIn;
        p = plan;
        if (GetBlockIdx() != 0U) return;
        const uint32_t rows = static_cast<uint32_t>(p->rows);
        const uint32_t classes = static_cast<uint32_t>(p->classes);
        const uint32_t labelCount = static_cast<uint32_t>(p->labels);
        const uint32_t totalElems = rows * classes;
        const uint32_t totalLabels = rows * labelCount;
        const uint32_t yCount = p->reduction ? 1U : rows;
        x.SetGlobalBuffer((__gm__ T*)xp);
        labels.SetGlobalBuffer((__gm__ int32_t*)tp);
        counts.SetGlobalBuffer((__gm__ int32_t*)cp);
        if constexpr (sizeof(T) == 4) y32.SetGlobalBuffer((__gm__ float*)yp);
        else y16.SetGlobalBuffer((__gm__ uint16_t*)yp);
        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(classes));
        if (classes < 16U) {
            const uint32_t cntBytes = (totalElems * 4U + 31U) & ~31U;
            const uint32_t xBytes = (totalElems * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;
            const uint32_t lBytes = (totalLabels * 4U + 31U) & ~31U;
            const uint32_t oBytes = (yCount * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;
            pipe->InitBuffer(workBuf, cntBytes + xBytes + lBytes + oBytes);
            auto rawU8 = workBuf.Get<uint8_t>();
            auto cnt = rawU8.template ReinterpretCast<int32_t>();
            auto vals = rawU8[cntBytes].template ReinterpretCast<T>();
            auto ids = rawU8[cntBytes + xBytes].template ReinterpretCast<int32_t>();
            auto out32 = rawU8[cntBytes + xBytes + lBytes].template ReinterpretCast<float>();
            auto out16 = rawU8[cntBytes + xBytes + lBytes].template ReinterpretCast<uint16_t>();
            const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
            const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
            const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
            const DataCopyExtParams rdL{1, static_cast<uint32_t>(totalLabels * 4U), 0, 0, 0};
            DataCopyPad(vals, x, rdX, padX);
            DataCopyPad(ids, labels, rdL, padL);
            Wait<HardEvent::MTE2_S>();
            float totalSum = 0.0f;
            bool needExactAll = false;
            auto ids64 = ids.template ReinterpretCast<uint64_t>();
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            auto vals64 = vals.template ReinterpretCast<uint64_t>();
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t base = row * classes;
                const uint32_t lbase = row * labelCount;
                int32_t cReg[16];
                for (uint32_t j = 0; j < classes; ++j) cReg[j] = 0;
                uint8_t uniq[16];
                uint32_t numT = 0;
                uint32_t j = 0;
                if ((lbase & 1U) != 0U && j < labelCount) {
                    const int32_t label = ids.GetValue(lbase);
                    if (label < 0) j = labelCount;
                    else {
                        const uint32_t ul = static_cast<uint32_t>(label);
                        if (ul < classes) {
                            if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                            cReg[ul] += 1;
                        }
                        j = 1U;
                    }
                }
                for (; j + 2U <= labelCount; j += 2U) {
                    const uint64_t p01 = ids64.GetValue((lbase + j) >> 1);
                    const int32_t k0 = static_cast<int32_t>(p01);
                    if (k0 < 0) { j = labelCount; break; }
                    const uint32_t u0 = static_cast<uint32_t>(k0);
                    if (u0 < classes) {
                        if (cReg[u0] == 0) uniq[numT++] = static_cast<uint8_t>(u0);
                        cReg[u0] += 1;
                    }
                    const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                    if (k1 < 0) { j = labelCount; break; }
                    const uint32_t u1 = static_cast<uint32_t>(k1);
                    if (u1 < classes) {
                        if (cReg[u1] == 0) uniq[numT++] = static_cast<uint8_t>(u1);
                        cReg[u1] += 1;
                    }
                }
                if (j < labelCount) {
                    const int32_t label = ids.GetValue(lbase + j);
                    if (label >= 0) {
                        const uint32_t ul = static_cast<uint32_t>(label);
                        if (ul < classes) {
                            if (cReg[ul] == 0) uniq[numT++] = static_cast<uint8_t>(ul);
                            cReg[ul] += 1;
                        }
                    }
                }
                if (((base & 1U) == 0U) && ((classes & 1U) == 0U)) {
                    for (uint32_t ci = 0; ci < classes; ci += 2U) {
                        const uint64_t p01 = static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci])) |
                                             (static_cast<uint64_t>(static_cast<uint32_t>(cReg[ci + 1U])) << 32);
                        cnt64.SetValue((base + ci) >> 1, p01);
                    }
                } else {
                    for (uint32_t ci = 0; ci < classes; ++ci) cnt.SetValue(base + ci, cReg[ci]);
                }
                float rowSum = 0.0f;
                bool rowFinite = true;
                if (numT > 0 && numT < classes) {
                    float xReg[16];
                    if constexpr (sizeof(T) == 4) {
                        uint32_t xi = 0;
                        if ((base & 1U) != 0U) { xReg[0] = InputValue<T>::Read(vals.GetValue(base)); xi = 1U; }
                        for (; xi + 2U <= classes; xi += 2U) {
                            const uint64_t pack = vals64.GetValue((base + xi) >> 1);
                            FloatWord w0, w1;
                            w0.u = static_cast<uint32_t>(pack);
                            w1.u = static_cast<uint32_t>(pack >> 32);
                            xReg[xi] = w0.f;
                            xReg[xi + 1U] = w1.f;
                        }
                        if (xi < classes) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                    } else {
                        for (uint32_t xi = 0; xi < classes; ++xi) xReg[xi] = InputValue<T>::Read(vals.GetValue(base + xi));
                    }
                    float otherReg[16];
                    uint32_t n = 0;
                    for (uint32_t ci = 0; ci < classes; ++ci) {
                        if (cReg[ci] == 0) {
                            const float sh = xReg[ci] + 1.0f;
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
                    if (!rowFinite || !Finite(val)) {
                        MarginSum one{};
                        ExactRange(vals, cnt, row, row + 1U, classes, classes, one);
                        StoreOut(out32, out16, row, Result(one, classes));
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
                if (needExactAll || !Finite(val)) {
                    MarginSum total{};
                    ExactRange(vals, cnt, 0U, rows, classes, classes, total);
                    StoreOut(out32, out16, 0U, Result(total, div));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(0U, val);
                    else out16.SetValue(0U, static_cast<uint16_t>(Narrow(val)));
                }
            }
            Wait<HardEvent::S_MTE3>();
            const DataCopyExtParams wrC{1, static_cast<uint32_t>(totalElems * 4U), 0, 0, 0};
            DataCopyPad(counts, cnt, wrC);
            const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};
            if constexpr (sizeof(T) == 4) DataCopyPad(y32, out32, wrY);
            else DataCopyPad(y16, out16, wrY);
            Wait<HardEvent::MTE3_S>();
            return;
        }
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t cStride = (classes <= 64U)
            ? ((classes + blockElems - 1U) / blockElems * blockElems)
            : ((classes + 63U) / 64U * 64U);
        const uint32_t totalStride = rows * cStride;
        const uint32_t totalStridePad = (totalStride + 7U) & ~7U;
        const uint32_t rowsPad = (rows + 7U) & ~7U;
        const uint32_t chunks64 = (cStride > 64U) ? (cStride >> 6) : 1U;
        const uint32_t rowSumElems = ((rows * chunks64 + 63U) & ~63U);
        const uint32_t cntBytes = (totalElems * 4U + 31U) & ~31U;
        const uint32_t xBytes = (totalStride * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;
        const uint32_t x32Bytes = (sizeof(T) == 2) ? (totalStridePad * 4U) : 0U;
        const uint32_t lBytes = (totalLabels * 4U + 31U) & ~31U;
        const uint32_t wBytes = (totalStridePad * 4U + rowSumElems * 2U) * 4U;
        const uint32_t brcBytes = (rows > 1U && cStride <= 64U) ? ((rowsPad * 16U + 64U * rowsPad * 2U) * 4U) : 0U;
        const uint32_t oBytes = (yCount * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;
        pipe->InitBuffer(workBuf, cntBytes + xBytes + x32Bytes + lBytes + wBytes + brcBytes + oBytes);
        auto rawU8 = workBuf.Get<uint8_t>();
        auto cnt = rawU8.template ReinterpretCast<int32_t>();
        auto vals = rawU8[cntBytes].template ReinterpretCast<T>();
        LocalTensor<float> x32;
        if constexpr (sizeof(T) == 4) x32 = vals.template ReinterpretCast<float>();
        else x32 = rawU8[cntBytes + xBytes].template ReinterpretCast<float>();
        const uint32_t offL = cntBytes + xBytes + x32Bytes;
        auto ids = rawU8[offL].template ReinterpretCast<int32_t>();
        const uint32_t offW = offL + lBytes;
        auto shifted = rawU8[offW].template ReinterpretCast<float>();
        const uint32_t offBrc = offW + wBytes;
        const uint32_t offOut = offBrc + brcBytes;
        auto out32 = rawU8[offOut].template ReinterpretCast<float>();
        auto out16 = rawU8[offOut].template ReinterpretCast<uint16_t>();
        auto mask = shifted[totalStridePad];
        auto acc = shifted[totalStridePad * 2U];
        auto work = shifted[totalStridePad * 3U];
        auto rowSumVec = shifted[totalStridePad * 4U];
        auto finSumVec = shifted[totalStridePad * 4U + rowSumElems];
        const DataCopyPadExtParams<T> padX{false, 0, 0, 0};
        const DataCopyPadExtParams<int32_t> padL{false, 0, 0, 0};
        if (classes == cStride) {
            const DataCopyExtParams rdX{1, static_cast<uint32_t>(totalElems * sizeof(T)), 0, 0, 0};
            DataCopyPad(vals, x, rdX, padX);
        } else {
            const uint32_t rowBlkElems = (classes + blockElems - 1U) / blockElems * blockElems;
            const uint32_t dstStrideBlk = ((cStride - rowBlkElems) * sizeof(T)) >> 5;
            const DataCopyExtParams rdX2{static_cast<uint16_t>(rows), static_cast<uint32_t>(classes * sizeof(T)), 0, dstStrideBlk, 0};
            DataCopyPad(vals, x, rdX2, padX);
        }
        const DataCopyExtParams rdL{1, static_cast<uint32_t>(totalLabels * 4U), 0, 0, 0};
        DataCopyPad(ids, labels, rdL, padL);
        Duplicate(cnt, int32_t(0), totalElems);
        Duplicate(mask, 1.0f, totalStridePad);
        Duplicate(acc, 0.0f, totalStridePad);
        Wait<HardEvent::MTE2_V>();
        if constexpr (sizeof(T) == 2) {
            CastXToFp32Small(x32, vals, totalStride);
            PipeBarrier<PIPE_V>();
        }
        Adds(shifted, x32, 1.0f, totalStride);
        Wait<HardEvent::MTE2_S>();
        Wait<HardEvent::V_S>();
        uint8_t uniq[2048];
        uint16_t rowOff[64];
        uint8_t rowNumT[64];
        uint32_t uniqTotal = 0;
        uint32_t maxNumT = 0;
        bool anyActive = false;
        auto ids64 = ids.template ReinterpretCast<uint64_t>();
        for (uint32_t row = 0; row < rows; ++row) {
            rowOff[row] = static_cast<uint16_t>(uniqTotal);
            const uint32_t base = row * classes;
            const uint32_t lbase = row * labelCount;
            const uint32_t xbase = row * cStride;
            uint32_t numT = 0;
            uint32_t j = 0;
            if ((lbase & 1U) != 0U && j < labelCount) {
                const int32_t k = ids.GetValue(lbase);
                if (k < 0) j = labelCount;
                else {
                    const uint32_t u = static_cast<uint32_t>(k);
                    if (u < classes) {
                        const int32_t prev = cnt.GetValue(base + u);
                        if (prev == 0) {
                            uniq[uniqTotal++] = static_cast<uint8_t>(u);
                            ++numT;
                            mask.SetValue(xbase + u, 0.0f);
                        }
                        cnt.SetValue(base + u, prev + 1);
                    }
                    j = 1U;
                }
            }
            for (; j + 2U <= labelCount; j += 2U) {
                const uint64_t p01 = ids64.GetValue((lbase + j) >> 1);
                const int32_t k0 = static_cast<int32_t>(p01);
                if (k0 < 0) { j = labelCount; break; }
                const uint32_t u0 = static_cast<uint32_t>(k0);
                if (u0 < classes) {
                    const int32_t prev = cnt.GetValue(base + u0);
                    if (prev == 0) {
                        uniq[uniqTotal++] = static_cast<uint8_t>(u0);
                        ++numT;
                        mask.SetValue(xbase + u0, 0.0f);
                    }
                    cnt.SetValue(base + u0, prev + 1);
                }
                const int32_t k1 = static_cast<int32_t>(p01 >> 32);
                if (k1 < 0) { j = labelCount; break; }
                const uint32_t u1 = static_cast<uint32_t>(k1);
                if (u1 < classes) {
                    const int32_t prev = cnt.GetValue(base + u1);
                    if (prev == 0) {
                        uniq[uniqTotal++] = static_cast<uint8_t>(u1);
                        ++numT;
                        mask.SetValue(xbase + u1, 0.0f);
                    }
                    cnt.SetValue(base + u1, prev + 1);
                }
            }
            if (j < labelCount) {
                const int32_t k = ids.GetValue(lbase + j);
                if (k >= 0) {
                    const uint32_t u = static_cast<uint32_t>(k);
                    if (u < classes) {
                        const int32_t prev = cnt.GetValue(base + u);
                        if (prev == 0) {
                            uniq[uniqTotal++] = static_cast<uint8_t>(u);
                            ++numT;
                            mask.SetValue(xbase + u, 0.0f);
                        }
                        cnt.SetValue(base + u, prev + 1);
                    }
                }
            }
            if (classes < cStride) {
                for (uint32_t ci = classes; ci < cStride; ++ci) {
                    mask.SetValue(xbase + ci, 0.0f);
                    shifted.SetValue(xbase + ci, 0.0f);
                }
            }
            if (numT == classes) numT = 0;
            rowNumT[row] = static_cast<uint8_t>(numT);
            if (numT > 0) {
                anyActive = true;
                if (numT > maxNumT) maxNumT = numT;
            }
        }
        Wait<HardEvent::S_MTE3>();
        const DataCopyExtParams wrC{1, static_cast<uint32_t>(totalElems * 4U), 0, 0, 0};
        DataCopyPad(counts, cnt, wrC);
        bool finiteRows[64];
        for (uint32_t r = 0; r < rows; ++r) finiteRows[r] = true;
        if (anyActive) {
            Wait<HardEvent::S_V>();
            Mul(work, shifted, mask, totalStride);
            PipeBarrier<PIPE_V>();
            if (chunks64 == 1U) {
                WholeReduceSum(finSumVec, work, static_cast<int32_t>(cStride), static_cast<int32_t>(rows),
                               1, 1, static_cast<int32_t>(cStride >> 3));
            } else {
                WholeReduceSum(finSumVec, work, 64, static_cast<int32_t>(rows * chunks64), 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            bool grouped = rows >= 2U && rows <= 8U && cStride > 64U && maxNumT <= 16U;
            for (uint32_t r = 0; grouped && r < rows; ++r) grouped = rowNumT[r] == maxNumT;
            if (grouped) {
                int32_t weights[8];
                for (uint32_t t = 0; t < maxNumT; ++t) {
                    bool weighted = false;
                    for (uint32_t r = 0; r < rows; ++r) {
                        const uint32_t u = uniq[rowOff[r] + t];
                        const uint32_t xbase = r * cStride;
                        const float score = x32.GetValue(xbase + u);
                        if (!Finite(score)) finiteRows[r] = false;
                        weights[r] = cnt.GetValue(r * classes + u);
                        if (weights[r] != 1) weighted = true;
                        Adds(work[xbase], shifted[xbase], Finite(score) ? -score : 0.0f, cStride);
                    }
                    PipeBarrier<PIPE_V>();
                    if (t == 0U && !weighted) {
                        Maxs(acc, work, 0.0f, totalStride);
                        PipeBarrier<PIPE_V>();
                        continue;
                    }
                    Maxs(work, work, 0.0f, totalStride);
                    PipeBarrier<PIPE_V>();
                    if (weighted) {
                        for (uint32_t r = 0; r < rows; ++r) {
                            if (weights[r] == 1) continue;
                            const uint32_t xbase = r * cStride;
                            Muls(work[xbase], work[xbase], static_cast<float>(weights[r]), cStride);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    Add(acc, acc, work, totalStride);
                    PipeBarrier<PIPE_V>();
                }
            } else if (rows == 1U || cStride > 64U || maxNumT > 64U) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t nT = rowNumT[r];
                    if (nT == 0 || !finiteRows[r]) continue;
                    const uint32_t off = rowOff[r];
                    const uint32_t base = r * classes;
                    const uint32_t xbase = r * cStride;
                    for (uint32_t t = 0; t < nT; ++t) {
                        const uint32_t u = uniq[off + t];
                        const float score = x32.GetValue(xbase + u);
                        if (!Finite(score)) { finiteRows[r] = false; break; }
                        const int32_t wu = cnt.GetValue(base + u);
                        Adds(work[xbase], shifted[xbase], -score, classes);
                        PipeBarrier<PIPE_V>();
                        if (t == 0U && wu == 1) {
                            Maxs(acc[xbase], work[xbase], 0.0f, classes);
                            PipeBarrier<PIPE_V>();
                            continue;
                        }
                        Maxs(work[xbase], work[xbase], 0.0f, classes);
                        PipeBarrier<PIPE_V>();
                        if (wu != 1) {
                            const float wf = static_cast<float>(wu);
                            Muls(work[xbase], work[xbase], wf, classes);
                            PipeBarrier<PIPE_V>();
                        }
                        Add(acc[xbase], acc[xbase], work[xbase], classes);
                        PipeBarrier<PIPE_V>();
                    }
                }
            } else {
                auto brcS = rawU8[offBrc].template ReinterpretCast<float>();
                auto brcW = brcS[rowsPad * 8U];
                auto srcSAll = brcS[rowsPad * 16U];
                auto srcWAll = srcSAll[64U * rowsPad];
                bool allW1[64];
                for (uint32_t t = 0; t < maxNumT; ++t) {
                    bool w1 = true;
                    const uint32_t slot = t * rowsPad;
                    for (uint32_t r = 0; r < rows; ++r) {
                        if (t < rowNumT[r]) {
                            const uint32_t u = uniq[rowOff[r] + t];
                            const float score = x32.GetValue(r * cStride + u);
                            if (!Finite(score)) {
                                finiteRows[r] = false;
                                srcSAll.SetValue(slot + r, 0.0f);
                                srcWAll.SetValue(slot + r, 0.0f);
                                w1 = false;
                            } else {
                                srcSAll.SetValue(slot + r, -score);
                                const int32_t wu = cnt.GetValue(r * classes + u);
                                if (wu != 1) w1 = false;
                                srcWAll.SetValue(slot + r, static_cast<float>(wu));
                            }
                        } else {
                            srcSAll.SetValue(slot + r, 0.0f);
                            srcWAll.SetValue(slot + r, 0.0f);
                            w1 = false;
                        }
                    }
                    allW1[t] = w1;
                }
                Wait<HardEvent::S_V>();
                const uint8_t bRep = static_cast<uint8_t>(rowsPad >> 3);
                const uint8_t rowBlk = static_cast<uint8_t>(cStride >> 3);
                const BinaryRepeatParams brcAddP{1, 1, 0, rowBlk, rowBlk, 1};
                for (uint32_t t = 0; t < maxNumT; ++t) {
                    const uint32_t slot = t * rowsPad;
                    Brcb(brcS, srcSAll[slot], bRep, BrcbRepeatParams{1, 8});
                    if (!allW1[t]) Brcb(brcW, srcWAll[slot], bRep, BrcbRepeatParams{1, 8});
                    PipeBarrier<PIPE_V>();
                    Add(work, shifted, brcS, cStride, static_cast<uint8_t>(rows), brcAddP);
                    PipeBarrier<PIPE_V>();
                    if (t == 0U && allW1[t]) {
                        Maxs(acc, work, 0.0f, totalStride);
                        PipeBarrier<PIPE_V>();
                        continue;
                    }
                    Maxs(work, work, 0.0f, totalStride);
                    PipeBarrier<PIPE_V>();
                    if (!allW1[t]) {
                        Mul(work, work, brcW, cStride, static_cast<uint8_t>(rows), brcAddP);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(acc, acc, work, totalStride);
                    PipeBarrier<PIPE_V>();
                }
            }
            Mul(acc, acc, mask, totalStride);
            PipeBarrier<PIPE_V>();
            if (chunks64 == 1U) {
                WholeReduceSum(rowSumVec, acc, static_cast<int32_t>(cStride), static_cast<int32_t>(rows),
                               1, 1, static_cast<int32_t>(cStride >> 3));
            } else {
                WholeReduceSum(rowSumVec, acc, 64, static_cast<int32_t>(rows * chunks64), 1, 1, 8);
            }
            Wait<HardEvent::V_S>();
        }
        float totalSum = 0.0f;
        bool needExactAll = false;
        for (uint32_t r = 0; r < rows; ++r) {
            float rSum = 0.0f;
            if (anyActive && rowNumT[r] > 0) {
                float fSum = 0.0f;
                for (uint32_t c64 = 0; c64 < chunks64; ++c64) {
                    fSum += finSumVec.GetValue(r * chunks64 + c64);
                    rSum += rowSumVec.GetValue(r * chunks64 + c64);
                }
                if (!Finite(fSum)) finiteRows[r] = false;
            }
            const bool rOk = finiteRows[r] && Finite(rSum);
            if (!rOk) needExactAll = true;
            if (!p->reduction) {
                const float val = rSum * invC;
                if (!rOk || !Finite(val)) {
                    MarginSum one{};
                    ExactRange(vals, cnt, r, r + 1U, classes, cStride, one);
                    StoreOut(out32, out16, r, Result(one, classes));
                } else {
                    if constexpr (sizeof(T) == 4) out32.SetValue(r, val);
                    else out16.SetValue(r, static_cast<uint16_t>(Narrow(val)));
                }
            } else {
                totalSum += rSum;
            }
        }
        if (p->reduction) {
            const uint64_t div = p->reduction == 1 ? uint64_t(rows) * classes : uint64_t(classes);
            const float val = totalSum / static_cast<float>(static_cast<int64_t>(div));
            if (needExactAll || !Finite(val)) {
                MarginSum total{};
                ExactRange(vals, cnt, 0U, rows, classes, cStride, total);
                StoreOut(out32, out16, 0U, Result(total, div));
            } else {
                if constexpr (sizeof(T) == 4) out32.SetValue(0U, val);
                else out16.SetValue(0U, static_cast<uint16_t>(Narrow(val)));
            }
        }
        Wait<HardEvent::MTE3_S>();
        Wait<HardEvent::S_MTE3>();
        const DataCopyExtParams wrY{1, static_cast<uint32_t>(yCount * sizeof(T)), 0, 0, 0};
        if constexpr (sizeof(T) == 4) DataCopyPad(y32, out32, wrY);
        else DataCopyPad(y16, out16, wrY);
        Wait<HardEvent::MTE3_S>();
    }
};
}
template<uint32_t schMode>
__global__ __aicore__ void kernelB(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                                   GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, p, tiling);
    if constexpr (schMode == 3) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        if (NSB::RawSmallTiny<float>(x, target, y, is_target, p)) return;
#endif
        AscendC::TPipe pipe;
        NSB::SmallTinyLoss<float> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == 4) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        if (NSB::RawSmallTiny<half>(x, target, y, is_target, p)) return;
#endif
        AscendC::TPipe pipe;
        NSB::SmallTinyLoss<half> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == 5) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        if (NSB::RawSmallTiny<uint16_t>(x, target, y, is_target, p)) return;
#endif
        AscendC::TPipe pipe;
        NSB::SmallTinyLoss<uint16_t> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == 6) {
        AscendC::TPipe pipe;
        NSB::MultilabelMarginLoss<float, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 7) {
        AscendC::TPipe pipe;
        NSB::MultilabelMarginLoss<half, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 8) {
        AscendC::TPipe pipe;
        NSB::MultilabelMarginLoss<uint16_t, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 9) {
        AscendC::TPipe pipe;
        NSB::MultilabelMarginLoss<float, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 10) {
        AscendC::TPipe pipe;
        NSB::MultilabelMarginLoss<half, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 11) {
        AscendC::TPipe pipe;
        NSB::MultilabelMarginLoss<uint16_t, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 1) {
        AscendC::TPipe pipe;
        NSB::MultilabelMarginLoss<float, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == 2) {
        AscendC::TPipe pipe;
        NSB::MultilabelMarginLoss<uint16_t, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else {
        AscendC::TPipe pipe;
        NSB::MultilabelMarginLoss<half, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    }
}

