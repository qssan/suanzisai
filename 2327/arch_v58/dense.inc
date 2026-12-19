    // K <= 2048. A local pair owns both signed counts. Only dirty pairs reach UB.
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
    // Exclusive carries between independent 64-lane scans, reset at every row.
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
