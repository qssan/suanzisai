    // Cold irregular broadcasts: only one scalar result per reduction, never one load per column.
    template<bool squares>
    __aicore__ inline float ColdFold(uint64_t offset, uint64_t n, float center) {
        auto slab = sumWorkBuf.Get<uint8_t>();
        auto input = slab.template ReinterpretCast<T>();
        auto values = slab[512].template ReinterpretCast<float>();
        auto index = slab[1536].template ReinterpretCast<int32_t>();
        auto cols = slab[9728].template ReinterpretCast<float>();
        auto sum = slab[17920].template ReinterpretCast<float>();
        auto tmp = slab[17952].template ReinterpretCast<bfloat16_t>();
        Duplicate(sum, 0.0f, 8U);
        Duplicate(index, static_cast<int32_t>(0), 8U);
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 1U; k < 256U; k *= 2U) {
            Adds(index[k*8U], index, static_cast<int32_t>(4U*k), static_cast<int32_t>(8U*k));
            PipeBarrier<PIPE_V>();
        }
        for (uint64_t j = 0; j < n; j += 256U) {
            const uint32_t count = static_cast<uint32_t>(n-j < 256U ? n-j : 256U);
            Load1D(input, x[offset+j], count);
            Sync<HardEvent::MTE2_V>();
            CastToFp32(values, input, count);
            PipeBarrier<PIPE_V>();
            if constexpr (squares) {
                Adds(values, values, -center, count);
                PipeBarrier<PIPE_V>();
                CastFromFp32(input, values, count);
                PipeBarrier<PIPE_V>();
                CastToFp32(values, input, count);
                PipeBarrier<PIPE_V>();
                Mul(values, values, values, count);
                PipeBarrier<PIPE_V>();
                CastFromFp32(input, values, count);
                PipeBarrier<PIPE_V>();
                CastToFp32(values, input, count);
                PipeBarrier<PIPE_V>();
            }
            Gather(cols.template ReinterpretCast<uint32_t>(), values.template ReinterpretCast<uint32_t>(),
                   index.template ReinterpretCast<uint32_t>(), 0U, count*8U);
            PipeBarrier<PIPE_V>();
            for (uint32_t c = 0; c < count; ++c) OrderedStep(sum, cols[c*8U], tmp, 1U);
            Sync<HardEvent::V_MTE2>();
        }
        Sync<HardEvent::V_S>();
        const float result = sum.GetValue(0);
        Sync<HardEvent::S_V>();
        return result;
    }

