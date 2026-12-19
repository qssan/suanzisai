    // Exclude all positive labels before reducing the upper hinge bound.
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

