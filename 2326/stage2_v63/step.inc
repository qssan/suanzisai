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

