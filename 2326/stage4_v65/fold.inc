// Independent lane blocks. The middle phase issues one Add and two conversions
// to disjoint ranges. q offsets are in BF16 elements, s offsets in floats.
static __aicore__ __attribute__((noinline)) void FoldColumns(LocalTensor<float> s,
    LocalTensor<float> data, LocalTensor<bfloat16_t> q, uint32_t rows,
    uint32_t pitch, uint32_t first, uint32_t end) {
    if (first >= end) return;
    if (rows <= 8U || end-first < 3U) {
        for (uint32_t c=first; c<end; ++c)
            OrderedStep(s, data[c*pitch], q, rows);
        return;
    }
    const uint32_t nb = rows > 16U ? 8U : rows-8U;
    const uint32_t nc = rows > 16U ? rows-16U : 0U;
    // Prime A, then A/B. Groups start one phase apart.
    Add(s,s,data[first*pitch],8U);
    PipeBarrier<PIPE_V>();
    Cast(q,s,RoundMode::CAST_RINT,8U);
    Add(s[8],s[8],data[first*pitch+8U],nb);
    PipeBarrier<PIPE_V>();
    for (uint32_t c=first; c<end; ++c) {
        Cast(s,q,RoundMode::CAST_NONE,8U);
        Cast(q[16],s[8],RoundMode::CAST_RINT,nb);
        if (nc) Add(s[16],s[16],data[c*pitch+16U],nc);
        PipeBarrier<PIPE_V>();
        if (c+1U<end) Add(s,s,data[(c+1U)*pitch],8U);
        Cast(s[8],q[16],RoundMode::CAST_NONE,nb);
        if (nc) Cast(q[32],s[16],RoundMode::CAST_RINT,nc);
        PipeBarrier<PIPE_V>();
        if (c+1U<end) {
            Cast(q,s,RoundMode::CAST_RINT,8U);
            Add(s[8],s[8],data[(c+1U)*pitch+8U],nb);
        }
        if (nc) Cast(s[16],q[32],RoundMode::CAST_NONE,nc);
        if (nc || c+1U<end) PipeBarrier<PIPE_V>();
    }
}

// A 16x16 transpose, repeated over width. The last partial group aliases
// row zero only on the read side. Each destination block has a unique address.
__aicore__ inline void PackColumns(LocalTensor<uint16_t> dst, LocalTensor<uint16_t> src,
                                  uint32_t rows, uint32_t stride, uint32_t pitch) {
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.dstHighHalf=false;
    prm.srcHighHalf=false;
    prm.repeatTimes=static_cast<uint8_t>(stride/16U);
    prm.srcRepStride=stride>16U ? 1U : 0U;
    prm.dstRepStride=stride>16U ? static_cast<uint16_t>(pitch) : 0U;
    for (uint32_t r=0;r<rows;r+=16U) {
        for (uint32_t j=0;j<16U;++j) {
            from[j]=(uint64_t)src[(r+j<rows?r+j:0U)*stride].GetPhyAddr();
            to[j]=(uint64_t)dst[j*pitch+r].GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(to,from,prm);
    }
    PipeBarrier<PIPE_V>();
}
