// Exact binary32 square root followed by exact binary32 division of 1 by the root.
// N has 47 or 48 bits. For floor root r, N-r*r > r iff nearest root is r+1.
__aicore__ inline float TinyInvStd(float z) {
    FloatBits a; a.value=z;
    uint32_t m=a.bits & 0x7fffffU;
    int32_t e=static_cast<int32_t>((a.bits>>23)&255U)-127;
    if ((a.bits&0x7fffffffU)==0U) { a.bits|=0x7f800000U; return a.value; }
    if ((a.bits>>31) || e==128) {
        a.bits=(a.bits==0x7f800000U)?0U:0x7fc00000U;
        return a.value;
    }
    if (e==-127) {
        e=-126;
        while (m<0x800000U) { m<<=1; --e; }
    } else m|=0x800000U;
    uint64_t n=uint64_t(m)<<(23+(e&1));
    uint64_t r=0;
    for (uint64_t b=1ULL<<46; b!=0ULL; b>>=2) {
        if (n>=r+b) { n-=r+b; r=(r>>1)+b; }
        else r>>=1;
    }
    if (n>r) ++r;
    int32_t exp=(e-(e&1))/2+127;
    if (r==0x1000000ULL) { r>>=1; ++exp; }
    const uint64_t scale=1ULL<<47;
    uint64_t q=scale/r;
    const uint64_t twice=(scale-q*r)<<1;
    if (twice>r || (twice==r && (q&1ULL))) ++q;
    a.bits=(static_cast<uint32_t>(252-exp)<<23)+static_cast<uint32_t>(q);
    return a.value;
}
__aicore__ inline float TinyRound(float v) {
    return Number<uint16_t>::Read(Number<uint16_t>::Write(v));
}
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
template<bool MIX>
__aicore__ inline float ParamAt(__ubuf__ uint8_t* buf, uint32_t j) {
    if constexpr (MIX) return ((__ubuf__ float*)buf)[j];
    else return Number<uint16_t>::Read(((__ubuf__ uint16_t*)buf)[j]);
}
template<bool MIX>
__aicore__ inline void RawFold(GM_ADDR xp, GM_ADDR gp, GM_ADDR bp, GM_ADDR yp, GM_ADDR mp, GM_ADDR rp,
                               const LayerNormV3FastTilingData& p) {
    if (GetBlockIdx()!=0U) return;
    const uint32_t rows=static_cast<uint32_t>(p.rows), w=static_cast<uint32_t>(p.width);
    const uint32_t bytes=rows*w*2U;
    const bool gs=p.gammaPeriod==1ULL, bs=p.betaPeriod==1ULL;
    constexpr uint32_t unit=MIX?4U:2U;
    auto x=(__ubuf__ uint8_t*)uint64_t(256U);
    auto g=(__ubuf__ uint8_t*)uint64_t(1280U);
    auto b=(__ubuf__ uint8_t*)uint64_t(1536U);
    auto y=(__ubuf__ uint8_t*)uint64_t(1792U);
    auto mean=(__ubuf__ uint8_t*)uint64_t(2816U);
    auto inv=(__ubuf__ uint8_t*)uint64_t(2944U);
    copy_gm_to_ubuf_align_b8(x, (__gm__ uint8_t*)xp, 0, 1, bytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(g, (__gm__ uint8_t*)gp, 0, 1, (gs?1U:w)*unit, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(b, (__gm__ uint8_t*)bp, 0, 1, (bs?1U:w)*unit, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    auto v=(__ubuf__ uint16_t*)x;
    auto out=(__ubuf__ uint16_t*)y;
    for (uint32_t i=0; i<rows; ++i) {
        const uint32_t base=i*w;
        float sum=0.0f;
        uint32_t j=0;
        if (!(base&3U)) {
            for (;j+4U<=w;j+=4U) {
                const uint64_t u=((__ubuf__ uint64_t*)x)[(base+j)>>2];
                for (uint32_t t=0;t<4U;++t)
                    sum=TinyRound(sum+Number<uint16_t>::Read(static_cast<uint16_t>(u>>(t*16U))));
            }
        }
        for (;j<w;++j) sum=TinyRound(sum+Number<uint16_t>::Read(v[base+j]));
        const float mu=TinyRound(sum*p.invWidth);
        ((__ubuf__ uint16_t*)mean)[i]=Number<uint16_t>::Write(mu);
        float sq=0.0f;
        for (j=0;j<w;++j) {
            const float d=TinyRound(Number<uint16_t>::Read(v[base+j])-mu);
            out[base+j]=Number<uint16_t>::Write(d);
            sq=TinyRound(sq+TinyRound(d*d));
        }
        const float a=TinyInvStd(TinyRound(sq*p.invWidth)+p.epsilon);
        ((__ubuf__ uint16_t*)inv)[i]=Number<uint16_t>::Write(a);
        const float factor=gs ? a*ParamAt<MIX>(g,0U) : a;
        const float shift=bs ? ParamAt<MIX>(b,0U) : 0.0f;
        for (j=0;j<w;++j) {
            float z=Number<uint16_t>::Read(out[base+j])*factor;
            if (!gs) z*=ParamAt<MIX>(g,j);
            out[base+j]=Number<uint16_t>::Write(z+(bs?shift:ParamAt<MIX>(b,j)));
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)yp, y, 0, 1, bytes, 0, 0, 0, 0);
    if (mp!=nullptr) copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)mp, mean, 0, 1, rows*2U, 0, 0, 0, 0);
    if (rp!=nullptr) copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)rp, inv, 0, 1, rows*2U, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif
