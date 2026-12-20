#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#include <type_traits>
#include "layer_norm_v3_tiling_data.h"
#define __aicore__
#define __gm__
#define __ubuf__
using GM_ADDR=uint8_t*;
using half=_Float16;
unsigned GetBlockIdx(){return 0;}
struct bfloat16_t {uint16_t u;};
uint32_t bits(float f){uint32_t u;memcpy(&u,&f,4);return u;}
float fp(uint32_t u){float f;memcpy(&f,&u,4);return f;}
uint16_t narrow(float f){
    uint32_t n=bits(f),hi=n>>16,lo=n&65535;
    if((n&0x7fffffff)>0x7f800000)return hi|64;
    return hi+(lo>32768||(lo==32768&&(hi&1)));
}
namespace AscendC {
enum class TPosition{VECCALC,VECOUT};
enum class HardEvent{MTE2_V,MTE2_S,V_MTE3,S_V,V_MTE2,V_S,MTE3_V,MTE3_MTE2,MTE2_MTE3,MTE3_S,S_MTE2,S_MTE3};
enum class RoundMode{CAST_NONE,CAST_RINT};
enum{PIPE_V,PIPE_MTE3,PIPE_S,EVENT_ID0};
static int event[32],barriers,transposes,gathers,peak,allocSize;
alignas(32) uint8_t ub[180*1024];
void check(const void* p,size_t n){
    assert((uintptr_t(p)&31)==0 && (const uint8_t*)p>=ub && (const uint8_t*)p+n<=ub+allocSize);
}
template<HardEvent e>void SetFlag(int){assert(event[int(e)]++==0);}
template<HardEvent e>void WaitFlag(int){assert(--event[int(e)]==0);}
void set_flag(int,int,int){assert(event[4]++==0);}
void wait_flag(int,int,int){assert(--event[4]==0);}
template<int>void PipeBarrier(){++barriers;}
template<class T>struct LocalTensor{
    T* a=nullptr;
    template<class U>LocalTensor<U> ReinterpretCast(){return {(U*)a};}
    LocalTensor operator[](int i){return {a+i};}
    T GetValue(int i){return a[i];}
    void SetValue(int i,T v){a[i]=v;}
    uint64_t GetPhyAddr(){return uintptr_t(a);}
};
template<class T>struct GlobalTensor {
    T* a=nullptr;
    void SetGlobalBuffer(T* x){a=x;}
    GlobalTensor operator[](int i){return {a+i};}
    T GetValue(int i){return a[i];}
};
template<TPosition>struct TBuf{unsigned off=0;template<class T>LocalTensor<T> Get(){return {(T*)(ub+off)};}};
struct TPipe { unsigned used=0;
    int FetchEventID(HardEvent){return 0;}
    template<class B>void InitBuffer(B& buf,unsigned n){buf.off=used;used+=n;assert(used<=sizeof ub&&n%32==0);allocSize=used;peak=std::max(peak,(int)used);memset(ub+buf.off,0,n);}
};
struct BinaryRepeatParams{int d,s,t,dr,sr,tr;};
struct BrcbRepeatParams{int a,b;};
struct DataCopyExtParams{unsigned n,len,sg,dg,z;};
template<class T>struct DataCopyPadExtParams{bool pad;int a,b,c;};
template<class T>void DataCopy(LocalTensor<T> a,GlobalTensor<T> b,int n){check(a.a,n*sizeof(T));memcpy(a.a,b.a,n*sizeof(T));}
template<class T>void DataCopy(GlobalTensor<T> a,LocalTensor<T> b,int n){check(b.a,n*sizeof(T));memcpy(a.a,b.a,n*sizeof(T));}
template<class T>void DataCopyPad(LocalTensor<T> a,GlobalTensor<T> b,DataCopyExtParams p,DataCopyPadExtParams<T>){
    for(unsigned i=0;i<p.n;i++)memcpy((uint8_t*)a.a+i*((p.len+31)/32+p.dg)*32,(uint8_t*)b.a+i*(p.len+p.sg),p.len);
}
template<class T>void DataCopyPad(GlobalTensor<T> a,LocalTensor<T> b,DataCopyExtParams p){
    for(unsigned i=0;i<p.n;i++)memcpy((uint8_t*)a.a+i*(p.len+p.dg),(uint8_t*)b.a+i*((p.len+31)/32+p.sg)*32,p.len);
}
void dma(uint8_t* u,uint8_t* g,int n,bool load){
    assert(n>=1&&n<=65535);check(u,(n+31)/32*32);
    if(load)memcpy(u,g,n);else memcpy(g,u,n);
}
void copy_gm_to_ubuf_align_b8(uint8_t*u,uint8_t*g,int,int count,int n,int,int,int a,int b){assert(count==1&&!a&&!b);dma(u,g,n,true);}
void copy_ubuf_to_gm_align_b8(uint8_t*g,uint8_t*u,int,int count,int n,int,int,int a,int b){assert(count==1&&!a&&!b);dma(u,g,n,false);}
struct TransDataTo5HDParams{bool dstHighHalf,srcHighHalf;int repeatTimes,srcRepStride,dstRepStride;};
template<class T>void TransDataTo5HD(uint64_t (&dst)[16],uint64_t (&src)[16],TransDataTo5HDParams p){
    assert(p.repeatTimes>=1&&p.repeatTimes<=4&&!p.srcHighHalf&&!p.dstHighHalf);
    assert(p.srcRepStride==(p.repeatTimes==1?0:1)&&p.dstRepStride==(p.repeatTimes==1?0:p.dstRepStride));
    assert(p.repeatTimes==1 || (p.dstRepStride>=16 && p.dstRepStride<=64 && p.dstRepStride%16==0));++transposes;
    for(int t=0;t<p.repeatTimes;t++)for(int i=0;i<16;i++){
        auto in=(T*)(src[i]+t*p.srcRepStride*32);
        check(in,32);
        for(int j=0;j<16;j++){
            auto out=(T*)(dst[j]+t*p.dstRepStride*32);
            check(out,32); assert(out!=in); out[i]=in[j];
        }
    }
}
using F=LocalTensor<float>;
template<class T>void Duplicate(LocalTensor<T> a,T v,int n){check(a.a,n*sizeof(T));std::fill_n(a.a,n,v);}
template<class T>void Adds(LocalTensor<T>a,LocalTensor<T>b,T v,int n){for(int i=0;i<n;i++)a.a[i]=b.a[i]+v;}
void Muls(F a,F b,float v,int n){for(int i=0;i<n;i++)a.a[i]=b.a[i]*v;}
void Sqrt(F a,F b,int n){for(int i=0;i<n;i++)a.a[i]=std::sqrt(b.a[i]);}
void Div(F a,F b,F c,int n){for(int i=0;i<n;i++)a.a[i]=b.a[i]/c.a[i];}
void Add(F a,F b,F c,int n){for(int i=0;i<n;i++)a.a[i]=b.a[i]+c.a[i];}
void Sub(F a,F b,F c,int n){for(int i=0;i<n;i++)a.a[i]=b.a[i]-c.a[i];}
void Mul(F a,F b,F c,int n){for(int i=0;i<n;i++)a.a[i]=b.a[i]*c.a[i];}
#define BIN(name,op) void name(F a,F b,F c,int w,int r,BinaryRepeatParams p){assert(w<=64 && r<=255);for(int i=0;i<r;i++)for(int j=0;j<w;j++)a.a[i*p.dr*8+j]=b.a[i*p.sr*8+j] op c.a[i*p.tr*8+(p.t?j:j%8)];}
BIN(Add,+)
BIN(Sub,-)
BIN(Mul,*)
void Brcb(F a,F b,int n,BrcbRepeatParams){for(int i=0;i<n*8;i++)std::fill_n(a.a+8*i,8,b.a[i]);}
void WholeReduceSum(F a,F b,int w,int n,int,int,int stride){
    for(int i=0;i<n;i++){float s=0;for(int j=0;j<w;j++)s+=b.a[i*stride*8+j];a.a[i]=s;}
}
void BlockReduceSum(F a,F b,int n,int w,int,int,int){assert(w==64);for(int i=0;i<n*8;i++){float x=0;for(int j=0;j<8;j++)x+=b.a[i*8+j];a.a[i]=x;}}
template<class A,class B>void Cast(LocalTensor<A>a,LocalTensor<B>b,RoundMode m,int n){
    check(a.a,n*sizeof(A));check(b.a,n*sizeof(B));
    for(int i=0;i<n;i++){
        if constexpr(std::is_same_v<A,bfloat16_t>){assert(m==RoundMode::CAST_RINT);a.a[i].u=narrow(b.a[i]);}
        else if constexpr(std::is_same_v<B,bfloat16_t>)a.a[i]=fp(uint32_t(b.a[i].u)<<16);
        else a.a[i]=A(b.a[i]);
    }
}
void Gather(LocalTensor<uint32_t>a,LocalTensor<uint32_t>b,LocalTensor<uint32_t>idx,unsigned bias,int n){
    ++gathers;for(int i=0;i<n;i++){assert((uint8_t*)(b.a+(idx.a[i]+bias)/4+1)<=ub+allocSize);a.a[i]=b.a[(idx.a[i]+bias)/4];}
}
}
namespace AscendC{
template<class T>void AddImpl(T*a,T*b,T*c,int n){Add({a},{b},{c},n);}
template<class T,class U>void CastImpl(T*a,U*b,RoundMode m,int n){Cast(LocalTensor<T>{a},LocalTensor<U>{b},m,n);}
void pipe_barrier(int){barriers++;}
}

namespace NsLayerNormV3 {
using namespace AscendC;

union FloatBits { float value; uint32_t bits; };

template<class T> struct Number {
    __aicore__ static inline float Read(T x) { return static_cast<float>(x); }
    __aicore__ static inline T Write(float x) { return static_cast<T>(x); }
};
template<> struct Number<uint16_t> {
    __aicore__ static inline float Read(uint16_t x) {
        FloatBits f;
        f.bits = static_cast<uint32_t>(x) << 16;
        return f.value;
    }
    __aicore__ static inline uint16_t Write(float x) {
        FloatBits f;
        f.value = x;
        if ((f.bits & 0x7fffffffU) > 0x7f800000U) return (f.bits >> 16) | 0x40;
        return (f.bits + 0x7fffU + ((f.bits >> 16) & 1)) >> 16;
    }
};


#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
__aicore__ inline void TinyRead(uint64_t u, GM_ADDR g, uint32_t n) {
    auto dst = (__ubuf__ uint8_t*)u;
    copy_gm_to_ubuf_align_b8(dst, (__gm__ uint8_t*)g, 0, 1, n, 0, 0, 0, 0);
}
__aicore__ inline void TinyWrite(GM_ADDR g, uint64_t u, uint32_t n) {
    auto src = (__ubuf__ uint8_t*)u;
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)g, src, 0, 1, n, 0, 0, 0, 0);
}
#endif
template<class T>
class LayerNormV3Tiny {
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    GlobalTensor<T> x, gamma, beta, y, mean, rstd;

    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline void Load1D(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void LoadRows(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(T) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(T) > natBytes) ? ((rowStride * sizeof(T) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    __aicore__ inline void Write1D(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline void WriteRows(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

public:
    __aicore__ inline void RunTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        if (p->cores!=1U || p->width>64ULL || (p->width & 15ULL)!=0ULL) { ColdTiny(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p); return; }
        CoreTiny<true>(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p);
    }
    __aicore__ __attribute__((noinline)) void ColdTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        CoreTiny<false>(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p);
    }
    template<bool Slim>
    __aicore__ inline void CoreTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        const uint32_t id = GetBlockIdx();
        if (id >= p->cores) return;
        uint64_t rowStart = 0ULL, rowEnd = p->rows;
        if (!Slim && p->cores > 1U) {
            const uint64_t unit = p->rowUnit ? static_cast<uint64_t>(p->rowUnit) : 1ULL;
            const uint64_t groups = (p->rows + unit - 1ULL) / unit;
            const uint64_t base = groups / p->cores;
            const uint64_t extra = groups % p->cores;
            const uint64_t gStart = id * base + (id < extra ? id : extra);
            const uint64_t gCount = base + (id < extra ? 1ULL : 0ULL);
            rowStart = gStart * unit;
            rowEnd = (gStart + gCount) * unit;
            if (rowStart > p->rows) rowStart = p->rows;
            if (rowEnd > p->rows) rowEnd = p->rows;
            if (rowStart >= rowEnd) return;
        }
        const uint32_t rows = static_cast<uint32_t>(rowEnd - rowStart);
        const uint32_t width = static_cast<uint32_t>(p->width);
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = Slim ? width : (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
        const uint32_t elems = rows * rowStride;
        const bool gScalar = (p->gammaPeriod == 1ULL);
        const bool bScalar = (p->betaPeriod == 1ULL);
        const bool wantM = (meanAddr != nullptr);
        const bool wantR = (rstdAddr != nullptr);
        const bool pow2W = (width & (width - 1U)) == 0U;

        const uint64_t rowElemOff = rowStart * width;
        const bool xAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(xAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool yAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(yAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool gAl = !gScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(gammaAddr) & 31ULL) == 0ULL);
        const bool bAl = !bScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(betaAddr) & 31ULL) == 0ULL);

        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xAddr));
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gammaAddr));
        beta.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr));
        if (wantM) mean.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(meanAddr));
        if (wantR) rstd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstdAddr));

        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        const uint32_t chunks = full + (tail ? 1U : 0U);
        const bool useBrs = (width >= 128U && width <= 512U && tail == 0U && width == rowStride);
        const uint32_t blkCols = width / 8U;
        const uint32_t swElems = (Slim || width <= 64U) ? rowsPad : (useBrs ? (rows * blkCols) : (chunks * rowsPad));
        const uint32_t bSw = swElems * sizeof(float);
        const uint32_t bStat32 = rowsPad * sizeof(float);
        const uint32_t bBrc = rowsPad * 8U * sizeof(float);
        const uint32_t bData = elems * sizeof(T);
        const uint32_t bF32 = elems * sizeof(float);
        const uint32_t bParam = rowStride * sizeof(T);
        const uint32_t bParam32 = rowStride * sizeof(float);
        const uint32_t bStat16 = ((rowsPad * sizeof(T) + 31U) / 32U) * 32U;

        uint32_t off = 0U;
        const uint32_t oSw = off; off += bSw;
        const uint32_t oMean = off; off += bStat32;
        const uint32_t oRstd = off; off += bStat32;
        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oWVec = off; if constexpr (sizeof(T) == 4) { if (!pow2W) off += bStat32; }
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oY32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oOut = (sizeof(T) == 2) ? oX32 : off;
        if constexpr (sizeof(T) == 4) off += bData;
        const uint32_t oG = off; if (!Slim || !gScalar) off += bParam;
        const uint32_t oB = off; if (!Slim || !bScalar) off += bParam;
        const uint32_t oG32 = off; if constexpr (sizeof(T) == 2) { if (!gScalar) off += bParam32; }
        const uint32_t oB32 = off; if constexpr (sizeof(T) == 2) { if (!bScalar) off += bParam32; }
        const uint32_t oM16 = off; if constexpr (sizeof(T) == 2) off += bStat16;
        const uint32_t oR16 = off; if constexpr (sizeof(T) == 2) off += bStat16;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto input = slab[oIn].template ReinterpretCast<T>();
        auto output = slab[oOut].template ReinterpretCast<T>();
        auto scales = slab[oG].template ReinterpretCast<T>();
        auto biases = slab[oB].template ReinterpretCast<T>();

        LocalTensor<float> x32, y32, g32, b32, widthVec;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
            g32 = scales.template ReinterpretCast<float>();
            b32 = biases.template ReinterpretCast<float>();
        } else {
            x32 = slab[oX32].template ReinterpretCast<float>();
            y32 = slab[oY32].template ReinterpretCast<float>();
            if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();
            means16 = slab[oM16].template ReinterpretCast<T>();
            invs16 = slab[oR16].template ReinterpretCast<T>();
        }

        if (gAl) DataCopy(scales, gamma, width);
        else if (!Slim || !gScalar) Load1D(scales, gamma, gScalar ? 1U : width);
        if (bAl) DataCopy(biases, beta, width);
        else if (!Slim || !bScalar) Load1D(biases, beta, bScalar ? 1U : width);
        if (Slim) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            TinyRead((uint64_t)input.GetPhyAddr(),xAddr,elems*sizeof(T));
#else
            DataCopy(input,x,elems);
#endif
        } else if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        Duplicate(ones, p->sqrtWidth, rows);
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) Duplicate(widthVec, p->widthAsFloat, rows);
        }
        Sync<HardEvent::MTE2_V>();
        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar || bScalar) {
            if (!Slim) Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = Number<T>::Read(Slim ? gamma.GetValue(0) : scales.GetValue(0));
            if (bScalar) b0 = Number<T>::Read(Slim ? beta.GetValue(0) : biases.GetValue(0));
        }

        if constexpr (sizeof(T) == 2) {
            Cast(x32, input.template ReinterpretCast<half>(), RoundMode::CAST_NONE, elems);
            if (!gScalar) Cast(g32, scales.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowStride);
            if (!bScalar) Cast(b32, biases.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowStride);
            PipeBarrier<PIPE_V>();
        }

        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        const BinaryRepeatParams repBrc{1, 1, 0, repStride, repStride, 1};
        const BinaryRepeatParams repParam{1, 1, 1, repStride, repStride, 0};

        if (Slim || width <= 64U) {
            WholeReduceSum(mean32, x32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], x32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(mean32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], x32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], x32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(mean32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
        if (pow2W || sizeof(T) == 2) Muls(mean32, mean32, p->invWidth, rows);
        else Div(mean32, mean32, widthVec, rows);
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(means16.template ReinterpretCast<half>(), mean32, RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(mean32, means16.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowsPad);
        }
        PipeBarrier<PIPE_V>();
        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            Sub(x32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Sub(x32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Sub(x32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, x32, elems);
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            WholeReduceSum(rstd32, y32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], y32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(rstd32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], y32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], y32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(rstd32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        if (gScalar) {
            Muls(x32, x32, g0, elems);
        } else if (Slim || width <= 64U) {
            Mul(x32, x32, g32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(x32[c * 64U], x32[c * 64U], g32[c * 64U], 64, rCnt, repParam);
            if (tail) Mul(x32[full * 64U], x32[full * 64U], g32[full * 64U], tail, rCnt, repParam);
        }
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->wEps, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
        }
        Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            Mul(y32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(y32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Mul(y32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        if (bScalar) {
            Adds(y32, y32, b0, elems);
        } else if (Slim || width <= 64U) {
            Add(y32, y32, b32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Add(y32[c * 64U], y32[c * 64U], b32[c * 64U], 64, rCnt, repParam);
            if (tail) Add(y32[full * 64U], y32[full * 64U], b32[full * 64U], tail, rCnt, repParam);
        }
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(output.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, elems);
        }
        Sync<HardEvent::V_MTE3>();
        if (Slim) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            TinyWrite(yAddr,(uint64_t)output.GetPhyAddr(),elems*sizeof(T));
#else
            DataCopy(y,output,elems);
#endif
        } else if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);
        if (wantM) {
            if constexpr (sizeof(T) == 4) Write1D(mean[rowStart], mean32.template ReinterpretCast<T>(), rows);
            else Write1D(mean[rowStart], means16, rows);
        }
        if (wantR) {
            if constexpr (sizeof(T) == 4) Write1D(rstd[rowStart], rstd32.template ReinterpretCast<T>(), rows);
            else Write1D(rstd[rowStart], invs16, rows);
        }
    }
};

template<class T>
class LayerNormV3TinyBf16T {
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    GlobalTensor<T> x, gamma, beta, y, mean, rstd;

    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline void Load1D(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void LoadRows(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(T) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(T) > natBytes) ? ((rowStride * sizeof(T) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    __aicore__ inline void Write1D(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline void WriteRows(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

public:
    __aicore__ inline void RunTinyBf16(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        if (p->cores!=1U || p->width>64ULL || (p->width & 15ULL)!=0ULL) { ColdTiny(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p); return; }
        CoreTiny<true>(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p);
    }
    __aicore__ __attribute__((noinline)) void ColdTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        CoreTiny<false>(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p);
    }
    template<bool Slim>
    __aicore__ inline void CoreTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        const uint32_t id = GetBlockIdx();
        if (id >= p->cores) return;
        uint64_t rowStart = 0ULL, rowEnd = p->rows;
        if (!Slim && p->cores > 1U) {
            const uint64_t unit = p->rowUnit ? static_cast<uint64_t>(p->rowUnit) : 1ULL;
            const uint64_t groups = (p->rows + unit - 1ULL) / unit;
            const uint64_t base = groups / p->cores;
            const uint64_t extra = groups % p->cores;
            const uint64_t gStart = id * base + (id < extra ? id : extra);
            const uint64_t gCount = base + (id < extra ? 1ULL : 0ULL);
            rowStart = gStart * unit;
            rowEnd = (gStart + gCount) * unit;
            if (rowStart > p->rows) rowStart = p->rows;
            if (rowEnd > p->rows) rowEnd = p->rows;
            if (rowStart >= rowEnd) return;
        }
        const uint32_t rows = static_cast<uint32_t>(rowEnd - rowStart);
        const uint32_t width = static_cast<uint32_t>(p->width);
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = Slim ? width : (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
        const uint32_t elems = rows * rowStride;
        const bool gScalar = (p->gammaPeriod == 1ULL);
        const bool bScalar = (p->betaPeriod == 1ULL);
        const bool wantM = (meanAddr != nullptr);
        const bool wantR = (rstdAddr != nullptr);
        const bool pow2W = (width & (width - 1U)) == 0U;

        const uint64_t rowElemOff = rowStart * width;
        const bool xAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(xAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool yAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(yAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool gAl = !gScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(gammaAddr) & 31ULL) == 0ULL);
        const bool bAl = !bScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(betaAddr) & 31ULL) == 0ULL);

        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xAddr));
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gammaAddr));
        beta.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr));
        if (wantM) mean.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(meanAddr));
        if (wantR) rstd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstdAddr));

        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        const uint32_t chunks = full + (tail ? 1U : 0U);
        const bool useBrs = (width >= 128U && width <= 512U && tail == 0U && width == rowStride);
        const uint32_t blkCols = width / 8U;
        const uint32_t swElems = (Slim || width <= 64U) ? rowsPad : (useBrs ? (rows * blkCols) : (chunks * rowsPad));
        const uint32_t bSw = swElems * sizeof(float);
        const uint32_t bStat32 = rowsPad * sizeof(float);
        const uint32_t bBrc = rowsPad * 8U * sizeof(float);
        const uint32_t bData = elems * sizeof(T);
        const uint32_t bF32 = elems * sizeof(float);
        const uint32_t bParam = rowStride * sizeof(T);
        const uint32_t bParam32 = rowStride * sizeof(float);
        const uint32_t bStat16 = ((rowsPad * sizeof(T) + 31U) / 32U) * 32U;

        uint32_t off = 0U;
        const uint32_t oSw = off; off += bSw;
        const uint32_t oMean = off; off += bStat32;
        const uint32_t oRstd = off; off += bStat32;
        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oWVec = off; { if (!pow2W) off += bStat32; }
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oY32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oOut = (sizeof(T) == 2) ? oX32 : off;
        if constexpr (sizeof(T) == 4) off += bData;
        const uint32_t oG = off; if (!Slim || !gScalar) off += bParam;
        const uint32_t oB = off; if (!Slim || !bScalar) off += bParam;
        const uint32_t oG32 = off; if constexpr (sizeof(T) == 2) { if (!gScalar) off += bParam32; }
        const uint32_t oB32 = off; if constexpr (sizeof(T) == 2) { if (!bScalar) off += bParam32; }
        const uint32_t oM16 = off; if constexpr (sizeof(T) == 2) off += bStat16;
        const uint32_t oR16 = off; if constexpr (sizeof(T) == 2) off += bStat16;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto input = slab[oIn].template ReinterpretCast<T>();
        auto output = slab[oOut].template ReinterpretCast<T>();
        auto scales = slab[oG].template ReinterpretCast<T>();
        auto biases = slab[oB].template ReinterpretCast<T>();

        LocalTensor<float> x32, y32, g32, b32, widthVec;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
            g32 = scales.template ReinterpretCast<float>();
            b32 = biases.template ReinterpretCast<float>();
        } else {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = slab[oX32].template ReinterpretCast<float>();
            y32 = slab[oY32].template ReinterpretCast<float>();
            if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();
            means16 = slab[oM16].template ReinterpretCast<T>();
            invs16 = slab[oR16].template ReinterpretCast<T>();
        }

        if (gAl) DataCopy(scales, gamma, width);
        else if (!Slim || !gScalar) Load1D(scales, gamma, gScalar ? 1U : width);
        if (bAl) DataCopy(biases, beta, width);
        else if (!Slim || !bScalar) Load1D(biases, beta, bScalar ? 1U : width);
        if (Slim) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            TinyRead((uint64_t)input.GetPhyAddr(),xAddr,elems*sizeof(T));
#else
            DataCopy(input,x,elems);
#endif
        } else if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        Duplicate(ones, 1.0f, rows);
        {
            if (!pow2W) Duplicate(widthVec, p->widthAsFloat, rows);
        }
        Sync<HardEvent::MTE2_V>();
        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar || bScalar) {
            if (!Slim) Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = Number<T>::Read(Slim ? gamma.GetValue(0) : scales.GetValue(0));
            if (bScalar) b0 = Number<T>::Read(Slim ? beta.GetValue(0) : biases.GetValue(0));
        }

        if constexpr (sizeof(T) == 2) {
            Cast(x32, input.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elems);
            if (!gScalar) Cast(g32, scales.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowStride);
            if (!bScalar) Cast(b32, biases.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowStride);
            PipeBarrier<PIPE_V>();
        }

        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        const BinaryRepeatParams repBrc{1, 1, 0, repStride, repStride, 1};
        const BinaryRepeatParams repParam{1, 1, 1, repStride, repStride, 0};

        if (Slim || width <= 64U) {
            WholeReduceSum(mean32, x32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], x32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(mean32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], x32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], x32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(mean32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
        if (pow2W) Muls(mean32, mean32, p->invWidth, rows);
        else Div(mean32, mean32, widthVec, rows);
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            if (wantM) Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
        }
        PipeBarrier<PIPE_V>();
        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            Sub(x32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Sub(x32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Sub(x32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, x32, elems);
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            WholeReduceSum(rstd32, y32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], y32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(rstd32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], y32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], y32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(rstd32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
        if (pow2W) Muls(rstd32, rstd32, p->invWidth, rows);
        else Div(rstd32, rstd32, widthVec, rows);
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->epsilon, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
        }
        Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            Mul(y32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(y32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Mul(y32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        if (gScalar) {
            Muls(y32, y32, g0, elems);
        } else if (Slim || width <= 64U) {
            Mul(y32, y32, g32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(y32[c * 64U], y32[c * 64U], g32[c * 64U], 64, rCnt, repParam);
            if (tail) Mul(y32[full * 64U], y32[full * 64U], g32[full * 64U], tail, rCnt, repParam);
        }
        PipeBarrier<PIPE_V>();
        if (bScalar) {
            Adds(y32, y32, b0, elems);
        } else if (Slim || width <= 64U) {
            Add(y32, y32, b32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Add(y32[c * 64U], y32[c * 64U], b32[c * 64U], 64, rCnt, repParam);
            if (tail) Add(y32[full * 64U], y32[full * 64U], b32[full * 64U], tail, rCnt, repParam);
        }
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(output.template ReinterpretCast<bfloat16_t>(), y32, RoundMode::CAST_RINT, elems);
        }
        Sync<HardEvent::V_MTE3>();
        if (Slim) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            TinyWrite(yAddr,(uint64_t)output.GetPhyAddr(),elems*sizeof(T));
#else
            DataCopy(y,output,elems);
#endif
        } else if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);
        if (wantM) {
            if constexpr (sizeof(T) == 4) Write1D(mean[rowStart], mean32.template ReinterpretCast<T>(), rows);
            else Write1D(mean[rowStart], means16, rows);
        }
        if (wantR) {
            if constexpr (sizeof(T) == 4) Write1D(rstd[rowStart], rstd32.template ReinterpretCast<T>(), rows);
            else Write1D(rstd[rowStart], invs16, rows);
        }
    }
};


using LayerNormV3TinyBf16 = LayerNormV3TinyBf16T<uint16_t>;
template<class T>
class MixedTiny {
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    GlobalTensor<T> x, gamma, beta, y, mean, rstd;
    GlobalTensor<float> fg, fb;
    __aicore__ __attribute__((noinline)) void Weight(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n) {
        const DataCopyExtParams copy{1, n * 4U, 0, 0, 0};
        const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }

    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline void Load1D(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void LoadRows(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(T) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(T) > natBytes) ? ((rowStride * sizeof(T) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    __aicore__ inline void Write1D(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline void WriteRows(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

public:
    __aicore__ inline void RunTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        if (p->cores!=1U || p->width>64ULL || (p->width & 15ULL)!=0ULL) { ColdTiny(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p); return; }
        CoreTiny<true>(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p);
    }
    __aicore__ __attribute__((noinline)) void ColdTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        CoreTiny<false>(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p);
    }
    template<bool Slim>
    __aicore__ inline void CoreTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        const uint32_t id = GetBlockIdx();
        if (id >= p->cores) return;
        uint64_t rowStart = 0ULL, rowEnd = p->rows;
        if (!Slim && p->cores > 1U) {
            const uint64_t unit = p->rowUnit ? static_cast<uint64_t>(p->rowUnit) : 1ULL;
            const uint64_t groups = (p->rows + unit - 1ULL) / unit;
            const uint64_t base = groups / p->cores;
            const uint64_t extra = groups % p->cores;
            const uint64_t gStart = id * base + (id < extra ? id : extra);
            const uint64_t gCount = base + (id < extra ? 1ULL : 0ULL);
            rowStart = gStart * unit;
            rowEnd = (gStart + gCount) * unit;
            if (rowStart > p->rows) rowStart = p->rows;
            if (rowEnd > p->rows) rowEnd = p->rows;
            if (rowStart >= rowEnd) return;
        }
        const uint32_t rows = static_cast<uint32_t>(rowEnd - rowStart);
        const uint32_t width = static_cast<uint32_t>(p->width);
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = Slim ? width : (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
        const uint32_t elems = rows * rowStride;
        const bool gScalar = (p->gammaPeriod == 1ULL);
        const bool bScalar = (p->betaPeriod == 1ULL);
        constexpr bool mixed = true;
        if constexpr (mixed) {
            fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gammaAddr));
            fb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(betaAddr));
        }
        const bool wantM = (meanAddr != nullptr);
        const bool wantR = (rstdAddr != nullptr);
        const bool pow2W = (width & (width - 1U)) == 0U;

        const uint64_t rowElemOff = rowStart * width;
        const bool xAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(xAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool yAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(yAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool gAl = !gScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(gammaAddr) & 31ULL) == 0ULL);
        const bool bAl = !bScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(betaAddr) & 31ULL) == 0ULL);

        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xAddr));
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gammaAddr));
        beta.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr));
        if (wantM) mean.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(meanAddr));
        if (wantR) rstd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstdAddr));

        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        const uint32_t chunks = full + (tail ? 1U : 0U);
        const bool useBrs = (width >= 128U && width <= 512U && tail == 0U && width == rowStride);
        const uint32_t blkCols = width / 8U;
        const uint32_t swElems = (Slim || width <= 64U) ? rowsPad : (useBrs ? (rows * blkCols) : (chunks * rowsPad));
        const uint32_t bSw = swElems * sizeof(float);
        const uint32_t bStat32 = rowsPad * sizeof(float);
        const uint32_t bBrc = rowsPad * 8U * sizeof(float);
        const uint32_t bData = elems * sizeof(T);
        const uint32_t bF32 = elems * sizeof(float);
        const uint32_t bParam = rowStride * sizeof(T);
        const uint32_t bParam32 = rowStride * sizeof(float);
        const uint32_t bStat16 = ((rowsPad * sizeof(T) + 31U) / 32U) * 32U;

        uint32_t off = 0U;
        const uint32_t oSw = off; off += bSw;
        const uint32_t oMean = off; off += bStat32;
        const uint32_t oRstd = off; off += bStat32;
        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oWVec = off; if constexpr (sizeof(T) == 4) { if (!pow2W) off += bStat32; }
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oY32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oOut = (sizeof(T) == 2) ? oX32 : off;
        if constexpr (sizeof(T) == 4) off += bData;
        const uint32_t oG = off; if (!Slim || !gScalar) off += bParam;
        const uint32_t oB = off; if (!Slim || !bScalar) off += bParam;
        const uint32_t oG32 = off; if constexpr (sizeof(T) == 2) { if (!gScalar) off += bParam32; }
        const uint32_t oB32 = off; if constexpr (sizeof(T) == 2) { if (!bScalar) off += bParam32; }
        const uint32_t oM16 = off; if constexpr (sizeof(T) == 2) off += bStat16;
        const uint32_t oR16 = off; if constexpr (sizeof(T) == 2) off += bStat16;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto input = slab[oIn].template ReinterpretCast<T>();
        auto output = slab[oOut].template ReinterpretCast<T>();
        auto scales = slab[oG].template ReinterpretCast<T>();
        auto biases = slab[oB].template ReinterpretCast<T>();

        LocalTensor<float> x32, y32, g32, b32, widthVec;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
            g32 = scales.template ReinterpretCast<float>();
            b32 = biases.template ReinterpretCast<float>();
        } else {
            x32 = slab[oX32].template ReinterpretCast<float>();
            y32 = slab[oY32].template ReinterpretCast<float>();
            if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();
            means16 = slab[oM16].template ReinterpretCast<T>();
            invs16 = slab[oR16].template ReinterpretCast<T>();
        }

        if constexpr (mixed) {
            if (!gScalar) Weight(g32, fg, width);
            if (!bScalar) Weight(b32, fb, width);
        } else {
        if (gAl) DataCopy(scales, gamma, width);
        else if (!Slim || !gScalar) Load1D(scales, gamma, gScalar ? 1U : width);
        if (bAl) DataCopy(biases, beta, width);
        else if (!Slim || !bScalar) Load1D(biases, beta, bScalar ? 1U : width);
        }
        if (Slim) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            TinyRead((uint64_t)input.GetPhyAddr(),xAddr,elems*sizeof(T));
#else
            DataCopy(input,x,elems);
#endif
        } else if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        Duplicate(ones, p->sqrtWidth, rows);
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) Duplicate(widthVec, p->widthAsFloat, rows);
        }
        Sync<HardEvent::MTE2_V>();
        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar || bScalar) {
            if (!Slim) Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = mixed ? fg.GetValue(0) : Number<T>::Read(Slim ? gamma.GetValue(0) : scales.GetValue(0));
            if (bScalar) b0 = mixed ? fb.GetValue(0) : Number<T>::Read(Slim ? beta.GetValue(0) : biases.GetValue(0));
        }

        if constexpr (sizeof(T) == 2) {
            Cast(x32, input.template ReinterpretCast<half>(), RoundMode::CAST_NONE, elems);
            if (!mixed && !gScalar) Cast(g32, scales.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowStride);
            if (!mixed && !bScalar) Cast(b32, biases.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowStride);
            PipeBarrier<PIPE_V>();
        }

        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        const BinaryRepeatParams repBrc{1, 1, 0, repStride, repStride, 1};
        const BinaryRepeatParams repParam{1, 1, 1, repStride, repStride, 0};

        if (Slim || width <= 64U) {
            WholeReduceSum(mean32, x32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], x32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(mean32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], x32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], x32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(mean32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
        if (pow2W || sizeof(T) == 2) Muls(mean32, mean32, p->invWidth, rows);
        else Div(mean32, mean32, widthVec, rows);
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(means16.template ReinterpretCast<half>(), mean32, RoundMode::CAST_NONE, rowsPad);
            PipeBarrier<PIPE_V>();
            Cast(mean32, means16.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowsPad);
        }
        PipeBarrier<PIPE_V>();
        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            Sub(x32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Sub(x32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Sub(x32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, x32, elems);
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            WholeReduceSum(rstd32, y32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], y32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(rstd32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], y32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], y32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(rstd32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        if (gScalar) {
            Muls(x32, x32, g0, elems);
        } else if (Slim || width <= 64U) {
            Mul(x32, x32, g32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(x32[c * 64U], x32[c * 64U], g32[c * 64U], 64, rCnt, repParam);
            if (tail) Mul(x32[full * 64U], x32[full * 64U], g32[full * 64U], tail, rCnt, repParam);
        }
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->wEps, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
        }
        Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            Mul(y32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(y32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Mul(y32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        if (bScalar) {
            Adds(y32, y32, b0, elems);
        } else if (Slim || width <= 64U) {
            Add(y32, y32, b32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Add(y32[c * 64U], y32[c * 64U], b32[c * 64U], 64, rCnt, repParam);
            if (tail) Add(y32[full * 64U], y32[full * 64U], b32[full * 64U], tail, rCnt, repParam);
        }
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(output.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, elems);
        }
        Sync<HardEvent::V_MTE3>();
        if (Slim) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            TinyWrite(yAddr,(uint64_t)output.GetPhyAddr(),elems*sizeof(T));
#else
            DataCopy(y,output,elems);
#endif
        } else if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);
        if (wantM) {
            if constexpr (sizeof(T) == 4) Write1D(mean[rowStart], mean32.template ReinterpretCast<T>(), rows);
            else Write1D(mean[rowStart], means16, rows);
        }
        if (wantR) {
            if constexpr (sizeof(T) == 4) Write1D(rstd[rowStart], rstd32.template ReinterpretCast<T>(), rows);
            else Write1D(rstd[rowStart], invs16, rows);
        }
    }
};

template<class T>
class MixedTinyBf16T {
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    GlobalTensor<T> x, gamma, beta, y, mean, rstd;
    GlobalTensor<float> fg, fb;
    __aicore__ __attribute__((noinline)) void Weight(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n) {
        const DataCopyExtParams copy{1, n * 4U, 0, 0, 0};
        const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }

    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline void Load1D(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    __aicore__ inline void LoadRows(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(T) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(T) > natBytes) ? ((rowStride * sizeof(T) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    __aicore__ inline void Write1D(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline void WriteRows(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1U) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

public:
    __aicore__ inline void RunTinyBf16(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        if (p->cores!=1U || p->width>64ULL || (p->width & 15ULL)!=0ULL) { ColdTiny(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p); return; }
        CoreTiny<true>(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p);
    }
    __aicore__ __attribute__((noinline)) void ColdTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        CoreTiny<false>(xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p);
    }
    template<bool Slim>
    __aicore__ inline void CoreTiny(GM_ADDR xAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR yAddr,
                                   GM_ADDR meanAddr, GM_ADDR rstdAddr, const LayerNormV3FastTilingData* p) {
        const uint32_t id = GetBlockIdx();
        if (id >= p->cores) return;
        uint64_t rowStart = 0ULL, rowEnd = p->rows;
        if (!Slim && p->cores > 1U) {
            const uint64_t unit = p->rowUnit ? static_cast<uint64_t>(p->rowUnit) : 1ULL;
            const uint64_t groups = (p->rows + unit - 1ULL) / unit;
            const uint64_t base = groups / p->cores;
            const uint64_t extra = groups % p->cores;
            const uint64_t gStart = id * base + (id < extra ? id : extra);
            const uint64_t gCount = base + (id < extra ? 1ULL : 0ULL);
            rowStart = gStart * unit;
            rowEnd = (gStart + gCount) * unit;
            if (rowStart > p->rows) rowStart = p->rows;
            if (rowEnd > p->rows) rowEnd = p->rows;
            if (rowStart >= rowEnd) return;
        }
        const uint32_t rows = static_cast<uint32_t>(rowEnd - rowStart);
        const uint32_t width = static_cast<uint32_t>(p->width);
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = Slim ? width : (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
        const uint32_t elems = rows * rowStride;
        const bool gScalar = (p->gammaPeriod == 1ULL);
        const bool bScalar = (p->betaPeriod == 1ULL);
        constexpr bool mixed = true;
        if constexpr (mixed) {
            fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gammaAddr));
            fb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(betaAddr));
        }
        const bool wantM = (meanAddr != nullptr);
        const bool wantR = (rstdAddr != nullptr);
        const bool pow2W = (width & (width - 1U)) == 0U;

        const uint64_t rowElemOff = rowStart * width;
        const bool xAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(xAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool yAl = (width == rowStride) && (((reinterpret_cast<uint64_t>(yAddr) + rowElemOff * sizeof(T)) & 31ULL) == 0ULL);
        const bool gAl = !gScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(gammaAddr) & 31ULL) == 0ULL);
        const bool bAl = !bScalar && (width == rowStride) && ((reinterpret_cast<uint64_t>(betaAddr) & 31ULL) == 0ULL);

        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xAddr));
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gammaAddr));
        beta.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr));
        if (wantM) mean.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(meanAddr));
        if (wantR) rstd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstdAddr));

        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        const uint32_t chunks = full + (tail ? 1U : 0U);
        const bool useBrs = (width >= 128U && width <= 512U && tail == 0U && width == rowStride);
        const uint32_t blkCols = width / 8U;
        const uint32_t swElems = (Slim || width <= 64U) ? rowsPad : (useBrs ? (rows * blkCols) : (chunks * rowsPad));
        const uint32_t bSw = swElems * sizeof(float);
        const uint32_t bStat32 = rowsPad * sizeof(float);
        const uint32_t bBrc = rowsPad * 8U * sizeof(float);
        const uint32_t bData = elems * sizeof(T);
        const uint32_t bF32 = elems * sizeof(float);
        const uint32_t bParam = rowStride * sizeof(T);
        const uint32_t bParam32 = rowStride * sizeof(float);
        const uint32_t bStat16 = ((rowsPad * sizeof(T) + 31U) / 32U) * 32U;

        uint32_t off = 0U;
        const uint32_t oSw = off; off += bSw;
        const uint32_t oMean = off; off += bStat32;
        const uint32_t oRstd = off; off += bStat32;
        const uint32_t oOnes = off; off += bStat32;
        const uint32_t oWVec = off; { if (!pow2W) off += bStat32; }
        const uint32_t oBrc = off; off += bBrc;
        const uint32_t oIn = off; off += bData;
        const uint32_t oX32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oY32 = off; if constexpr (sizeof(T) == 2) off += bF32;
        const uint32_t oOut = (sizeof(T) == 2) ? oX32 : off;
        if constexpr (sizeof(T) == 4) off += bData;
        const uint32_t oG = off; if (!Slim || !gScalar) off += bParam;
        const uint32_t oB = off; if (!Slim || !bScalar) off += bParam;
        const uint32_t oG32 = off; if constexpr (sizeof(T) == 2) { if (!gScalar) off += bParam32; }
        const uint32_t oB32 = off; if constexpr (sizeof(T) == 2) { if (!bScalar) off += bParam32; }
        const uint32_t oM16 = off; if constexpr (sizeof(T) == 2) off += bStat16;
        const uint32_t oR16 = off; if constexpr (sizeof(T) == 2) off += bStat16;

        pipe.InitBuffer(sumWorkBuf, off);
        auto slab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = slab[oSw].template ReinterpretCast<float>();
        auto mean32 = slab[oMean].template ReinterpretCast<float>();
        auto rstd32 = slab[oRstd].template ReinterpretCast<float>();
        auto ones = slab[oOnes].template ReinterpretCast<float>();
        auto brc = slab[oBrc].template ReinterpretCast<float>();
        auto input = slab[oIn].template ReinterpretCast<T>();
        auto output = slab[oOut].template ReinterpretCast<T>();
        auto scales = slab[oG].template ReinterpretCast<T>();
        auto biases = slab[oB].template ReinterpretCast<T>();

        LocalTensor<float> x32, y32, g32, b32, widthVec;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
            g32 = scales.template ReinterpretCast<float>();
            b32 = biases.template ReinterpretCast<float>();
        } else {
            if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();
            x32 = slab[oX32].template ReinterpretCast<float>();
            y32 = slab[oY32].template ReinterpretCast<float>();
            if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();
            means16 = slab[oM16].template ReinterpretCast<T>();
            invs16 = slab[oR16].template ReinterpretCast<T>();
        }

        if constexpr (mixed) {
            if (!gScalar) Weight(g32, fg, width);
            if (!bScalar) Weight(b32, fb, width);
        } else {
        if (gAl) DataCopy(scales, gamma, width);
        else if (!Slim || !gScalar) Load1D(scales, gamma, gScalar ? 1U : width);
        if (bAl) DataCopy(biases, beta, width);
        else if (!Slim || !bScalar) Load1D(biases, beta, bScalar ? 1U : width);
        }
        if (Slim) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            TinyRead((uint64_t)input.GetPhyAddr(),xAddr,elems*sizeof(T));
#else
            DataCopy(input,x,elems);
#endif
        } else if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);

        Duplicate(ones, 1.0f, rows);
        {
            if (!pow2W) Duplicate(widthVec, p->widthAsFloat, rows);
        }
        Sync<HardEvent::MTE2_V>();
        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar || bScalar) {
            if (!Slim) Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = mixed ? fg.GetValue(0) : Number<T>::Read(Slim ? gamma.GetValue(0) : scales.GetValue(0));
            if (bScalar) b0 = mixed ? fb.GetValue(0) : Number<T>::Read(Slim ? beta.GetValue(0) : biases.GetValue(0));
        }

        if constexpr (sizeof(T) == 2) {
            Cast(x32, input.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elems);
            if (!mixed && !gScalar) Cast(g32, scales.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowStride);
            if (!mixed && !bScalar) Cast(b32, biases.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowStride);
            PipeBarrier<PIPE_V>();
        }

        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        const BinaryRepeatParams repBrc{1, 1, 0, repStride, repStride, 1};
        const BinaryRepeatParams repParam{1, 1, 1, repStride, repStride, 0};

        if (Slim || width <= 64U) {
            WholeReduceSum(mean32, x32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], x32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(mean32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], x32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], x32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(mean32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
        if (pow2W) Muls(mean32, mean32, p->invWidth, rows);
        else Div(mean32, mean32, widthVec, rows);
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            if (wantM) Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
        }
        PipeBarrier<PIPE_V>();
        Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            Sub(x32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Sub(x32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Sub(x32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        Mul(y32, x32, x32, elems);
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            WholeReduceSum(rstd32, y32, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
        } else if (useBrs) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(sumWork[r0 * blkCols], y32[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(rstd32, sumWork, static_cast<int32_t>(blkCols), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(full));
        } else {
            for (uint32_t c = 0; c < full; ++c) {
                WholeReduceSum(sumWork[c * rowsPad], y32[c * 64U], 64, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            if (tail) {
                WholeReduceSum(sumWork[full * rowsPad], y32[full * 64U], static_cast<int32_t>(tail), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(repStride));
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = chunks;
            while (active > 1U) {
                const uint32_t stride = (active + 1U) / 2U;
                for (uint32_t k = 0; k + stride < active; ++k) {
                    if (active == 2U) Add(rstd32, sumWork, sumWork[rowsPad], rows);
                    else Add(sumWork[k * rowsPad], sumWork[k * rowsPad], sumWork[(k + stride) * rowsPad], rows);
                }
                active = stride;
                if (active > 1U) PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
        if (pow2W) Muls(rstd32, rstd32, p->invWidth, rows);
        else Div(rstd32, rstd32, widthVec, rows);
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->epsilon, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork, rstd32, rows);
        PipeBarrier<PIPE_V>();
        Div(rstd32, ones, sumWork, rows);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            if (wantR) Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
        }
        Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        if (Slim || width <= 64U) {
            Mul(y32, x32, brc, width, rCnt, repBrc);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(y32[c * 64U], x32[c * 64U], brc, 64, rCnt, repBrc);
            if (tail) Mul(y32[full * 64U], x32[full * 64U], brc, tail, rCnt, repBrc);
        }
        PipeBarrier<PIPE_V>();
        if (gScalar) {
            Muls(y32, y32, g0, elems);
        } else if (Slim || width <= 64U) {
            Mul(y32, y32, g32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Mul(y32[c * 64U], y32[c * 64U], g32[c * 64U], 64, rCnt, repParam);
            if (tail) Mul(y32[full * 64U], y32[full * 64U], g32[full * 64U], tail, rCnt, repParam);
        }
        PipeBarrier<PIPE_V>();
        if (bScalar) {
            Adds(y32, y32, b0, elems);
        } else if (Slim || width <= 64U) {
            Add(y32, y32, b32, width, rCnt, repParam);
        } else {
            for (uint32_t c = 0; c < full; ++c) Add(y32[c * 64U], y32[c * 64U], b32[c * 64U], 64, rCnt, repParam);
            if (tail) Add(y32[full * 64U], y32[full * 64U], b32[full * 64U], tail, rCnt, repParam);
        }
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(output.template ReinterpretCast<bfloat16_t>(), y32, RoundMode::CAST_RINT, elems);
        }
        Sync<HardEvent::V_MTE3>();
        if (Slim) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            TinyWrite(yAddr,(uint64_t)output.GetPhyAddr(),elems*sizeof(T));
#else
            DataCopy(y,output,elems);
#endif
        } else if (yAl) DataCopy(y[rowElemOff], output, elems);
        else WriteRows(y[rowElemOff], output, rows, width, rowStride);
        if (wantM) {
            if constexpr (sizeof(T) == 4) Write1D(mean[rowStart], mean32.template ReinterpretCast<T>(), rows);
            else Write1D(mean[rowStart], means16, rows);
        }
        if (wantR) {
            if constexpr (sizeof(T) == 4) Write1D(rstd[rowStart], rstd32.template ReinterpretCast<T>(), rows);
            else Write1D(rstd[rowStart], invs16, rows);
        }
    }
};


using MixedTinyBf16 = MixedTinyBf16T<uint16_t>;
template<class T>
struct LayerNormV3 {
    static constexpr uint32_t chunk = 256;
    static constexpr uint32_t batchCapFp32 = 17408;
    static constexpr uint32_t batchCap16 = 13824;
    static constexpr uint32_t batchCapBf16 = 9216;
    static constexpr uint32_t wideTile = 4096;
    static constexpr uint32_t sumWorkElems = 1024;
    TPipe pipe;
    TBuf<TPosition::VECCALC> sumWorkBuf;
    TBuf<TPosition::VECOUT> stage;
    TBuf<TPosition::VECCALC> root;
    GlobalTensor<T> x, gamma, beta, y, mean, rstd;
    GlobalTensor<T> wsMean, wsRstd;
    GlobalTensor<float> gamma32, beta32;
    const LayerNormV3FastTilingData* plan;
    const LayerNormV3TilingData* fullPlan;
    bool wantMean, wantRstd, useWs;
    bool xAl32, yAl32, gAl32, bAl32;
    uint32_t workers, slotElems;

    __aicore__ inline float Round(float f) {
        if (plan->bf16) return f;
        return Number<T>::Read(Number<T>::Write(f));
    }
    __aicore__ inline float Read(GlobalTensor<T>& a, uint64_t idx) {
        return Number<T>::Read(a[idx].GetValue(0));
    }
    __aicore__ inline uint64_t ParamIndex(uint64_t i, uint64_t period, const uint64_t* strides) {
        if (period) return i % period;
        uint64_t offset = 0;
        for (uint32_t d = fullPlan->rank; d > 0 && i; --d) {
            offset += (i % fullPlan->shape[d - 1]) * strides[d - 1];
            i /= fullPlan->shape[d - 1];
        }
        return offset;
    }
    template<HardEvent event> __aicore__ inline void Sync() {
        const auto id = pipe.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }
    __aicore__ inline float Root(float f) {
        auto v = root.Get<float>();
        v.SetValue(0, f);
        Sync<HardEvent::S_V>();
        Sqrt(v, v, 1);
        Sync<HardEvent::V_S>();
        return v.GetValue(0);
    }
    __aicore__ inline void Store(GlobalTensor<T>& dst, uint64_t offset, uint32_t count) {
        Sync<HardEvent::S_MTE3>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst[offset], stage.Get<T>(), copy);
        Sync<HardEvent::MTE3_S>();
    }
    __aicore__ inline void Stat(GlobalTensor<T>& dst, uint64_t row, float value) {
        stage.Get<T>().SetValue(0, Number<T>::Write(value));
        Store(dst, row, 1);
    }
    template<bool squares>
    __aicore__ inline float Term(uint64_t idx, float center) {
        const float v = Read(x, idx);
        if constexpr (squares) {
            float delta = Round(v - center);
            return Round(delta * delta);
        }
        return v;
    }
    template<bool squares>
    __aicore__ inline float Sum(uint64_t offset, uint64_t n, float center) {
        float total = 0;
        const uint32_t blockWidth = sizeof(T) == 4 && n <= 65536 ? 65536 : 8192;
        while (n) {
            uint32_t size = n > blockWidth ? blockWidth : static_cast<uint32_t>(n);
            uint32_t pending[10], depth = 0;
            float left[10];
            bool visited[10];
            uint32_t len = size;
            for (;;) {
                while (len > 128) {
                    uint32_t halfLen = (len / 2) & ~7U;
                    pending[depth] = len - halfLen;
                    visited[depth++] = false;
                    len = halfLen;
                }
                uint32_t k = 0;
                float sum = 0;
                if (len >= 8) {
                    float lane[8];
                    for (; k < 8; ++k) lane[k] = Term<squares>(offset + k, center);
                    for (; k + 8 <= len; k += 8)
                        for (uint32_t j = 0; j < 8; ++j) lane[j] += Term<squares>(offset + k + j, center);
                    sum = ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
                }
                for (; k < len; ++k) sum += Term<squares>(offset + k, center);
                offset += len;
                while (depth && visited[depth - 1]) sum = left[--depth] + sum;
                if (!depth) { total += sum; break; }
                left[depth - 1] = sum;
                visited[depth - 1] = true;
                len = pending[depth - 1];
            }
            n -= size;
        }
        return total;
    }
    __aicore__ inline float InverseStd(float sd) {
        return plan->bf16 ? 1.0f / sd : Round(1.0f / Round(sd));
    }
    __aicore__ inline void Stats(uint64_t row, float& avg, float& inv) {
        if (plan->width == 0) {
            FloatBits nan;
            nan.bits = 0x7fc00000U;
            avg = inv = nan.value;
            return;
        }
        const uint64_t n = plan->width, base = row * n;
        const float sum = Sum<false>(base, n, 0);
        avg = Round(sum / plan->widthAsFloat);
        const float center = Round(Round(sum) / plan->widthAsFloat);
        const float variance = Round(Round(Sum<true>(base, n, center)) / plan->widthAsFloat);
        const float ve = plan->bf16 ? variance + plan->epsilon : Round(variance + Round(plan->epsilon));
        inv = InverseStd(Root(ve));
    }
    __aicore__ inline T Scale(float centered, float inv, float g, float b) {
        if (plan->bf16 || plan->floatParams) {
            float normalized = centered * inv;
            if (!plan->bf16) normalized = Round(normalized);
            volatile float scaled = normalized * g;
            return Number<T>::Write(scaled + b);
        }
        float norm = Round(centered * inv);
        return Number<T>::Write(Round(norm * g) + b);
    }
    __aicore__ inline T Affine(uint64_t outputIndex, uint64_t xIndex, float avg, float inv) {
        float centered = Round(Read(x, xIndex) - avg);
        uint64_t gi = ParamIndex(outputIndex, fullPlan->gammaPeriod, fullPlan->gammaStride);
        uint64_t bi = ParamIndex(outputIndex, fullPlan->betaPeriod, fullPlan->betaStride);
        if (plan->floatParams)
            return Scale(centered, inv, gamma32[gi].GetValue(0), beta32[bi].GetValue(0));
        return Scale(centered, inv, Read(gamma, gi), Read(beta, bi));
    }
    __aicore__ inline void Row(uint64_t row) {
        float avg, inv;
        Stats(row, avg, inv);
        uint64_t n = plan->width, base = row * n;
        if (wantMean) Stat(mean, row, avg);
        if (wantRstd) Stat(rstd, row, inv);
        if (plan->expanded) return;
        auto out = stage.Get<T>();
        for (uint64_t start = 0; start < n; start += chunk) {
            uint32_t count = n - start < chunk ? static_cast<uint32_t>(n - start) : chunk;
            for (uint32_t i = 0; i < count; ++i) {
                uint64_t idx = base + start + i;
                out.SetValue(i, Affine(idx, idx, avg, inv));
            }
            Store(y, base + start, count);
        }
    }
    __aicore__ inline void Expanded(uint32_t id) {
        uint64_t lastRow = UINT64_MAX;
        float avg = 0, inv = 0;
        auto out = stage.Get<T>();
        for (uint64_t start = uint64_t(id) * chunk; start < plan->outputSize; start += uint64_t(workers) * chunk) {
            uint32_t count = plan->outputSize - start < chunk ? plan->outputSize - start : chunk;
            for (uint32_t i = 0; i < count; ++i) {
                uint64_t xi = ParamIndex(start + i, 0, fullPlan->xStride);
                uint64_t row = xi / plan->width;
                if (row != lastRow) { Stats(row, avg, inv); lastRow = row; }
                out.SetValue(i, Affine(start + i, xi, avg, inv));
            }
            Store(y, start, count);
        }
    }

    template<class U>
    __aicore__ inline void Load1D(LocalTensor<U> dst, GlobalTensor<U> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(U)), 0, 0, 0};
        const DataCopyPadExtParams<U> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    template<class U>
    __aicore__ inline void LoadRows(LocalTensor<U> dst, GlobalTensor<U> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1) {
            Load1D(dst, src, rows * width);
        } else {
            const uint32_t natBytes = (width * sizeof(U) + 31U) / 32U * 32U;
            const uint32_t dstStrideBlk = (rowStride * sizeof(U) > natBytes) ? ((rowStride * sizeof(U) - natBytes) / 32U) : 0U;
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(U)), 0, dstStrideBlk, 0};
            const DataCopyPadExtParams<U> pad{false, 0, 0, 0};
            DataCopyPad(dst, src, copy, pad);
        }
    }
    template<class U>
    __aicore__ inline void Write1D(GlobalTensor<U> dst, LocalTensor<U> src, uint32_t n) {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(U)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    template<class U>
    __aicore__ inline void WriteRows(GlobalTensor<U> dst, LocalTensor<U> src, uint32_t rows, uint32_t width, uint32_t rowStride) {
        if (width == rowStride || rows == 1) {
            Write1D(dst, src, rows * width);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(U)), 0, 0, 0};
            DataCopyPad(dst, src, copy);
        }
    }

    template<class U>
    __aicore__ inline void Load1DAl(LocalTensor<U> dst, GlobalTensor<U> src, uint64_t off, uint32_t n, bool baseAl32) {
        if (baseAl32 && (((off * sizeof(U)) & 31ULL) == 0ULL) && (((n * sizeof(U)) & 31U) == 0U)) {
            DataCopy(dst, src[off], n);
        } else {
            Load1D(dst, src[off], n);
        }
    }
    template<class U>
    __aicore__ inline void Write1DAl(GlobalTensor<U> dst, uint64_t off, LocalTensor<U> src, uint32_t n, bool baseAl32) {
        if (baseAl32 && (((off * sizeof(U)) & 31ULL) == 0ULL) && (((n * sizeof(U)) & 31U) == 0U)) {
            DataCopy(dst[off], src, n);
        } else {
            Write1D(dst[off], src, n);
        }
    }
    template<class U>
    __aicore__ inline void LoadRowsAl(LocalTensor<U> dst, GlobalTensor<U> src, uint64_t off,
                                      uint32_t rows, uint32_t width, uint32_t rowStride, bool baseAl32) {
        if (width == rowStride || rows == 1U) {
            Load1DAl(dst, src, off, rows * width, baseAl32);
        } else {
            LoadRows(dst, src[off], rows, width, rowStride);
        }
    }
    template<class U>
    __aicore__ inline void WriteRowsAl(GlobalTensor<U> dst, uint64_t off, LocalTensor<U> src,
                                       uint32_t rows, uint32_t width, uint32_t rowStride, bool baseAl32) {
        if (width == rowStride || rows == 1U) {
            Write1DAl(dst, off, src, rows * width, baseAl32);
        } else {
            WriteRows(dst[off], src, rows, width, rowStride);
        }
    }

    __aicore__ inline void WorkerRange(uint32_t id, uint64_t& rowStart, uint64_t& rowEnd) const {
        if (workers <= 1U) {
            rowStart = 0ULL;
            rowEnd = plan->rows;
            return;
        }
        const uint64_t unit = plan->rowUnit ? static_cast<uint64_t>(plan->rowUnit) : 256ULL;
        const uint64_t totalGroups = (plan->rows + unit - 1) / unit;
        const uint64_t baseG = totalGroups / workers;
        const uint64_t extraG = totalGroups % workers;
        const uint64_t gStart = id * baseG + (id < extraG ? id : extraG);
        const uint64_t gCount = baseG + (id < extraG ? 1 : 0);
        rowStart = gStart * unit;
        rowEnd = (gStart + gCount) * unit;
        if (rowStart > plan->rows) rowStart = plan->rows;
        if (rowEnd > plan->rows) rowEnd = plan->rows;
    }

    __aicore__ inline void CastToFp32(LocalTensor<float> dst, LocalTensor<T> src, uint32_t count) {
        if constexpr (sizeof(T) == 2) {
            if (plan->bf16) {
                Cast(dst, src.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, count);
            } else {
                Cast(dst, src.template ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
            }
        }
    }
    __aicore__ inline void CastFromFp32(LocalTensor<T> dst, LocalTensor<float> src, uint32_t count) {
        if constexpr (sizeof(T) == 2) {
            if (plan->bf16) {
                Cast(dst.template ReinterpretCast<bfloat16_t>(), src, RoundMode::CAST_RINT, count);
            } else {
                Cast(dst.template ReinterpretCast<half>(), src, RoundMode::CAST_NONE, count);
            }
        }
    }

    // Hardware WholeReduceSum across `rows` rows (rows <= 255), ANY width 1..8192, rowStride % 8 == 0.
    // When uniformLw != 0 (uniform NumPy leaves), folds stride-8 leaves via vector Add to match NumPy bit-for-bit.
    __aicore__ inline void VecRowSum(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> work,
                                     uint32_t rows, uint32_t width, uint32_t rowStride) {
        const int32_t rCnt = static_cast<int32_t>(rows);
        const int32_t srcRep = static_cast<int32_t>(rowStride / 8U);
        if (width <= 64U) {
            WholeReduceSum(dst, src, static_cast<int32_t>(width), rCnt, 1, 1, srcRep);
            return;
        }
        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        if (width >= 128U && width <= 512U && tail == 0U && width == rowStride && rows * (width / 8U) <= 1024U) {
            const uint32_t blkCols = width / 8U;
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                BlockReduceSum(work[r0 * blkCols], src[r0 * rowStride], static_cast<int32_t>(rn * full), 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, work, static_cast<int32_t>(blkCols), rCnt, 1, 1, static_cast<int32_t>(full));
            return;
        }
        if (width >= 512U && width <= 4096U && (width & 511U) == 0 && width == rowStride && rows * full <= 1024U) {
            const uint32_t maxR = 255U / full;
            for (uint32_t r0 = 0; r0 < rows; r0 += maxR) {
                const uint32_t rn = (rows - r0 < maxR) ? (rows - r0) : maxR;
                WholeReduceSum(work[r0 * full], src[r0 * rowStride], 64, static_cast<int32_t>(rn * full), 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, work, static_cast<int32_t>(full), rCnt, 1, 1, static_cast<int32_t>(full / 8U));
            return;
        }
        if (width <= 512U) {
            const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
            const uint32_t chunks = full + (tail ? 1U : 0U);
            const bool oneBarWrs = (tail == 0U) &&
                                   ((full >= 5U && rows <= 12U) || (full >= 3U && rows <= 6U)) &&
                                   (rows * 8U <= 1024U);
            if (oneBarWrs || (chunks >= 5U && rows <= 8U && (rows * 8U + rowsPad) <= 1024U)) {
                for (uint32_t r = 0; r < rows; ++r) {
                    WholeReduceSum(work[r * 8U], src[r * rowStride], 64, static_cast<int32_t>(full), 1, 1, 8);
                }
                if (tail) {
                    WholeReduceSum(work[rows * 8U], src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
                }
                PipeBarrier<PIPE_V>();
                WholeReduceSum(dst, work, static_cast<int32_t>(full), rCnt, 1, 1, 1);
                if (tail) {
                    PipeBarrier<PIPE_V>();
                    Add(dst, dst, work[rows * 8U], rows);
                }
                return;
            }
            if (chunks * rowsPad <= 1024U) {
                for (uint32_t c = 0; c < full; ++c) {
                    WholeReduceSum(work[c * rowsPad], src[c * 64U], 64, rCnt, 1, 1, srcRep);
                }
                if (tail) {
                    WholeReduceSum(work[full * rowsPad], src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
                }
                PipeBarrier<PIPE_V>();
                uint32_t active = chunks;
                while (active > 1U) {
                    const uint32_t stride = (active + 1U) / 2U;
                    for (uint32_t k = 0; k + stride < active; ++k) {
                        if (active == 2U) {
                            Add(dst, work, work[rowsPad], rows);
                        } else {
                            Add(work[k * rowsPad], work[k * rowsPad], work[(k + stride) * rowsPad], rows);
                        }
                    }
                    active = stride;
                    if (active > 1U) PipeBarrier<PIPE_V>();
                }
                return;
            }
            WholeReduceSum(dst, src, 64, rCnt, 1, 1, srcRep);
            for (uint32_t c = 1; c < full; ++c) {
                WholeReduceSum(work, src[c * 64U], 64, rCnt, 1, 1, srcRep);
                PipeBarrier<PIPE_V>();
                Add(dst, dst, work, rows);
                if (c + 1 < full || tail) PipeBarrier<PIPE_V>();
            }
            if (tail) {
                WholeReduceSum(work, src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
                PipeBarrier<PIPE_V>();
                Add(dst, dst, work, rows);
            }
            return;
        }
        if (full <= 64U) {
            const uint32_t wStride = (full + 7U) / 8U * 8U;
            const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
            const bool overlapTail = (tail != 0U) && (rows * wStride + rowsPad <= 1024U);
            for (uint32_t r = 0; r < rows; ++r) {
                WholeReduceSum(work[r * wStride], src[r * rowStride], 64, static_cast<int32_t>(full), 1, 1, 8);
            }
            if (overlapTail) {
                WholeReduceSum(work[rows * wStride], src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, work, static_cast<int32_t>(full), rCnt, 1, 1, static_cast<int32_t>(wStride / 8U));
            if (tail) {
                if (overlapTail) {
                    PipeBarrier<PIPE_V>();
                    Add(dst, dst, work[rows * wStride], rows);
                } else {
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(work, src[full * 64U], static_cast<int32_t>(tail), rCnt, 1, 1, srcRep);
                    PipeBarrier<PIPE_V>();
                    Add(dst, dst, work, rows);
                }
            }
            return;
        }
        WholeReduceSum(work, src, 64, static_cast<int32_t>(full), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        if (full > 128U) {
            Add(work, work, work[128], full - 128U);
            PipeBarrier<PIPE_V>();
            Add(work, work, work[64], 64);
        } else {
            Add(work, work, work[64], full - 64U);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, work, 64, 1, 1, 1, 0);
        if (tail) {
            PipeBarrier<PIPE_V>();
            WholeReduceSum(work[256], src[full * 64U], static_cast<int32_t>(tail), 1, 1, 1, 0);
            PipeBarrier<PIPE_V>();
            Add(dst, dst, work[256], 1);
        }
    }

    __aicore__ inline void VecDivWidth(LocalTensor<float> dst, LocalTensor<float> widthVec, uint32_t rows, bool pow2Width, float invWidth) {
        if (pow2Width || (sizeof(T) == 2 && !plan->bf16)) {
            Muls(dst, dst, invWidth, rows);
        } else {
            Div(dst, dst, widthVec, rows);
        }
    }

    // Broadcast-column binary op across all `rows` (rowStride <= 2040 -> repStride <= 255):
    // opMode 0: dst = src0 - brc[r], opMode 1: dst = src0 * brc[r]
    // opMode 2: dst = src0 * param,  opMode 3: dst = src0 + param
    __aicore__ inline void VecBrcOp(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> src1,
                                    uint32_t rows, uint32_t width, uint32_t rowStride, uint32_t opMode) {
        const uint32_t full = width / 64U;
        const uint32_t tail = width & 63U;
        if (rows == 1U && full <= 255U) {
            if (opMode <= 1U) {
                const BinaryRepeatParams rep1{1, 1, 0, 8, 8, 0};
                if (full) {
                    if (opMode == 0U) Sub(dst, src0, src1, 64, static_cast<uint8_t>(full), rep1);
                    else Mul(dst, src0, src1, 64, static_cast<uint8_t>(full), rep1);
                }
                if (tail) {
                    const uint32_t off = full * 64U;
                    if (opMode == 0U) Sub(dst[off], src0[off], src1, tail, 1, rep1);
                    else Mul(dst[off], src0[off], src1, tail, 1, rep1);
                }
            } else if (opMode == 2U) {
                Mul(dst, src0, src1, width);
            } else {
                Add(dst, src0, src1, width);
            }
            return;
        }
        const uint8_t repStride = static_cast<uint8_t>(rowStride / 8U);
        const uint8_t rCnt = static_cast<uint8_t>(rows);
        if (opMode <= 1U) {
            const BinaryRepeatParams rep{1, 1, 0, repStride, repStride, 1};
            for (uint32_t c = 0; c < full; ++c) {
                const uint32_t off = c * 64U;
                if (opMode == 0U) Sub(dst[off], src0[off], src1, 64, rCnt, rep);
                else Mul(dst[off], src0[off], src1, 64, rCnt, rep);
            }
            if (tail) {
                const uint32_t off = full * 64U;
                if (opMode == 0U) Sub(dst[off], src0[off], src1, tail, rCnt, rep);
                else Mul(dst[off], src0[off], src1, tail, rCnt, rep);
            }
        } else {
            const BinaryRepeatParams rep{1, 1, 1, repStride, repStride, 0};
            for (uint32_t c = 0; c < full; ++c) {
                const uint32_t off = c * 64U;
                if (opMode == 2U) Mul(dst[off], src0[off], src1[off], 64, rCnt, rep);
                else Add(dst[off], src0[off], src1[off], 64, rCnt, rep);
            }
            if (tail) {
                const uint32_t off = full * 64U;
                if (opMode == 2U) Mul(dst[off], src0[off], src1[off], tail, rCnt, rep);
                else Add(dst[off], src0[off], src1[off], tail, rCnt, rep);
            }
        }
    }

void FinishWorkspaceStats(uint32_t,LocalTensor<T>,LocalTensor<T>,uint32_t,uint32_t){assert(false);}

    // Fast tiled vectorized path for ultra-wide rows (width > 2048, ALL dtypes: FP32, FP16, BF16).
    template<class P>
    __aicore__ __attribute__((noinline)) void WideTiled(uint32_t id, GlobalTensor<P> gGm, GlobalTensor<P> bGm) {
        const uint64_t width = plan->width;
        const uint64_t ng = plan->gammaPeriod;
        const uint64_t nb = plan->betaPeriod;
        const bool rowVaryG = (ng > width);
        const bool rowVaryB = (nb > width);
        const uint64_t widthPad8 = (width + 7ULL) / 8ULL * 8ULL;
        const uint64_t maxCacheW = plan->bf16 ? 24576ULL : 32768ULL;
        bool cacheX = width <= maxCacheW && plan->ubBytes >= 163840U;
        if constexpr (sizeof(T) == sizeof(float)) {
            // Keep the row in UB for all three passes only when total TPipe UB stays <= 150 KB.
            const uint32_t maxUb = (plan->ubBytes < 153600U) ? plan->ubBytes : 153600U;
            const uint32_t fixedBytes = wideTile * sizeof(T) +
                ((ng == 1 ? 8U : wideTile) + (nb == 1 ? 8U : wideTile)) * sizeof(P) +
                1024U * sizeof(float) + 160U;
            cacheX = maxUb >= fixedBytes &&
                     widthPad8 <= (maxUb - fixedBytes) / sizeof(T);
        }
        const bool wtAliasOut = (sizeof(T) == 2) && !plan->bf16;
        const bool wtAliasFp16 = wtAliasOut && (sizeof(P) == 2);
        const uint32_t wtTile = cacheX
            ? ((wtAliasOut && width <= 8192ULL) ? 8192U : wideTile)
            : ((sizeof(T) == 4) ? 8192U : (plan->bf16 ? 4096U : 8192U));
        const uint32_t inElems = cacheX ? static_cast<uint32_t>(widthPad8) : wtTile;
        const uint32_t bIn = ((inElems * sizeof(T) + 31U) / 32U) * 32U;
        const uint32_t bOut = ((wtTile * sizeof(T) + 31U) / 32U) * 32U;
        const uint32_t bG = (((ng == 1 ? 8U : wtTile) * sizeof(P) + 31U) / 32U) * 32U;
        const uint32_t bB = (((nb == 1 ? 8U : wtTile) * sizeof(P) + 31U) / 32U) * 32U;
        const uint32_t bF32Tile = wtTile * sizeof(float);
        const uint32_t bF32G = (ng == 1 ? 8U : wtTile) * sizeof(float);
        const uint32_t bF32B = (nb == 1 ? 8U : wtTile) * sizeof(float);
        uint32_t wtOff = 0U;
        const uint32_t oSw = wtOff; wtOff += 1024U * sizeof(float);
        const uint32_t oSDst = wtOff; wtOff += 32U;
        const uint32_t oRoot = wtOff; wtOff += 64U;
        const uint32_t oStat = wtOff; wtOff += 64U;
        const uint32_t oIn = wtOff; wtOff += bIn;
        const uint32_t oX32 = wtOff; if constexpr (sizeof(T) == 2) wtOff += bF32Tile;
        const uint32_t oY32 = wtOff; if constexpr (sizeof(T) == 2) wtOff += bF32Tile;
        const uint32_t oOut = wtAliasOut ? oX32 : wtOff; if (!wtAliasOut) wtOff += bOut;
        const uint32_t oG = (wtAliasFp16 && ng != 1) ? oY32 : wtOff; if (!(wtAliasFp16 && ng != 1)) wtOff += bG;
        const uint32_t oB = (wtAliasFp16 && nb != 1) ? (oY32 + (wtTile / 2U) * sizeof(float)) : wtOff;
        if (!(wtAliasFp16 && nb != 1)) wtOff += bB;
        const uint32_t oG32 = wtOff; if constexpr (sizeof(T) == 2 && sizeof(P) == 2) wtOff += bF32G;
        const uint32_t oB32 = wtOff; if constexpr (sizeof(T) == 2 && sizeof(P) == 2) wtOff += bF32B;
        pipe.InitBuffer(sumWorkBuf, wtOff);
        auto wtSlab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = wtSlab[oSw].template ReinterpretCast<float>();
        auto sDst = wtSlab[oSDst].template ReinterpretCast<float>();
        auto roots = wtSlab[oRoot].template ReinterpretCast<float>();
        auto statBuf = wtSlab[oStat].template ReinterpretCast<T>();
        auto rawIn = wtSlab[oIn].template ReinterpretCast<T>();
        auto rawOut = wtSlab[oOut].template ReinterpretCast<T>();
        auto rawG = wtSlab[oG].template ReinterpretCast<P>();
        auto rawB = wtSlab[oB].template ReinterpretCast<P>();

        LocalTensor<float> x32, y32, g32, b32;
        if constexpr (sizeof(T) == 4) {
            y32 = rawOut.template ReinterpretCast<float>();
            g32 = rawG.template ReinterpretCast<float>();
            b32 = rawB.template ReinterpretCast<float>();
        } else {
            x32 = wtSlab[oX32].template ReinterpretCast<float>();
            y32 = wtSlab[oY32].template ReinterpretCast<float>();
            if constexpr (sizeof(P) == 4) {
                g32 = rawG.template ReinterpretCast<float>();
                b32 = rawB.template ReinterpretCast<float>();
            } else {
                g32 = wtSlab[oG32].template ReinterpretCast<float>();
                b32 = wtSlab[oB32].template ReinterpretCast<float>();
            }
        }

        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        float g0 = 1.0f, b0 = 0.0f;
        const bool cacheB = (nb != 1) && !rowVaryB && (width <= wtTile) && !wtAliasFp16 && (rowEnd > rowStart + 1ULL);
        if (ng == 1) Load1D(rawG, gGm, 1);
        if (nb == 1) Load1D(rawB, bGm, 1);
        else if (cacheB) Load1D(rawB, bGm[0], static_cast<uint32_t>(width));
        if (ng == 1 || nb == 1) {
            Sync<HardEvent::MTE2_S>();
            if (ng == 1) g0 = Number<P>::Read(rawG.GetValue(0));
            if (nb == 1) b0 = Number<P>::Read(rawB.GetValue(0));
        }
        if (cacheB) {
            Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2 && sizeof(P) == 2) {
                CastToFp32(b32, rawB, static_cast<uint32_t>(widthPad8));
            }
        }
        for (uint64_t r = rowStart; r < rowEnd; ++r) {
            const uint64_t rowBase = r * width;
            if (cacheX) {
                Load1DAl(rawIn, x, rowBase, static_cast<uint32_t>(width), xAl32);
                Sync<HardEvent::MTE2_V>();
            }
            float avg = 0.0f;
            float var = 0.0f;
            if (plan->bf16) {
                for (uint32_t pass=0; pass<2U; ++pass) {
                    float total=0.0f;
                for (uint64_t pos = 0; pos < width; pos += wtTile) {
                    const uint32_t n = (width - pos < wtTile) ? static_cast<uint32_t>(width - pos) : wtTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1D(rawIn, x[rowBase + pos], n);
                        Sync<HardEvent::MTE2_V>();
                    }
                    CastToFp32(x32, inSlice, nPad);
                    PipeBarrier<PIPE_V>();
                    if (pass) {
                        Adds(y32, x32, -avg, n);
                        PipeBarrier<PIPE_V>();
                        Mul(y32, y32, y32, n);
                        PipeBarrier<PIPE_V>();
                        VecRowSum(roots, y32, sumWork, 1, n, nPad);
                    } else {
                        VecRowSum(roots, x32, sumWork, 1, n, nPad);
                    }
                    Sync<HardEvent::V_S>();
                    total += roots.GetValue(0);
                    Sync<HardEvent::S_V>();
                    if (!cacheX) Sync<HardEvent::S_MTE2>();
                    }
                    if (!pass) avg = total / plan->widthAsFloat;
                    else var = total / plan->widthAsFloat;
                }
            } else {
                // Shifted One-Pass Moments: cuts GM reads of X from 3 -> 2 for uncached wide rows!
                float shift = 0.0f;
                for (uint64_t pos = 0; pos < width; pos += wtTile) {
                    const uint32_t n = (width - pos < wtTile) ? static_cast<uint32_t>(width - pos) : wtTile;
                    const uint32_t nPad = (n + 7U) / 8U * 8U;
                    auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                    if (!cacheX) {
                        Load1DAl(rawIn, x, rowBase + pos, n, xAl32);
                        Sync<HardEvent::MTE2_V>();
                    }
                    if constexpr (sizeof(T) == 4) {
                        x32 = inSlice.template ReinterpretCast<float>();
                    } else {
                        CastToFp32(x32, inSlice, nPad);
                        PipeBarrier<PIPE_V>();
                    }
                    if (pos == 0ULL) {
                        Sync<HardEvent::V_S>();
                        const float x0Raw = x32.GetValue(0);
                        shift = x0Raw;
                    }
                    if (shift != 0.0f) {
                        Adds(y32, x32, -shift, n);
                        PipeBarrier<PIPE_V>();
                        if (pos == 0ULL) {
                            VecRowSum(roots, y32, sumWork, 1, n, nPad);
                            Mul(y32, y32, y32, n);
                            PipeBarrier<PIPE_V>();
                            VecRowSum(roots[8], y32, sumWork, 1, n, nPad);
                        } else {
                            VecRowSum(sDst, y32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            Add(roots, roots, sDst, 1);
                            Mul(y32, y32, y32, n);
                            PipeBarrier<PIPE_V>();
                            VecRowSum(sDst, y32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            Add(roots[8], roots[8], sDst, 1);
                        }
                    } else {
                        Mul(y32, x32, x32, n);
                        if (pos == 0ULL) {
                            VecRowSum(roots, x32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            VecRowSum(roots[8], y32, sumWork, 1, n, nPad);
                        } else {
                            VecRowSum(sDst, x32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            Add(roots, roots, sDst, 1);
                            VecRowSum(sDst, y32, sumWork, 1, n, nPad);
                            PipeBarrier<PIPE_V>();
                            Add(roots[8], roots[8], sDst, 1);
                        }
                    }
                    if (!cacheX) Sync<HardEvent::V_MTE2>();
                }
                Sync<HardEvent::V_S>();
                const float meanD = roots.GetValue(0) * plan->invWidth;
                avg = shift + meanD;
                if constexpr (sizeof(T) == 2) avg = Round(avg);
                var = roots.GetValue(8) * plan->invWidth - meanD * meanD;
                if (var < 0.0f) var = 0.0f;
                if constexpr (sizeof(T) == 2) var = Round(var);
            }
            // Prefetch Phase-2 tile-0 (x/gamma/beta) overlapped with Sqrt + mean/rstd MTE3 stores!
            const bool loadB = (nb != 1) && !cacheB;
            const bool loadAny = !cacheX || ng != 1 || loadB;
            const uint32_t n0 = (width < wtTile) ? static_cast<uint32_t>(width) : wtTile;
            if (cacheX && wtAliasFp16 && (ng != 1 || loadB)) Sync<HardEvent::V_MTE2>();
            if (!cacheX) Load1DAl(rawIn, x, rowBase, n0, xAl32);
            if (ng != 1) Load1DAl(rawG, gGm, rowVaryG ? (rowBase % ng) : 0ULL, n0, gAl32);
            if (loadB) Load1DAl(rawB, bGm, rowVaryB ? (rowBase % nb) : 0ULL, n0, bAl32);

            roots.SetValue(0, var + plan->epsilon);
            Sync<HardEvent::S_V>();
            Sqrt(roots, roots, 1);
            Sync<HardEvent::V_S>();
            const float inv = 1.0f / roots.GetValue(0);

            if (wantMean || wantRstd) {
                constexpr uint32_t statOff = 32U / sizeof(T);
                if (wantMean) statBuf.SetValue(0, Number<T>::Write(avg));
                if (wantRstd) statBuf.SetValue(statOff, Number<T>::Write(inv));
                Sync<HardEvent::S_MTE3>();
                if (wantMean) {
                    if (useWs) Write1D(wsMean[uint64_t(id) * slotElems + (r - rowStart)], statBuf, 1);
                    else Write1D(mean[r], statBuf, 1);
                }
                if (wantRstd) {
                    if (useWs) Write1D(wsRstd[uint64_t(id) * slotElems + (r - rowStart)], statBuf[statOff], 1);
                    else Write1D(rstd[r], statBuf[statOff], 1);
                }
                if (r + 1 < rowEnd) Sync<HardEvent::MTE3_S>();
            }

            for (uint64_t pos = 0; pos < width; pos += wtTile) {
                const uint32_t n = (width - pos < wtTile) ? static_cast<uint32_t>(width - pos) : wtTile;
                const uint32_t nPad = (n + 7U) / 8U * 8U;
                auto inSlice = cacheX ? rawIn[static_cast<uint32_t>(pos)] : rawIn;
                if (loadAny) Sync<HardEvent::MTE2_V>();
                const bool x32Hot = cacheX && (width <= wtTile);
                if constexpr (sizeof(T) == 4) {
                    x32 = inSlice.template ReinterpretCast<float>();
                } else {
                    if (!x32Hot) CastToFp32(x32, inSlice, nPad);
                }
                if constexpr (sizeof(T) == 2 && sizeof(P) == 2) {
                    if (ng != 1) CastToFp32(g32, rawG, nPad);
                    if (loadB) CastToFp32(b32, rawB, nPad);
                }
                if constexpr (sizeof(T) == 2) {
                    if (!x32Hot || (sizeof(P) == 2 && (ng != 1 || loadB))) PipeBarrier<PIPE_V>();
                }
                const bool wtMixedHalf = (sizeof(T) == 2 && sizeof(P) == 4 && !plan->bf16);
                Adds(y32, x32, -avg, n);
                if (!wtMixedHalf && !plan->bf16 && ng != 1) Muls(g32, g32, inv, n);
                PipeBarrier<PIPE_V>();
                if (wtMixedHalf) {
                    Muls(y32, y32, inv, n);
                    PipeBarrier<PIPE_V>();
                    Cast(rawOut.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, nPad);
                    PipeBarrier<PIPE_V>();
                    Cast(y32, rawOut.template ReinterpretCast<half>(), RoundMode::CAST_NONE, nPad);
                    PipeBarrier<PIPE_V>();
                    if (ng == 1) Muls(y32, y32, g0, n);
                    else Mul(y32, y32, g32, n);
                } else if (plan->bf16) {
                    Muls(y32, y32, inv, n);
                    PipeBarrier<PIPE_V>();
                    if (ng == 1) Muls(y32, y32, g0, n);
                    else Mul(y32, y32, g32, n);
                } else {
                    if (ng == 1) Muls(y32, y32, inv * g0, n);
                    else Mul(y32, y32, g32, n);
                }
                PipeBarrier<PIPE_V>();
                if (nb == 1) Adds(y32, y32, b0, n);
                else Add(y32, y32, b32, n);
                if constexpr (sizeof(T) == 2) {
                    PipeBarrier<PIPE_V>();
                    CastFromFp32(rawOut, y32, nPad);
                }
                Sync<HardEvent::V_MTE3>();
                Write1DAl(y, rowBase + pos, rawOut, n, yAl32);
                const bool moreChunks = (pos + wtTile < width);
                if (moreChunks) {
                    const uint64_t nextPos = pos + wtTile;
                    const uint32_t nextN = (width - nextPos < wtTile) ? static_cast<uint32_t>(width - nextPos) : wtTile;
                    if (loadAny) {
                        Sync<HardEvent::V_MTE2>();
                        if (!cacheX) Load1DAl(rawIn, x, rowBase + nextPos, nextN, xAl32);
                        if (ng != 1) Load1DAl(rawG, gGm, rowVaryG ? ((rowBase + nextPos) % ng) : nextPos, nextN, gAl32);
                        if (loadB) Load1DAl(rawB, bGm, rowVaryB ? ((rowBase + nextPos) % nb) : nextPos, nextN, bAl32);
                    }
                    Sync<HardEvent::MTE3_V>();
                } else if (r + 1 < rowEnd || useWs) {
                    Sync<HardEvent::V_MTE2>();
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
        if (useWs) {
            FinishWorkspaceStats(id, rawIn, rawOut, inElems, wtTile);
        }
    }

    // Unified zero-stall vectorized Batches path for ALL dtypes (FP32, FP16, BF16, mixed),
    // ANY width 1..8192, scalar/vector/row-broadcast gamma & beta!
    template<class P, int Bf16Mode = -1, bool FastMode = false>
    __aicore__ inline void Batches(uint32_t id, GlobalTensor<P> g, GlobalTensor<P> b) {
        const bool isBf16 = (Bf16Mode == 1) ? true : ((Bf16Mode == 0) ? false : (plan->bf16 != 0));
        const uint32_t width = static_cast<uint32_t>(plan->width);
        const uint32_t gPeriod = static_cast<uint32_t>(plan->gammaPeriod);
        const uint32_t bPeriod = static_cast<uint32_t>(plan->betaPeriod);
        const bool gScalar = (gPeriod == 1);
        const bool bScalar = (bPeriod == 1);
        const bool gExpand = FastMode ? false : ((plan->rowBroadcastParams != 0) && !gScalar && (gPeriod != width));
        const bool bExpand = FastMode ? false : ((plan->rowBroadcastParams != 0) && !bScalar && (bPeriod != width));
        const uint32_t gLoadElems = gScalar ? 1U : (gExpand ? plan->gammaElems : width);
        const uint32_t bLoadElems = bScalar ? 1U : (bExpand ? plan->betaElems : width);

        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        // Zero-stall Brcb + BinaryRepeatParams applies whenever rowStride/8 <= 255 (width <= 2040).
        const bool useBrcb = (rowStride <= 2040U) || (plan->wideRow && width <= 16320U);

        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        const uint64_t myTotalRows = rowEnd - rowStart;

        const uint32_t bf16CapDyn = (width <= 1024U) ? 12288U : batchCapBf16;
        const uint32_t cap = plan->wideRow ? rowStride : ((sizeof(T) == 4) ? batchCapFp32 : (isBf16 ? bf16CapDyn : batchCap16));
        uint32_t rowsPerBatch = plan->wideRow ? 1U : (cap / rowStride);
        if (rowsPerBatch == 0) rowsPerBatch = 1;
        const uint32_t maxBatchRows = isBf16 ? 64U : 255U;
        if (rowsPerBatch > maxBatchRows) rowsPerBatch = maxBatchRows;
        if (myTotalRows > 0 && myTotalRows < rowsPerBatch && !useWs) {
            rowsPerBatch = static_cast<uint32_t>(myTotalRows);
        }

        const uint32_t elemPerBatch = rowsPerBatch * rowStride;
        const uint32_t batchBytes = (elemPerBatch * sizeof(T) + 31U) / 32U * 32U;
        const uint32_t statsBytes = (rowsPerBatch * sizeof(T) + 31U) / 32U * 32U;
        const uint32_t rowsPadElems = (rowsPerBatch + 7U) / 8U * 8U;
        const uint32_t rowsPad32 = rowsPadElems * sizeof(float);
        const uint32_t widthPad32 = ((width + 7U) / 8U * 8U) * sizeof(float);
        const bool useDoubleBuf = false;
        const uint32_t swElems = (width <= 64U) ? rowsPadElems : ((sizeof(T) == 4) ? 1024U : sumWorkElems);
        const uint32_t packedWorkElems = swElems + 4U * rowsPadElems + (useBrcb ? (rowsPadElems * 8U) : 0U);

        const bool needFp32G = (!gScalar) && (sizeof(P) == 2 || gExpand);
        const bool needFp32B = (!bScalar) && (sizeof(P) == 2 || bExpand);
        const uint32_t wPadElems = (width + 7U) / 8U * 8U;
        const uint32_t ePadElems = (elemPerBatch + 7U) / 8U * 8U;
        const uint32_t workPadElems = (packedWorkElems + 7U) / 8U * 8U;
        const uint32_t gBytes = (gLoadElems * sizeof(P) + 31U) / 32U * 32U;
        const uint32_t bBytes = (bLoadElems * sizeof(P) + 31U) / 32U * 32U;
        uint32_t totalCalcElems = workPadElems;
        const uint32_t offFp32In = totalCalcElems;
        if constexpr (sizeof(T) == 2) totalCalcElems += 2U * ePadElems;
        const uint32_t offFp32Out = offFp32In + ePadElems;
        const uint32_t offFp32G = totalCalcElems;
        if (needFp32G) totalCalcElems += wPadElems;
        const uint32_t offFp32B = totalCalcElems;
        if (needFp32B) totalCalcElems += wPadElems;
        const bool aliasOutToX32 = (sizeof(T) == 2) && !isBf16 && !useDoubleBuf;
        uint32_t ubOff = totalCalcElems * sizeof(float);
        const uint32_t oIn = ubOff; ubOff += batchBytes;
        const uint32_t oOut = aliasOutToX32 ? (offFp32In * sizeof(float)) : ubOff;
        if (!aliasOutToX32) ubOff += batchBytes;
        const uint32_t oG = ubOff; ubOff += gBytes;
        const uint32_t oB = ubOff; ubOff += bBytes;
        const uint32_t oStats = ubOff;
        if constexpr (sizeof(T) == 2) ubOff += 2U * statsBytes;
        pipe.InitBuffer(sumWorkBuf, ubOff);
        auto bSlab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = bSlab.template ReinterpretCast<float>();
        auto input = bSlab[oIn].template ReinterpretCast<T>();
        auto output = bSlab[oOut].template ReinterpretCast<T>();
        auto scales = bSlab[oG].template ReinterpretCast<P>();
        auto biases = bSlab[oB].template ReinterpretCast<P>();
        auto mean32 = sumWork[swElems];
        auto rstd32 = mean32[rowsPadElems];
        auto ones = rstd32[rowsPadElems];
        auto widthVec = ones[rowsPadElems];
        auto brcPacked = widthVec[rowsPadElems];

        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 2) {
            means16 = bSlab[oStats].template ReinterpretCast<T>();
            invs16 = means16[statsBytes / sizeof(T)];
        }

        const bool pow2Width = (width & (width - 1U)) == 0U;
        const float invWidth = plan->invWidth;
        const float wEps = plan->wEps;

        LocalTensor<float> x32, y32, g32, b32;
        if constexpr (sizeof(T) == 4) {
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
        } else {
            x32 = sumWork[offFp32In];
            y32 = sumWork[offFp32Out];
        }
        if (needFp32G) g32 = sumWork[offFp32G];
        else if constexpr (sizeof(P) == 4) g32 = scales.template ReinterpretCast<float>();
        if (needFp32B) b32 = sumWork[offFp32B];
        else if constexpr (sizeof(P) == 4) b32 = biases.template ReinterpretCast<float>();

        float g0 = 1.0f, b0 = 0.0f;
        float avgArr[16], invArr[16];


        if (myTotalRows > 0) {
            const uint32_t firstRows = (myTotalRows < rowsPerBatch) ? static_cast<uint32_t>(myTotalRows) : rowsPerBatch;
            if (!gScalar) Load1DAl(scales, g, 0ULL, gLoadElems, gAl32);
            if (!bScalar) Load1DAl(biases, b, 0ULL, bLoadElems, bAl32);
            LoadRowsAl(input, x, rowStart * width, firstRows, width, rowStride, xAl32);
            Duplicate(ones, isBf16 ? 1.0f : plan->sqrtWidth, rowsPerBatch);
            if (!pow2Width && (sizeof(T) == 4 || plan->bf16)) Duplicate(widthVec, plan->widthAsFloat, rowsPerBatch);
            if (gScalar) g0 = Number<P>::Read(g.GetValue(0));
            if (bScalar) b0 = Number<P>::Read(b.GetValue(0));
            Sync<HardEvent::MTE2_V>();
            if (gExpand || bExpand) Sync<HardEvent::MTE2_S>();

            if constexpr (!FastMode) {
                if (gExpand) {
                    for (uint32_t i = 0; i < width; ++i) {
                        const uint64_t idx = ParamIndex(i, fullPlan->gammaPeriod, fullPlan->gammaStride);
                        g32.SetValue(i, Number<P>::Read(scales.GetValue(static_cast<uint32_t>(idx))));
                    }
                }
                if (bExpand) {
                    for (uint32_t i = 0; i < width; ++i) {
                        const uint64_t idx = ParamIndex(i, fullPlan->betaPeriod, fullPlan->betaStride);
                        b32.SetValue(i, Number<P>::Read(biases.GetValue(static_cast<uint32_t>(idx))));
                    }
                }
                if (gExpand || bExpand) Sync<HardEvent::S_V>();
            }

            if constexpr (sizeof(P) == 2) {
                const uint32_t wPad = (width + 7U) / 8U * 8U;
                bool didParamCast = false;
                if (!gScalar && !gExpand) {
                    if (isBf16) Cast(g32, scales.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, wPad);
                    else Cast(g32, scales.template ReinterpretCast<half>(), RoundMode::CAST_NONE, wPad);
                    didParamCast = true;
                }
                if (!bScalar && !bExpand) {
                    if (isBf16) Cast(b32, biases.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, wPad);
                    else Cast(b32, biases.template ReinterpretCast<half>(), RoundMode::CAST_NONE, wPad);
                    didParamCast = true;
                }
                if constexpr (sizeof(T) == 4) { if (didParamCast) PipeBarrier<PIPE_V>(); }
            }

        }

        for (uint64_t row = rowStart; row < rowEnd; row += rowsPerBatch) {
            const uint32_t rows = (rowEnd - row < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - row) : rowsPerBatch;
            const uint32_t rowsPad = (rows + 7U) / 8U * 8U;
            if (row > rowStart) {
                Sync<HardEvent::MTE2_V>();
            }

            if constexpr (sizeof(T) == 2) {
                CastToFp32(x32, input, rows * rowStride);
                PipeBarrier<PIPE_V>();
            }

            if (isBf16) {
            VecRowSum(mean32, x32, sumWork, rows, width, rowStride);
            PipeBarrier<PIPE_V>();
            VecDivWidth(mean32, widthVec, rows, pow2Width, invWidth);
                PipeBarrier<PIPE_V>();
                if (wantMean) Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
            if (useBrcb) {
                auto brc = brcPacked;
                PipeBarrier<PIPE_V>();
                Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                VecBrcOp(x32, x32, brc, rows, width, rowStride, 0U);
            } else {
                Sync<HardEvent::V_S>();
                for (uint32_t r = 0; r < rows; ++r) avgArr[r] = mean32.GetValue(r);
                Sync<HardEvent::S_V>();
                for (uint32_t r = 0; r < rows; ++r) {
                    Adds(x32[r * rowStride], x32[r * rowStride], -avgArr[r], width);
                }
            }
                PipeBarrier<PIPE_V>();
                Mul(y32, x32, x32, rows * rowStride);
                PipeBarrier<PIPE_V>();
                VecRowSum(rstd32, y32, sumWork, rows, width, rowStride);
                PipeBarrier<PIPE_V>();
            VecDivWidth(rstd32, widthVec, rows, pow2Width, invWidth);
                PipeBarrier<PIPE_V>();
                Adds(rstd32, rstd32, plan->epsilon, rows);
                PipeBarrier<PIPE_V>();
                Sqrt(sumWork, rstd32, rows);
                PipeBarrier<PIPE_V>();
                Div(rstd32, ones, sumWork, rows);
                if (wantRstd) {
                    PipeBarrier<PIPE_V>();
                    Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rowsPad);
                }
            } else {
            // --- Pass 1: Mean via exact NumPy pairwise FP32 / WholeReduceSum + exact Div ---
            VecRowSum(mean32, x32, sumWork, rows, width, rowStride);
            PipeBarrier<PIPE_V>();
            VecDivWidth(mean32, widthVec, rows, pow2Width, invWidth);
            if constexpr (sizeof(T) == 2) {
                if (!isBf16) {
                    PipeBarrier<PIPE_V>();
                    Cast(means16.template ReinterpretCast<half>(), mean32, RoundMode::CAST_NONE, rowsPad);
                    PipeBarrier<PIPE_V>();
                    Cast(mean32, means16.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rowsPad);
                } else if (wantMean) {
                    PipeBarrier<PIPE_V>();
                    Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
                }
            }

            // --- Pass 2: Center x32 in-place, Variance & exact Rstd ---
            if (useBrcb) {
                auto brc = brcPacked;
                PipeBarrier<PIPE_V>();
                Brcb(brc, mean32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                VecBrcOp(x32, x32, brc, rows, width, rowStride, 0U);
            } else {
                Sync<HardEvent::V_S>();
                for (uint32_t r = 0; r < rows; ++r) avgArr[r] = mean32.GetValue(r);
                Sync<HardEvent::S_V>();
                for (uint32_t r = 0; r < rows; ++r) {
                    Adds(x32[r * rowStride], x32[r * rowStride], -avgArr[r], width);
                }
            }

            const bool overlapG = !(sizeof(T) == 2 && sizeof(P) == 4);
            PipeBarrier<PIPE_V>();
            Mul(y32, x32, x32, rows * rowStride);
            PipeBarrier<PIPE_V>();
            VecRowSum(rstd32, y32, sumWork, rows, width, rowStride);
            if (overlapG) {
                if (gScalar) {
                    Muls(x32, x32, g0, rows * rowStride);
                } else if (useBrcb) {
                    VecBrcOp(x32, x32, g32, rows, width, rowStride, 2U);
                } else {
                    for (uint32_t r = 0; r < rows; ++r) {
                        Mul(x32[r * rowStride], x32[r * rowStride], g32, width);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            Adds(rstd32, rstd32, wEps, rows);
            PipeBarrier<PIPE_V>();
            Sqrt(sumWork, rstd32, rows);
                PipeBarrier<PIPE_V>();
                Div(rstd32, ones, sumWork, rows);
            if constexpr (sizeof(T) == 2) {
                if (!isBf16) {
                    if (wantRstd) {
                        PipeBarrier<PIPE_V>();
                        Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rowsPad);
                    }
                }
            }
            }

            const bool didOverlapG = (!isBf16) && !(sizeof(T) == 2 && sizeof(P) == 4);
            const bool fuseGScalar = !isBf16 && (!didOverlapG) && gScalar && !(sizeof(T) == 2 && sizeof(P) == 4 && !isBf16);
            if (useBrcb) {
                auto brc = brcPacked;
                if constexpr (sizeof(T) == 4) {
                    PipeBarrier<PIPE_V>();
                } else if (!wantRstd) {
                    PipeBarrier<PIPE_V>();
                }
                if (fuseGScalar) {
                    Muls(sumWork, rstd32, g0, rows);
                    PipeBarrier<PIPE_V>();
                    Brcb(brc, sumWork, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                } else {
                    Brcb(brc, rstd32, static_cast<uint8_t>(rowsPad / 8U), BrcbRepeatParams{1, 8});
                }
                PipeBarrier<PIPE_V>();
                VecBrcOp(y32, x32, brc, rows, width, rowStride, 1U);
            } else {
                Sync<HardEvent::V_S>();
                for (uint32_t r = 0; r < rows; ++r) invArr[r] = fuseGScalar ? (rstd32.GetValue(r) * g0) : rstd32.GetValue(r);
                Sync<HardEvent::S_V>();
                for (uint32_t r = 0; r < rows; ++r) {
                    Muls(y32[r * rowStride], x32[r * rowStride], invArr[r], width);
                }
            }

            if constexpr (sizeof(T) == 2 && sizeof(P) == 4) {
                if (!isBf16) {
                    PipeBarrier<PIPE_V>();
                    Cast(output.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, rows * rowStride);
                    PipeBarrier<PIPE_V>();
                    Cast(y32, output.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rows * rowStride);
                }
            }
            if (!didOverlapG && !fuseGScalar) {
                PipeBarrier<PIPE_V>();
                if (gScalar) {
                    Muls(y32, y32, g0, rows * rowStride);
                } else if (useBrcb) {
                    VecBrcOp(y32, y32, g32, rows, width, rowStride, 2U);
                } else {
                    for (uint32_t r = 0; r < rows; ++r) {
                        Mul(y32[r * rowStride], y32[r * rowStride], g32, width);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            if (bScalar) {
                Adds(y32, y32, b0, rows * rowStride);
            } else if (useBrcb) {
                VecBrcOp(y32, y32, b32, rows, width, rowStride, 3U);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    Add(y32[r * rowStride], y32[r * rowStride], b32, width);
                }
            }
            if constexpr (sizeof(T) == 2) {
                PipeBarrier<PIPE_V>();
                CastFromFp32(output, y32, rows * rowStride);
            }
            Sync<HardEvent::V_MTE3>();

            // Issue y, mean, rstd MTE3 stores back-to-back!
            WriteRowsAl(y, row * width, output, rows, width, rowStride, yAl32);
            if (wantMean) {
                if constexpr (sizeof(T) == 4) {
                    auto mOut = mean32.template ReinterpretCast<T>();
                    if (useWs) Write1D(wsMean[uint64_t(id) * slotElems + (row - rowStart)], mOut, rows);
                    else Write1D(mean[row], mOut, rows);
                } else {
                    if (useWs) Write1D(wsMean[uint64_t(id) * slotElems + (row - rowStart)], means16, rows);
                    else Write1D(mean[row], means16, rows);
                }
            }
            if (wantRstd) {
                if constexpr (sizeof(T) == 4) {
                    auto rOut = rstd32.template ReinterpretCast<T>();
                    if (useWs) Write1D(wsRstd[uint64_t(id) * slotElems + (row - rowStart)], rOut, rows);
                    else Write1D(rstd[row], rOut, rows);
                } else {
                    if (useWs) Write1D(wsRstd[uint64_t(id) * slotElems + (row - rowStart)], invs16, rows);
                    else Write1D(rstd[row], invs16, rows);
                }
            }

            // Overlap next batch MTE2 prefetch with current batch MTE3 stores!
            const bool hasNextBatch = (row + rows < rowEnd);
            if (hasNextBatch) {
                const uint64_t nextRow = row + rows;
                const uint32_t nextRows = (rowEnd - nextRow < rowsPerBatch)
                                              ? static_cast<uint32_t>(rowEnd - nextRow)
                                              : rowsPerBatch;
                Sync<HardEvent::V_MTE2>();
                LoadRowsAl(input, x, nextRow * width, nextRows, width, rowStride, xAl32);
            }

            if (hasNextBatch) {
                if (!useBrcb) Sync<HardEvent::S_V>();
                Sync<HardEvent::MTE3_V>();
            } else if (useWs) {
                if (!useBrcb) Sync<HardEvent::S_V>();
                Sync<HardEvent::V_MTE2>();
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_MTE2>();
            }
        }

        if (useWs) {
            FinishWorkspaceStats(id, input, output, elemPerBatch, elemPerBatch);
        }
    }


    template<class P>
    __aicore__ inline void LoadRvBatch(LocalTensor<T> input, LocalTensor<P> rawG, LocalTensor<P> rawB,
                                       GlobalTensor<P> gGm, GlobalTensor<P> bGm, uint64_t base,
                                       uint32_t rows, uint32_t width, uint32_t rowStride, uint32_t pRowStride,
                                       bool gScalar, bool bScalar) {
        LoadRows(input, x[base], rows, width, rowStride);
        if (!gScalar) {
            const uint64_t gOff = base % plan->gammaPeriod;
            if (gOff + uint64_t(rows) * width <= plan->gammaPeriod) {
                LoadRows(rawG, gGm[gOff], rows, width, pRowStride);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    Load1D(rawG[r * pRowStride], gGm[(base + uint64_t(r) * width) % plan->gammaPeriod], width);
                }
            }
        }
        if (!bScalar) {
            const uint64_t bOff = base % plan->betaPeriod;
            if (bOff + uint64_t(rows) * width <= plan->betaPeriod) {
                LoadRows(rawB, bGm[bOff], rows, width, pRowStride);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    Load1D(rawB[r * pRowStride], bGm[(base + uint64_t(r) * width) % plan->betaPeriod], width);
                }
            }
        }
    }

    // Batched vectorized path for dense row-varying gamma/beta (begin_params_axis < begin_norm_axis)
    template<class P>
    __aicore__ __attribute__((noinline)) void RowVaryingVec(uint32_t id, GlobalTensor<P> gGm, GlobalTensor<P> bGm) {
        const uint32_t width = static_cast<uint32_t>(plan->width);
        const bool gScalar = (plan->gammaPeriod == 1);
        const bool bScalar = (plan->betaPeriod == 1);
        constexpr uint32_t blockElems = 32U / sizeof(T);
        const uint32_t rowStride = (width + blockElems - 1U) / blockElems * blockElems;
        const uint32_t pRowStride = rowStride;
        const uint32_t cap = (sizeof(T) == 4) ? 8192U : (plan->bf16 ? 2048U : 6144U);
        uint32_t rowsPerBatch = cap / rowStride;
        if (rowsPerBatch < 1U) rowsPerBatch = 1U;
        const uint32_t maxRvRows = plan->bf16 ? 32U : 64U;
        if (rowsPerBatch > maxRvRows) rowsPerBatch = maxRvRows;

        uint64_t rowStart = 0, rowEnd = 0;
        WorkerRange(id, rowStart, rowEnd);
        if (rowEnd <= rowStart) return;
        const uint64_t myRows = rowEnd - rowStart;
        if (myRows == 0ULL) return;
        if (myRows < rowsPerBatch) rowsPerBatch = static_cast<uint32_t>(myRows);

        const uint32_t rowsPad = (rowsPerBatch + 7U) / 8U * 8U;
        const uint32_t batchElems = rowsPerBatch * rowStride;
        const uint32_t pBatchElems = rowsPerBatch * pRowStride;
        const uint32_t swElems = 1024U;
        const bool useBrcb = (rowStride <= 2040U) || (rowsPerBatch == 1U);
        const uint32_t packedWorkElems = swElems + 4U * rowsPad + (useBrcb ? (rowsPad * 8U) : 0U);

        const uint32_t bIo = ((batchElems * sizeof(T) + 31U) / 32U) * 32U;
        const uint32_t bG = gScalar ? 32U : ((pBatchElems * sizeof(P) + 31U) / 32U * 32U);
        const uint32_t bB = bScalar ? 32U : ((pBatchElems * sizeof(P) + 31U) / 32U * 32U);
        const uint32_t bF32 = ((batchElems * sizeof(float) + 31U) / 32U) * 32U;
        const uint32_t bWork = ((packedWorkElems * sizeof(float) + 31U) / 32U) * 32U;
        const uint32_t bStats = ((2U * rowsPad * sizeof(T) + 31U) / 32U) * 32U;
        const bool rvAliasOut = (sizeof(T) == 2) && !plan->bf16;
        uint32_t rvOff = 0U;
        const uint32_t oWork = rvOff; rvOff += bWork;
        const uint32_t oIn = rvOff; rvOff += bIo;
        const uint32_t oX32 = rvOff; if constexpr (sizeof(T) == 2) rvOff += bF32;
        const uint32_t oOut = rvAliasOut ? oX32 : rvOff; if (!rvAliasOut) rvOff += bIo;
        const uint32_t oG = rvOff; rvOff += bG;
        const uint32_t oB = rvOff; rvOff += bB;
        const uint32_t oY32 = rvOff; if constexpr (sizeof(T) == 2) rvOff += bF32;
        const uint32_t oStats = rvOff; if constexpr (sizeof(T) == 2) rvOff += bStats + 32U;
        const uint32_t oG32 = rvOff; if constexpr (sizeof(P) == 2) { if (!gScalar) rvOff += bF32; }
        const uint32_t oB32 = rvOff; if constexpr (sizeof(P) == 2) { if (!bScalar) rvOff += bF32; }
        pipe.InitBuffer(sumWorkBuf, rvOff);
        auto rvSlab = sumWorkBuf.Get<uint8_t>();

        auto sumWork = rvSlab[oWork].template ReinterpretCast<float>();
        auto input = rvSlab[oIn].template ReinterpretCast<T>();
        auto output = rvSlab[oOut].template ReinterpretCast<T>();
        auto rawG = rvSlab[oG].template ReinterpretCast<P>();
        auto rawB = rvSlab[oB].template ReinterpretCast<P>();
        auto mean32 = sumWork[swElems];
        auto rstd32 = mean32[rowsPad];
        auto ones = rstd32[rowsPad];
        auto widthVec = ones[rowsPad];
        auto brc = widthVec[rowsPad];

        LocalTensor<float> x32, y32, g32, b32;
        LocalTensor<T> means16, invs16;
        if constexpr (sizeof(T) == 4) {
            x32 = input.template ReinterpretCast<float>();
            y32 = output.template ReinterpretCast<float>();
        } else {
            x32 = rvSlab[oX32].template ReinterpretCast<float>();
            y32 = rvSlab[oY32].template ReinterpretCast<float>();
            auto s16 = rvSlab[oStats].template ReinterpretCast<T>();
            means16 = s16;
            invs16 = s16[(rowsPad + 15U) / 16U * 16U];
        }
        if constexpr (sizeof(P) == 4) {
            if (!gScalar) g32 = rawG.template ReinterpretCast<float>();
            if (!bScalar) b32 = rawB.template ReinterpretCast<float>();
        } else {
            if (!gScalar) g32 = rvSlab[oG32].template ReinterpretCast<float>();
            if (!bScalar) b32 = rvSlab[oB32].template ReinterpretCast<float>();
        }

        const bool pow2Width = (width & (width - 1U)) == 0U;
        const float invWidth = plan->invWidth;
        const float wEps = plan->wEps;
        Duplicate(ones, plan->bf16 ? 1.0f : plan->sqrtWidth, rowsPerBatch);
        if (!pow2Width && (sizeof(T) == 4 || plan->bf16)) Duplicate(widthVec, plan->widthAsFloat, rowsPerBatch);

        float g0 = 1.0f, b0 = 0.0f;
        if (gScalar) Load1D(rawG, gGm, 1);
        if (bScalar) Load1D(rawB, bGm, 1);
        if (gScalar || bScalar) {
            Sync<HardEvent::MTE2_S>();
            if (gScalar) g0 = Number<P>::Read(rawG.GetValue(0));
            if (bScalar) b0 = Number<P>::Read(rawB.GetValue(0));
        }
        const uint32_t firstRows = (rowEnd - rowStart < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - rowStart) : rowsPerBatch;
        LoadRvBatch(input, rawG, rawB, gGm, bGm, rowStart * width, firstRows, width, rowStride, pRowStride, gScalar, bScalar);


        for (uint64_t row = rowStart; row < rowEnd; row += rowsPerBatch) {
            const uint32_t rows = (rowEnd - row < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - row) : rowsPerBatch;
            const uint32_t rPad = (rows + 7U) / 8U * 8U;
            const uint64_t base = row * width;

            Sync<HardEvent::MTE2_V>();

            if constexpr (sizeof(P) == 2) {
                const uint32_t pElems = rows * rowStride;
                if (!gScalar) {
                    if (plan->bf16) Cast(g32, rawG.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, pElems);
                    else Cast(g32, rawG.template ReinterpretCast<half>(), RoundMode::CAST_NONE, pElems);
                }
                if (!bScalar) {
                    if (plan->bf16) Cast(b32, rawB.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, pElems);
                    else Cast(b32, rawB.template ReinterpretCast<half>(), RoundMode::CAST_NONE, pElems);
                }
                if constexpr (sizeof(T) == 4) { if (!gScalar || !bScalar) PipeBarrier<PIPE_V>(); }
            }

            if (plan->bf16) {
                CastToFp32(x32, input, rows * rowStride);
                PipeBarrier<PIPE_V>();
            VecRowSum(mean32, x32, sumWork, rows, width, rowStride);
            PipeBarrier<PIPE_V>();
            VecDivWidth(mean32, widthVec, rows, pow2Width, invWidth);
                PipeBarrier<PIPE_V>();
                if (wantMean) Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rPad);
                PipeBarrier<PIPE_V>();
                Brcb(brc, mean32, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                VecBrcOp(x32, x32, brc, rows, width, rowStride, 0U);
                PipeBarrier<PIPE_V>();
                Mul(y32, x32, x32, rows * rowStride);
                PipeBarrier<PIPE_V>();
                VecRowSum(rstd32, y32, sumWork, rows, width, rowStride);
                PipeBarrier<PIPE_V>();
            VecDivWidth(rstd32, widthVec, rows, pow2Width, invWidth);
                PipeBarrier<PIPE_V>();
                Adds(rstd32, rstd32, plan->epsilon, rows);
                PipeBarrier<PIPE_V>();
                Sqrt(sumWork, rstd32, rows);
                PipeBarrier<PIPE_V>();
                Div(rstd32, ones, sumWork, rows);
                if (wantRstd) {
                    PipeBarrier<PIPE_V>();
                    Cast(invs16.template ReinterpretCast<bfloat16_t>(), rstd32, RoundMode::CAST_RINT, rPad);
                }
            } else {
                if constexpr (sizeof(T) == 2) {
                    CastToFp32(x32, input, rows * rowStride);
                    PipeBarrier<PIPE_V>();
                }
                VecRowSum(mean32, x32, sumWork, rows, width, rowStride);
                PipeBarrier<PIPE_V>();
                VecDivWidth(mean32, widthVec, rows, pow2Width, invWidth);
                if constexpr (sizeof(T) == 2) {
                    PipeBarrier<PIPE_V>();
                    Cast(means16.template ReinterpretCast<half>(), mean32, RoundMode::CAST_NONE, rPad);
                    PipeBarrier<PIPE_V>();
                    Cast(mean32, means16.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rPad);
                }
                PipeBarrier<PIPE_V>();
                Brcb(brc, mean32, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                VecBrcOp(x32, x32, brc, rows, width, rowStride, 0U);
                PipeBarrier<PIPE_V>();
                Mul(y32, x32, x32, rows * rowStride);
                PipeBarrier<PIPE_V>();
                VecRowSum(rstd32, y32, sumWork, rows, width, rowStride);
                if constexpr (!(sizeof(T) == 2 && sizeof(P) == 4)) {
                    if (gScalar) Muls(x32, x32, g0, rows * rowStride);
                    else Mul(x32, x32, g32, rows * rowStride);
                }
                PipeBarrier<PIPE_V>();
                Adds(rstd32, rstd32, wEps, rows);
                PipeBarrier<PIPE_V>();
                Sqrt(sumWork, rstd32, rows);
                PipeBarrier<PIPE_V>();
                Div(rstd32, ones, sumWork, rows);
                if constexpr (sizeof(T) == 2) {
                    if (wantRstd) {
                        PipeBarrier<PIPE_V>();
                        Cast(invs16.template ReinterpretCast<half>(), rstd32, RoundMode::CAST_NONE, rPad);
                    }
                }
            }

            if constexpr (sizeof(T) == 4) {
                PipeBarrier<PIPE_V>();
            } else if (!wantRstd) {
                PipeBarrier<PIPE_V>();
            }
            const bool rvFuseG = false;
            if (rvFuseG) {
                Muls(sumWork, rstd32, g0, rows);
                PipeBarrier<PIPE_V>();
                Brcb(brc, sumWork, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
            } else {
                Brcb(brc, rstd32, static_cast<uint8_t>(rPad / 8U), BrcbRepeatParams{1, 8});
            }
            PipeBarrier<PIPE_V>();
            VecBrcOp(y32, x32, brc, rows, width, rowStride, 1U);
            if constexpr (sizeof(T) == 2 && sizeof(P) == 4) {
                if (!plan->bf16) {
                    PipeBarrier<PIPE_V>();
                    Cast(output.template ReinterpretCast<half>(), y32, RoundMode::CAST_NONE, rows * rowStride);
                    PipeBarrier<PIPE_V>();
                    Cast(y32, output.template ReinterpretCast<half>(), RoundMode::CAST_NONE, rows * rowStride);
                }
            }
            if (!rvFuseG && (plan->bf16 || (sizeof(T) == 2 && sizeof(P) == 4))) {
                PipeBarrier<PIPE_V>();
                if (gScalar) Muls(y32, y32, g0, rows * rowStride);
                else Mul(y32, y32, g32, rows * rowStride);
            }
            PipeBarrier<PIPE_V>();
            if (bScalar) Adds(y32, y32, b0, rows * rowStride);
            else Add(y32, y32, b32, rows * rowStride);
            if constexpr (sizeof(T) == 2) {
                PipeBarrier<PIPE_V>();
                CastFromFp32(output, y32, rows * rowStride);
            }
            Sync<HardEvent::V_MTE3>();
            WriteRows(y[base], output, rows, width, rowStride);
            if constexpr (sizeof(T) == 4) {
                if (wantMean) Write1D(mean[row], mean32.template ReinterpretCast<T>(), rows);
                if (wantRstd) Write1D(rstd[row], rstd32.template ReinterpretCast<T>(), rows);
            } else {
                if (wantMean) Write1D(mean[row], means16, rows);
                if (wantRstd) Write1D(rstd[row], invs16, rows);
            }
            if (row + rows < rowEnd) {
                const uint64_t nextRow = row + rows;
                const uint32_t nextRows = (rowEnd - nextRow < rowsPerBatch) ? static_cast<uint32_t>(rowEnd - nextRow) : rowsPerBatch;
                Sync<HardEvent::V_MTE2>();
                LoadRvBatch(input, rawG, rawB, gGm, bGm, nextRow * width, nextRows, width, rowStride, pRowStride, gScalar, bScalar);
                Sync<HardEvent::MTE3_V>();
            }
        }
    }

};
}
using namespace NsLayerNormV3;
using namespace AscendC;
using namespace std;
long long tested=0;
long long bitsOff=0; int cases=0;
 FILE* record;
 bool nostats=false;
 int seqMismatch=0, seqChecks=0;
 
float ex(uint16_t x){return fp(unsigned(x)<<16);}
float q(float x){return ex(narrow(x));}
template<class T>T enc(float x){if constexpr(is_same_v<T,uint16_t>)return narrow(x);else return T(x);}
template<class T>float val(T x){if constexpr(is_same_v<T,uint16_t>)return ex(x);else return float(x);}

float tree(const vector<float>& x, bool tiny, bool row){
 int w=x.size();
 float total=0;
 for(int o=0;o<w;o+=4096){
  int n=min(4096,w-o);
  if(row){
   float u[8]={}; for(int j=0;j<n;j++)u[j%8]+=x[o+j];
   return ((u[0]+u[1])+(u[2]+u[3]))+((u[4]+u[5])+(u[6]+u[7]));
  }
  int block=tiny&&n>=128&&n<=512&&n%64==0?8:64;
  vector<float> parts;
  for(int i=0;i<n;i+=block){
   float acc=0;for(int j=i;j<min(n,i+block);j++)acc+=x[o+j];
   parts.push_back(acc);
  }
  if(tiny&&block==64){
   while(parts.size()>1){
    int m=(parts.size()+1)/2;for(int j=m;j<int(parts.size());j++)parts[j-m]+=parts[j];
    parts.resize(m);
   }
  }
  float v=0;for(float z:parts)v+=z;total+=v;
 }
 return total;
}
template<class T,class P>void trial(int rows,int w,int kind,int workers){
    // kind 0 full, 1 scalar, 2 row-varying 4x1x8, 3 partial 6x1.
    const bool bf=is_same_v<T,uint16_t>;
    int n=rows*w,ng=kind==1?1:kind==2?32:kind==3?6:kind==4?n:w;
    LayerNormV3TilingData p{};
    p.ubBytes=196608;p.rows=rows;p.width=w;p.cores=workers;p.rowUnit=rows/workers;p.bf16=bf;
    p.floatParams=!is_same_v<T,P>;p.gammaPeriod=p.betaPeriod=(kind==2||kind==3)?0:ng;
    p.gammaElems=p.betaElems=ng;p.rowBroadcastParams=kind==3?1:0;
    p.rank=3;p.shape[0]=4;p.shape[1]=6;p.shape[2]=8;p.gammaStride[1]=p.betaStride[1]=1;
    p.invWidth=1.f/w;p.widthAsFloat=w;p.epsilon=1e-5f;p.wEps=w*p.epsilon;p.sqrtWidth=sqrt(float(w));
    vector<T> a(n),out(n+2*rows);vector<P> g(ng),b(ng);
    unsigned u=34589;
    for(auto& x:a){u=u*1664525+1013904223;x=enc<T>((int(u>>20)-2048)/1024.f);}
    for(int i=0;i<ng;i++){g[i]=enc<P>(.75f+(i%7)*.125f);b[i]=enc<P>((i%5-2)*.0625f);}
    auto X=(GM_ADDR)a.data(),Y=(GM_ADDR)out.data(),G=(GM_ADDR)g.data(),B=(GM_ADDR)b.data();
    auto M=(GM_ADDR)(out.data()+n),R=(GM_ADDR)(out.data()+n+rows);
    if(nostats) M=R=nullptr;
    int old=barriers,oldG=gathers,oldT=transposes;
    if(kind==2){
        p.gammaStride[0]=p.betaStride[0]=8;
        p.gammaStride[1]=p.betaStride[1]=0;
        p.gammaStride[2]=p.betaStride[2]=1;
        LayerNormV3<T> op{};op.plan=&p;op.fullPlan=&p;op.workers=workers;
        op.wantMean=op.wantRstd=true;op.x.SetGlobalBuffer(a.data());op.y.SetGlobalBuffer(out.data());
        op.mean.SetGlobalBuffer(out.data()+n);op.rstd.SetGlobalBuffer(out.data()+n+rows);
        if constexpr(is_same_v<P,T>){op.gamma.SetGlobalBuffer(g.data());op.beta.SetGlobalBuffer(b.data());}
        else if constexpr(is_same_v<P,float>){op.gamma32.SetGlobalBuffer(g.data());op.beta32.SetGlobalBuffer(b.data());}
        op.pipe.InitBuffer(op.sumWorkBuf,18016U);op.pipe.InitBuffer(op.root,32);
        op.pipe.InitBuffer(op.stage,256*sizeof(T));
        for(int i=0;i<rows;i++)op.Row(i);
    }else if(w<=512&&kind!=3&&kind!=4&&rows*((w+15)/16*16)<=6144&&workers==1){
        if constexpr(is_same_v<T,uint16_t>){conditional_t<is_same_v<T,P>,LayerNormV3TinyBf16,MixedTinyBf16> op;op.RunTinyBf16(X,G,B,Y,M,R,&p);}
        else {conditional_t<is_same_v<T,P>,LayerNormV3Tiny<T>,MixedTiny<T>> op;op.RunTiny(X,G,B,Y,M,R,&p);}
    }else{
        for(int i=0;i<workers;i++){
            LayerNormV3<T> op{};op.plan=&p;op.fullPlan=&p;op.workers=workers;
            op.wantMean=op.wantRstd=true;op.x.SetGlobalBuffer(a.data());op.y.SetGlobalBuffer(out.data());
            op.mean.SetGlobalBuffer(out.data()+n);op.rstd.SetGlobalBuffer(out.data()+n+rows);
            GlobalTensor<P> ag,ab;ag.SetGlobalBuffer(g.data());ab.SetGlobalBuffer(b.data());
            if(kind==4)op.RowVaryingVec(i,ag,ab);else if(w>2048)op.WideTiled(i,ag,ab);
            else op.template Batches<P,is_same_v<T,uint16_t>?1:0,false>(i,ag,ab);
        }
    }
    if((cases<12 || w>=768)&&!nostats)
       printf("N=%d W=%d kind=%d BF=%d mixed=%d bar=%d gather=%d hd=%d UB=%d\n",rows,w,kind,bf,int(!is_same_v<T,P>),barriers-old,gathers-oldG,transposes-oldT,allocSize);
    fwrite(out.data(),sizeof(T),nostats?n:n+2*rows,record);
    for(int i=0;i<rows;i++){
        int k=i*w; float m=0,v=0;
        for(int j=0;j<w;j++){float t=m+val(a[k+j]);m=t;}
        m=bf?m/float(w):val(enc<T>(m/w));
        for(int j=0;j<w;j++){float d=val(a[k+j])-m;v+=d*d;}
        float em=0,ei=0;
        if(bf){
         bool tiny=w<=512&&kind<2&&rows*((w+15)/16*16)<=8192&&workers==1;
         vector<float> z(w);for(int j=0;j<w;j++)z[j]=val(a[k+j]);
         em=tree(z,tiny,kind==2)/w;for(auto& t:z){t-=em;t*=t;}
         ei=1.f/sqrt(tree(z,tiny,kind==2)/w+p.epsilon);
        }
        float inv=1.f/sqrt((bf?v/float(w):v/w)+p.epsilon);
        for(int j=nostats?0:-2;j<w;j++){
            float ref;
            if(j<0)ref=j==-2?m:inv;
            else{
                int l=kind==0?j:kind==1?0:kind==2?i*8+j%8:kind==4?k+j:j/8;
                float d=val(a[k+j])-m;
                ref=d*inv*val(g[l])+val(b[l]);
            }
            auto got=out[j<0?n+(j+2)*rows+i:k+j];
            if(bf){
             int l=kind==0?j:kind==1?0:kind==2?i*8+j%8:kind==4?k+j:j/8;
             float want=j==-2?em:j==-1?ei:(val(a[k+j])-em)*ei*val(g[l])+val(b[l]);
             if(got!=enc<T>(want)){fprintf(stderr,"tree diff %d %d kind=%d row=%d col=%d got=%g exp=%g\n",rows,w,kind,i,j,val(got),q(want));abort();}
             if(got!=enc<T>(ref))bitsOff++;
            }
            if((bf&&got!=enc<T>(ref)&&abs(val(got)-val(enc<T>(ref)))>.01f*(1+abs(ref)))||(!bf&&abs(val(got)-ref)>(sizeof(T)==4?1.e-4f:.001f)*(1+abs(ref)))){
                fprintf(stderr,"FAIL r=%d w=%d kind=%d i=%d j=%d got=%g ref=%g\n",rows,w,kind,i,j,val(got),val(enc<T>(ref)));abort();}
            tested++;
        }
    }
    for(int e:event)assert(!e);
    cases++;
}
int main(){record=fopen("outputs.bin","wb");assert(record);
 trial<float,float>(4,48,0,1);trial<float,float>(4,48,1,1);
 trial<half,half>(4,48,0,1);trial<half,float>(4,48,0,1);
 for(int kind:{0,1,2,3}){trial<uint16_t,uint16_t>(4,48,kind,1);trial<uint16_t,float>(4,48,kind,1);}
 for(int w:{7,15,48,64,96,128,768,4096,8192,32768}){
   trial<uint16_t,uint16_t>(w>=4096?8:4,w,0,w>=4096?8:1);
   trial<uint16_t,float>(w>=4096?8:4,w,0,w>=4096?8:1);}
 for(int w:{768,4096})trial<uint16_t,uint16_t>(512,w,0,32);
 printf("initial cases=%d values=%lld peak=%d\n",cases,tested,peak);
 for(int r=1;r<=64;r++){
    for(int w: {1,3,7,8,15,16,17,24,31,32,33,47,48,49,63,64}){
      if(r*((w+15)/16*16)>2048)continue;
      for(int kind:{0,1}){
       nostats=((r+w+kind)%5==0);
       trial<uint16_t,uint16_t>(r,w,kind,1);
       trial<uint16_t,float>(r,w,kind,1);
       trial<float,float>(r,w,kind,1);
       trial<half,half>(r,w,kind,1);
       trial<half,float>(r,w,kind,1);
      }
    }
 }
 nostats=false;
 for(int r:{2,3,4,8,9,13,16,17,23,24,31,32,33,47,48,63,64}){
    for(int w:{96,128,256,768,1024,4096})trial<uint16_t,uint16_t>(r,w,0,1);
 }
 for(int w:{8192,32768})for(int workers:{1,2,8})trial<uint16_t,uint16_t>(8,w,0,workers);
 for(int w:{65,127,192,255,511,512,513,767,769,1025,2047,2048,2049,4095,4097,65536}){
 trial<uint16_t,float>(3,w,0,1);trial<uint16_t,uint16_t>(3,w,1,1);}
 printf("BF16 linear-order FP32 final-bit differences=%lld\n",bitsOff);
 for(int w:{48,768,2048}){trial<uint16_t,float>(9,w,4,1);trial<uint16_t,uint16_t>(9,w,4,1);}
 fclose(record);
 printf("PASS cases=%d values=%lld peak=%d mismatch=0\n",cases,tested,peak);
}
