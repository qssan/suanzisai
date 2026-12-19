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
enum class TPosition{VECCALC};
enum class HardEvent{MTE2_V,MTE2_S,V_MTE3,S_V};
enum class RoundMode{CAST_NONE,CAST_RINT};
enum{PIPE_V,PIPE_MTE3,PIPE_S,EVENT_ID0};
static int event[5],barriers,transposes,gathers,peak,allocSize;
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
template<TPosition>struct TBuf{template<class T>LocalTensor<T> Get(){return {(T*)ub};}};
struct TPipe {
    int FetchEventID(HardEvent){return 0;}
    template<class B>void InitBuffer(B&,unsigned n){assert(n<=sizeof ub&&n%32==0);allocSize=n;peak=std::max(peak,(int)n);memset(ub,0,n);}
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
    assert(p.srcRepStride==(p.repeatTimes==1?0:1)&&p.dstRepStride==(p.repeatTimes==1?0:16));
    ++transposes;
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
void Mul(F a,F b,F c,int n){for(int i=0;i<n;i++)a.a[i]=b.a[i]*c.a[i];}
#define BIN(name,op) void name(F a,F b,F c,int w,int r,BinaryRepeatParams p){assert(w<=64 && r<=255);for(int i=0;i<r;i++)for(int j=0;j<w;j++)a.a[i*p.dr*8+j]=b.a[i*p.sr*8+j] op c.a[i*p.tr*8+(p.t?j:j%8)];}
BIN(Add,+)
BIN(Sub,-)
BIN(Mul,*)
void Brcb(F a,F b,int n,BrcbRepeatParams){for(int i=0;i<n*8;i++)std::fill_n(a.a+8*i,8,b.a[i]);}
void WholeReduceSum(F a,F b,int w,int n,int,int,int stride){
    for(int i=0;i<n;i++){float s=0;for(int j=0;j<w;j++)s+=b.a[i*stride*8+j];a.a[i]=s;}
}
void BlockReduceSum(F,F,int,int,int,int,int){assert(false);}
template<class A,class B>void Cast(LocalTensor<A>a,LocalTensor<B>b,RoundMode m,int n){
    check(a.a,n*sizeof(A));check(b.a,n*sizeof(B));
    for(int i=0;i<n;i++){
        if constexpr(std::is_same_v<A,bfloat16_t>){assert(m==RoundMode::CAST_RINT);a.a[i].u=narrow(b.a[i]);}
        else if constexpr(std::is_same_v<B,bfloat16_t>)a.a[i]=fp(uint32_t(b.a[i].u)<<16);
        else a.a[i]=A(b.a[i]);
    }
}
void Gather(LocalTensor<uint32_t>a,LocalTensor<uint32_t>b,LocalTensor<uint32_t>idx,unsigned,int n){
    ++gathers;for(int i=0;i<n;i++)a.a[i]=b.a[idx.a[i]/4];
}
}
// KERNEL
