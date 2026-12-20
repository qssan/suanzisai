#include <bits/stdc++.h>
#include <cassert>
#include "A/code/op_kernel/multilabel_margin_loss_tiling_data.h"
#define __aicore__
#define __gm__
using GM_ADDR=uint8_t*;
using half=_Float16;
struct bfloat16_t{uint16_t b;operator float()const{return std::bit_cast<float>(uint32_t(b)<<16);}};
struct Plan{uint64_t w,ws,tile;int path;};
struct Stats{int init,dma,vec,bar,cast,get,set,event,ub,sync,pipe,zero,prune,sort;};
thread_local Stats m{};
alignas(32) thread_local uint8_t arena[184320];
thread_local int core;
std::barrier<>* gate;
namespace AscendC{
enum class HardEvent{MTE2_MTE3,MTE2_S,MTE2_V,MTE3_MTE2,MTE3_S,S_MTE2,S_MTE3,S_V,V_MTE2,V_MTE3,V_S};
enum class TPosition{VECCALC};enum class RoundMode{CAST_NONE};
constexpr int PIPE_V=0;
template<int> void PipeBarrier(){m.bar++;}
template<bool> void SyncAll(){m.sync++;gate->arrive_and_wait();}
int GetBlockIdx(){return core;}
thread_local int pending=-1;
template<HardEvent e>void SetFlag(int id){assert(pending==-1);pending=id;}
template<HardEvent e>void WaitFlag(int id){assert(pending==id);pending=-1;m.event++;}
template<class T,bool g=false>struct Tensor{
 T* p=nullptr;T* GetPhyAddr(){return p;}void SetGlobalBuffer(T*q){p=q;}
 Tensor operator[](uint64_t n)const{return {p+n};}
 T GetValue(uint64_t i)const{m.get++;return p[i];}
 void SetValue(uint64_t i,T v){m.set++;p[i]=v;}
 template<class U> Tensor<U,g> ReinterpretCast()const{return {(U*)p};}
};
template<class T>using LocalTensor=Tensor<T>;
template<class T>using GlobalTensor=Tensor<T,true>;
template<TPosition>struct TBuf{uint8_t*p=nullptr;template<class T>Tensor<T> Get(){return {(T*)p};}};
struct TPipe{ TPipe(){m.pipe++;}
 int FetchEventID(HardEvent e){return int(e);}
 void InitBuffer(TBuf<TPosition::VECCALC>&b,int n){m.init++;b.p=arena+m.ub;m.ub+=(n+31)&~31;assert(m.ub<=184320);memset(b.p,0x55,n);}
};
struct DataCopyExtParams{uint32_t n,l,s,d,e;};
template<class T>struct DataCopyPadExtParams{bool on;int a,b;T v;};
void DataCopyPad(auto d,auto s,DataCopyExtParams q,auto){m.dma++;for(unsigned i=0;i<q.n;i++)memcpy((char*)d.p+i*(((q.l+31)&~31)+q.d*32),(char*)s.p+i*(q.l+q.s),q.l);}
void DataCopyPad(auto d,auto s,DataCopyExtParams q){m.dma++;for(unsigned i=0;i<q.n;i++)memcpy((char*)d.p+i*(q.l+q.d),(char*)s.p+i*(((q.l+31)&~31)+q.s*32),q.l);}
struct BinaryRepeatParams{int a,b,c,d,e,f;};struct UnaryRepeatParams{int a,b,c,d;};struct BrcbRepeatParams{int a,b;};
void Brcb(auto d,auto s,int n,BrcbRepeatParams){m.vec++;for(int i=0;i<n*64;i++)d.p[i]=s.p[i/8];}
void Duplicate(auto d,auto v,int n){m.vec++;std::fill_n(d.p,n,v);}
void Cast(auto d,auto s,RoundMode,int n){m.cast++;m.vec++;for(int i=0;i<n;i++)d.p[i]=float(s.p[i]);}
#define SC(F,E) void F(auto d,auto s,float b,int n){m.vec++;for(int i=0;i<n;i++){auto a=s.p[i];d.p[i]=E;}}
SC(Adds,a+b) SC(Muls,a*b) SC(Maxs,std::max(a,b)) SC(Mins,std::min(a,b)) SC(Axpy,d.p[i]+a*b)
#define BIN(F,E) void F(auto d,auto s,auto t,int n){m.vec++;for(int i=0;i<n;i++){auto a=s.p[i],b=t.p[i];d.p[i]=E;}} \
void F(auto d,auto s,auto t,int n,int r,BinaryRepeatParams q){m.vec++;for(int j=0;j<r;j++)for(int i=0;i<n;i++){auto a=s.p[j*q.e*8+i],b=t.p[j*q.f*8+(q.c?i:i%8)];d.p[j*q.d*8+i]=E;}}
BIN(Add,a+b) BIN(Sub,a-b) BIN(Mul,a*b)
void WholeReduceSum(auto d,auto s,int n,int r,int ds,int,int ss){m.vec++;for(int j=0;j<r;j++){float f=0;for(int i=0;i<n;i++)f+=s.p[j*ss*8+i];d.p[j*ds]=f;}}
template<class T>void BlockReduceSum(auto d,auto s,int r,int n,int,int,int){WholeReduceSum(d,s,8,n*r/8,1,1,1);}
template<class T>void ReduceMax(auto d,auto s,auto,int n,bool){d.p[0]=*std::max_element(s.p,s.p+n);}
template<class T>struct MrgSortSrcList{Tensor<T>src1,src2,src3,src4;};
struct MrgSort4Info{int elementLengths[4],validBit,repeatTimes;bool ifExhaustedSuspension;};
using Pair=std::pair<float,uint32_t>;
void put(Tensor<float>d,std::vector<Pair>&buf){
 std::stable_sort(buf.begin(),buf.end(),[](Pair a,Pair b){return a.first>b.first;});
 for(size_t i=0;i<buf.size();i++){d.p[2*i]=buf[i].first;memcpy(d.p+2*i+1,&buf[i].second,4);}
}
template<class T>void MrgSort(Tensor<T>d,MrgSortSrcList<T>s,MrgSort4Info inf){
 Tensor<T>p[]={s.src1,s.src2,s.src3,s.src4};
 int off=0;
 for(int g=0;g<inf.repeatTimes;g++){
  std::vector<Pair>b;
  for(int a=0;a<4;a++)if(inf.validBit&(1<<a))for(int j=0;j<inf.elementLengths[a];j++){
   float*v=p[a].p+2*(off+j);b.emplace_back(v[0],std::bit_cast<uint32_t>(v[1]));
  }
  put(d[off*2],b);off+=b.size();
 }}
template<class T>void Sort32(Tensor<T>d,Tensor<T>s,Tensor<uint32_t>payload,int r){
 m.sort++;for(int j=0;j<r;j++){std::vector<Pair>b;for(int i=32*j;i<32*j+32;i++)b.emplace_back(s.p[i],payload.p[i]);put(d[j*64],b);}
}
void Add(auto d,auto a,auto b,const uint64_t*mask,int r,BinaryRepeatParams){m.vec++;for(int j=0;j<64*r;j++)if((*mask>>(j%64))&1)d.p[j]=a.p[j]+b.p[j];}
void Extract(auto d,auto w,auto s,int r){m.vec++;for(int j=0;j<32*r;j++){d.p[j]=s.p[2*j];memcpy(w.p+j,s.p+2*j+1,4);}}
void Gather(auto d,auto s,auto off,int,int n){m.vec++;for(int j=0;j<n;j++)d.p[j]=s.p[off.p[j]/4];}
void Adds(auto d,auto s,float x,int n,int r,UnaryRepeatParams){for(int j=0;j<r;j++)Adds(d[j*64],s[j*64],x,n);}
}
#define __ubuf__
#define __global__
#define REGISTER_TILING_DEFAULT(T)
#define GET_TILING_DATA_WITH_STRUCT(T,p,t) T p=*(T*)t
enum {PIPE_MTE2,PIPE_S,PIPE_MTE3,EVENT_ID0};
thread_local int ev=-1;
void set_flag(int x,int y,int){assert(ev==-1);ev=x*10+y;}
void wait_flag(int x,int y,int){assert(ev==x*10+y);ev=-1;m.event++;}
void copy_gm_to_ubuf_align_b8(uint8_t*d,uint8_t*s,int,int r,int n,int,int,int,int){assert(r==1&&n<=2048);m.dma++;memcpy(d,s,n);if(!m.pipe)m.ub=8704;}
void copy_ubuf_to_gm_align_b8(uint8_t*d,uint8_t*s,int,int r,int n,int,int,int,int){assert(r==1&&n<=2048);m.dma++;memcpy(d,s,n);}
template<class A,class B>void CastImpl(A* a,B* b,AscendC::RoundMode,int n){m.vec++;m.cast++;for(int i=0;i<n;i++)a[i]=float(b[i]);}
#include "generated.inc"
