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
void copy_gm_to_ubuf_align_b8(uint8_t*d,uint8_t*s,int,int r,int n,int,int,int,int){assert(r==1&&n<=2048);m.dma++;memcpy(d,s,n);m.ub=6464;}
void copy_ubuf_to_gm_align_b8(uint8_t*d,uint8_t*s,int,int r,int n,int,int,int,int){assert(r==1&&n<=2048);m.dma++;memcpy(d,s,n);}
#include "generated.inc"
