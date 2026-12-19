#define main regression_main
#include "regression.cpp"
#undef main
#include <functional>
#include <fstream>
#include <array>

// Ordered vector queue: V barriers order vector operations but do not wait S.
// V->S waits flush queued vector reads before a scalar seed overwrite.
// This models instruction semantics/hazards, not hardware latency.
namespace RawModel {
using namespace NsConfusionTransposeD;
constexpr int PIPE_V=0,PIPE_S=1,PIPE_MTE2=2,PIPE_MTE3=3,EVENT_ID0=0;
alignas(32) static uint8_t arena[196608];
static size_t ubLimit=sizeof(arena),peak=0,gathers=0;
static uint8_t *input,*output;static size_t gmBytes;
static std::vector<std::function<void()>> queue;
static bool flags[4][4][8]{};
static uint8_t* Arena(size_t n){assert(n<ubLimit);return arena+n;}
static void Check(const void* p,size_t n){auto a=reinterpret_cast<uintptr_t>(p),b=reinterpret_cast<uintptr_t>(arena);assert(a>=b&&a+n<=b+ubLimit);peak=std::max(peak,size_t(a+n-b));}
static void CheckGm(const void* p,size_t n,const uint8_t* base){auto a=reinterpret_cast<uintptr_t>(p),b=reinterpret_cast<uintptr_t>(base);assert(a>=b&&a+n<=b+gmBytes);}
static void Flush(){for(auto& f:queue)f();queue.clear();}
static void pipe_barrier(int){} // not a scalar wait
static void set_flag(int a,int b,int e){assert(e>=0&&e<8&&!flags[a][b][e]);flags[a][b][e]=true;}
static void wait_flag(int a,int b,int e){assert(e>=0&&e<8&&flags[a][b][e]);flags[a][b][e]=false;if(a==PIPE_V&&(b==PIPE_S||b==PIPE_MTE3))Flush();}
static void copy_gm_to_ubuf_align_b8(uint8_t* d,uint8_t* s,int,uint32_t blocks,uint32_t bytes,int,int,uint32_t sg,uint32_t dg){
 for(uint32_t i=0;i<blocks;++i){auto x=s+size_t(i)*(bytes+sg);auto y=d+size_t(i)*(Align32(bytes)+32*dg);CheckGm(x,bytes,input);Check(y,bytes);std::memcpy(y,x,bytes);}}
static void copy_ubuf_to_gm_align_b8(uint8_t* d,uint8_t* s,int,uint32_t blocks,uint32_t bytes,int,int,uint32_t sg,uint32_t dg){
 for(uint32_t i=0;i<blocks;++i){auto x=s+size_t(i)*(Align32(bytes)+32*sg);auto y=d+size_t(i)*(bytes+dg);Check(x,bytes);CheckGm(y,bytes,output);
  const uintptr_t base=reinterpret_cast<uintptr_t>(output)&~uintptr_t(511),begin=reinterpret_cast<uintptr_t>(y);
  for(size_t k=(begin-base)/512;k<=(begin+bytes-1-base)/512;++k){auto& owner=AscendC::g_outputOwners[k];assert(owner<0||owner==int32_t(AscendC::g_blockIdx));owner=AscendC::g_blockIdx;}
  std::memcpy(y,x,bytes);}}
template<class T>static void AddsImpl(T* d,T* s,T delta,int32_t n){Check(d,n*sizeof(T));Check(s,n*sizeof(T));queue.push_back([=]{for(int i=0;i<n;++i)d[i]=s[i]+delta;});}
template<class T>static void MulsImpl(T* d,T* s,T scalar,int32_t n){Check(d,n*sizeof(T));Check(s,n*sizeof(T));queue.push_back([=]{for(int i=0;i<n;++i)d[i]=s[i]*scalar;});}
template<class T>static void AddImpl(T* d,T* a,T* b,int32_t n){Check(d,n*sizeof(T));Check(a,n*sizeof(T));Check(b,n*sizeof(T));queue.push_back([=]{for(int i=0;i<n;++i)d[i]=a[i]+b[i];});}
template<class T,class U>static void CastImpl(T* d,U* s,AscendC::RoundMode,uint32_t n){Check(d,n*sizeof(T));Check(s,n*sizeof(U));queue.push_back([=]{for(uint32_t i=0;i<n;++i)d[i]=static_cast<T>(std::floor(s[i]));});}
template<class T>static void GatherImpl(T* d,T* s,uint32_t* ix,uint32_t srcBytes,uint32_t base,uint64_t mask,uint8_t repeats,uint16_t stride){
 const uint32_t lanes=256/sizeof(T);assert(uint32_t(repeats)*lanes<=8192);++gathers;
 queue.push_back([=]{for(uint32_t r=0;r<repeats;++r)for(uint32_t j=0;j<mask;++j){auto off=ix[r*lanes+j]+base;assert(off+sizeof(T)<=srcBytes);auto dst=reinterpret_cast<uint8_t*>(d)+r*stride*32+j*sizeof(T);Check(dst,sizeof(T));Check(reinterpret_cast<uint8_t*>(s)+off,sizeof(T));std::memcpy(dst,reinterpret_cast<uint8_t*>(s)+off,sizeof(T));}});
}
static void RawRepeat(int32_t* index,uint32_t unit,uint32_t count,uint32_t delta){
 for(uint32_t n=1;n<count;n*=2){const uint32_t more=std::min(n,count-n);assert((n*unit)%8==0);AddsImpl<int32_t>(index+n*unit,index,static_cast<int32_t>(n*delta),more*unit);pipe_barrier(PIPE_V);}}
#define __ubuf__
#include "stripe_safe_body.inc"
#undef __ubuf__
}

static size_t cases=0;static uint64_t selected[16]{};
static void Case(std::vector<int64_t> dims,std::vector<int64_t> perm,ge::DataType dt,size_t bias,uint64_t ub){
 gert::TilingContext c;c.raw.buf.assign(4096,0);c.platform.cores=48;c.platform.ubBytes=ub;
 c.attrs.hasListInts[0]=c.attrs.hasListInts[1]=true;c.attrs.listInts[0].data=perm;
 std::vector<int64_t> shape;for(auto p:perm)shape.push_back(dims[p]);c.attrs.listInts[1].data=shape;c.attrs.hasBools={false,false,true};c.attrs.bools={false,false,true};
 c.inShapes.push_back(MakeS(dims));c.outShapes.push_back(MakeS(shape));c.inDescs.push_back({dt,ge::FORMAT_ND});c.outDescs.push_back({dt,ge::FORMAT_ND});
 assert(optiling::ConfusionTransposeDTilingFunc(&c)==ge::GRAPH_SUCCESS);
 if(c.tilingKey!=3&&c.tilingKey!=4&&c.tilingKey!=5&&c.tilingKey!=8&&c.tilingKey!=9&&c.tilingKey!=11&&c.tilingKey!=12
#ifdef CTD_PADDED
 &&c.tilingKey!=13
#endif

#ifdef RAW_GENERIC_MODEL
 &&c.tilingKey!=1
#endif
 )return;
 size_t eb=ElemBytes(dt),n=eb;for(auto d:dims)n*=d;
 std::vector<uint8_t> x(n+2048,0x67),y(n+2048,0xa5),ref(n);
 auto xp=reinterpret_cast<uint8_t*>((uintptr_t(x.data())+511)&~uintptr_t(511))+bias;
 auto yp=reinterpret_cast<uint8_t*>((uintptr_t(y.data())+511)&~uintptr_t(511))+bias;
 for(size_t i=0;i<n;++i)xp[i]=static_cast<uint8_t>((i*119+i/43+cases*17)&255);
 std::vector<size_t> stride(dims.size(),eb);for(int i=int(dims.size())-2;i>=0;--i)stride[i]=stride[i+1]*dims[i+1];
 for(size_t i=0;i<n/eb;++i){size_t rem=i,src=0;for(int a=int(shape.size())-1;a>=0;--a){src+=(rem%shape[a])*stride[perm[a]];rem/=shape[a];}std::memcpy(ref.data()+i*eb,xp+src,eb);}
 auto original=x;RawModel::input=xp;RawModel::output=yp;RawModel::gmBytes=n;RawModel::ubLimit=ub;
 AscendC::g_checkedOutput=yp;AscendC::g_checkedOutputBytes=n;AscendC::g_outputOwners.assign((n+(uintptr_t(yp)&511)+511)/512,-1);
 for(uint32_t id=0;id<c.blockDim;++id){AscendC::g_blockIdx=id;AscendC::g_curUbBytes=0;AscendC::g_pipeConstructions=0;std::memset(RawModel::arena,0x5a,sizeof(RawModel::arena));assert(RawModel::queue.empty());
  CTDSmall t{};CTDFlat p{};std::memcpy(&t,c.raw.buf.data(),sizeof(t));std::memcpy(&p,c.raw.buf.data(),sizeof(p));
  switch(c.tilingKey){
#ifdef RAW_GENERIC_MODEL
  case 1:{ConfusionTransposeDTilingData g{};std::memcpy(&g,c.raw.buf.data(),sizeof(g));RawModel::RawGenericCopy(xp,yp,g);break;}
#endif
  case 3:RawModel::RawSmall(xp,yp,t);break;case 4:{uint32_t rows=t.srcGap?t.blocks:t.lines,cols=t.srcGap?t.lines:t.blocks;RawModel::RawSmallGather(xp,yp,t,rows,cols,((t.tile&0x80000000U)?(rows%8?(rows+15U)/16U*16U:rows):NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows)));break;}
#ifdef CTD_PADDED
  case 13:RawModel::RawPadded(xp,yp,p);break;
#endif
  case 5:RawModel::RawFlat(xp,yp,p);break;case 8:RawModel::RawRows(xp,yp,p);break;case 9:RawModel::RawSeedGeneral(xp,yp,p);break;case 11:RawModel::RawBatch(xp,yp,t);break;
#ifdef CTD_BATCH_LARGE
  case 12:RawModel::RawBatch<true>(xp,yp,t);break;
#else
  case 12:RawModel::RawSeedGeneral(xp,yp,p);break;
#endif
  }
  RawModel::Flush();assert(AscendC::g_pipeConstructions<=1);
  for(auto& a:RawModel::flags)for(auto& b:a)for(bool flag:b)assert(!flag);
 }
 assert(x==original);assert(std::memcmp(yp,ref.data(),n)==0);
 for(size_t i=0;i<y.size();++i)if(y.data()+i<yp||y.data()+i>=yp+n)assert(y[i]==0xa5);
 ++cases;++selected[c.tilingKey];AscendC::g_checkedOutput=nullptr;
}
int main(){
 // The former >1024-word Flat failure is first so the negative control is explicit.
 Case({2,3,4,5,7},{4,2,0,3,1},ge::DT_INT64,0,196608);
#ifdef RAW_GENERIC_MODEL
 for(auto dt:{ge::DT_FLOAT,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_INT8,ge::DT_UINT8,ge::DT_INT16,ge::DT_UINT16,ge::DT_INT32,ge::DT_UINT32,ge::DT_INT64,ge::DT_UINT64})
  for(size_t bias:{size_t(0),size_t(32),size_t(511)})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}){
   Case({2,4,8,32,64},{1,3,0,4,2},dt,bias,ub);
   Case({2,3,4,32,64},{1,0,2,4,3},dt,bias,ub);
   Case(std::vector<int64_t>(17,2),{16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0},dt,bias,ub);
  }
#endif
 for(auto dt:{ge::DT_FLOAT,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_INT8,ge::DT_UINT8,ge::DT_INT16,ge::DT_UINT16,ge::DT_INT32,ge::DT_UINT32,ge::DT_INT64,ge::DT_UINT64})
  for(size_t bias:{size_t(0),size_t(32),size_t(511)})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}){
   for(auto d:std::vector<std::vector<int64_t>>{{13,65},{20,64},{32,32},{5,820},{8,7},{3,257},{129,17}})Case(d,{1,0},dt,bias,ub);
   Case({2,3,4,5,7},{4,2,0,3,1},dt,bias,ub);Case({7,20,64},{0,2,1},dt,bias,ub);
   for(int64_t b:{2,7,16,48,49})for(int64_t h:{7,16,20,31}){
       Case({b,h,64},{0,2,1},dt,bias,ub);
       Case({b,h,64,2},{0,2,1,3},dt,bias,ub);
       Case({b,h,64,4},{0,2,1,3},dt,bias,ub);
   }
   for(int64_t run:{2,3,4,8,12,16,24,32,48,64})Case({2,7,11,run},{0,2,1,3},dt,bias,ub);
  }
 std::cout<<"RAW_MODEL_CASES="<<cases<<" PEAK_UB="<<RawModel::peak<<" GATHERS="<<RawModel::gathers<<"\n";
 for(int i=0;i<16;++i)if(selected[i])std::cout<<i<<":"<<selected[i]<<" ";std::cout<<"\n";
}
