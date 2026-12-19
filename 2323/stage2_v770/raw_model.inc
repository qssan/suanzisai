namespace raw_model {
using GM_ADDR=uint8_t*;
using half=uint16_t; // exact integer surrogate for uint8 -> half -> uint8 roundtrip
enum class RoundMode{CAST_NONE};
enum {PIPE_S,PIPE_MTE2,PIPE_MTE3,PIPE_V,EVENT_ID0};
static int flags[4][4],runs,seedRuns;
alignas(512) static uint8_t ub[196608];
static uint8_t* x0;
static uint8_t* y0;
static size_t bytes;
static std::vector<uint8_t> written;
uint32_t Align32(uint32_t n){return (n+31U)&~31U;}
uint32_t Minimum(uint32_t a,uint32_t b){return a<b?a:b;}
int GetBlockIdx(){return 0;}
void pipe_barrier(int){}
void set_flag(int a,int b,int){assert(flags[a][b]++==0);}
void wait_flag(int a,int b,int){assert(flags[a][b]--==1);}
template<class T>void AddsImpl(T* dst,T* src,T delta,int n){
    assert((uint8_t*)(dst+n)<=ub+sizeof ub);
    for(int i=0;i<n;i++)dst[i]=src[i]+delta;
}
template<class A,class B>void CastImpl(A* dst,B* src,RoundMode,unsigned n){
    for(unsigned i=0;i<n;i++)dst[i]=A(src[i]);
}
template<class T>void GatherImpl(T* dst,T* src,uint32_t* idx,unsigned n,int,unsigned lanes,unsigned rep,unsigned stride){
    assert(stride==8&&rep&&rep<=255);
    for(unsigned i=0;i<lanes*rep;i++){
        assert(idx[i]+sizeof(T)<=n&&idx[i]%sizeof(T)==0);
        dst[i]=src[idx[i]/sizeof(T)];
    }
}
void copy_gm_to_ubuf_align_b8(uint8_t* d,uint8_t* s,int,unsigned n,unsigned len,int,int,unsigned gs,unsigned us){
    assert(n&&n<=4095&&len);
    for(unsigned i=0;i<n;i++){
        assert(s>=x0&&s+len<=x0+bytes&&d>=ub&&d+len<=ub+sizeof ub&&(d-ub)%32==0);
        memcpy(d,s,len);
        if(i+1<n){d+=Align32(len)+32*us;s+=len+gs;}
    }
}
void copy_ubuf_to_gm_align_b8(uint8_t* d,uint8_t* s,int,unsigned n,unsigned len,int,int,unsigned us,unsigned gs){
    assert(n&&n<=4095&&len);
    for(unsigned i=0;i<n;i++){
        assert(d>=y0&&d+len<=y0+bytes&&s>=ub&&s+len<=ub+sizeof ub&&(s-ub)%32==0);
        for(unsigned j=0;j<len;j++)assert(!written[d-y0+j]++);
        memcpy(d,s,len);
        if(i+1<n){s+=Align32(len)+32*us;d+=len+gs;}
    }
}
// EXTRACT
void verify(unsigned key,const void* tiling,uint8_t* x,const std::vector<uint8_t>& ref){
    if(key!=3&&key!=10)return;
    std::vector<uint8_t> out(ref.size());written.assign(ref.size(),0);
    x0=x;y0=out.data();bytes=out.size();
    if(key==3){
        CTDSmall t;memcpy(&t,tiling,sizeof t);
        RawSmall(x0,y0,t);runs++;
    }else{
        CTDFlat p;memcpy(&p,tiling,sizeof p);
        if(p.kind!=2||p.rank!=2||p.runBytes!=1||p.seedWords!=8||p.seedAxis!=1||p.seedGroup!=8||
           p.totalBytes%128||p.extent[1]%8||p.extent[0]<2||p.totalBytes>16384||
           p.srcStride[0]!=1||p.srcStride[1]!=p.extent[0])return;
        assert(256+10*bytes<=164096);
        RawByteGather(x0,y0,p);seedRuns++;
    }
    assert(out==ref);
    for(auto i:written)assert(i==1);
    for(auto& a:flags)for(int v:a)assert(v==0);
}
}
