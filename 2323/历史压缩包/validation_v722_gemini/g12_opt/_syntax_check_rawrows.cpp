
#include <cstdint>
#define __aicore__
#define __ubuf__
#define __gm__
using GM_ADDR = uint8_t*;
constexpr uint32_t kPayloadBytes = 4;
constexpr int PIPE_MTE2 = 0, PIPE_V = 1, PIPE_S = 2, PIPE_MTE3 = 3, EVENT_ID0 = 0;
struct CTDFlat {
    uint32_t totalBytes, runBytes, wordBytes, rank;
    uint32_t extent[8], srcStride[8];
};
inline uint32_t GetBlockIdx() { return 0; }
inline uint32_t Align32(uint32_t n) { return (n + 31U) & ~31U; }
inline void RawRead(uint8_t*, GM_ADDR, uint32_t) {}
inline void RawScalarReady() {}
inline void RawRepeat(int32_t*, uint32_t, uint32_t, uint32_t) {}
inline void RawReorderWord(uint8_t*, uint8_t*, int32_t*, uint32_t, uint32_t, uint32_t) {}
inline void RawWrite(GM_ADDR, uint8_t*, uint32_t, uint32_t, uint32_t = 0) {}
inline void set_flag(int, int, int) {}
inline void wait_flag(int, int, int) {}
inline void pipe_barrier(int) {}
template<typename T> inline void AddsImpl(T*, T*, T, int32_t) {}
__aicore__ inline void RawRows(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if(GetBlockIdx())return;
    const uint32_t total=p.totalBytes,run=p.runBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes;
    const uint32_t last=p.rank-1,rows=p.extent[last],row=rows*run,pitch=Align32(row),count=total/row,outBytes=count*pitch;
    auto in=(__ubuf__ uint8_t*)uint64_t(256);
    auto out=(__ubuf__ uint8_t*)uint64_t(256+Align32(total));
    auto index=(__ubuf__ int32_t*)uint64_t(256+Align32(total)+outBytes);
    RawRead(in,x,total);
    const uint32_t lanes=run/word,valid=rows*lanes,padded=pitch/word;
    uint32_t seed=lanes;while(seed%8)seed*=2;
    const uint32_t groups=valid/seed,initial=groups>1?seed:valid;
    for(uint32_t i=0;i<initial;++i)index[i]=static_cast<int32_t>((i/lanes)*p.srcStride[last]+(i%lanes)*word);
    if(groups>1)for(uint32_t i=groups*seed;i<valid;++i)index[i]=static_cast<int32_t>((i/lanes)*p.srcStride[last]+(i%lanes)*word);
    for(uint32_t i=valid;i<padded;++i)index[i]=0;
    RawScalarReady();if(groups>1)RawRepeat(index,seed,groups,(seed/lanes)*p.srcStride[last]);
    uint32_t entries=padded;
    for(uint32_t d=last;d>0;--d){RawRepeat(index,entries,p.extent[d-1],p.srcStride[d-1]);entries*=p.extent[d-1];}
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    RawReorderWord(out,in,index,word,outBytes,total);
    if(row!=pitch){
        const uint32_t low=valid&(0U-valid),group=(valid&7U)?(8U/low):1U,unit=group*valid;
        if(count>=16U&&count>=group&&unit<=640U&&unit<=count*8U){
            set_flag(PIPE_V,PIPE_S,EVENT_ID0);wait_flag(PIPE_V,PIPE_S,EVENT_ID0);
            uint32_t at=0;
            for(uint32_t g=0;g<group;++g){
                const uint32_t base=g*pitch;
                for(uint32_t w=0;w<valid;++w)index[at++]=static_cast<int32_t>(base+w*word);
            }
            RawScalarReady();
            const uint32_t copies=count/group,delta=group*pitch,totalWords=total/word;
            if(copies>1U)RawRepeat(index,unit,copies,delta);
            const uint32_t tail=totalWords-copies*unit;
            if(tail){
                AddsImpl<int32_t>(index+copies*unit,index,static_cast<int32_t>(copies*delta),static_cast<int32_t>(tail));
                pipe_barrier(PIPE_V);
            }
            RawReorderWord(in,out,index,word,total,outBytes);
            RawWrite(y,in,1U,total);
            return;
        }
    }
    RawWrite(y,out,row==pitch?1:count,row==pitch?total:row);
}
