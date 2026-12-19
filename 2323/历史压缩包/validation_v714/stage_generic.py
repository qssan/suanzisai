from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;src=R/'work/dynamic/code';dst=R/'work/generic/code';m=json.loads((R/'dynamic-source-manifest.json').read_text())
for n in m:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((src/n).read_bytes())
p=dst/'op_kernel/confusion_transpose_d.cpp';s=p.read_text(encoding='utf-8')
a=s.index('__aicore__ inline void DispatchStrided(');b=s.index('__aicore__ inline void FlatRowOffsets(',a)
dispatch='''static __aicore__ __attribute__((noinline)) void RunStridedGrid(GM_ADDR x,GM_ADDR y,const ConfusionTransposeDTilingData& p,const Grid& g){GridTranspose(x,y,p,g);}
static __aicore__ __attribute__((noinline)) void RunStridedFallback(GM_ADDR x,GM_ADDR y,const ConfusionTransposeDTilingData& p){ConfusionTransposeD<CTD_STRIDED,ConfusionTransposeDTilingData> op;op.Init(x,y,&p);op.Process();}
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
__aicore__ inline void RawGenericCopy(GM_ADDR x,GM_ADDR y,const ConfusionTransposeDTilingData& p);
#endif
__aicore__ inline void DispatchStrided(GM_ADDR x,GM_ADDR y,const ConfusionTransposeDTilingData& p)
{
    Grid g{};if(SelectGrid(p,y,g)){RunStridedGrid(x,y,p,g);return;}
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    RunStridedFallback(x,y,p);
#else
    // Preserve proven vectorized rectangles, including all unaligned tails.
    if(p.axisCount>=2&&p.extent[p.axisCount-1]>=16&&p.srcStride[p.axisCount-2]==p.runBytes&&
       (p.runBytes==1||p.runBytes==2||p.runBytes==4||p.runBytes==8))RunStridedFallback(x,y,p);
    else RawGenericCopy(x,y,p);
#endif
}

'''
s=s[:a]+dispatch+s[b:]
at=s.index('// Whole-kernel ownership:')
generic='''// A direct DMA cursor for non-Rect generic permutations. Coordinate carries
// replace repeated Locate/modulo; the existing Host budget bounds all live buffers.
__aicore__ inline void RawGenericCopy(GM_ADDR x,GM_ADDR y,const ConfusionTransposeDTilingData& p)
{
    const uint32_t id=GetBlockIdx();if(!p.totalBytes||id>=p.blockCount)return;
    const uint64_t run=p.runBytes,pitch=(run+31U)/32U*32U;
    const uint32_t rank=p.axisCount,last=rank?rank-1:0;
    uint32_t slots=p.tileBytes==32?1U:(pitch<=32768U/Minimum(rank?p.extent[last]:1U,4095U)?4U:2U);
    if(uint64_t(slots)*p.tileBytes<4096){RunStridedFallback(x,y,p);return;}
    const uint32_t budget=static_cast<uint32_t>(Minimum(uint64_t(slots)*p.tileBytes,184U*1024U));
    uint32_t cap=static_cast<uint32_t>(Minimum(p.tileBytes,(budget-256U)/slots/32U*32U));
    uint64_t begin=0,end=p.totalBytes;
    if(p.blockCount>1){
        const uint64_t bias=reinterpret_cast<uint64_t>(y)&511U,groups=(end+bias+511U)/512U;
        const uint64_t base=groups/p.blockCount,extra=groups%p.blockCount,first=id*base+Minimum(id,extra);
        begin=id?first*512U-bias:0;
        if(id+1<p.blockCount)end=(first+base+(id<extra))*512U-bias;
    }
    if(begin>=end)return;
    uint64_t coord[CTD_MAX_RANK]{},linear=begin/run,from=0,inside=begin%run;
    for(uint32_t d=rank;d>0;--d){coord[d-1]=linear%p.extent[d-1];linear/=p.extent[d-1];from+=coord[d-1]*p.srcStride[d-1];}
    const uint64_t stride=rank?p.srcStride[last]:run;
    const uint32_t maxRuns=(pitch<=cap&&stride>=run&&stride-run<=UINT32_MAX)?
        static_cast<uint32_t>(Minimum(Minimum(cap/pitch,4095),p.batchRuns?p.batchRuns:1)):0;
    if(maxRuns)cap=static_cast<uint32_t>(Minimum(cap,uint64_t(maxRuns)*pitch));
    uint32_t slot=0,live=0;
    for(uint64_t pos=begin;pos<end;){
        const auto event=static_cast<decltype(EVENT_ID0)>(slot);
        if(live==slots)wait_flag(PIPE_MTE3,PIPE_MTE2,event);else ++live;
        auto buffer=(__ubuf__ uint8_t*)uint64_t(256+slot*cap);
        uint32_t blocks=1,bytes=0,gap=0;uint64_t advance=0;
        if(inside||end-pos<run||!maxRuns){bytes=static_cast<uint32_t>(Minimum(Minimum(run-inside,end-pos),cap));}
        else{
            blocks=static_cast<uint32_t>(Minimum(Minimum(maxRuns,(end-pos)/run),rank?p.extent[last]-coord[last]:1));
            bytes=static_cast<uint32_t>(run);gap=blocks>1?static_cast<uint32_t>(stride-run):0;advance=blocks;
        }
        copy_gm_to_ubuf_align_b8(buffer,(__gm__ uint8_t*)x+from+inside,0,blocks,bytes,0,0,gap,0);
        set_flag(PIPE_MTE2,PIPE_MTE3,event);wait_flag(PIPE_MTE2,PIPE_MTE3,event);
        copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)y+pos,buffer,0,blocks,bytes,0,0,0,0);
        set_flag(PIPE_MTE3,PIPE_MTE2,event);
        pos+=uint64_t(blocks)*bytes;
        if(!advance){inside+=bytes;if(inside==run){inside=0;advance=1;}}
        if(advance&&rank){
            for(uint32_t d=last;;--d){
                if(advance<p.extent[d]-coord[d]){coord[d]+=advance;from+=advance*p.srcStride[d];break;}
                from-=coord[d]*p.srcStride[d];coord[d]=0;if(!d)break;advance=1;
            }
        }
        if(++slot==slots)slot=0;
    }
    // Balance every reuse flag, including the last writes that have no successor.
    for(uint32_t j=0;j<live;++j)wait_flag(PIPE_MTE3,PIPE_MTE2,static_cast<decltype(EVENT_ID0)>(j));
    set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
}

'''
s=s[:at]+generic+s[at:];p.write_text(s,encoding='utf-8',newline='\n')
m={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m}
(R/'generic-source-manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print('GENERIC_STAGED',len(m))
