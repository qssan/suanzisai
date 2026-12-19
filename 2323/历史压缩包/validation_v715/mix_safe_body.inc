// Whole-kernel ownership: no TPipe allocations coexist with these fixed UB spans.
__aicore__ inline void RawRead(__ubuf__ uint8_t* dst, GM_ADDR src, uint32_t n)
{
    copy_gm_to_ubuf_align_b8(dst, (__gm__ uint8_t*)src, 0, 1, n, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
__aicore__ inline void RawWrite(GM_ADDR dst, __ubuf__ uint8_t* src,
                                uint32_t blocks, uint32_t bytes, uint32_t gap = 0)
{
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)dst, src, 0, blocks, bytes, 0, 0, gap, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
template<class T>
__aicore__ inline void RawReorder(__ubuf__ uint8_t* out, __ubuf__ uint8_t* in,
                                  __ubuf__ int32_t* index, uint32_t bytes, uint32_t inputBytes)
{
    for (uint32_t at = 0; at < bytes / sizeof(T); at += 8192) {
        const uint32_t n = static_cast<uint32_t>(Minimum(8192, bytes / sizeof(T) - at));
        const uint32_t lanes = 256 / sizeof(T), repeats = n / lanes, tail = n % lanes;
        if (repeats) GatherImpl<T>((__ubuf__ T*)out + at, (__ubuf__ T*)in,
            (__ubuf__ uint32_t*)index + at, inputBytes, 0, uint64_t(lanes), uint8_t(repeats), uint16_t(8));
        if (tail) GatherImpl<T>((__ubuf__ T*)out + at + n - tail, (__ubuf__ T*)in,
            (__ubuf__ uint32_t*)index + at + n - tail, inputBytes, 0, uint64_t(tail), uint8_t(1), uint16_t(8));
    }
    pipe_barrier(PIPE_V);
}
__aicore__ inline void RawReorderWord(__ubuf__ uint8_t* out, __ubuf__ uint8_t* in,
                                     __ubuf__ int32_t* index, uint32_t word, uint32_t bytes, uint32_t inputBytes)
{
    if constexpr (kPayloadBytes >= 4) RawReorder<uint32_t>(out,in,index,bytes,inputBytes);
    else if constexpr (kPayloadBytes != 0) RawReorder<uint16_t>(out,in,index,bytes,inputBytes);
    else if (word == 4) RawReorder<uint32_t>(out,in,index,bytes,inputBytes);
    else RawReorder<uint16_t>(out,in,index,bytes,inputBytes);
}
__aicore__ inline void RawScalarReady()
{
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}
__aicore__ inline void RawSeedGeneral(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
    const uint32_t total=p.totalBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes,lanes=p.runBytes/word;
    const uint32_t capacity=Align32(total);
    auto in=reinterpret_cast<uint8_t*>(Arena(256));
    auto out=reinterpret_cast<uint8_t*>(Arena(256+capacity));
    auto index=reinterpret_cast<int32_t*>(Arena(256+2*capacity));
    RawRead(in,x,total);
    if(p.seedWords==lanes){
        for(uint32_t i=0;i<p.seedWords;++i)index[i]=static_cast<int32_t>(i*word);
    }else{
    for(uint32_t i=0;i<p.seedWords;++i){
        uint32_t linear=i/lanes,offset=i%lanes*word;
        for(uint32_t d=p.rank;d&&linear;--d){offset+=(linear%p.extent[d-1])*p.srcStride[d-1];linear/=p.extent[d-1];}
        index[i]=static_cast<int32_t>(offset);
    }
    }
    RawScalarReady();uint32_t entries=p.seedWords;
    if(p.seedAxis<p.rank){const uint32_t n=p.extent[p.seedAxis]/p.seedGroup;RawRepeat(index,entries,n,p.seedGroup*p.srcStride[p.seedAxis]);entries*=n;}
    for(uint32_t d=p.seedAxis;d>0;--d){RawRepeat(index,entries,p.extent[d-1],p.srcStride[d-1]);entries*=p.extent[d-1];}
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    RawReorderWord(out,in,index,word,total,total);RawWrite(y,out,1,total);
}
__aicore__ inline void RawRows(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if(GetBlockIdx())return;
    const uint32_t total=p.totalBytes,run=p.runBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes;
    const uint32_t last=p.rank-1,rows=p.extent[last],row=rows*run,pitch=Align32(row),count=total/row,outBytes=count*pitch;
    auto in=reinterpret_cast<uint8_t*>(Arena(256));
    auto out=reinterpret_cast<uint8_t*>(Arena(256+Align32(total)));
    auto index=reinterpret_cast<int32_t*>(Arena(256+Align32(total))+outBytes);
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
    RawReorderWord(out,in,index,word,outBytes,total);RawWrite(y,out,row==pitch?1:count,row==pitch?total:row);
}
__aicore__ inline void RawSmall(GM_ADDR x, GM_ADDR y, const CTDSmall& t)
{
    if(GetBlockIdx()||!t.total)return;
    auto a=reinterpret_cast<uint8_t*>(Arena(256));
    const uint32_t cells=uint32_t(t.lines)*t.blocks,pitch=Align32(t.run);
    if(t.groups>t.blocks){
        for(uint32_t i=0;i<t.lines;++i)for(uint32_t j=0;j<t.blocks;++j)
            copy_gm_to_ubuf_align_b8(a+i*t.ubLine+j*(pitch+32U*t.ubStride),(__gm__ uint8_t*)x+i*t.srcLine+j*(t.run+t.srcGap),0,t.groups,t.run,0,0,(cells-1)*t.run,(cells-1)*(pitch/32));
    }else{
        for(uint32_t g=0;g<t.groups;++g)for(uint32_t i=0;i<t.lines;++i)
            copy_gm_to_ubuf_align_b8(a+g*cells*pitch+i*t.ubLine,(__gm__ uint8_t*)x+g*cells*t.run+i*t.srcLine,0,t.blocks,t.run,0,0,t.srcGap,t.ubStride);
    }
    set_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)y,a,0,pitch==t.run?1:cells*t.groups,pitch==t.run?t.total:t.run,0,0,0,0);
    set_flag(PIPE_MTE3,PIPE_S,EVENT_ID0);wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID0);
}
__aicore__ inline void RawSmallGather(GM_ADDR x,GM_ADDR y,const CTDSmall& t,uint32_t rows,uint32_t cols,uint32_t height)
{
    if(GetBlockIdx())return;
    const uint32_t word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):((t.tile&0x80000000U)?2U:4U),outBytes=height*cols*t.groups*t.run;
    auto in=reinterpret_cast<uint8_t*>(Arena(256));
    auto out=reinterpret_cast<uint8_t*>(Arena(256+Align32(t.total)));
    auto index=reinterpret_cast<int32_t*>(Arena(256+Align32(t.total))+Align32(outBytes));
    RawRead(in,x,t.total);
    const uint32_t lanes=t.run/word,entries=height*lanes;
    uint32_t seed=lanes;while(seed%8)seed*=2;
    const uint32_t initial=height==rows?seed:entries;
    for(uint32_t i=0;i<initial;++i)index[i]=static_cast<int32_t>(((i/lanes)<rows?i/lanes:0)*cols*t.run+(i%lanes)*word);
    RawScalarReady();
    if(height==rows)RawRepeat(index,seed,entries/seed,(seed/lanes)*cols*t.run);
    RawRepeat(index,entries,cols,t.run);RawRepeat(index,entries*cols,t.groups,rows*cols*t.run);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    RawReorderWord(out,in,index,word,outBytes,t.total);
    RawWrite(y,out,height==rows?1:t.groups*cols,height==rows?t.total:rows*t.run,height==rows?0:(height*t.run-Align32(rows*t.run))/32);
}
// Only large unaligned batches enter the established 512B-owner kernel.
// No raw UB writes or TPipe construction precede this mutually exclusive branch.
static __aicore__ __attribute__((noinline)) void RunBatchFallback(GM_ADDR x,GM_ADDR y,const CTDSmall& p)
{
    CTDCompact q{};
    q.totalBytes=uint32_t(p.ubStride)*p.total;q.runBytes=p.run;q.axisCount=3;
    q.blockCount=static_cast<uint32_t>(Minimum(p.ubStride,(q.totalBytes+8191U)/8192U));
    if(GetBlockIdx()>=q.blockCount)return;
    q.slots=4;q.tileBytes=static_cast<uint32_t>(Minimum(32768U,p.tile/q.slots/32U*32U));
    q.batchRuns=p.lines;
    q.extent[0]=p.ubStride;q.extent[1]=p.blocks;q.extent[2]=p.lines;
    q.srcStride[0]=p.total;q.srcStride[1]=p.run;q.srcStride[2]=uint32_t(p.blocks)*p.run;
    RunCompactFallback(x,y,q);
}
template<bool Large = false>
__aicore__ inline void RawBatch(GM_ADDR x,GM_ADDR y,const CTDSmall& p)
{
    const uint32_t batches=p.ubStride,id=GetBlockIdx();if(id>=batches)return;
    const bool aligned=(reinterpret_cast<uint64_t>(y)&511U)==0;
    if constexpr(Large){if(!aligned){RunBatchFallback(x,y,p);return;}}
    if(!aligned&&id)return;
    const uint32_t amount=aligned?1U:p.groups,first=aligned?id:0,stop=aligned?id+1:batches;
    const uint32_t word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.ubLine,lanes=p.run/word,capacity=amount*p.total;
    auto in=reinterpret_cast<uint8_t*>(Arena(256));auto out=reinterpret_cast<uint8_t*>(Arena(256+capacity));
    auto index=reinterpret_cast<int32_t*>(Arena(256+2*capacity));
    uint32_t at=0;
    for(uint32_t c=0;c<p.srcLine;++c)for(uint32_t row=0;row<p.lines;++row){
        const uint32_t from=c*p.run+row*uint32_t(p.blocks)*p.run;
        for(uint32_t lane=0;lane<lanes;++lane)index[at++]=static_cast<int32_t>(from+lane*word);
    }
    RawScalarReady();RawRepeat(index,p.srcGap,p.blocks/p.srcLine,p.srcLine*p.run);
    RawRepeat(index,p.total/word,amount,p.total);
    for(uint32_t batch=first;batch<stop;batch+=amount){
        const uint32_t bytes=static_cast<uint32_t>(Minimum(amount,stop-batch))*p.total;
        RawRead(in,x+uint64_t(batch)*p.total,bytes);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        RawReorderWord(out,in,index,word,bytes,bytes);RawWrite(y+uint64_t(batch)*p.total,out,1,bytes);
    }
}
// A pointer-based iota. Seed and copy destinations are 32B aligned.
template<class T>
__aicore__ inline void RawIota(__ubuf__ T* dst,T first,T step,uint32_t n)
{
    for(uint32_t i=0;i<8;++i)dst[i]=first+static_cast<T>(static_cast<int32_t>(i))*step;
    RawScalarReady();
    for(uint32_t at=8;at<n;at*=2){
        AddsImpl<T>(dst+at,dst,static_cast<T>(static_cast<int32_t>(at))*step,static_cast<int32_t>(Minimum(at,n-at)));pipe_barrier(PIPE_V);
    }
}
__aicore__ inline void RawFlat(GM_ADDR x,GM_ADDR y,const CTDFlat& p)
{
    if(GetBlockIdx())return;
    const uint32_t total=p.totalBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes,words=total/word,scratch=1024;
    const uint32_t outAt=256+Align32(total),indexAt=outAt+Align32(p.tileWords*word),posAt=indexAt+Align32(p.tileWords*4);
    auto in=reinterpret_cast<uint8_t*>(Arena(256));auto out=reinterpret_cast<uint8_t*>(Arena(outAt));
    auto index=reinterpret_cast<int32_t*>(Arena(indexAt));
    RawRead(in,x,total);
    // Measured 64-bit payloads benefit from padded LUT; other dtype kernels
    // compile this block out and retain the lean folded generic path.
    if constexpr(kPayloadBytes==8){
    // Exact integer LUT: pad innermost row to 8 words, expand outer axes via RawRepeat,
    // and compact to dense index with one uint32 Gather (reusing out as pack when word==4).
    if(p.tileWords>=words&&p.rank>=2){
        const uint32_t last=p.rank-1,lanes=p.runBytes/word,rows=p.extent[last],rowWords=rows*lanes;
        const uint32_t pitchWords=(rowWords+7U)&~7U,rowCount=words/rowWords;
        const uint32_t g=(rowWords&1U)?1U:((rowWords&2U)?2U:((rowWords&4U)?4U:8U));
        const uint32_t rowsPerLcm=8U/g,lcmUnit=rowsPerLcm*rowWords;
        const uint32_t paddedWords=rowCount*pitchWords;
        const uint32_t tmpBytes=Align32(paddedWords*4U),packBytes=Align32(words*4U);
        const bool packInOut=packBytes<=Align32(total);
        const bool fitsBudget=packInOut?(tmpBytes<=12288U):(tmpBytes+packBytes<=12288U);
        if(rowWords<=32U&&lcmUnit<=64U&&fitsBudget){
            auto tmp=reinterpret_cast<int32_t*>(Arena(posAt));
            auto pack=packInOut?reinterpret_cast<int32_t*>(Arena(outAt)):reinterpret_cast<int32_t*>(Arena(posAt+tmpBytes));
            const uint32_t sLast=p.srcStride[last];
            uint32_t t=0;
            for(uint32_t r=0;r<rows;++r){
                const uint32_t base=r*sLast;
                for(uint32_t l=0;l<lanes;++l)tmp[t++]=static_cast<int32_t>(base+l*word);
            }
            while(t<pitchWords)tmp[t++]=0;
            const uint32_t seedRows=static_cast<uint32_t>(Minimum(rowCount,rowsPerLcm));
            uint32_t pk=0;
            for(uint32_t r=0;r<seedRows;++r){
                const uint32_t base=r*pitchWords*4U;
                for(uint32_t c=0;c<rowWords;++c)pack[pk++]=static_cast<int32_t>(base+c*4U);
            }
            RawScalarReady();
            uint32_t entries=pitchWords;
            for(uint32_t d=last;d>0;--d){
                RawRepeat(tmp,entries,p.extent[d-1],p.srcStride[d-1]);
                entries*=p.extent[d-1];
            }
            if(rowCount>rowsPerLcm){
                const uint32_t fullGroups=rowCount/rowsPerLcm,remRows=rowCount%rowsPerLcm;
                if(fullGroups>1)RawRepeat(pack,lcmUnit,fullGroups,rowsPerLcm*pitchWords*4U);
                if(remRows){
                    AddsImpl<int32_t>(pack+fullGroups*lcmUnit,pack,
                        static_cast<int32_t>(fullGroups*rowsPerLcm*pitchWords*4U),
                        static_cast<int32_t>(remRows*rowWords));
                    pipe_barrier(PIPE_V);
                }
            }
            RawReorder<uint32_t>((__ubuf__ uint8_t*)index,(__ubuf__ uint8_t*)tmp,pack,words*4U,paddedWords*4U);
            wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
            RawReorderWord(out,in,index,word,total,total);
            RawWrite(y,out,1,total);
            return;
        }
    }
    }
    auto pos=reinterpret_cast<float*>(Arena(posAt));
    auto q=reinterpret_cast<float*>(Arena(posAt+Align32(scratch*4)));auto iq=reinterpret_cast<int32_t*>(Arena(posAt+2*Align32(scratch*4)));
    // When inverse[0]==1.0f (divisor==1), floor((i+0.5)*1)==i: fold d=0 directly into initial iota step.
    const bool foldFirst=p.axisCount>0&&p.inverse[0]==1.0f;
    const int32_t step=foldFirst?(static_cast<int32_t>(word)+p.coefficient[0]):static_cast<int32_t>(word);
    const uint32_t startAxis=foldFirst?1U:0U;
    for(uint32_t first=0;first<words;first+=p.tileWords){
        const uint32_t active=static_cast<uint32_t>(Minimum(p.tileWords,words-first));
        for(uint32_t start=0;start<active;start+=scratch){
            if(start){set_flag(PIPE_V,PIPE_S,EVENT_ID0);wait_flag(PIPE_V,PIPE_S,EVENT_ID0);}
            const uint32_t n=static_cast<uint32_t>(Minimum(scratch,active-start));
            for(uint32_t i=0;i<8;++i){index[start+i]=static_cast<int32_t>(uint32_t(first+start+i)*static_cast<uint32_t>(step));pos[i]=static_cast<float>(static_cast<int32_t>(first+start+i))+0.5f;}
            RawScalarReady();
            for(uint32_t at=8;at<n;at*=2){
                const int32_t more=static_cast<int32_t>(Minimum(at,n-at));
                AddsImpl<int32_t>(index+start+at,index+start,static_cast<int32_t>(at)*step,more);
                AddsImpl<float>(pos+at,pos,static_cast<float>(static_cast<int32_t>(at)),more);pipe_barrier(PIPE_V);
            }
            for(uint32_t d=startAxis;d<p.axisCount;++d){
                MulsImpl<float>(q,pos,p.inverse[d],static_cast<int32_t>(n));pipe_barrier(PIPE_V);
                CastImpl<int32_t,float>(iq,q,RoundMode::CAST_FLOOR,n);pipe_barrier(PIPE_V);
                MulsImpl<int32_t>(iq,iq,p.coefficient[d],static_cast<int32_t>(n));pipe_barrier(PIPE_V);
                AddImpl<int32_t>(index+start,index+start,iq,static_cast<int32_t>(n));pipe_barrier(PIPE_V);
            }
        }
        if(!first)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        RawReorderWord(out,in,index,word,active*word,total);RawWrite(y+first*word,out,1,active*word);
        // RawWrite waits MTE3->S, after its V->MTE3 dependency: no live LUT reads remain.
    }
}
