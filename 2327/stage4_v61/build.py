from pathlib import Path
import sys,re,zipfile,hashlib,io,difflib,subprocess
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
S=D.parent/'stage3_v60'
sys.path.insert(0,str(D.parent/'stage2_v59'))
import build_s2d as ref
H,T,K=ref.H,ref.T,ref.K
source=S/'2327_S3B_BITMAP_STRIPE_CLEAN38.zip'
base=ref.read(source)
def sub(x,u,v):
    assert x.count(u)==1,(u,x.count(u))
    return x.replace(u,v)
def make(bold):
    b=base.copy()
    h,t,k=[b[n].decode() for n in (H,T,K)]
    # A raw dispatch carries element bytes in the otherwise unused tile word.
    t=sub(t,'if (dtype == ge::DT_FLOAT && uc <= 16ULL) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_3));','''if (uc <= 16ULL || (uc <= 64ULL && uk <= 4ULL && un * uc <= 256ULL)) {
            p->tile = elemSize;
            ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_3));
        }''')
    k=sub(k,'NsMultilabelMarginLoss::StageTiny<float>','NsMultilabelMarginLoss::StageTiny')
    lo=h.index('        int32_t cReg[16];',h.index('void StageTiny('))
    hi=h.index('        if (!TinyFinite(rowSum))',lo)
    h=h[:lo]+(D/'raw.inc').read_text()+'\n'+h[hi:]
    # Keep just one arithmetic body in key 3. Separate 16-bit input and expanded UB.
    lo=h.index('template<class T>\n__aicore__ inline void TinyStore(')
    hi=h.index('template<class T>\nclass StripeTiny',lo)
    raw=h[lo:hi].replace('template<class T>\n','').replace('__aicore__ __attribute__((noinline))', 'static __aicore__ __attribute__((noinline))')
    raw=raw.replace('sizeof(T) == 4','wide').replace('if constexpr (wide)','if (wide)')
    raw=raw.replace('bool bf) {','bool bf, bool wide) {').replace('idx, uint32_t bits) {','idx, uint32_t bits, bool wide) {')
    raw=raw.replace('const __ubuf__ T* vals','const __ubuf__ float* vals').replace('InputValue<T>::Read','InputValue<float>::Read')
    raw=raw.replace('auto vals = (__ubuf__ T*)x;', '''const bool wide=p.tile==4ULL;
    auto expanded=(__ubuf__ float*)uint64_t(6656U);
    auto vals=wide ? (__ubuf__ float*)x : expanded;''')
    raw=raw.replace('static_cast<uint32_t>(sizeof(T))','static_cast<uint32_t>(p.tile)')
    raw=raw.replace('    float totalSum = 0.0f;', '''    if (!wide) {
        auto pairs=(__ubuf__ uint32_t*)x;
        uint32_t j=0;
        for (;j+1U<totalElems;j+=2U) {
            const uint32_t pair=pairs[j>>1];
            const uint16_t l=static_cast<uint16_t>(pair), hi=static_cast<uint16_t>(pair>>16);
            vals[j]=bf ? TinyBf16ToFloat(l) : TinyHalfToFloat(l);
            vals[j+1U]=bf ? TinyBf16ToFloat(hi) : TinyHalfToFloat(hi);
        }
        if (j<totalElems) {
            const uint16_t l=((__ubuf__ uint16_t*)x)[j];
            vals[j]=bf ? TinyBf16ToFloat(l) : TinyHalfToFloat(l);
        }
    }
    float totalSum = 0.0f;''')
    raw=raw.replace('<T>(', '(').replace(', bf));',', bf, wide), wide);').replace(', val, bf);',', val, bf, wide);')
    assert 'sizeof(T)' not in raw and 'T*' not in raw
    h=h[:lo]+raw+h[hi:]
    # Hide row-local padding writes behind two V operations per aligned tail.
    h=sub(h,'        Adds(shifted, x32, 1.0f, totalStride);','''        Adds(shifted, x32, 1.0f, totalStride);
        const bool vectorTail = classes < cStride && !(classes & 7U);
        if (vectorTail) {
            PipeBarrier<PIPE_V>();
            for (uint32_t r=0;r<rows;++r) {
                const uint32_t pad=r*cStride+classes;
                Duplicate(mask[pad],0.0f,cStride-classes);
                Duplicate(shifted[pad],0.0f,cStride-classes);
            }
        }''')
    h=sub(h,'if (classes < cStride) {\n                for (uint32_t ci = classes;', 'if (!vectorTail && classes < cStride) {\n                for (uint32_t ci = classes;')
    # Two distinct sparse targets are common. Capture their ids and unit-weight flag
    # while scanning; no readback of compacted ids/counts on this hot stripe.
    h=sub(h,'        uint32_t rowNumT[16];','        uint32_t head[16];\n        uint32_t rowNumT[16];')
    h=sub(h,'            uint32_t base=row*classes, xbase=row*cStride, numT=0;',
          '            uint32_t base=row*classes, xbase=row*cStride, numT=0, pair=0;')
    h=sub(h,'                    ids.SetValue(row*labelCount+numT++,id);','''                    if (numT<2U) pair |= u<<(numT*8U);
                    if (numT!=j) ids.SetValue(row*labelCount+numT,id);
                    ++numT;''')
    h=sub(h,'                cnt.SetValue(base+u,w+1);','''                if (w) pair|=0x10000U;
                cnt.SetValue(base+u,w+1);''')
    h=sub(h,'            rowNumT[row] = static_cast<uint8_t>(numT);\n            if (numT > 0) {\n                anyActive = true;\n                if (numT > maxNumT) maxNumT = numT;','''            head[row]=pair;
            rowNumT[row] = static_cast<uint8_t>(numT);
            if (numT > 0) {
                anyActive = true;
                if (numT > maxNumT) maxNumT = numT;''')
    h=sub(h,'weights[r] = cnt.GetValue(r * classes + u);','weights[r] = (head[r]&0x10000U) ? cnt.GetValue(r * classes + u) : 1;')
    # RowFast is active at N==workers. Don't force a dense batch on single-row workers.
    anchor='        uint32_t end = static_cast<uint32_t>(p->labels);\n        for (uint32_t pos = 0; pos < end;) {'
    i=h.index(anchor,h.index('const uint32_t effCap =',h.index('bool RowFast(')))+anchor.index('        for')
    h=h[:i]+'''        if (size>=64U && size<=512U && firstLabels==end && end>64U &&
            subWorkers==1U && lbuf.GetValue(64U)>=0) {
            uint32_t bits[16];
            for (uint32_t i=0;i<((size+31U)>>5);++i) bits[i]=0U;
            auto pairs=lbuf.template ReinterpretCast<uint64_t>();
            uint64_t packed=0ULL;
            for (uint32_t i=0;i<end;++i) {
                int32_t id;
                if (i&1U) id=static_cast<int32_t>(packed>>32);
                else if (i+1U<end) {
                    packed=pairs.GetValue(i>>1);
                    id=static_cast<int32_t>(packed);
                } else id=lbuf.GetValue(i);
                if (id<0) { end=i; break; }
                const uint32_t u=static_cast<uint32_t>(id);
                if (u>=size) continue;
                const uint32_t bit=1U<<(u&31U);
                if (bits[u>>5]&bit) cnt.SetValue(u,cnt.GetValue(u)+1);
                else {
                    bits[u>>5]|=bit;
                    cnt.SetValue(u,1);
                    ++totalUnique;
                    if (numUnique<64U) uniqStack[numUnique++]=static_cast<uint16_t>(u);
                    else listComplete=false;
                }
            }
        } else '''+h[i:].lstrip()
    for fn in ['SortPairs32','EvalBatchRowExact','RunParHistIntraRow','ProcessBatchChunk','RowFast']:
        h,n=re.subn(r'__aicore__ inline ((?:bool|void) '+fn+r'\()',r'__aicore__ __attribute__((noinline)) \1',h)
        assert n==1,fn
    if bold:
        h,t=aggressive(h,t)
    h=sub(h,'const uint32_t u = static_cast<uint32_t>(ids.GetValue(r * labelCount + t));',
          'const uint32_t u = t<2U ? ((head[r]>>(t*8U))&255U) : static_cast<uint32_t>(ids.GetValue(r * labelCount + t));')
    for n,x in zip((H,T,K),(h,t,k)):b[n]=x.encode()
    return b

def aggressive(h,t):
    # Mask empty lanes before the grouped clamp. No short-row ids are fetched.
    h=sub(h,'            for (uint32_t r = 0; grouped && r < rows; ++r) grouped = rowNumT[r] == maxNumT;', '            // A missing target contributes zero, including fully masked rows.')
    h=sub(h,'                        const uint32_t u = static_cast<uint32_t>(ids.GetValue(r * labelCount + t));','''                        if (t>=rowNumT[r]) {
                            Duplicate(work[r*cStride],0.0f,cStride);
                            weights[r]=1;
                            continue;
                        }
                        const uint32_t u = static_cast<uint32_t>(ids.GetValue(r * labelCount + t));''')
    h=h.replace('Equal-length wide rows:', 'Ragged rows:')
    # Collect a conservative tile occupancy mask during the first complete label scan.
    h=sub(h,'        bool labelsResident = false;', '''        bool labelsResident = false;
        uint32_t occupied=0U;
        bool occupancyKnown=false;''')
    i=h.index('bool occupancyKnown=')
    a,h=h[:i],h[i:]
    h=sub(h,'                    for (uint32_t pos = 0; pos < end;) {','''                    const bool absent=occupancyKnown && !(occupied & (1U<<(start/tile)));
                    for (uint32_t pos = 0; !absent && pos < end;) {''')
    h=sub(h,'                            if (idx >= start && idx < start + size) {','''                            if (!occupancyKnown && tile==4096U && idx<p->classes && idx<32768U)
                                occupied |= 1U<<(idx>>12);
                            if (idx >= start && idx < start + size) {''')
    h=sub(h,'                    labelsResident = (!boundaryStage', '''                    occupancyKnown=tile==4096U && p->classes<=32768ULL;
                    labelsResident = (!boundaryStage''')
    h=sub(h,'                    Histogram(row, start, size, tmpEnd, labelsResident);','''                    if (occupancyKnown && !(occupied & (1U<<(start/tile)))) {
                        Wait<HardEvent::S_V>();
                        Duplicate(cnt,int32_t(0),size);
                        Wait<HardEvent::V_S>();
                    } else Histogram(row, start, size, tmpEnd, labelsResident);''')
    h=sub(h,'''                        for (uint32_t i = 0; i < n; ++i) {
                            const int32_t k = lbuf.GetValue(i);''','''                        auto labels64=lbuf.template ReinterpretCast<uint64_t>();
                        uint64_t packed=0ULL;
                        for (uint32_t i = 0; i < n; ++i) {
                            int32_t k;
                            if (i&1U) k=static_cast<int32_t>(packed>>32);
                            else if (i+1U<n) {
                                packed=labels64.GetValue(i>>1);
                                k=static_cast<int32_t>(packed);
                            } else k=lbuf.GetValue(i);''')
    h=a+h
    # Limit reduction fan-in. Disjoint output groups can omit the global barrier.
    for who in ['host','kernel']:
        c,n=('uc','un') if who=='host' else ('p->classes','p->rows')
        x=t if who=='host' else h
        x=sub(x,f'(({c} == 512ULL && {n} * {c} <= 65536ULL) ? 1024ULL : 64ULL)',
              f'(({c} >= 256ULL && {c} <= 512ULL && {n} * {c} <= 65536ULL) ? ({c} == 512ULL ? 2048ULL : 512ULL) : 64ULL)')
        if who=='host':t=x
        else:h=x
    t=sub(t,'(groupsY >= targetWorkers ||', '''(groupsY >= targetWorkers ||
             (uc >= 128ULL && uc <= 512ULL && groupsY >= 12ULL && groupsY * 4ULL >= targetWorkers) ||''')
    return h,t
