from pathlib import Path
import sys,io,re,zipfile,hashlib,subprocess
D=Path(__file__).resolve().parent
S=D.parent/'stage2_v59'
sys.dont_write_bytecode=True
sys.path.insert(0,str(S))
import build_s2d as old
H,T,K=old.H,old.T,old.K
L=lambda i,j:old.chunk(old.a[H].decode(),i,j)
def make(bold=False):
 b=old.build_s2d()
 h,t,k=(b[n].decode() for n in (H,T,K))
 # Preserve a single source of truth for tile count in host and kernel.
 for var in ['sz','szPad','selfLoss']:
  h=h.replace(var+'[4] =',var+'[8] =')
 h=h.replace('p->classes <= 16384ULL','p->classes <= 32768ULL')
 t=t.replace('uc <= 16384ULL','uc <= 32768ULL')
 assert 'sz[8]' in h and 'selfLoss[8]' in h
 # FastBatch: build all dense keys before sortA aliases shiftedAll.
 h=h.replace('            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();\n            auto rowW64', '''            const bool mergedKeys = vecMask && classes == cPad64 && strideElems <= 2048U;
            auto allKeys = swork[4096U];
            if (mergedKeys) {
                auto binary = swork[6144U];
                Cast(binary, cnt, RoundMode::CAST_NONE, strideElems);
                PipeBarrier<PIPE_V>();
                Mins(binary, binary, 1.0f, strideElems);
                PipeBarrier<PIPE_V>();
                Sub(allKeys, shiftedAll, binary, strideElems);
                PipeBarrier<PIPE_V>();
            }
            auto cnt64 = cnt.template ReinterpretCast<uint64_t>();
            auto rowW64''')
 assert h.count('const bool mergedKeys')==1
 h=h.replace('                        if (vecMask && (classes == cPad64)) {\n                            Cast(rowX32', '''                        if (mergedKeys) {
                            rowKey = allKeys[sBase];
                            sortW = cnt.template ReinterpretCast<uint32_t>()[base];
                        } else if (vecMask && (classes == cPad64)) {
                            Cast(rowX32''')
 assert 'rowKey = allKeys' in h
 # Separate tiny keys. Key 3 only sees float, <=16 columns.
 t=t[:t.index('    const bool useTinySmallKey')]+'''    const bool useTinySmallKey = workers == 1ULL && un && un <= 16ULL && uc && uc <= 128ULL &&
                                 uk && uk <= 512ULL && un * uc <= 512ULL && un * uk <= 512ULL;
'''+t[t.index('    bool useFastBatchKey'):]
 t=t[:t.index('        if (dtype',t.index('    if (useTinySmallKey) {'))]+'''        if (dtype == ge::DT_FLOAT && uc <= 16ULL) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_3));
        else if (dtype == ge::DT_FLOAT) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_4));
        else ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_5));
'''+t[t.index('    } else if (useFastBatchKey)'):]
 k=k[:k.index('        if (p.classes')]+'''        NsMultilabelMarginLoss::StageTiny<float>(x, target, y, is_target, p);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_4) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::StripeTiny<float> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_5) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::StripeTiny<uint16_t> op;
        op.Run(x, target, y, is_target, &p, &pipe);
'''+k[k.index('    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_6)'):]
 raw=(S/'tiny.inc').read_text(encoding='utf8')
 raw=raw[:raw.index('__aicore__ inline bool TinyEvalOne')]+raw[raw.index('template<class T>\n__aicore__ __attribute__((noinline)) uint32_t StageTinyExactCold'):]
 raw=raw[:raw.index('    auto order =')]+'''    auto vals = (__ubuf__ T*)x;
    auto ids = (__ubuf__ int32_t*)labels;
    auto cnt = (__ubuf__ int32_t*)counts;
'''+raw[raw.index('    const uint32_t totalElems'):]
 raw=raw[:raw.index('    // Overlap')]+'''    const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(c));
'''+raw[raw.index('    wait_flag(PIPE_MTE2'):]
 raw=raw[:raw.index('        uint32_t used')]+'''        int32_t cReg[16];
        float xReg[16];
        uint8_t order[16];
        uint32_t used = 0;
        for (uint32_t i=0; i<c; ++i) cReg[i]=0;
        for (uint32_t i=0; i<k; ++i) {
            int32_t u = ids[lbase+i];
            if (u < 0) break;
            if (static_cast<uint32_t>(u)<c && !cReg[u]++) order[used++]=static_cast<uint8_t>(u);
        }
        for (uint32_t i=0; i<c; ++i) {
            cnt[base+i]=cReg[i];
            xReg[i]=vals[base+i];
        }
        float rowSum=0.0f;
        bool rowOk=true;
        for (uint32_t i=0; i<used && used<c; ++i) {
            uint32_t u=order[i];
            for (uint32_t j=0; j<c; ++j) if (!cReg[j]) {
                float d=(xReg[j]+1.0f)-xReg[u];
                if (d>0.0f) rowSum+=d*static_cast<float>(cReg[u]);
                if (!TinyFinite(d)) rowOk=false;
            }
        }
        if (!TinyFinite(rowSum)) rowOk=false;
'''+raw[raw.index('        if (!rowOk) needExactAll'):]
 h=h[:h.rindex('union HalfWord')]+raw.rstrip()[:-1]+stripe()
 assert 'SmallTinyLoss' not in h+k and 'StageTiny<' in k
 if bold:
  h=h.replace('rows <= 8U && maxNumT','rows <= 16U && maxNumT').replace('int32_t weights[8];','int32_t weights[16];')
  h=h.replace('        bool chunkHitSort = false;', """        // Hint only. A negative earlier in the list still terminates the true scan.
        const bool denseFirst = canSortChunk && classes >= 128U && labelCount > sortThreshPre &&
                                ids.GetValue(sortThreshPre) >= 0;
        bool chunkHitSort = denseFirst;""")
  h=h.replace('            if (!vecMask && !chunkHitSort) {',"""            if (denseFirst) {
                uint32_t seen[16];
                for (uint32_t z=0; z<((classes+31U)>>5); ++z) seen[z]=0U;
                uint32_t distinct=0U;
                uint64_t pair=0ULL;
                for (uint32_t j=0; j<labelCount; ++j) {
                    const uint32_t at=lbase+j;
                    int32_t id;
                    if (!(at & 1U) && j+1U<labelCount) {
                        pair=ids64.GetValue(at>>1);
                        id=static_cast<int32_t>(pair);
                    } else if ((at&1U) && j) id=static_cast<int32_t>(pair>>32);
                    else id=ids.GetValue(at);
                    if (id<0) break;
                    const uint32_t u=static_cast<uint32_t>(id);
                    if (u>=classes) continue;
                    const uint32_t bit=1U<<(u&31U);
                    if (seen[u>>5]&bit) cnt.SetValue(base+u,cnt.GetValue(base+u)+1);
                    else {
                        seen[u>>5]|=bit;
                        cnt.SetValue(base+u,1);
                        ++distinct;
                    }
                }
                rowNumT[row]=static_cast<uint16_t>(distinct);
                rowNonFin[row]=0U;
                rowHasDup[row]=0U;
                rowOff[row]=0U;
                continue;
            }
            if (!vecMask && !chunkHitSort) {""")
  h=h.replace('&& maxNumT > sortThresh) {','&& (denseFirst || maxNumT > sortThresh)) {')
  assert h.count('denseFirst')==4
  for name in ['RowFastMultiTile','RunParHistIntraRow2Tile','EvalSortedRowVecCore']:
   h=h.replace('__aicore__ inline bool '+name+'(', '__aicore__ __attribute__((noinline)) bool '+name+'(')
 for n,x in [(H,h),(T,t),(K,k)]:b[n]=x.encode()
 return b

def stripe():
 # One slab layout and fused stripe loop from v57_02; all other primitives from v47.
 ref=old.read(next(old.P.glob('*v57_02_*CLEAN38.zip')))[H].decode()
 def V(i,j):return old.chunk(ref,i,j)
 s=L(4487,4488).replace('SmallTinyLoss','StripeTiny')+'''    TPipe* pipe;
    TBuf<TPosition::VECCALC> workBuf;
'''+L(4491,4521)+'''        for (uint32_t r=rBegin; r<rEnd; ++r) {
            for (uint32_t i=0; i<classes; ++i) {
                int32_t w=cnt.GetValue(r*classes+i);
                if (!w) continue;
                float score=Decode(vals.GetValue(r*cStride+i));
                for (uint32_t j=0; j<classes; ++j) if (!cnt.GetValue(r*classes+j)) {
                    float d=(Decode(vals.GetValue(r*cStride+j))+1.0f)-score;
                    if (d>0.0f) { for (int32_t q=0;q<w;++q) sum.AddTerm(d); }
                    else if (d!=d) sum.nan=true;
                }
            }
        }
    }
    __aicore__ inline float Decode(T xval) const {
        if constexpr (sizeof(T)==4) return xval;
        else return p->bf16 ? TinyBf16ToFloat(xval) : TinyHalfToFloat(xval);
    }
'''+L(4548,4559)+'''                               const MultilabelMarginLossTilingData* plan, TPipe* parent) {
        pipe = parent;
'''+L(4563,4578)+V(4745,4808)+'''        uint32_t rowNumT[16];
        bool anyActive=false;
        uint32_t maxNumT=0;
        for (uint32_t row=0;row<rows;++row) {
            uint32_t base=row*classes, xbase=row*cStride, numT=0;
            for (uint32_t j=0;j<labelCount;++j) {
                int32_t id=ids.GetValue(row*labelCount+j);
                if (id<0) break;
                uint32_t u=static_cast<uint32_t>(id);
                if (u>=classes) continue;
                int32_t w=cnt.GetValue(base+u);
                if (!w) {
                    ids.SetValue(row*labelCount+numT++,id);
                    mask.SetValue(xbase+u,0.0f);
                }
                cnt.SetValue(base+u,w+1);
            }
'''+V(4883,4951)+'''            } else {
'''+L(4914,4937)+'''            }
'''+L(4991,5052)
 s=s.replace('uniq[rowOff[r] + t]','static_cast<uint32_t>(ids.GetValue(r * labelCount + t))').replace('rowOff[r]','r * labelCount').replace('uniq[off + t]','static_cast<uint32_t>(ids.GetValue(off + t))')
 s=s.replace('cStride > 64U && maxNumT','maxNumT').replace('finiteRows[64]','finiteRows[16]').replace('inline void ExactRange','__attribute__((noinline)) void ExactRange')
 s=re.sub(r'const uint32_t brcBytes = .*?;', 'const uint32_t brcBytes = 0U;',s)
 return s

