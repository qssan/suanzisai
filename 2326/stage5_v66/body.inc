# V57A split thresholds, S3A mixed keys and dedicated float split key.
 a=h.splitlines(True)
 def R(i,j):return ''.join(a[i-1:j])
 assert 'OrderedStep' in R(31,31) and 'CastToFp32' in R(3396,3396)
 i=t.index('    const bool tinyFast')
 j=t.index('    const bool tinyBf16')
 t=t[:j]+t[i:j].replace('tinyFast','tinyBf16').replace('!p.bf16','p.bf16')+t[t.index(';',j)+1:]
 tiny=R(1,29)
 if bold:
  dma=(D.parent/'opt_v62/build.py').read_text(encoding='utf-8-sig')
  tiny+='\n#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1\n'+between(dma,'__aicore__ inline void TinyRead','__aicore__ inline bool TinyEligible')+'#endif\n'
 for start,end,name,delta in [(54,364,'LayerNormV3Tiny',0),(647,973,'MixedTiny',609)]:
  x=R(start,end)
  tiny+=small(x,bold)
  def seg(i,j):return R(i+delta,j+delta)
  x=x.replace(seg(265,270),seg(265,267).replace('Cast(means16','if (wantM) Cast(means16')+seg(270,270))
  x=x.replace(seg(312,319),'').replace(seg(339,339),seg(312,319).replace('x32','y32')+seg(338,339))
  x=x.replace('p->sqrtWidth','1.0f').replace('Adds(rstd32, rstd32, p->wEps, rows);','''if (pow2W) Muls(rstd32, rstd32, p->invWidth, rows);
        else Div(rstd32, rstd32, widthVec, rows);
        PipeBarrier<PIPE_V>();
        Adds(rstd32, rstd32, p->epsilon, rows);''')
  x=x.replace('pow2W || sizeof(T) == 2','pow2W').replace('if constexpr (sizeof(T) == 4) { if (!pow2W)','{ if (!pow2W)')
  x=x.replace('x32 = slab[oX32]', 'if (!pow2W) widthVec = slab[oWVec].template ReinterpretCast<float>();\n            x32 = slab[oX32]')
  x=x.replace('if constexpr (sizeof(T) == 4) {\n            if (!pow2W) Duplicate','{\n            if (!pow2W) Duplicate')
  x=x.replace('ReinterpretCast<half>', 'ReinterpretCast<bfloat16_t>')
  x=re.sub(r'(Cast\((?:means16|invs16|output)\.template [^\n]+?)CAST_NONE',r'\1CAST_RINT',x)
  assert x.count('CAST_RINT')==3 and 'Cast(mean32,' not in x
  tiny+=small(x,bold).replace('class '+name+' {','class '+name+'Bf16T {').replace('RunTiny(', 'RunTinyBf16(')+'\nusing '+name+'Bf16 = '+name+'Bf16T<uint16_t>;\n'
 main=R(1262,1283)+'        if (plan->bf16) return f;\n'+R(1292,1340)+R(1345,1802)+R(2108,2110)+R(2121,2220)
 main+='''                for (uint32_t pass=0; pass<2U; ++pass) {
                    float total=0.0f;
'''+R(2222,2230)+'''                    PipeBarrier<PIPE_V>();
                    if (pass) {
                        Adds(y32, x32, -avg, n);
                        PipeBarrier<PIPE_V>();
                        Mul(y32, y32, y32, n);
                        PipeBarrier<PIPE_V>();
                        VecRowSum(roots, y32, sumWork, 1, n, nPad);
                    } else {
                        VecRowSum(roots, x32, sumWork, 1, n, nPad);
                    }
                    Sync<HardEvent::V_S>();
                    total += roots.GetValue(0);
                    Sync<HardEvent::S_V>();
                    if (!cacheX) Sync<HardEvent::S_MTE2>();
                    }
                    if (!pass) avg = total / plan->widthAsFloat;
                    else var = total / plan->widthAsFloat;
                }
'''
 main+=R(2265,2381)+R(2390,2481)+R(2485,2511)+R(2516,2565)+R(2581,2630)
 def stats(rv):
  block=R(2732,2734)+R(2660,2661).replace('Cast(means16','if (wantMean) Cast(means16')
  block+=(R(3498,3501) if rv else R(2748,2761))+R(3502,3505)+R(2660,2660)+R(2734,2734).replace('mean32','rstd32')+R(2720,2729)
  return block.replace('rowsPad','rPad') if rv else block
 main+=stats(False)+R(2730,3287)+R(3290,3305)+R(3308,3360)+R(3374,3397)+stats(True)+R(3484,len(a))
 main=main.replace('pow2Width || sizeof(T) == 2','pow2Width || (sizeof(T) == 2 && !plan->bf16)').replace('!pow2Width && sizeof(T) == 4','!pow2Width && (sizeof(T) == 4 || plan->bf16)')
 main=main.replace('const bool fuseGScalar = (!didOverlapG)','const bool fuseGScalar = !isBf16 && (!didOverlapG)').replace('const bool rvFuseG = plan->bf16 && gScalar','const bool rvFuseG = false')
 main=main.replace('s16[rowsPad]', 's16[(rowsPad + 15U) / 16U * 16U]').replace('rvOff += bStats;', 'rvOff += bStats + 32U;')
 main=main.replace('batchCapFp32 = 19456','batchCapFp32 = 17408').replace('batchCap16 = 14848','batchCap16 = 13824')
 h=tiny+main
 for n,x in zip((H,T,K,KEY),(h,t,k,key)):f[n]=x.encode()
 for n,b in f.items():
  if n.endswith(('.h','.cpp')):
   assert not re.search(rb'(?m)^__aicore__\s+__attribute__\(\(noinline\)\)',b)
   assert not any(v in b for v in (b'PackColumns',b'TransDataTo5HD',b'EVENT_ID0',b'OrderedStep',b'Gather(',b'transF32',b'idxI32')),n
 return f
