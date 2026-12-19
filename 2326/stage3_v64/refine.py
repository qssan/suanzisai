from pathlib import Path
def refine(f,H,K,T,KEY,raw):
 h,k,t,key=[f[n].decode() for n in [H,K,T,KEY]]
 # Wave 4, host partitioning only. Split-D still wins before either rule.
 t=t.replace('p.rows <= 1 || totalBytes < 8192ULL','p.rows <= 1 || totalBytes < (p.bf16 ? 2048ULL : 8192ULL)')
 t=t.replace('(totalBytes < 32768ULL && dirGroups512 >= dirGroupsFb)', '((totalBytes < 32768ULL || (dirGroups512 >= 4 && totalBytes <= 131072ULL)) && dirGroups512 >= dirGroupsFb)')
 t=t.replace('(!p.bf16 && totalBytes <= 32768ULL)', '(!p.bf16 && (totalBytes <= 32768ULL || (dirGroupsFb >= 4 && totalBytes <= 131072ULL)))')
 assert 'dirGroupsFb >= 4 &&' in t and 'dirGroups512 >= 4 &&' in t and 'p.bf16 ? 2048ULL : 8192ULL' in t
 # Isolate homogeneous FP16 SplitReductionD from the mixed dtype general key.
 idx=h.index('    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR gp')
 pre=h[idx:h.index('        const bool simpleParams',idx)]
 pre=pre.replace('void Run(', 'void RunHalfSplit(')
 pre=pre[:pre.index('        if (p->floatParams)')]+'''        gamma.SetGlobalBuffer((__gm__ T*)gp);
        beta.SetGlobalBuffer((__gm__ T*)bp);
'''+pre[pre.index('        y.SetGlobalBuffer'):pre.index('        slotElems =')]
 pre+='''        if (useWs && workers == p->cores) {
            SplitReductionD<T>(id, gamma, beta, wp);
        } else {
            WideTiled<T>(id, gamma, beta);
        }
    }

'''
 h=h[:idx]+pre+h[idx:]
 tag='LAYERNORMV3_TPL_SCH_MODE_'
 dispatch='''    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_10) {
        LayerNormV3TilingData p;
        LoadFastTilingHeader(p, tiling);
        NsLayerNormV3::LayerNormV3<half> op;
        op.RunHalfSplit(x, gamma, beta, y, mean, rstd, workspace, &p);
'''
 host='''    if (type == ge::DT_FLOAT16 && !p.floatParams && p.useWorkspace == 2U)
        tKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_10);
'''
 if raw:
  anchor='// One dependent left fold'
  h=h.replace(anchor,Path(__file__).with_name('raw.inc').read_text(encoding='utf8')+'\n'+anchor)
  host+='''    if (tinyBf16 && p.cores == 1U && p.rows * p.width <= 512ULL) {
        tKey = p.floatParams ? GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_12)
                             : GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_11);
    }
'''
  for i,flag,cls in [(11,'false','LayerNormV3TinyBf16'),(12,'true','MixedTinyBf16')]:
   dispatch+='''    } else if constexpr (schMode == '''+tag+str(i)+''') {
        LayerNormV3FastTilingData p;
        LoadFastTiling64(p, tiling);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        NsLayerNormV3::RawFold<'''+flag+'''>(x, gamma, beta, y, mean, rstd, p);
#else
        NsLayerNormV3::'''+cls+''' op;
        op.RunTinyBf16(x, gamma, beta, y, mean, rstd, &p);
#endif
'''
 a='    } else if constexpr (schMode == '+tag+'1)'
 assert k.count(a)==1
 k=k.replace(a,dispatch+a)
 t=t.replace('    c->SetTilingKey(tKey);',host+'    c->SetTilingKey(tKey);')
 for i in range(10,13 if raw else 11):
  prev=tag+str(i-1)
  cur=tag+str(i)
  key=key.replace('#define '+prev+' '+str(i-1),'#define '+prev+' '+str(i-1)+'\n#define '+cur+' '+str(i))
  key=key.replace(prev+')',prev+', '+cur+')')
  assert key.count(cur)==3 and cur in t and cur in k
 for n,x in [(H,h),(K,k),(T,t),(KEY,key)]:f[n]=x.encode()
 return f
