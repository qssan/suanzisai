from pathlib import Path
import zipfile,io,re,sys,subprocess,hashlib,difflib,tempfile
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
S=D.parent/'stage2_v63'
P=D.parent/'stage3_v64'
sys.path.insert(0,str(S))
from build_s2d import H,K,T,L,base,between
F='code/op_kernel/layer_norm_v3_tiling_data.h'
KEY=F.replace('_data','_key')
names=['2326_S5A_PURE_FP32_BF16_CLEAN38.zip','2326_S5B_PURE_FP32_BF16_SLIM_DMA_CLEAN38.zip']
with zipfile.ZipFile(P/'2326_S3A_MIXED_KEYS_CLEAN38.zip') as z:
 parent={n:z.read(n) for n in z.namelist()}
def inc(n):return (D/n).read_text(encoding='utf8')
def replace_span(s,start,end,x):
 i=s.index(start);j=s.index(end,i+len(start))
 return s[:i]+x+s[j:]
def small(s,bold):
 # Split off general/multi-core code. Same data layout and arithmetic order.
 sig=between(s,'    __aicore__ inline void RunTiny(', '        const uint32_t id = GetBlockIdx();')
 args='xAddr,gammaAddr,betaAddr,yAddr,meanAddr,rstdAddr,p'
 decl=sig.replace('inline void RunTiny(', '__attribute__((noinline)) void ColdTiny(')
 hot=sig+'''        if (p->cores!=1U || p->width>64ULL'''
 if bold:hot+=' || (p->width & 15ULL)!=0ULL'
 hot+=') { ColdTiny('+args+'); return; }\n        CoreTiny<true>('+args+');\n    }\n'
 i=s.index(sig)
 s=s[:i]+hot+decl+'        CoreTiny<false>('+args+');\n    }\n    template<bool Slim>\n'+s[i:].replace('void RunTiny(', 'void CoreTiny(',1)
 s=s.replace('if (p->cores > 1U)', 'if (!Slim && p->cores > 1U)').replace('if (width <= 64U)','if (Slim || width <= 64U)').replace('(width <= 64U) ? rowsPad','(Slim || width <= 64U) ? rowsPad')
 if bold:
  s=s.replace('const uint32_t rowStride = (width','const uint32_t rowStride = Slim ? width : (width')
  s=s.replace('if (xAl) DataCopy(input,','if (Slim) {\n#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1\n            TinyRead((uint64_t)input.GetPhyAddr(),xAddr,elems*sizeof(T));\n#else\n            DataCopy(input,x,elems);\n#endif\n        } else if (xAl) DataCopy(input,')
  s=s.replace('if (yAl) DataCopy(y[rowElemOff], output, elems);','''if (Slim) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            TinyWrite(yAddr,(uint64_t)output.GetPhyAddr(),elems*sizeof(T));
#else
            DataCopy(y,output,elems);
#endif
        } else if (yAl) DataCopy(y[rowElemOff], output, elems);''')
  # Avoid unneeded scalar-parameter DMAs for slim calls.
  s=s.replace('else Load1D(scales, gamma, gScalar','else if (!Slim || !gScalar) Load1D(scales, gamma, gScalar').replace('else Load1D(biases, beta, bScalar','else if (!Slim || !bScalar) Load1D(biases, beta, bScalar')
  s=s.replace('            Sync<HardEvent::MTE2_S>();','            if (!Slim) Sync<HardEvent::MTE2_S>();')
  s=s.replace('Number<T>::Read(scales.GetValue(0))','Number<T>::Read(Slim ? gamma.GetValue(0) : scales.GetValue(0))').replace('Number<T>::Read(biases.GetValue(0))','Number<T>::Read(Slim ? beta.GetValue(0) : biases.GetValue(0))')
  s=s.replace('const uint32_t oG = off; off += bParam;', 'const uint32_t oG = off; if (!Slim || !gScalar) off += bParam;').replace('const uint32_t oB = off; off += bParam;', 'const uint32_t oB = off; if (!Slim || !bScalar) off += bParam;')
 return s
def make(bold):
 f=parent.copy()
 h,t,k,key=[f[n].decode() for n in (H,T,K,KEY)]
 # Remove the two changed host partition policies in isolation.
 for i in [192,195,199]:
  t=t.replace(t.splitlines()[i-1],base[T].decode().splitlines()[i-1])
 assert 'p.bf16 ? 2048ULL' not in t and 'dirGroupsFb >= 4 &&' not in t
 # Isolate float split-D on a dedicated entry just like half.
 tag='LAYERNORMV3_TPL_SCH_MODE_'
 split=between(k,'    } else if constexpr (schMode == '+tag+'10)', '    } else if constexpr (schMode == '+tag+'1)')
 k=k.replace(split,split+split.replace(tag+'10',tag+'11').replace('<half>','<float>'))
 t=t.replace('    c->SetTilingKey(tKey);','    if (type == ge::DT_FLOAT && p.useWorkspace == 2U) tKey = GET_TPL_TILING_KEY('+tag+'11);\n    c->SetTilingKey(tKey);')
 key=key.replace(tag+'10 10',tag+'10 10\n#define '+tag+'11 11').replace(tag+'10)',tag+'10, '+tag+'11)')
 assert key.count(tag+'11')==3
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

def package(i,publish=False):
 f=make(i)
 stream=io.BytesIO()
 with zipfile.ZipFile(stream,'w') as z:
  for n,x in sorted(f.items()):z.writestr(zipfile.ZipInfo(n),x,compress_type=8,compresslevel=9)
 path=D/names[i]
 if publish and not path.exists():
  with path.open('xb') as out:out.write(stream.getvalue())
 if path.exists():assert path.read_bytes()==stream.getvalue()
 with zipfile.ZipFile(path if path.exists() else stream) as z:
  assert len(z.infolist())==38 and z.testzip() is None and set(z.namelist())==set(parent)
  assert all(n.startswith('code/') and not n.endswith(('/','.orig','.rej')) and b'\r' not in z.read(n) and z.read(n)==f[n] for n in f)
  assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in f.values())==1
  tree=D/'AB'[i]
  z.extractall(tree)
 print(path.name,len(stream.getvalue()),hashlib.sha256(stream.getvalue()).hexdigest(),flush=True)
 subprocess.run([sys.executable,'-X','utf8',D.parents[1]/'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py',tree/'code'],check=True)
 return f
if __name__=='__main__':
 for i in range(2):package(i,'--publish' in sys.argv)
