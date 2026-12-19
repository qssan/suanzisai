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
names=['2326_S4A_CLEAN_PIPE_BF16_CLEAN38.zip','2326_S4B_ZERO_TPIPE_TINY_AND_WIDEBF16_CLEAN38.zip']
with zipfile.ZipFile(P/'2326_S3A_MIXED_KEYS_CLEAN38.zip') as z:
 parent={n:z.read(n) for n in z.namelist()}
def inc(n):return (D/n).read_text(encoding='utf8')
def replace_span(s,start,end,x):
 i=s.index(start);j=s.index(end,i+len(start))
 return s[:i]+x+s[j:]
def bf(s,mixed,bold):
 s=s.replace('(rows + 7U) / 8U * 8U','(rows + 15U) / 16U * 16U')
 s=s.replace('const uint32_t bData = elems','const uint32_t bData = rowsPad * rowStride').replace('const uint32_t bF32 = elems','const uint32_t bF32 = rowsPad * rowStride')
 s=s.replace('rowsPad * width * sizeof(float)','rowsPad * rowStride * sizeof(float)')
 s=s.replace('off += bStat16;', 'off += bStat16 + 64U;')
 s='\n'.join(l for l in s.split('\n') if not any(k in l for k in [' bBrc =',' oBrc =','auto brc =']))
 s=s.replace('Duplicate(ones, 1.0f, rows);','Duplicate(ones, 1.0f, rowsPad);')
 weights='' if mixed else '''if (!gScalar) Cast(g32,scales.template ReinterpretCast<bfloat16_t>(),RoundMode::CAST_NONE,width);
        if (!bScalar) Cast(b32,biases.template ReinterpretCast<bfloat16_t>(),RoundMode::CAST_NONE,width);'''
 body=inc('tiny.inc').replace('// WEIGHTS',weights)
 if bold:
  # No inverse LUT for scalar affine. PackColumns also serves as inverse with swapped axes.
  p=body.index('        // UB index')
  q=body.index('        Sync<HardEvent::MTE2_V>();',p)
  body=body[:p]+'''        const bool direct=gScalar && bScalar;
        if (!direct) {
'''+body[p:q]+'''        }
'''+body[q:]
  body=body.replace('        Gather(y32','''        if (direct) {
            Adds(transF32,transF32,b0,panel);
            PipeBarrier<PIPE_V>();
            Cast(y32.template ReinterpretCast<bfloat16_t>(),transF32,RoundMode::CAST_RINT,panel);
            PipeBarrier<PIPE_V>();
            PackColumns(output,y32.template ReinterpretCast<uint16_t>(),rowStride,rowsPad,rowStride);
        } else {
        Gather(y32''')+'\n        }'
 s=replace_span(s,'        for (uint32_t r = 0; r < rowsPad; ++r) {','        Sync<HardEvent::V_MTE3>();',body+'\n')
 assert 'Brcb(' not in s and s.count('Gather(')==1 and 'bTrans = rowsPad * rowStride' in s
 return s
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
 pre=h[:h.index('// Ultra-light standalone')]
 helper=inc('fold.inc')
 if bold:
  dma=(D.parent/'opt_v62/build.py').read_text(encoding='utf-8-sig')
  helper+='\n#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1\n'+between(dma,'__aicore__ inline void TinyRead','__aicore__ inline bool TinyEligible')+'#endif\n'
 # Per-core triplets share a barrier. B fuses an already contiguous 16-lane group.
 if bold:helper=helper.replace('rows <= 8U || end-first','rows <= 16U || end-first')
 cut=[h.index(p) for p in ('template<class T>\nclass LayerNormV3Tiny {','class LayerNormV3TinyBf16 {','template<class T>\nclass MixedTiny {','class MixedTinyBf16 {','template<class T>\nclass LayerNormV3 {')]
 tiny=''
 for j in range(4):
  x=h[cut[j]:cut[j+1]]
  tiny+=bf(x,j==3,bold) if j%2 else small(x,bold)
 tiny=tiny.replace('const auto id = pipe.FetchEventID(event);','#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1\n        const auto id = EVENT_ID0;\n#else\n        const auto id = pipe.FetchEventID(event);\n#endif')
 main=h[cut[-1]:]
 # Only the wide and Batches scratch buffers gain separate 32B-aligned cast slots.
 main=main.replace('off += bStat16;', 'off += bStat16 + 64U;').replace('const uint32_t statsBytes = (rowsPerBatch','const uint32_t statsBytes = (isBf16 ? 64U : 0U) + (rowsPerBatch')
 pat=r'for \(uint32_t c = cStart; c < (\w+); \+\+c\) \{\s+OrderedStep\((\w+), transF32\[c \* (\w+)\], (\w+).template ReinterpretCast<bfloat16_t>\(\), rows\);\s+\}'
 main,num=re.subn(pat,r'FoldColumns(\2,transF32,\4.template ReinterpretCast<bfloat16_t>(),rows,\3,cStart,\1);',main,count=4)
 assert num==4
 h=pre+helper+'\n'+tiny+main
 for n,x in zip((H,T,K,KEY),(h,t,k,key)):f[n]=x.encode()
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
