from pathlib import Path
import sys,re,zipfile,hashlib,io,difflib,subprocess
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
S=D.parent/'stage3_v60'
sys.path.insert(0,str(D.parent/'stage2_v59'))
import build_s2d as ref
H,T,K=ref.H,ref.T,ref.K
source=D.parent/'stage4_v61/2327_S4B_NO_SYNCALL_AND_DENSE_VEC_V2_CLEAN38.zip'
base=ref.read(source)
names=['2327_S6A_SLIM_ELF_ZERO_TPIPE_C128_CLEAN38.zip','2327_S6B_BIG_BATCH_PIPELINE_CLEAN38.zip']
def make(bold):
 b=base.copy()
 h,t=[b[n].decode() for n in (H,T)]
 i=h.index('    if (!wide) {',h.index('void StageTiny('))
 j=h.index('    float totalSum',i)
 h=h[:i]+'''    if (!wide) {
        if (bf) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            CastImpl<float, bfloat16_t>(expanded, (__ubuf__ bfloat16_t*)x, RoundMode::CAST_NONE, totalElems);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        } else {
            auto fp16 = (__ubuf__ half*)x;
            for (uint32_t i=0; i<totalElems; ++i) vals[i]=static_cast<float>(fp16[i]);
        }
    }
'''+h[j:]
 # Split cold member functions. Keep per-element arithmetic inline.
 for n in 'ComputeBoundaryRange ComputeWriterSpan FlushBoundaryCounts Histogram PairsScalar LoadWsSortSub EnsureScanOffsets PrefixSum64Dual GatherFastSlots CopyStagedCounts CopyLocalF32 CopyLocalU16 ParallelGatherYFromWs CopyStagedCountsSlotted ProcessTinyClassChunk'.split():
  key='__aicore__ inline void '+n+'('
  assert h.count(key)==1,n
  h=h.replace(key,'__aicore__ __attribute__((noinline)) void '+n+'(')
 a,h=h.split('class StripeTiny {')
 def dma(old,new):
  assert h.count(old)==1
  return h.replace(old,'\n#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1\n            '+new+'\n#else\n            '+old+'\n#endif')
 for dst,src,count,old in [('vals','xp','totalElems * sizeof(T)','DataCopyPad(vals, x, rdX, padX);'),('ids','tp','totalLabels * 4U','DataCopyPad(ids, labels, rdL, padL);')]:
  h=dma(old,f'copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*){dst}.GetPhyAddr(), (__gm__ uint8_t*){src}, 0, 1, {count}, 0, 0, 0, 0);')
 h=dma('DataCopyPad(counts, cnt, wrC);','copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)cp, (__ubuf__ uint8_t*)cnt.GetPhyAddr(), 0, 1, totalElems * 4U, 0, 0, 0, 0);')
 h=dma('if constexpr (sizeof(T) == 4) DataCopyPad(y32, out32, wrY);\n        else DataCopyPad(y16, out16, wrY);','copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)yp, (__ubuf__ uint8_t*)out32.GetPhyAddr(), 0, 1, yCount * sizeof(T), 0, 0, 0, 0);')
 h=h.replace('int32_t id=ids.GetValue(row*labelCount+j);','''const uint32_t at=row*labelCount+j;
                int32_t id;
                if (!(at&1U) && j+1U<labelCount) {
                    packedId=ids.template ReinterpretCast<uint64_t>().GetValue(at>>1);
                    id=static_cast<int32_t>(packedId);
                } else if ((at&1U) && j) id=static_cast<int32_t>(packedId>>32);
                else id=ids.GetValue(at);''').replace('uint32_t base=row*classes, xbase=', 'uint64_t packedId=0ULL;\n            uint32_t base=row*classes, xbase=')
 h=a+'class StripeTiny {'+h
 if bold:
  for host in [True,False]:
   x=t if host else h
   c,n,r=('uc','un','mode') if host else ('p->classes','p->rows','p->reduction')
   i=x.index('const uint64_t workDiv = ')
   j=x.index(';',i)
   x=x[:i]+f'''const uint64_t workDiv = ({r} == 0) ? (({c} >= 128ULL) ? 256ULL : 128ULL) :
            (({c} >= 32ULL && {c} <= 512ULL && {n} >= 32ULL) ?
             (({n}*{c} <= 16384ULL) ? ({c} >= 256ULL ? 1024ULL : 512ULL) :
              ({n}*{c} <= 65536ULL ? 2048ULL : 3072ULL)) : 64ULL)'''+x[j:]
   if host:t=x
   else:h=x
  i=h.index('void ProcessBatchChunk(');j=h.index('void ProcessTinyClassChunk(',i)
  batch=h[i:j]
  # 3072 entries per score/weight/index plane. Brcb still uses two 1024-entry panels.
  batch=re.sub(r'\b(4224|5248|6272)U?\b',lambda m:{'4224':'5248U','5248':'6272U','6272':'8320U'}[m[1]],batch)
  batch=batch.replace('(useBrcb ? 72U : 48U)','(useBrcb ? 56U : 40U)')
  batch=batch.replace('classes == cPad64 && strideElems <= 2048U','classes == cPad64 && strideElems <= 3072U').replace('auto binary = swork[6144U]','auto binary = swork[7168U]')
  h=h[:i]+batch+h[j:]
  t=t.replace('2048ULL / cStrideH','3072ULL / cStrideH').replace('2048ULL / uk','3072ULL / uk')
  h=h.replace('batchElemCap = 2048U','batchElemCap = 3072U').replace('useBatchRows ? 9088U','useBatchRows ? 12160U').replace('sumWorkBuf, 9088 * 4','sumWorkBuf, 12160 * 4')
 b[H]=h.encode();b[T]=t.encode()
 for n,x in b.items():
  if n.endswith(('.cpp','.h')):
   for line in x.decode().splitlines():
    if 'noinline' in line and '__aicore__' in line:assert line.startswith('    ') or line.startswith('static '),line
 return b
