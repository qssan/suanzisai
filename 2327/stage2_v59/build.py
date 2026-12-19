from pathlib import Path
import io,zipfile,sys,re,hashlib,subprocess
D=Path(__file__).resolve().parent
P=D.parent/'历史压缩包'
H='code/op_kernel/multilabel_margin_loss.h'
K=H[:-1]+'cpp'
T='code/op_host/multilabel_margin_loss_tiling.cpp'
def read(f):
 with zipfile.ZipFile(f) as z:
  assert not z.testzip()
  return {n:z.read(n) for n in z.namelist() if not n.endswith('/')}
pb=P/'MultilabelMarginLoss_2327_v47.0_C1_submit.zip'
a=read(pb)
assert len(a)==38 and pb.stat().st_size==80046
def path(v):return D/('2327_S2'+v+'_'+dict(A='V47_CLEAN_RM_WIN',B='PURE_TINY_NO_TPIPE',C='SYNCALL_AND_BATCH_OPT')[v]+'_CLEAN38.zip')
def chunk(s,i,j):return ''.join(s.splitlines(True)[i-1:j])
def inp(n):return (D/n).read_text(encoding='utf8')
def make(v):
 b={n:x.replace(b'\r',b'') for n,x in a.items()}
 h,t,k=[b[n].decode() for n in (H,T,K)]
 def L(i,j):return chunk(b[H].decode(),i,j)
 for i,j in [(411,417),(909,915),(919,919),(1710,1734),(1803,1832),(1889,1895)]:
  assert h.count(L(i,j))==1
  h=h.replace(L(i,j),'')
 h=h.replace('if (!useRangePrune || score < maxShifted) {','{')
 h=h.replace(L(552,552),'                auto x32Reuse = x32;\n')
 h=h.replace('TPipe* pipeIn = nullptr) {\n        TPipe fallbackPipe;\n        pipe = pipeIn ? pipeIn : &fallbackPipe;', 'TPipe* pipeIn) {\n        pipe = pipeIn;')
 t=t.replace('if (un < cores && uc >= 512ULL && effRowUnit == 1ULL)', 'if (un < cores && (uc > 4096ULL || (un == 1ULL && uc >= 512ULL)) && effRowUnit == 1ULL)')
 h=h.replace(L(1533,1533),'''        const uint32_t sortThresh = size >= 1024U ? (subWorkers == 1U ? 10U : 16U * subWorkers) : 48U * subWorkers;
''')
 h=h.replace(L(778,778),'        bool labelsResident = false;\n'+L(778,778)).replace(L(795,795),L(795,795).replace('Read(', 'if (!labelsResident) Read('))
 h=h.replace(L(822,822),'''                    labelsResident = (!boundaryStage || !doEmitTile) && (end < kLabelChunk || p->labels <= kLabelChunk);
'''+L(822,822))
 h=h.replace(L(418,418),L(418,418).replace('end)', 'end, bool resident = false)')).replace(L(430,430)+'            for (uint32_t i = 0; i < n; ++i) {\n                const int32_t k = buf.GetValue(i);',L(430,430).replace('Read(', 'if (!resident) Read(')+'            for (uint32_t i = 0; i < n; ++i) {\n                const int32_t k = buf.GetValue(i);')
 h=h.replace('Histogram(row, start, size, tmpEnd);','Histogram(row, start, size, tmpEnd, labelsResident);')
 if v!='A':
  t=t[:t.index('    const bool useTinySmallKey')]+'''    const bool useTinySmallKey = workers == 1ULL && un && un <= 64ULL && uc && uc <= 128ULL &&
                                 uk && uk <= 512ULL && un * uc <= 512ULL && un * uk <= 512ULL;
'''+t[t.index('    bool useFastBatchKey'):]
  k=k.replace('    AscendC::TPipe pipe;\n','').replace('        NsMultilabelMarginLoss::MultilabelMarginLoss<','        AscendC::TPipe pipe;\n        NsMultilabelMarginLoss::MultilabelMarginLoss<')
  k=re.sub(r'SmallTinyLoss<(\w+)> op;\n        op.Run\(x, target, y, is_target, &p, &pipe\);',r'StageTiny<\1>(x, target, y, is_target, p);',k)
  assert h.count('// Ultra-lean dedicated kernel')==1
  h=h[:h.index('// Ultra-lean dedicated kernel')]+inp('tiny.inc')
 if v=='C':
  t=t.replace(': 64ULL;',': ((uc >= 16ULL && uc <= 512ULL && un * uc <= 65536ULL) ? 1024ULL : 64ULL);')
  h=h.replace('128ULL) : 64ULL;', '128ULL) : ((p->classes >= 16ULL && p->classes <= 512ULL && p->rows * p->classes <= 65536ULL) ? 1024ULL : 64ULL);')
 h=re.sub(r'__aicore__ inline ((?:void|uint32_t) (?:Rounded|RowExact|ExactRange)\()',r'__aicore__ __attribute__((noinline)) \1',h)
 assert all(x not in h for x in ['fallbackPipe','VecMax1D','PackedHist','DenseChunk','NonTargetMax','useRangePrune','@4'])
 assert 'kFastSlotWords = 128U' in h and 'if (!resident)' in h and 'uc > 4096ULL ||' in t
 for n,x in [(H,h),(T,t),(K,k)]:b[n]=x.encode()
 return b
def check(b):
 assert len(b)==38 and all(n.startswith('code/') and not n.endswith(('.orig','.rej')) and b'\r' not in x for n,x in b.items())
 assert sum(x.count(b'REGISTER_TILING_DEFAULT') for x in b.values())==1
 assert set(map(int,re.findall(rb'GET_TPL_TILING_KEY\(MULTILABELMARGINLOSS_TPL_SCH_MODE_(\d+)',b[T])))==set(range(12))
if __name__=='__main__':
 for v in 'ABC':
  b=make(v);check(b)
  buf=io.BytesIO()
  with zipfile.ZipFile(buf,'w') as z:
   for n,x in sorted(b.items()):z.writestr(zipfile.ZipInfo(n,(2026,12,20,0,0,0)),x,compress_type=8,compresslevel=9)
  if '--publish' in sys.argv:
   with path(v).open('xb') as f:f.write(buf.getvalue())
  src=path(v) if path(v).exists() else buf
  data=read(src);assert data==b
  for n,x in data.items():
   p=D/v/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(x)
  print(v,len(buf.getvalue()),hashlib.sha256(buf.getvalue()).hexdigest())
  subprocess.run([sys.executable,'-X','utf8',str(D.parents[1]/'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py'),str(D/v/'code')],check=True)
