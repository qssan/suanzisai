from originals import *
def piece(s,i,j):return ''.join(s.splitlines(True)[i-1:j])
def gen():
 out=''
 ref=(D/'ref.h').read_text(encoding='utf8')
 for v in ['ref','A','B','56']:
  d=read(next(P.glob('*v57_0'+('1' if v=='A' else '2')+'*CLEAN38.zip'))) if v in ('A','B') else src('56' if v=='56' else '510')
  s=ref if v=='ref' else d[H].decode()
  if v!='56':assert s[:s.index('// Ultra-lean')]==ref[:ref.index('// Ultra-lean')] and d[T]==src('49')[T]
  if v!='ref':s=s[:s.index('template<class T, uint32_t kPath')]+s[s.index('template<class T>\nclass SmallTinyLoss'):]
  out+='\n'+s[s.index('namespace Ns'):].replace('NsMultilabelMarginLoss','NS'+v)+'\n'
  if v in ('ref','56'):
   h=d[T].decode()
   out+='namespace host'+v+'{\n'+piece(h,10,18)+'''Plan run(uint64_t n,uint64_t c,uint64_t k,int mode,uint64_t elemSize,uint32_t cores){
 uint64_t ub=196608;
'''+piece(h,44,49)+piece(h,51,141)+piece(h,152,173)+'''return {workers,wsSize,tile,useTinySmallKey?3:useFastBatchKey?1:useSingleTileRowKey?2:0};}}\n'''
 (D/'generated.inc').write_bytes(out.encode())
gen()
