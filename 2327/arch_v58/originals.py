from pathlib import Path
import zipfile,io,difflib,hashlib,json
D=Path(__file__).resolve().parent
P=D.parent/'历史压缩包'
R=D.parents[1]
H='code/op_kernel/multilabel_margin_loss.h'
K=H[:-1]+'cpp'
T='code/op_host/multilabel_margin_loss_tiling.cpp'
def read(f):
 with zipfile.ZipFile(f) as z:
  assert z.testzip() is None
  return {n:z.read(n) for n in z.namelist() if not n.endswith('/')}
bundle=read(next(D.parent.glob('*9_BENCH_PACKS.zip')))
def src(v):
 if v in ('49','492'):
  return read(io.BytesIO(next(t for n,t in bundle.items() if ('v49.0' if v=='49' else 'v49.2') in n)))
 return read(next((R/'2323' if v in ('51','510') else P).glob('*2327_'+{'51':'v51.1*','510':'v51.0*','56':'v56_01*CLEAN38'}[v]+'.zip')))
def diff(a,b):
 return ''.join(''.join(difflib.unified_diff(a[n].decode().splitlines(True),b[n].decode().splitlines(True),'a/'+n,'b/'+n,n=2)) for n in sorted(a) if a[n]!=b[n])
if __name__=='__main__':
 for v in ['49','492','510','51','56']:
  a=src(v);print(v,len(a))
  for n,e in [(H,'.h'),(T,'.host'),(K,'.cpp')]: (D/(v+e)).write_bytes(a[n])
 for x,y in [('49','510'),('510','51'),('51','56'),('49','492')]:
  a,b=src(x),src(y)
  print(x,y,[n for n in a if a[n]!=b[n]])
  (D/(x+'-'+y+'.diff')).write_bytes(diff(a,b).encode())
