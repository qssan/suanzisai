import zipfile as z,tarfile,io,hashlib,subprocess,sys,re,difflib
from pathlib import Path as P
D=P('verify_local_tmp')
def store(b):
 f=z.ZipFile(io.BytesIO(b));n=P(next((x for x in []),name)).name
 tag=n.split('_')[0][-1]+n.split('_')[1]
 (D/(tag+'.zip')).write_bytes(b)
 print(tag,n)
with z.ZipFile(next(P('2323').glob('*KIT.zip'))) as a:
 for name in a.namelist():
  if name.endswith('.zip'):store(a.read(name))
with tarfile.open(next(P('2327').glob('*.gz'))) as a:
 for name in a.getnames():
  if name.endswith('.zip'):store(a.extractfile(name).read())
p=next(P('2326').glob('*G2A*.zip'));name=p.name;store(p.read_bytes())
for op in '367':
 for path in [P('232'+op)/'code',P('2326/Gemini code/code')] if op=='6' else [P('232'+op)/'code']:
  t={x.relative_to(path.parent).as_posix():x.read_bytes() for x in path.rglob('*') if x.is_file()};print(path,len(t))
  for zp in D.glob(op+'*.zip'):
   f=z.ZipFile(zp); print(zp.stem,[k for k in f.namelist() if t.get(k,b'').replace(b'\r',b'')!=f.read(k).replace(b'\r',b'')][:5])
  if len(t)==38 and not (D/(op+path.parent.name+'.zip')).exists():
   with z.ZipFile(D/(op+path.parent.name+'.zip'),'x') as o:
    for k,v in t.items():o.writestr(k,v)
