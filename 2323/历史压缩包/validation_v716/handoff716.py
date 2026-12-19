"""Prepare a local research kit without holdout cases or connection data."""
from prepare716 import R,W,sha,zipfile,json
import tarfile
p=json.loads((R/'package.json').read_bytes())
b=(R.parent/p['name']).read_bytes()
assert sha(b)==p['sha256']
v=json.loads((R/'b3span-hardware.json').read_bytes())
assert p['source']==v['source']
with tarfile.open(R/'b3span.tar.xz') as z:
 specs=json.load(z.extractfile('span/a-specs.json'))
items=[]
for row in v['500']['rows']:
 vals=[list(map(int,x.split())) for x in specs[row['name']].splitlines()]
 (dt,bias,tf),*dims=vals
 assert len(dims)==4 and all(a[0]==len(a)-1 for a in dims)
 x,perm,shape,y=[a[1:] for a in dims]
 items.append(dict(name=row['name'],key=row['key'],dtype_id=dt,x_shape=x,perm=perm,shape_attr=shape,transpose_first=bool(tf),y_shape=y,y_bias=bias,total_bytes=row['bytes'],b3_v714_us=row['v714'],b3_v716_us=row['candidate']))
assert len(items)==500
files={p['name']:b,'GEMINI_NEXT_TASK.md':(R/'GEMINI_NEXT_TASK.md').read_bytes(),'package.json':(R/'package.json').read_bytes(),
       'training500.json':(json.dumps(sorted(items,key=lambda r:-r['b3_v716_us']),indent=1)+'\n').encode(),
       'raw/make_v716_raw_model.py':(R/'gemini/scripts/make_v716_raw_model.py').read_bytes(),
       'raw/bench_210.txt':(R/'gemini/results/bench_210.txt').read_bytes(),
       'raw/direct.cpp':(R/'span_direct.cpp').read_bytes(),'raw/short.cpp':(R/'span_short.cpp').read_bytes()}
for n in ['regression.cpp','extended.cpp','stratified.cpp','dtype_specialized.cpp','stratified-cases.txt','mock_ascend.hpp']:
 files['work/'+n]=(W/n).read_bytes()
for a in (W/'mock_inc').rglob('*'):
 if a.is_file():files[a.relative_to(R).as_posix()]=a.read_bytes()
assert not any(b'jt_' in b or b'@113.' in b or b'root@' in b for n,b in files.items() if not n.endswith('.zip'))
out=R/'Gemini_2323_next.zip'
with zipfile.ZipFile(out,'w') as z:
 for n,b in sorted(files.items()):
  f=zipfile.ZipInfo(n,(2026,12,14,0,0,0));f.create_system=3;f.external_attr=0o100644<<16
  z.writestr(f,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None and len(z.namelist())==len(files)
 print(len(files),out.stat().st_size,sha(out.read_bytes()))
