from pathlib import Path
import json,lzma,tarfile,hashlib,statistics as st
R=Path(__file__).resolve().parent
specs=json.loads(lzma.decompress((R/'specs.json.xz').read_bytes()))['500']
routes=json.loads((R/'routes.json').read_text())['500']
with tarfile.open(R/'safe.tar.xz','r:xz') as z:
 data=[json.load(z.extractfile('baseline/safe'+k+'.json')) for k in ['a','b']]
rows=[]
for name,r in routes.items():
 if r['key'] not in (8,9,10):continue
 dt,bias,first,*rest=map(int,specs[name].split())
 def take():
  n=rest.pop(0);a=rest[:n];del rest[:n];return a
 x,perm,shape,y=[take() for _ in range(4)]
 assert not rest and r['dense_safe']==r['baseline']
 rows.append(dict(key=r['key'],name=name,dtype_id=dt,x_shape=x,perm=perm,shape_attr=shape,transpose_first=bool(first),y_shape=y,y_bias=bias,total_bytes=data[0][name]['bytes'],b2_v714_median_us=round(st.median(data[0][name]['samples_us']+data[1][name]['samples_us']),4)))
rows.sort(key=lambda r:(r['key'],-r['b2_v714_median_us']))
assert len(rows)==210
for k in [8,9,10]:
 g=[r for r in rows if r['key']==k]
 print(k,len(g),g[0]['name'],g[0]['b2_v714_median_us'])
(R/'gemini-training-210.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
