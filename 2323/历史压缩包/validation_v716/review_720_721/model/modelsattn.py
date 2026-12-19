import sys,time,hashlib,json,numpy as np
from pathlib import Path
base=Path.cwd()
work=base/('model_'+sys.argv[1])
tests=[(4,512,512,32),(9,512,512,32),(4,257,131,32),(1,257,131,0),(0,512,512,32),(1,33,127,0),(27,33,127,32),(4,20,64,32),(0,1025,17,32),(9,1024,22,0),(4,1025,257,32),(1,513,129,32)]
cases=[(dt,[a,b],[1,0],bias) for dt,a,b,bias in tests]
cases+=[(0,[2,17,6,8],[0,2,1,3],0),(0,[2]*12,list(reversed(range(12))),32)]
cases=cases[-2:-1]
fmt=lambda d:' '.join([str(len(d)),*map(str,d)])
rng=np.random.default_rng(22444)
paths=[];report=[]
for dt,shape,perm,bias in cases:
 name=f'd{dt}_'+'x'.join(map(str,shape))+'_'+str(bias)
 root=work/name
 size={0:4,4:1,1:2,27:2,9:8}[dt]
 raw=rng.integers(0,256,size*int(np.prod(shape)),dtype=np.uint8)
 y=raw.view('u'+str(size)).reshape(shape).transpose(perm)
 if len(sys.argv)==2:
  (root/'input').mkdir(parents=True)
  (root/'output').mkdir()
  raw.tofile(root/'input/x.bin')
  (root/'spec.txt').write_text('\n'.join([f'{dt} {bias} 1',fmt(shape),fmt(perm),fmt(y.shape),fmt(y.shape)]))
  paths.append(str(root))
 else:
  assert (root/'output/x.bin').read_bytes()==raw.tobytes(),name
  b=(root/'output/y.bin').read_bytes()
  assert b==y.tobytes(),name
  report.append([name,len(b),hashlib.sha256(b).hexdigest()])
if paths:(work/'suite.txt').write_text('\n'.join(paths)+'\n')
else:
 (work/'checks.json').write_text(json.dumps(report))
 print('MODEL_PASS',len(report))
