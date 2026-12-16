import json,hashlib,base64,zlib,sys,statistics,math
from pathlib import Path
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
tags=['base','top','band']
def send(o):
 b=json.dumps(o,sort_keys=True,separators=(',',':')).encode()
 enc=base64.b64encode(zlib.compress(b,9)).decode()
 print('DATASTART '+sha(b))
 for i in range(0,len(enc),52): print(f'Y{i//52:05d}.'+enc[i:i+52])
 print('STOPDATA',len(enc))
def info():
 import struct,re
 files=read('input.json')
 out={}
 for t in tags:
  folder=Path(t)
  tree=sha(json.dumps({n:sha((folder/'code'/n).read_bytes()) for n in files['files']},sort_keys=True,separators=(',',':')).encode())
  assert tree==files[t]
  data={}
  for p in (folder/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d').glob('*.json'):
   dt=read(p)['supportInfo']['inputs'][0]['dtype']
   b=p.with_suffix('.o').read_bytes()
   off=struct.unpack_from('<Q',b,40)[0];ent,num,si=struct.unpack_from('<HHH',b,58)
   hs=[struct.unpack_from('<IIQQQQIIQQ',b,off+i*ent) for i in range(num)]
   h=hs[si];st=b[h[4]:h[4]+h[5]];names=[st[h[0]:].split(b'\0',1)[0].decode() for h in hs];tx=hs[names.index('.text')]
   sym=hs[names.index('.symtab')];ss=hs[sym[6]];strings=b[ss[4]:ss[4]+ss[5]]
   entries={}
   for i in range(sym[4],sym[4]+sym[5],sym[9]):
    n,inf,other,sec,addr,size=struct.unpack_from('<IBBHQQ',b,i)
    name=strings[n:].split(b'\0',1)[0].decode()
    m=re.fullmatch(r'ConfusionTransposeD_[0-9a-f]+_(\d+)',name)
    if m:
     start=tx[4]+addr-tx[3];entries[m[1]]=[size,sha(b[start:start+size])[:16]]
   data[dt]={'bytes':tx[5],'sha':sha(b[tx[4]:tx[4]+tx[5]]),'entries':entries}
  assert len(data)==11
  out[t]={'src':tree,'objects':data}
 return out
def bundle(label):
 groups=tags if label in ['main','hold','spot'] else ['band']
 datasets=['a','b'] if label=='main' else [label] if len(groups)==3 else ['all11','bias','edge','stress']
 out={'checks':{},'rows':{}}
 for t in groups:
  runs=[]
  for s in datasets:
   f=Path(t)/(s+'.json')
   x=read(f)
   assert all(q['bad_bytes']==0 and q['input_unchanged'] and q['gm_guards']=='pass' for q in x.values())
   out['checks'][t+'/'+s]=[len(x),sha(f.read_bytes())]
   runs.append(x)
  if len(groups)==1:continue
  assert all(set(g)==set(runs[0]) for g in runs)
  for k,v in runs[0].items():
   q=out['rows'].setdefault(k,[v['bytes']])
   assert len(q)==groups.index(t)+1 and q[0]==v['bytes']
   vals=[[float(v) for v in r[k]['samples_us']] for r in runs]
   assert all(math.isfinite(a) and a>0 for w in vals for a in w)
   if label=='spot':
    assert len(vals[0])==128
    q.append([round(statistics.mean(vals[0][:40]),6),round(statistics.median(vals[0][-50:]),6)])
   else:
    assert all(len(w)==10 for w in vals)
    med=lambda a:round(statistics.median(a),6)
    q.append([med(sum(vals,[])),*[med(w) for w in vals]] if label=='main' else med(vals[0]))
 return out
arg=sys.argv[1]
o=info() if arg=='elf' else bundle(arg)
send(o)
