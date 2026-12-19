# On the development board, with the V7.14 frozen source and V7.15 staging dirs.
from pathlib import Path
import sys,tarfile,io,json,hashlib,re,struct
exec(Path('analyze.py').read_text().split("out={'board'")[0])
sha=lambda b:hashlib.sha256(b).hexdigest()
def encode(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def readelf(folder):
 v=elf(folder)
 assert len(v)==11,(folder,len(v))
 for p in (folder/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d').glob('*.json'):
  dt=read(p)['supportInfo']['inputs'][0]['dtype'];b=p.with_suffix('.o').read_bytes()
  off=struct.unpack_from('<Q',b,40)[0];ent,num,si=struct.unpack_from('<HHH',b,58)
  hs=[struct.unpack_from('<IIQQQQIIQQ',b,off+i*ent) for i in range(num)]
  h=hs[si];st=b[h[4]:h[4]+h[5]];names=[st[h[0]:].split(b'\0',1)[0].decode() for h in hs];tx=hs[names.index('.text')]
  v[dt]['text_sha256']=sha(b[tx[4]:tx[4]+tx[5]])
 return v
manifest=read(R/'source-manifests.json')
def check(tag):
 folder=B if tag=='baseline' else R/'work'/tag
 src={n:sha((folder/'code'/n).read_bytes()) for n in manifest[tag]}
 assert src==manifest[tag],(tag,[n for n in src if src[n]!=manifest[tag][n]])
 return {'tree':sha(encode(src)),'elf':readelf(folder)}
group=sys.argv[1]
tags={'prior':['c01','c02','fold','split','mix'],'safe':['fold_safe','mix_safe','stripe_safe'],'final':['dense_safe']}[group]
base={'prior':('v715','final715'),'safe':('safe',),'final':('dense',)}[group]
bundle={}
def add(name,b):
 assert name not in bundle
 bundle[name]=b
meta={'board':'Ascend910B2','toolchain':'CANN 9.1.0','baseline':check('baseline')}
for tag in tags:
 meta[tag]=check(tag)
 assert (R/(tag+'-build.exit')).read_text().strip()=='0'
 add(tag+'/build.exit',b'0\n')
 add(tag+'/build.log',(R/(tag+'-build.log')).read_bytes())
 print(tag,meta[tag]['tree'][:12],meta[tag]['elf']['float32']['entries']['5']['symbol_bytes'])
for tag in tags+['baseline']:
 folder=B if tag=='baseline' else R/'work'/tag
 runs={}
 for p in sorted(folder.glob('*.json')):
  if tag=='baseline' and not p.stem.startswith(base):continue
  d=read(p)
  if not d or 'bad_bytes' not in next(iter(d.values())):continue
  assert all(x['bad_bytes']==0 and x['input_unchanged'] and x['gm_guards']=='pass' and x['samples_us'] for x in d.values())
  add(tag+'/'+p.name,p.read_bytes())
  runs[p.stem]=len(d)
 meta[tag]['checks']=runs
 print(tag,sum(runs.values()),len(runs))
for lab in dict(prior=['initial-run','key5-run','tuned-run','mix-run'],safe=['safe-run'],final=['dense-run','dense-model'])[group]:
 for ext in ('.exit','.log'):
  p=R/(lab+ext)
  if ext=='.exit':assert p.read_text().strip()=='0',lab
  add(p.name,p.read_bytes())
if group=='final':
 add('b3.json',(R/'dense-b3-model-check.json').read_bytes())
 for p in [R/'hardware_key5715.py',R/'hardware_edges715.py',R/'native-key5-cases.json',R/'run-safe.sh',R/'run-dense.sh',R/'run-b3.sh',R/'analyze.py',R/'collect.py',Path('/workspace/ctd_v714_hw/analyze714.py')]+[Path('/workspace/ctd_v78_hw')/(n+'.py') for n in ['hardware77','hardware500','hardware_stress79','hardware_bias78','hardware_re78']]+[Path('/workspace/ctd_v713_hw')/(n+'.py') for n in ['hardware_all11_713','hardware_holdout713','hardware_coldfinal713']]:
  add('drivers/'+p.name,p.read_bytes())
add('meta.json',encode(meta))
add('manifest.json',encode({k:sha(v) for k,v in bundle.items()}))
dst=R/(group+'.tar.xz')
with tarfile.open(dst,'w:xz',preset=6) as f:
 for name,b in sorted(bundle.items()):
  h=tarfile.TarInfo(name);h.size=len(b);f.addfile(h,io.BytesIO(b))
print('FROZEN',dst.name,dst.stat().st_size)
print(sha(dst.read_bytes()))
