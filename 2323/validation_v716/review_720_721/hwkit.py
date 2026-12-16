from restore import *
import tarfile,tempfile,sys,subprocess
p=r.parent
scripts=p.parent/'validation_v713/hardware-scripts'
src=sources()
for t in ('Direct32','DirectCore','WideCore'):
 src[t]={n:(p/'round4/cases'/t/'code'/n).read_bytes() for n in orig}
tags={'base':'base','top':'M1111','simple':'M1110','t20':'M1110_T02a','c21':'V21_CHAMP32K','small':'V21_CHAMP16K','fast':'Direct32','core':'DirectCore'}
tags['wide']='WideCore'
bundle={};config={'files':sorted(orig),'tags':tags}
for k,t in tags.items():
 config[k]=tree(src[t])
 bundle[k+'.patch']=diff(src[t])
bundle['input.json']=json.dumps(config,sort_keys=True).encode()
for fname in ['hardware77','hardware_edge','hardware500','hardware_bias78','hardware_stress79','hardware_re78','hardware_holdout713','hardware_all11_713']:
 f=next(scripts.rglob(fname+'.py'))
 bundle[f.name]=b''.join(l for l in f.read_bytes().splitlines(True) if b'sys.path.insert(' not in l)
bundle['spot.txt']=(p/'review_717_719/spot.txt').read_bytes()
bundle['spot.py']=b"""import inspect,re,sys
import hardware500
import hardware77 as hw
from pathlib import Path
source=inspect.getsource(hw.main)
source=re.sub(r'\\b15\\b','128',source).replace('records[i*128+5:(i+1)*128]','records[i*128:(i+1)*128]')
exec(source,hw.__dict__)
names=set(Path('spot.txt').read_text().splitlines())
items=[q for q in hw.cases() if q[0] in names]
assert len(items)==len(names)==104
hw.cases=lambda:items
hw.main()
"""
bundle['run.py']=b"""import json,subprocess,sys,pathlib,hashlib,zipfile
from pathlib import Path
p=Path.cwd()
spec=json.loads(Path('input.json').read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
def ck(folder):
 return sha(json.dumps({n:sha((folder/n).read_bytes()) for n in spec['files']},sort_keys=True,separators=(',',':')).encode())
def build(t):
 c=p/t/'code'
 if c.exists() and (c.parent/'built').exists():
  assert ck(c)==spec[t]
  return
 if not c.exists():
  c.mkdir(parents=True)
  if Path('base.zip').is_file():
   with zipfile.ZipFile('base.zip') as z:
    assert all(k.startswith('code/') and '..' not in k for k in z.namelist()) and len(z.namelist())==38
    for name in spec['files']:
     dest=c/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read('code/'+name))
  else:
   b=Path('/workspace/ctd_v716_hw/work/span/code')
   assert ck(b)==spec['base']
   for name in spec['files']:
    dest=c/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((b/name).read_bytes())
  assert ck(c)==spec['base']
  if t!='base':subprocess.run(['patch','-p1','--fuzz=0'],input=Path(t+'.patch').read_bytes(),cwd=c,check=True)
 assert ck(c)==spec[t]
 with Path(t+'.log').open('w') as f:subprocess.run(['bash','build.sh','-j4'],cwd=c,check=True,stdout=f,stderr=subprocess.STDOUT)
 assert ck(c)==spec[t]
 (c.parent/'built').write_text(spec[t])
 print('built',t,flush=True)
tests=dict(a='hardware500',b='hardware500',hold='hardware_holdout713',spot='spot',all11='hardware_all11_713',stress='hardware_stress79',bias='hardware_bias78',edge='hardware_re78')
tags=sys.argv[1:]
assert tags and all(t in spec['tags'] for t in tags)
for t in tags:build(t)
for s in ['a','b','hold','spot','all11','bias','edge','stress']:
 for t in tags[::-1] if s in ('b','spot') else tags:
  out=p/t/(s+'.json')
  if not out.is_file():subprocess.run([sys.executable,tests[s]+'.py',str(p/t),s],check=True)
  q=json.loads(out.read_bytes());assert len(q)>0 and all(v['bad_bytes']==0 and v['input_unchanged'] and v['gm_guards']=='pass' for v in q.values())
  print(s,t,len(q),sha(out.read_bytes()),flush=True)
"""
bundle['extract.py']=(p/'review_717_719/board_extract.py').read_bytes().replace(b"tags=['base','top','band']",b"tags=sys.argv[2:]").replace(b"else ['band']",b"else [tags[0]]").replace(b"if len(groups)==3",b"if len(groups)>1")
bundle['base.zip']=(p/'round4/ConfusionTransposeD_2323_v7.16.zip').read_bytes()
for n,b in bundle.items():
 if n.endswith('.py'):compile(b,n,'exec')
for full in [False,True]:
 with tarfile.open(r/('hw_full.tar.gz' if full else 'hw_light.tar.gz'),'w:gz') as tar:
  for n,b in bundle.items():
   if n=='base.zip' and not full:continue
   info=tarfile.TarInfo(n);info.size=len(b);tar.addfile(info,io.BytesIO(b))
print('staged',[(f.name,f.stat().st_size) for f in r.glob('hw*.tar.gz')])
