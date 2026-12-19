import io,tarfile,json,hashlib,sys
from pathlib import Path
v=Path('/workspace/ctd_v715_hw')
exec((v/'analyze.py').read_text().split("out={'board'")[0])
R=Path('/workspace/ctd_v716_hw')
sha=lambda b:hashlib.sha256(b).hexdigest()
def encode(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
exec((v/'collect.py').read_text().split('def readelf(')[0].split('exec(Path')[0])
src=(v/'collect.py').read_text()
exec(src[src.index('def readelf('):src.index('manifest=read')])
tag=sys.argv[1];c=R/'work'/tag
files={}
def add(n,p):files[n]=p.read_bytes()
def save(t,folder,ref):
 manifest=read(R/(tag+'-manifest.json'))
 src={n:sha((folder/'code'/n).read_bytes()) for n in manifest}
 tree=sha(encode(src));assert len(src)==38
 if ref:assert tree=='eaf2d0f63be3b9f0354e793ed438b90d1689269ff7a07513b437c9fb87c88f34'
 else:assert src==manifest
 files[t+'/hashes.json']=encode(src)
 elfinfo=readelf(folder);files[t+'/elf.json']=encode(elfinfo)
 print(t,tree[:12],{k:elfinfo['float32']['entries'][k]['symbol_bytes'] for k in ['5','8','9','13'] if k in elfinfo['float32']['entries']},elfinfo['int8']['entries']['10']['symbol_bytes'])
 checks={}
 for p in sorted(folder.glob('*.json')):
  if ref and not p.stem.startswith('v716'+tag): continue
  label=p.stem[len('v716'+tag):] if ref else p.stem
  d=read(p)
  assert all(a['bad_bytes']==0 and a['input_unchanged'] and a['gm_guards']=='pass' and a['samples_us'] for a in d.values())
  assert len(d)==len(list((folder/('verify_'+p.stem)).glob('*/spec.txt')))
  files[t+'/'+label+'.json']=encode(d)
  specs={f.parent.name:f.read_text() for f in (folder/('verify_'+p.stem)).glob('*/spec.txt')}
  assert specs.keys()==d.keys()
  files[t+'/'+label+'-specs.json']=encode(specs)
  checks[label]=len(d)
 print(t,sum(checks.values()),len(checks))
 return elfinfo
x=save('base',B,True);y=save(tag,c,False)
print('key5 equal',sum(x[dt]['entries']['5']['sha256']==y[dt]['entries']['5']['sha256'] for dt in x))
if len(sys.argv)>2:quit()
for label in [tag+'-build','measure-'+tag]+(['accept-'+tag,'model-'+tag] if tag!='trial' else []):
 assert (R/(label+'.exit')).read_text().strip()=='0'
 for ext in ['.log','.exit']:add(label+ext,R/(label+ext))
if tag!='trial':
 add('model.json',R/(tag+'-b3-model-check.json'))
for f in ['measure.sh','accept.sh','focus.py','focus.txt','stage.py','model716.sh','collect716.py']:add('drivers/'+f,R/f)
for f in ['hardware_key5715.py','analyze.py','collect.py']:add('drivers/'+f,v/f)
files['sha256.json']=encode({n:sha(b) for n,b in files.items()})
p=R/(tag+'.tar.xz')
with tarfile.open(p,'w:xz') as z:
 for n,b in sorted(files.items()):
  h=tarfile.TarInfo(n);h.size=len(b);z.addfile(h,io.BytesIO(b))
print('frozen',len(files),p.stat().st_size);print(sha(p.read_bytes()))
