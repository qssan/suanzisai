from restore import *
import re,tarfile
p=r.parent
old=p/'review_717_719'
blob={}
def add(n,b):
 assert n not in blob and not n.startswith('/') and '..' not in n.split('/')
 if n.endswith(('.txt','.md','.csv','.json','.sh','.cpp','.py','.patch','.log')):
  assert not re.search(rb'jt_[0-9A-F]{16}|BEGIN (?:OPENSSH|RSA) PRIVATE KEY|(?:passw[o]rd|token)\s*=[^=]',b,re.I),n
 blob[n]=b
def include(f):add(f.relative_to(p).as_posix(),f.read_bytes())
include(p/'Review_717_721.md')
for d1 in (r,old):
 for mask in ('*.csv','hw_*.json'):
  for f in d1.glob(mask):include(f)
for f in old.glob('*.py'):
 if f.name in ('board_stats.py','grid_probe.py','board_extract.py','summarize.py'):include(f)
for n in ('audit_inputs.py','restore.py','direct_rect.py','equiv.cpp','wide.py','compare.py','summaries.py','tile_stats.py','index720.json','index721.json','hw_full.tar.gz'):include(r/n)
for f in (r/'model').glob('*'):
 if f.suffix in ['.sh','.py']:include(f)
for f in r.glob('*.log'):
 b=f.read_bytes()
 if b.startswith(b'\xff\xfe'):b=b.decode('utf16').encode()
 if b'\x00' in b:b=b.decode('utf-16-le').encode()
 add('review_720_721/'+f.name,b.replace(b'\r\n',b'\n'))
for n in ('baseline_500.csv','training500.json','large_proxy.txt'):include(p/'round4'/n)
with tarfile.open(r/'hw_full.tar.gz') as a:
 m=json.load(a.extractfile('input.json'))
 for k,t in m['tags'].items():
  b=a.extractfile(k+'.patch').read()
  assert tree(apply(b))==m[k]
  if k!='base':add('patches/'+t+'.patch',b)
  if k in ('base','top'):continue
  project=p/'round4/cases'/t
  folder=next((project/'results').rglob('result.json')).parent
  js=json.loads((folder/'result.json').read_bytes())
  assert js['complete'] and len(js['passed'])==17
  for f in folder.iterdir():
   if f.name=='replay.csv' or f.name.endswith('.log') and f.stat().st_size>0:
    add('local/'+t+'/'+f.name,f.read_bytes())
  add('local/'+t+'/suite.json',(json.dumps({k:js[k] for k in ('complete','passed','key_changes_vs_500','replayed')},indent=1)+'\n').encode())
for t in ['base','M1111','T02a','EvalBand','Direct32','DirectCore','WideCore']:
 for folder in ['runs','neighbors']:
  for f in (p/'round4'/folder/t).glob('*/*/*'):
   if not (f.name.endswith('.csv.gz') or f.suffix=='.json'):continue
   if folder=='neighbors' and ('_1024_20261215.' not in f.name if t in ('DirectCore','Direct32','WideCore') else '_256_20261215.' not in f.name):continue
   include(f)
for t in ['EvalBand','T02a']:
 f=p/'round4/cases'/t/'changes.patch'
 assert tree(apply(f.read_bytes()))==json.loads((f.parent/'manifest.json').read_bytes())['tree_sha256']
 add('patches/'+t+'.patch',f.read_bytes())
for t in ('WideCore','DirectCore','Direct32'):
 assert sum(n.startswith('round4/runs/'+t+'/') and n.endswith('.csv.gz') for n in blob)==580
 assert sum(n.startswith('round4/neighbors/'+t+'/') and n.endswith('.csv.gz') for n in blob)==16
add('INDEX_SHA256.txt',''.join(f'{h(b)}  {n}\n' for n,b in sorted(blob.items())).encode())
out=p/'2323_Review_717_721.zip'
with zipfile.ZipFile(out,'w',8,compresslevel=5) as z:
 for n,b in sorted(blob.items()):z.writestr(n,b)
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None and len(z.namelist())==len(blob)
 assert all(z.read(n)==b for n,b in blob.items())
print(out.name,len(blob),out.stat().st_size,h(out.read_bytes()))
