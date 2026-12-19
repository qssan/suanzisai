import hashlib,json,zipfile,shutil,subprocess,zlib
from pathlib import Path
R=Path(__file__).resolve().parent;W=R/'work'; G=R/'gemini'
sha=lambda b:hashlib.sha256(b).hexdigest()
enc=lambda x:json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def paths(root):return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}
def fingerprint(d):return sha(enc({n:sha(b) for n,b in d.items()}))
def load(v):
 z=zipfile.ZipFile(R.parent/('ConfusionTransposeD_2323_v7.'+v+'.zip'))
 assert z.testzip() is None and len(z.namelist())==38
 return {n[5:]:z.read(n) for n in z.namelist()}
base=load('14');cur=load('15');cpp='op_kernel/confusion_transpose_d.cpp'
assert fingerprint(base)=='eaf2d0f63be3b9f0354e793ed438b90d1689269ff7a07513b437c9fb87c88f34'
def stage(tag,d):
 assert d.keys()==base.keys() and all(b'\r' not in b and b.endswith(b'\n') for b in d.values())
 for n,b in d.items():
  p=W/tag/'code'/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
 assert paths(W/tag/'code')==d
 print(tag,fingerprint(d)[:12])
def payload(tag,d):
 import difflib
 delta={}
 for n,b in d.items():
  if b==base[n]:continue
  a=base[n].decode().splitlines(True);s=b.decode().splitlines(True)
  delta[n]=[(i,j,''.join(s[u:v])) for op,i,j,u,v in difflib.SequenceMatcher(a=a,b=s,autojunk=False).get_opcodes() if op!='equal']
 obj=[tag,{n:sha(v) for n,v in base.items()},delta,fingerprint(d)]
 (R/(tag+'.z')).write_bytes(zlib.compress(enc(obj),9))
if __name__=='__main__':
 assert paths(R.parent/'code')==cur
 f=Path('C:/Users/LENOVO/Downloads/validation_v716_gemini.zip')
 shutil.copyfile(f,R/'gemini-original.zip')
 shutil.copyfile(f.with_name('report_v716.md'),R/'report_v716.md')
 with zipfile.ZipFile(f) as z:
  assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==130
  for n in z.namelist():
   assert n.startswith('validation_v716_gemini/') and '..' not in n and ':' not in n
   p=G/n.split('/',1)[1];assert G.resolve() in p.resolve().parents
   p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(z.read(n))
 m=json.loads((G/'results/candidate_fingerprints.json').read_text())
 stage('base',base);stage('trial',base)
 for k,folder,patch in zip([8,9,10],sorted((G/'candidates').iterdir()),sorted((G/'patches').glob('*.patch'))):
  d=paths(folder)
  assert [n for n in d if d[n]!=base[n]]==[cpp] and sha(patch.read_bytes())==m['patches'][patch.name]['sha256']
  stage('k'+str(k),d)
  subprocess.run(['C:/Program Files/Git/usr/bin/patch.exe','--batch','--fuzz=0','-p2'],cwd=W/'trial/code',input=patch.read_bytes(),check=True)
 trial=paths(W/'trial/code');payload('trial',trial);print('trial combined',fingerprint(trial))
 for n in ['mock_inc','mock_ascend.hpp','dtype_specialized.cpp','extended.cpp','regression.cpp','stratified.cpp','stratified-cases.txt']:
  src=R.parent/'validation_v715/work'/n
  if src.is_dir():shutil.copytree(src,W/n,dirs_exist_ok=True)
  else:shutil.copyfile(src,W/n)
