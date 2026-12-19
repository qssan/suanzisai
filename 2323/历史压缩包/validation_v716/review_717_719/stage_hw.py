from pathlib import Path
import json,hashlib,shutil,sys,subprocess
R=Path.cwd()
source=Path('/workspace/ctd_v716_hw/work/span/code')
m=json.loads((R/'input.json').read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
def check(p):
 return sha(json.dumps({n:sha((p/n).read_bytes()) for n in m['files']},sort_keys=True,separators=(',',':')).encode())
print('source',check(source),flush=True)
assert check(source)==m['base']
for t in ('base','band','top'):
 code=R/t/'code'
 if t=='base':
  (R/t).mkdir();code.symlink_to(source,target_is_directory=True)
 else:
  for n in m['files']:
   dest=code/n;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(source/n,dest)
  subprocess.run(['patch','--fuzz=0','-p1'],input=m[t+'patch'].encode(),cwd=code,check=True)
  assert check(code)==m[t]
  print(t,check(code),flush=True)
  with (R/(t+'.log')).open('wb') as log:
   subprocess.Popen(['bash','-c','bash build.sh -j4; echo $? > ../build.exit'],cwd=code,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
