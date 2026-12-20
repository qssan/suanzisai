from pathlib import Path as P
import os,hashlib,datetime,zipfile,json,sys
h={}; inv=[]
for d,dirs,files in os.walk('.'):
 dirs[:]=[x for x in dirs if x not in ('archive','.git','verify_local_tmp','__pycache__')]
 for f in files:
  p=P(d)/f;t=p.as_posix()
  if '历史压缩包' in p.parts or t.startswith(('2323/code/','2326/code/','2327/code/','ICT/rotate_turn.py')):
   h[t]=hashlib.sha256(p.read_bytes()).hexdigest();continue
  if p.suffix in ('.zip','.py','.cpp','.h','.gz','.md','.log','.patch','.diff'):
   inv.append([str(datetime.datetime.fromtimestamp(p.stat().st_mtime))[:19],t])
b=P('verify_local_tmp/state.json')
if b.exists():assert json.loads(b.read_text())==h;print('unchanged',len(h));sys.exit()
b.write_text(json.dumps(h));print(len(h))
P('verify_local_tmp/inv').write_text('\n'.join(' '.join(i) for i in sorted(inv)),encoding='utf8')
for _,t in sorted(inv):
 if t.endswith('.zip') and t.startswith(('2323','2326','2327')):
  with zipfile.ZipFile(t) as z: print(_[5:16],t,len(z.namelist()),[x for x in z.namelist() if x.endswith('.zip')][:12])
