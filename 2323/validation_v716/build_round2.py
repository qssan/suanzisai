from pathlib import Path
import hashlib,zipfile,json,csv,io,re,sys
r=Path(__file__).resolve().parent
out=r/'Gemini_2323_Round2.zip'
kit=r/'round2'
def sha(b):return hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(r/'Gemini_2323_V716_Day1.zip') as z:
 assert z.testzip() is None
 items={n:z.read(n) for n in z.namelist() if n not in ('TASKS.csv','START_HERE.md','package.json')}
for f in ['START_HERE.md','PROJECTS.md','campaign.py']:items[f]=(kit/f).read_bytes()
items['package.json']=(r/'package.json').read_bytes()
p=json.loads(items['package.json'])
assert p['judge']['score']==52.34 and sha(items[p['name']])==p['sha256']
for v in ('9','14'):
 n=f'ConfusionTransposeD_2323_v7.{v}.zip'
 b=(r.parent/n).read_bytes()
 with zipfile.ZipFile(io.BytesIO(b)) as z:assert len(z.namelist())==38 and z.testzip() is None
 items['history/'+n]=b
q=io.StringIO()
w=csv.writer(q,lineterminator='\n');w.writerow(['wave','id','project','experiment','start','replay'])
ids=[]
for l in items['PROJECTS.md'].decode().splitlines():
 if l.startswith('### G'):g,project=l[4:].split(' · ',1)
 if re.match(r'^- [A-D] ',l):
  tag=g+l[2];ids.append(tag);k=int(g[1:])
  w.writerow([(k+3)//4,tag,project,l[4:],'python day.py new '+tag if k<=18 else 'evidence/'+tag+'/src','python day.py run '+tag+' train' if k<=18 else 'python campaign.py'])
assert ids==[f'G{i:02}{a}' for i in range(1,25) for a in 'ABCD']
items['COMMANDS.csv']=q.getvalue().encode()
items['templates/record.json']=b'{"state":"wip","hypothesis":"","command":"","finding":""}\n'
items['KIT_SHA256.txt']=''.join(sha(b)+'  '+n+'\n' for n,b in sorted(items.items())).encode()
with zipfile.ZipFile(out,'w') as z:
 for n,b in sorted(items.items()):
  f=zipfile.ZipInfo(n,(2026,12,14,0,0,0));f.create_system=3;f.external_attr=0o100644<<16
  z.writestr(f,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None and set(z.namelist())==set(items)
 assert not any('717' in n or 'holdout' in n or n.startswith('/') or '..' in n for n in items)
 print('OK',len(items),len(ids),out.stat().st_size,sha(out.read_bytes()))
