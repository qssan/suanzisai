from pathlib import Path
import io,json,zipfile,csv,hashlib,difflib,re,collections
R=Path(__file__).resolve().parent
D=R/'round4'
D.mkdir(exist_ok=True)
h=lambda b:hashlib.sha256(b).hexdigest()
def tree(src):return h(json.dumps({n:h(b) for n,b in src.items()},sort_keys=True,separators=(',',':')).encode())
def store(out,items):
 with zipfile.ZipFile(out,'w') as w:
  for n,v in sorted(items.items()):
   i=zipfile.ZipInfo(n,(2026,12,15,0,0,0));i.compress_type=zipfile.ZIP_DEFLATED
   w.writestr(i,v)
with zipfile.ZipFile(R/'Gemini_2323_Round3.zip') as z:
 files={n:z.read(n) for n in z.namelist() if n.startswith(('work/','raw/')) or n in ('ConfusionTransposeD_2323_v7.16.zip','training500.json','baseline_500.csv','PROFILES.csv','package.json','sweep.py','day.py','audit.py','families.py','large_proxy.txt','roofline.py','roofline500.csv','strata.json','v718_source_only.zip')}
with zipfile.ZipFile(io.BytesIO(files['ConfusionTransposeD_2323_v7.16.zip'])) as z:
 base={n[5:]:z.read(n) for n in z.namelist()}
def patch(data,patch):
 out=dict(data)
 for part in patch.decode().split('--- a/')[1:]:
  n,part=part.split('\n',1)
  assert n in ('op_host/confusion_transpose_d_tiling.cpp','op_kernel/confusion_transpose_d.cpp','op_kernel/confusion_transpose_d.h')
  assert part.startswith('+++ b/'+n+'\n')
  a=out[n].decode().splitlines(True);p=0;b=[]
  for m in re.split('(?m)^@@ ',part)[1:]:
   idx=int(m.split(',')[0].split()[0][1:])-1
   assert idx>=p
   b+=a[p:idx];p=idx
   for s in m.splitlines(True)[1:]:
    if s[0] in ' -':
     assert a[p]==s[1:],(n,p,s[:60]);p+=1
    if s[0] in ' +':b.append(s[1:])
    assert s[0] in '+- '
  out[n]=''.join(b+a[p:]).encode()
 return out
with zipfile.ZipFile(Path.home()/'Downloads/validation_v719_gemini.zip') as z:
 prefix='validation_v719_gemini/cases/'
 cases={};reviewed={}
 for path in z.namelist():
  if not path.startswith(prefix) or not path.endswith('/changes.patch'):continue
  tag=path.split('/')[-2]
  assert re.fullmatch('[A-Za-z0-9_]+',tag)
  meta=json.loads(z.read(prefix+tag+'/manifest.json'))
  buf=z.read(path);assert h(buf)==meta['patch_sha256']
  try:src=patch(base,buf)
  except Exception as e:print(tag,repr(e));continue
  assert tree(src)==meta['tree_sha256'],tag
  assert len(src)==38 and all(b'\r' not in b and b.endswith(b'\n') for b in src.values())
  if src!=base:cases[tag]=src
  if tag=='C_TOP':
   assert all(z.read(prefix+tag+'/code/'+n)==b for n,b in src.items())
 print('verified',len(cases),'distinct',len(set(map(tree,cases.values()))))
def combine(tags):
 d=dict(base)
 edits=collections.defaultdict(list)
 for tag in tags:
  for n,v in cases[tag].items():
   if v==base[n]:continue
   a=base[n].splitlines(True);b=v.splitlines(True)
   for op,i,j,k,l in reversed(difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes()):
    if op=='equal':continue
    edits[n].append((i,j,b[k:l]))
 for n,q in edits.items():
  a=base[n].splitlines(True);last=len(a)
  for i,j,repl in sorted(q,reverse=True):
   assert j<=last
   a[i:j]=repl;last=i
  d[n]=b''.join(a)
 return d
with zipfile.ZipFile(Path.home()/'Downloads/validation_v717_gemini.zip') as z:
 for n in z.namelist():
  if n.endswith('.patch') and '/patches/' in n:
   t=Path(n).stem
   x={k:z.read('validation_v717_gemini/candidates/'+t+'/code/'+k) for k in base}
   assert all(k in ('op_host/confusion_transpose_d_tiling.cpp','op_kernel/confusion_transpose_d.cpp','op_kernel/confusion_transpose_d.h') for k in x if x[k]!=base[k])
   cases[t]=x
factors=['G05A','G08D','G09B','H08B']
for k in range(1,16):
 bits=f'{k:04b}';cases['M'+bits]=combine([t for t,b in zip(factors,bits) if b=='1'])
assert cases['M1111']==cases['C_TOP']
parts={};meta={}
for tag,d in cases.items():
 names=sorted(n for n in d if d[n]!=base[n])
 meta[tag]={'tree':tree(d),'changed':names}
 for n in names:
  assert b'jt_' not in d[n] and b'@113.47.' not in d[n]
  parts[tag+'/'+n]=d[n]
parts['manifest.json']=(json.dumps(meta,indent=1,sort_keys=True)+'\n').encode()
o=io.BytesIO();store(o,parts);files['sources.zip']=o.getvalue()
if (D/'BRIEF.md').is_file():
 jobs=[]
 for l in (D/'BRIEF.md').read_text(encoding='utf8').splitlines():
  if re.match(r'^\| [A-Z][0-9][0-9] ',l):
   tag,name,*targets=[s.strip() for s in l.strip('|').split('|')]
   assert len(targets)==4
   for c,target in zip('ABCD',targets):jobs.append([tag+c,name,target])
 stream=io.StringIO();w=csv.writer(stream,lineterminator='\n');w.writerow(['id','theme','deliverable']);w.writerows(jobs)
 files['QUEUE.csv']=stream.getvalue().encode();print('queue',len(jobs))
for n in ('BRIEF.md','rebuild.py','challenge.py','matrix.py','RUN.md'):
 if (D/n).is_file():files[n]=(D/n).read_bytes()
files['KIT_SHA256.txt']=''.join(h(v)+'  '+n+'\n' for n,v in sorted(files.items())).encode()
for n,b in files.items():
 p=D/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
out=R/'Gemini_2323_Round4.zip';store(out,files)
with zipfile.ZipFile(out) as z:assert z.testzip()==None
print(len(files),out.stat().st_size,h(out.read_bytes()))
