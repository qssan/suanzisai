"""V7.16 offline runner. Each candidate starts from the original archive."""
import argparse,csv,difflib,hashlib,json,os,re,shutil,subprocess,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'
PKG=ROOT/'ConfusionTransposeD_2323_v7.16.zip'
SHA='b5f57cee92de1ddef7cd36645601a0e06f8adf2e61d921100884fd52058a1241'
TYPES={0:'uint32_t',1:'uint16_t',27:'uint16_t',2:'int8_t',4:'uint8_t',6:'int16_t',7:'uint16_t',3:'int32_t',8:'uint32_t',9:'int64_t',10:'uint64_t'}
def need(v,msg):
 if not v:raise SystemExit(msg)
def digest(b):return hashlib.sha256(b).hexdigest()
def store(p,v):p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode())
def baseline():
 need(digest(PKG.read_bytes())==SHA,'Wrong V7.16 archive')
 with zipfile.ZipFile(PKG) as z:
  need(z.testzip() is None and len(z.namelist())==38,'Bad archive')
  return {n[5:]:z.read(n) for n in z.namelist()}
def source(code,ref):
 need(code.is_dir() and not code.is_symlink(),'Run new first')
 items=list(code.rglob('*'))
 need(not any(p.is_symlink() for p in items),'No links in the code tree')
 d={p.relative_to(code).as_posix():p.read_bytes() for p in items if p.is_file()}
 need(d.keys()==ref.keys(),'Template mismatch: '+repr(set(d)^set(ref)))
 for n,b in d.items():need(b'\r' not in b and b.endswith(b'\n'),'Line endings: '+n)
 return d
def runspec(a):
 result=[]
 for r in json.loads((ROOT/'training500.json').read_bytes()):
  if a.key and r['key'] not in a.key:continue
  y=r['y_bias'] if a.y is None else a.y
  x=(32 if y==0 else 0) if a.x is None else a.x
  s=[r['name'],r['dtype_id'],int(r['transpose_first']),x,y,a.cores,a.ub]
  for field in ['x_shape','perm','shape_attr']:s.extend([len(r[field]),*r[field]])
  result.append(' '.join(map(str,s)))
 need(result,'No matching rows in training500')
 return result
def main():
 p=argparse.ArgumentParser()
 p.add_argument('action',choices=['new','run','diff'])
 p.add_argument('tag')
 p.add_argument('suite',nargs='?',default='train',choices=['train','raw','high','types','all'])
 p.add_argument('--cores',type=int,default=40)
 p.add_argument('--ub',type=int,default=196608)
 p.add_argument('--x',type=int);p.add_argument('--y',type=int)
 p.add_argument('--key',type=int,nargs='+')
 a=p.parse_args()
 need(re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,45}',a.tag),'Use a simple experiment ID')
 need(0<a.cores<=64 and 32768<=a.ub<=196608 and all(i is None or 0<=i<512 for i in (a.x,a.y)),'Invalid replay parameters')
 ref=baseline()
 project=ROOT/'cases'/a.tag
 code=project/'code'
 if a.action=='new':
  need(not project.exists(),'Already exists, use run or a new tag')
  for n,b in ref.items():
   f=code/n;f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(b)
 d=source(code,ref)
 if a.tag=='base':need(d==ref,'Baseline modified')
 fingerprint=digest(json.dumps({n:digest(b) for n,b in d.items()},sort_keys=True,separators=(',',':')).encode())
 changed=sorted(n for n in d if ref[n]!=d[n])
 patch=''.join(''.join(difflib.unified_diff(ref[n].decode().splitlines(True),d[n].decode().splitlines(True),'a/'+n,'b/'+n)) for n in changed)
 (project/'changes.patch').write_bytes(patch.encode())
 store(project/'manifest.json',dict(tag=a.tag,baseline=SHA,tree_sha256=fingerprint,changed=changed,patch_sha256=digest(patch.encode())))
 print(a.tag,fingerprint,len(changed),'changed',flush=True)
 if a.action!='run':return
 cxx=os.environ.get('CXX') or shutil.which('g++') or 'C:/msys64/ucrt64/bin/g++.exe'
 need(shutil.which(cxx) or Path(cxx).is_file(),'Set CXX to a g++ executable')
 env=os.environ.copy()
 env['PATH']=str(Path(shutil.which(cxx) or cxx).parent)+os.pathsep+env.get('PATH','')
 variant=('_c%d_ub%d_x%s_y%s'%(a.cores,a.ub,a.x,a.y))+('' if not a.key else '_k'+'-'.join(map(str,a.key)))
 folder=project/'results'/fingerprint[:12]/(a.suite+variant)
 folder.mkdir(parents=True,exist_ok=True)
 receipt=dict(source=fingerprint,params=vars(a),complete=False,passed=[])
 store(folder/'result.json',receipt)
 def launch(name,src,opts=(),args=(),out=None):
  exe=folder/(name+('.exe' if os.name=='nt' else '.bin'))
  rel=lambda t:os.path.relpath(t,WORK)
  cmd=[cxx,'-O3','-std=c++17','-DCTD_SOFT_MOCK','-I'+rel(code),'-I.','-Imock_inc','-I'+rel(folder),*opts,rel(ROOT/src),'-o',rel(exe)]
  path=folder/(name+'.build.log')
  with path.open('wb') as f:
   rc=subprocess.run(cmd,cwd=WORK,env=env,stdout=f,stderr=subprocess.STDOUT)
  need(rc.returncode==0,'Compile failed, see '+str(path))
  out=out or folder/(name+'.log')
  with out.open('wb') as outlog,(folder/(name+'.err')).open('wb') as err:
   rc=subprocess.run([str(exe),*map(rel,args)],cwd=WORK,env=env,stdout=outlog,stderr=err)
  need(rc.returncode==0,'Failure: '+name+' see '+str(folder))
  receipt['passed'].append(name)
  store(folder/'result.json',receipt)
  print(name,'ok',flush=True)
 if a.suite in ('train','all'):
  specs=runspec(a)
  inp=folder/'replay.txt'
  inp.write_bytes(('\n'.join(specs)+'\n').encode())
  out=folder/'replay.csv'
  launch('replay','work/replay500.cpp',args=[str(inp)],out=out)
  with out.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
  need([r['name'] for r in rows]==[s.split()[0] for s in specs],'Replay count or names mismatch')
  receipt['replayed']=len(rows)
  expected={r['name']:r['key'] for r in json.loads((ROOT/'training500.json').read_bytes())}
  receipt['key_changes_vs_500']=[r['name'] for r in rows if int(r['key'])!=expected[r['name']]]
  print(len(rows),'executed,',len(receipt['key_changes_vs_500']),'route differences')
 if a.suite in ('raw','all'):
  subprocess.run([sys.executable,str(ROOT/'raw/make_v716_raw_model.py'),str(code/'op_kernel/confusion_transpose_d.cpp'),str(folder/'body.inc')],check=True)
  for t in ['direct','short']:
   launch(t,'raw/'+t+'.cpp',['-DRAW_BODY_INC="body.inc"'],[str(ROOT/'raw/bench_210.txt')] if t=='direct' else [])
 if a.suite in ('high','all'):
  for t in ['regression','extended','stratified']:launch(t,'work/'+t+'.cpp')
 if a.suite in ('types','all'):
  for t,ty in TYPES.items():launch('dtype'+str(t),'work/dtype_specialized.cpp',['-DCTD_TEST_DTYPE='+str(t),'-DDTYPE_X='+ty])
 need(source(code,ref)==d,'Sources changed during run')
 receipt['complete']=True
 store(folder/'result.json',receipt)
 print(folder.relative_to(ROOT))
if __name__=='__main__':main()
