"""Rebuild a single reviewed candidate and replay deterministic geometry shards.
No device access. Requires Python 3.10+ and g++ with C++17.
"""
import argparse,csv,gzip,hashlib,io,json,os,re,shutil,subprocess,sys,zipfile
from pathlib import Path
import day
R=Path(__file__).resolve().parent
W=R/'work'
def require(ok,reason):
 if not ok:raise SystemExit(reason)
def h(b):return hashlib.sha256(b).hexdigest()
def put(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_bytes((json.dumps(d,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode())
def fingerprint(src):
 return h(json.dumps({k:h(v) for k,v in src.items()},sort_keys=True,separators=(',',':')).encode())
def check():
 for s in (R/'KIT_SHA256.txt').read_text('utf8').splitlines():
  sha,n=s.split('  ',1)
  require(h((R/n).read_bytes())==sha,'changed kit input: '+n)
 print('kit files verified')
def init(a):
 require(re.fullmatch('G(0[1-9]|1[0-8])[A-D]',a.tag),'Use import only for G01A to G18D')
 target=R/'cases'/a.tag
 require(not target.exists(),'Already imported, review existing source or use run')
 files=day.baseline()
 with zipfile.ZipFile(R/'v718_source_only.zip') as z:
  manifest=json.loads(z.read('manifest.json'))[a.tag]
  for n in manifest['changed']:
   require(n in files and n.endswith(('.cpp','.h')),'unexpected source')
   files[n]=z.read(a.tag+'/'+n)
  require(fingerprint(files)==manifest['tree'],'candidate tree mismatch')
 for n,b in files.items():
  f=target/'code'/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
 subprocess.run([sys.executable,str(R/'day.py'),'diff',a.tag],check=True)
 print('Read cases/'+a.tag+'/changes.patch before running. Source import only.')
def prepare(a,folder,code,mode):
 exe=folder/('bench.exe' if os.name=='nt' else 'bench')
 cxx=os.getenv('CXX') or shutil.which('g++') or 'C:/msys64/ucrt64/bin/g++.exe'
 env=os.environ.copy()
 env['PATH']=str(Path(shutil.which(cxx) or cxx).parent)+os.pathsep+env.get('PATH','')
 def rel(p):return os.path.relpath(p,W)
 cmd=[cxx,'-std=c++17','-O3','-DCTD_SOFT_MOCK','-I'+rel(code),'-I.','-Imock_inc','-I'+rel(folder)]
 if mode=='raw':
  subprocess.run([sys.executable,str(R/'raw/make_v716_raw_model.py'),str(code/'op_kernel/confusion_transpose_d.cpp'),str(folder/'body.inc')],check=True)
  cmd+=['-DRAW_BODY_INC="body.inc"']
 cmd +=[rel(R/('raw/raw_sweep.cpp' if mode=='raw' else 'work/replay500.cpp')),'-o',rel(exe)]
 with (folder/'build.log').open('wb') as f:
  rc=subprocess.run(cmd,cwd=W,env=env,stdout=f,stderr=subprocess.STDOUT)
 require(rc.returncode==0,'compile failed, see '+str(folder/'build.log'))
 return exe,env
def inputs(family,profile,amount):
 from families import make
 row=PROFILES[profile]
 seed=71600000+family*1009+profile*7919
 cases=make(family,seed,amount)
 require(len(cases)==amount,'wrong number of cases')
 names=[];lines=[]
 for i,r in enumerate(cases):
  name=f'F{family:02}P{profile:02}_{i:04}'
  names.append(name)
  x,y=[row[k] if row[k]!=-1 else r[k+'_bias'] for k in ('x','y')]
  v=[name,r['dtype_id'],int(r['transpose_first']),x,y,row['cores'],row['ub']]
  for n in ('x_shape','perm','shape_attr'):v.extend([len(r[n]),*r[n]])
  lines.append(' '.join(map(str,v)))
 return names,('\n'.join(lines)+'\n').encode()
PROFILES=[dict(cores=c,ub=u,x=x,y=y) for c,u,x,y in (
 (40,196608,0,0),(40,196608,0,32),(48,196608,32,511),(1,196608,511,32),
 (48,32768,511,0),(40,32768,0,511),(1,32768,32,32),(8,65536,31,33),
 (20,131072,1,255),(48,196608,-1,-1),(40,196608,-1,-1),(1,98304,-1,-1))]
def run(a):
 from families import FAMILIES
 require(a.tag and re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_-]{0,45}',a.tag),'missing or invalid tag')
 code=R/'cases'/a.tag/'code';ref=day.baseline();d=day.source(code,ref)
 require(a.tag!='base' or d==ref,'baseline drift')
 tree=fingerprint(d)
 if a.tag!='base':require(d!=ref,'no change from base')
 require(1<=a.n<=2048 and all(1<=i<=24 for i in a.families) and all(0<=i<12 for i in a.profiles),'invalid range')
 require(len(set(a.families))==len(a.families) and len(set(a.profiles))==len(a.profiles),'duplicate IDs')
 work=R/'runs'/a.tag/tree[:16]/a.mode
 work.mkdir(exist_ok=True,parents=True)
 exe=None
 kit=h((R/'KIT_SHA256.txt').read_bytes())
 done=skipped=bad=executed=routed=0
 sequence=([-1] if a.train else [0] if a.large else [-1,0,*a.families] if a.complete else a.families)
 for fid in sequence:
  fixed=fid<=0
  family=max(0,fid)
  for pr in ([0] if fixed else a.profiles):
   if fid<0:
    name='train500'
    b=('\n'.join(day.runspec(argparse.Namespace(x=None,y=None,key=None,ub=196608,cores=40)))+'\n').encode()
    names=[s.split()[0] for s in b.decode().splitlines()]
   elif fid==0:
    name='large_proxy'
    b=(R/'large_proxy.txt').read_bytes()
    names=[s.split()[0] for s in b.decode().splitlines()]
   else:
    name=f'F{family:02}P{pr:02}N{a.n}'
    names,b=inputs(family,pr,a.n)
   out=work/(name+'.csv.gz');meta=work/(name+'.json')
   record=dict(tag=a.tag,source=tree,mode=a.mode,kit=kit,profile=None if fixed else pr,
               platform=name if fixed else PROFILES[pr],
               family=family,group=FAMILIES.get(family,name),attempted=len(names),input_sha256=h(b))
   if meta.is_file() and out.is_file() and not a.force:
    old=json.loads(meta.read_bytes())
    if old.get('ok') and all(old.get(k)==v for k,v in record.items()) and old.get('output_sha256')==h(out.read_bytes()):
     skipped+=1;continue
   if exe is None:exe,env=prepare(a,work,code,a.mode)
   inp=work/'current.txt';inp.write_bytes(b)
   rc=subprocess.run([str(exe),os.path.relpath(inp,W)],cwd=W,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
   rows=list(csv.DictReader(io.StringIO(rc.stdout.decode('utf8',errors='replace'))))
   ok=rc.returncode==0 and [r.get('name') for r in rows]==names and all(None not in r and None not in r.values() for r in rows)
   if a.mode=='raw':ok=ok and all(r.get('executed') in ('0','1') for r in rows)
   passed=sum(int(r.get('executed',1)) for r in rows)
   routed+=len(rows);executed+=passed
   out.write_bytes(gzip.compress(rc.stdout,compresslevel=6,mtime=0))
   record.update(ok=ok,completed=len(rows),executed=passed,skipped=len(rows)-passed,exit=rc.returncode,output_sha256=h(out.read_bytes()))
   if not ok:
    bad+=1
    (work/(name+'.failed.txt')).write_bytes(b)
    (work/(name+'.stderr')).write_bytes(rc.stderr)
    print('FAIL',name,'completed',len(rows),flush=True)
   else:done+=1
   put(meta,record)
   if bad>=a.max_fail:break
  if bad>=a.max_fail:break
 require(day.source(code,ref)==d,'source changed while testing')
 print(a.tag,tree[:16],a.mode,'new shards',done,'cached',skipped,'failed',bad,'rows',routed,'executed',executed,'skipped',routed-executed)
 require(not bad,'retain failure inputs, diagnose, and rerun')
def main():
 p=argparse.ArgumentParser()
 p.add_argument('action',choices=['import','run','check']);p.add_argument('tag',nargs='?',default='')
 p.add_argument('--mode',choices=['soft','raw'],default='soft')
 data=p.add_mutually_exclusive_group()
 data.add_argument('--large',action='store_true',help='Use large/control cases instead of synthetic shards')
 data.add_argument('--train',action='store_true',help='Use the 500 historical geometries and replay defaults')
 data.add_argument('--complete',action='store_true',help='Include train500, large controls and synthetic shards on all 12 profiles')
 p.add_argument('--families',nargs='+',type=int,default=list(range(1,25)))
 p.add_argument('--profiles',nargs='+',type=int,default=[0,1,2])
 p.add_argument('--n',type=int,default=128);p.add_argument('--max-fail',type=int,default=3)
 p.add_argument('--force',action='store_true')
 a=p.parse_args()
 if a.complete:a.profiles=list(range(12));a.families=list(range(1,25))
 check()
 if a.action=='import':init(a)
 if a.action=='run':run(a)
if __name__=='__main__':main()
