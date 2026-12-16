"""Independent, controlled input pairs + replay with the reviewed round-3 CPU harness."""
import random,math,argparse,gzip,csv,io,subprocess,os,json
from pathlib import Path
import sweep,day
from sweep import require,h,R
def pair(k,r):
 pick=r.choice
 if k==1:
  n=pick([16,17,19,20,23,31,32,33,47,48,63,64,65,95,96,127,128,129,255,256,257,511,512])
  m=pick([31,32,33,47,48,49,63,64,65,79,80,81,95,96,97,127,128,129,191,192,193,255,256,257,383,384,385,511,512,513,1024])
  return pick([2,4]),[n,m],[1,0]
 if k==2:
  return pick([2,4]),[pick([2,3,5,7,9,11,13,17,21,25,27,31]),r.randint(3,189),pick([1,3,5,7,9,11,13,15,17])],[1,0,2]
 if k==3:
  return pick([1,27,6,7,0,3,8,9,10]),[pick([3,5,7,9,11,15,17,21,23,25,31,33,35,47,49,55]),pick([58,59,60,61,62,63,64,65,95,96,97,126,127,128,129,255,256,257,511,819])],[1,0]
 if k==4:
  return pick([0,1,27,9,10]),[r.randint(2,13),pick([16,17,19,20,21,23,24,25,28,30,31,32]),pick([32,48,63,64,65,80,96,112,128,144,160,192,224,256])],[0,2,1]
 if k==5:
  return pick([0,1,27,9,10,2,4]),[pick([15,16,17,31,32,33,47,48,49,63,64,65,95,96,97,127,128,129]),pick([63,64,65,127,128,129,255,256,257,511,512,513])],[1,0]
 if k==6:
  return pick([2,4,1,27,0,3,9]),[r.randint(2,41),r.randint(2,41),pick([3,6,8,12,16,24,31,32,33,48,63,64,65,80,96,100,126,127])],[1,0,2]
 if k==7:
  n=r.randint(3,12)
  a=[pick([1,2,2,3,4]) for _ in range(n)]
  p=r.sample(range(n),n)
  return pick([0,1,27,9,10,2,4]),a,p
 return pick([0,1,27,9,10,2,4]),[pick([2,3,4,5,7,8,9,11,12,15,16]),pick([16,20,24,31,32,33,48,63,64,65,80,96,128]),pick([32,64,96,128,160,192,256,512])],[0,2,1]
def generate(k,n,seed):
 r=random.Random(seed+7919*k)
 used=set();lines=[];attempts=0
 while len(used)<n:
  attempts+=1
  require(attempts<500*n,'insufficient unique inputs')
  dt,a,p=pair(k,r)
  b=[a[i] for i in p]
  element={0:4,1:2,27:2,6:2,7:2,2:1,4:1,3:4,8:4,9:8,10:8}[dt]
  if not 1<math.prod(a)*element<=1048576:continue
  key=(dt,tuple(a),tuple(p))
  if key in used:continue
  idx=len(used);used.add(key)
  bias=r.choice([1,4,15,31,32,33,63,127,255,256,479,480,508,511])
  c=r.choice([1,8,20,48])
  cap=r.choice([32768,65536,98304,131072,188416])
  # I changes input alignment, O output alignment, R semantic encoding,
  # C core count, U available UB. Neighbors share all other attributes.
  for mode,x,y,cores,ub,tf in [('A',0,0,40,196608,1),('O',0,bias,40,196608,1),('I',bias,0,40,196608,1),
       ('R',0,0,40,196608,0),('C',0,0,c,196608,1),('U',0,0,40,cap,1)]:
   spec=[f'B{k}_{idx:05}_{mode}',dt,tf,x,y,cores,ub]
   for arr in [a if tf else [math.prod(a)],p,b if tf else a]:spec.extend([len(arr),*arr])
   lines.append(' '.join(map(str,spec)))
 return ('\n'.join(lines)+'\n').encode()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('tag');ap.add_argument('--mode',choices=['raw','soft','generate'],default='generate')
 ap.add_argument('--n',type=int,default=256);ap.add_argument('--seed',type=int,default=20261215)
 ap.add_argument('--families',type=int,nargs='+',default=list(range(1,9)))
 a=ap.parse_args()
 import re
 require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,45}',a.tag) and 0<a.n<=1024 and set(a.families)<=set(range(1,9)) and len(set(a.families))==len(a.families),'bad params')
 sweep.check()
 ref=day.baseline();code=R/'cases'/a.tag/'code'
 src=day.source(code,ref)
 require((a.tag=='base')==(ref==src),'incorrect baseline tag')
 tree=sweep.fingerprint(src)
 here=R/'neighbors'/a.tag/tree[:16]/a.mode
 here.mkdir(parents=True,exist_ok=True)
 exe=None
 for k in a.families:
  f=here/f'{k}_{a.n}_{a.seed}'
  b=generate(k,a.n,a.seed);inp=f.with_suffix('.txt');inp.write_bytes(b)
  if a.mode=='generate':print(k,a.n*6,h(b)[:12]);continue
  if exe is None:exe,env=sweep.prepare(a,here,code,a.mode)
  rc=subprocess.run([str(exe),os.path.relpath(inp,sweep.W)],cwd=sweep.W,env=env,capture_output=True)
  out=gzip.compress(rc.stdout,mtime=0)
  f.with_suffix('.csv.gz').write_bytes(out)
  f.with_suffix('.err').write_bytes(rc.stderr)
  rows=list(csv.DictReader(io.StringIO(rc.stdout.decode('utf8',errors='replace'))))
  ok=rc.returncode==0 and [r['name'] for r in rows]==[s.split()[0] for s in b.decode().splitlines()]
  count=sum(int(r.get('executed',1)) for r in rows)
  sweep.put(f.with_suffix('.json'),dict(source=tree,family=k,seed=a.seed,n=a.n,mode=a.mode,exit=rc.returncode,ok=ok,rows=len(rows),executed=count,skipped=len(rows)-count,input=h(b),output=h(out)))
  print(k,len(rows),count,ok,flush=True)
  require(ok,'failure, preserve the shard')
 require(day.source(code,ref)==src,'source changed during run')
if __name__=='__main__':main()
