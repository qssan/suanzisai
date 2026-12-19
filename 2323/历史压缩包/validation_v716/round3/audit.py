"""Recheck all shards for a candidate's current tree. This does not prove branch hits."""
import argparse,csv,gzip,io,json,collections
from pathlib import Path
import sweep as s
from sweep import day,require,h,R
def main():
 a=argparse.ArgumentParser()
 a.add_argument('tag')
 a.add_argument('--n',type=int,default=128)
 a.add_argument('--strict',action='store_true',help='require both fixed sets and all 288 shards per mode')
 q=a.parse_args()
 import re
 require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,45}',q.tag),'bad tag')
 s.check()
 ref=day.baseline()
 cur=day.source(R/'cases'/q.tag/'code',ref)
 require((q.tag=='base')==(cur==ref),'mislabeled reference')
 tree=s.fingerprint(cur);kit=h((R/'KIT_SHA256.txt').read_bytes())
 where=R/'runs'/q.tag/tree[:16]
 require(where.is_dir(),'no runs for current source')
 groups=['train500','large_proxy']+[f'F{i:02}P{j:02}N{q.n}' for i in range(1,25) for j in range(12)]
 incomplete=0;bad=0;seen=0
 for mode in ('soft','raw'):
  cnt=collections.Counter();active=collections.Counter();failed=[]
  for group in groups:
   p=where/mode/(group+'.json')
   if not p.exists():cnt['missing']+=1;continue
   try:
    r=json.loads(p.read_bytes());z=p.with_name(group+'.csv.gz').read_bytes()
    require(r['source']==tree and r['mode']==mode and r['tag']==q.tag,'identity')
    require(r['kit']==kit and h(z)==r['output_sha256'],'stale kit or output')
    if group=='train500':
     data=('\n'.join(day.runspec(argparse.Namespace(key=None,x=None,y=None,ub=196608,cores=40)))+'\n').encode()
    elif group=='large_proxy':data=(R/'large_proxy.txt').read_bytes()
    else:
     i=int(group[1:3]);j=int(group[4:6])
     require((r['family'],r['profile'])==(i,j),'bad family/profile')
     data=s.inputs(i,j,q.n)[1]
    names=[l.split()[0] for l in data.decode().splitlines()]
    require(h(data)==r['input_sha256'],'input')
    rows=list(csv.DictReader(io.StringIO(gzip.decompress(z).decode())))
    require([v['name'] for v in rows]==names and len(names)==len(set(names)),'names')
    require(r['ok'] and r['exit']==0 and len(rows)==r['completed']==r['attempted'],'status')
    require(mode!='raw' or all(v['executed'] in ('0','1') for v in rows),'bad executed flag')
    done=[v for v in rows if v.get('executed','1')=='1']
    require(len(done)==r['executed'] and len(rows)-len(done)==r['skipped'],'counts')
    cnt['shards']+=1;cnt['routed']+=len(rows);cnt['executed']+=len(done)
    cnt['skipped']+=len(rows)-len(done)
    active.update(int(v['key']) for v in done)
   except (ValueError,KeyError,OSError,SystemExit,EOFError) as err:
    failed.append((group,str(err)))
  seen+=cnt['shards'];bad+=len(failed);incomplete+=cnt['missing']
  print(mode,dict(cnt),'executed by key',dict(sorted(active.items())),'bad',len(failed),failed[:5])
 require(seen>0 and bad==0 and (not q.strict or incomplete==0),'missing, failed or stale evidence')
if __name__=='__main__':main()
