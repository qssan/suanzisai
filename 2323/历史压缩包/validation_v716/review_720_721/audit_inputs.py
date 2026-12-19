import zipfile,hashlib,io,csv,gzip,json,sys,collections
from pathlib import Path
r=Path(__file__).resolve().parent
d=Path.home()/'Downloads'
h=lambda b:hashlib.sha256(b).hexdigest()
tree=lambda m:h(json.dumps({n:h(b) for n,b in m.items()},sort_keys=True,separators=(',',':')).encode())
def write(f,rows):
 with (r/f).open('w',encoding='utf-8-sig',newline='') as w:
  e=csv.DictWriter(w,fieldnames=list(rows[0]),lineterminator='\n');e.writeheader();e.writerows(rows)
with zipfile.ZipFile(r.parent/'round4/ConfusionTransposeD_2323_v7.16.zip') as a:
 orig={n[5:]:a.read(n) for n in a.namelist()}
assert len(orig)==38 and tree(orig).startswith("93fee973f53bc3d5")
def get(z,t):
 pre=f'cases/{t}/'
 m=json.loads(z.read(pre+'manifest.json'))
 code={n[len(pre)+5:]:z.read(n) for n in z.namelist() if n.startswith(pre+'code/')}
 assert set(code)==set(orig) and all(b.endswith(b'\n') and b'\r' not in b for b in code.values())
 assert m['tree_sha256']==tree(code)
 assert sorted(m['changed'])==sorted(n for n in orig if code[n]!=orig[n])
 return code
def review(v):
 z=zipfile.ZipFile(d/f'validation_v{v}_gemini.zip')
 nn=set(z.namelist());assert len(nn)==len(z.namelist())
 idx={n:s for s,n in (l.split('  ',1) for l in z.read('INDEX_SHA256.txt').decode().splitlines())}
 bad=[n for n in idx if n not in nn or h(z.read(n))!=idx[n]]
 pn,ext=('progress.csv','progress (1).csv') if v==720 else ('progress_v721.csv','progress_v721.csv')
 rows=list(csv.DictReader(io.StringIO(z.read(pn).decode('utf-8-sig'))))
 mset=[n for n in nn if n.endswith('/manifest.json')]
 ts=sorted(n.split('/')[1] for n in nn if n.endswith('/code/build.sh'))
 print(v,len(nn),len(idx),len(bad),sorted(nn-set(idx))[:3],len(rows),collections.Counter(x.get('verdict') for x in rows),len(mset),len(ts),flush=True)
 src={t:tree(get(z,t)) for t in ts}
 pp=[n for n in mset if h(z.read(n.replace('manifest.json','changes.patch')))!=json.loads(z.read(n))['patch_sha256']]
 print("patch mismatches",len(pp))
 meta=dict(version=v,zip_sha=h(Path(z.filename).read_bytes()),nfiles=len(nn),indexed=len(idx),bad=bad,missing=sorted(nn-set(idx)),patch_mismatch=sorted(pp),tasks=len(rows),progress_equal=z.read(pn)==(d/ext).read_bytes(),report_equal=z.read(f'REPORT_V{v}.md')==(d/f'report_v{v}.md').read_bytes(),manifests=len(mset),unique=len({json.loads(z.read(n))['tree_sha256'] for n in mset}),full=src)
 (r/f'index{v}.json').write_text(json.dumps(meta,indent=2)+'\n')
 for mode in ['soft','raw']:
  for suite in ['sweep','chall','extra']:
   def part(t):
    pref=('runs/' if suite=='sweep' else 'neighbors/')+t+'/'+src[t][:16]+'/'+mode+'/'
    return sorted(n[len(pref):] for n in nn if n.startswith(pref) and n.endswith('.csv.gz') and (('N128.' in n or 'train500.' in n or 'large_proxy.' in n) if suite=='sweep' else ('_1024_20261215.' in n if suite=='chall' else '_256_90261215.' in n)))
   def each(t):
    for n in part(t):
     pre=('runs/' if suite=='sweep' else 'neighbors/')+t+'/'+src[t][:16]+'/'+mode+'/'+n
     b=z.read(pre);m=json.loads(z.read(pre[:-6]+'json'))
     assert m['source']==src[t] and m['ok'] and m['exit']==0 and h(b)==m.get('output_sha256',m.get('output'))
     a=gzip.decompress(b);data=list(csv.reader(io.StringIO(a.decode())));head=data.pop(0)
     num=sum(int(row[2]) for row in data) if mode=='raw' else len(data)
     assert m['executed']==num and m['skipped']==len(data)-num
     yield n,head,data,m.get('input_sha256',m.get('input')),h(a)
   base={n:(head,data,sh) for n,head,data,sh,_ in each('base')}
   if not base:continue
   for t in ts:
    shards=part(t)
    if len(shards)!=len(base):continue
    assert set(shards)==set(base)
    metrics=['write_segments','read_calls','write_calls','read_segments','read_bytes'] if mode=='soft' else ['dma_write_blocks','vec_gather_elems','pipe_barriers','dma_reads','read_bytes']
    total=exe=both=onlyb=onlyt=peak=0;diff=[0]*5;reg=[0]*5;paired=[0]*5;dig=hashlib.sha256()
    for n,head,data,sh,content in each(t):
     dig.update(content.encode())
     bh,bd,bs=base[n];assert head==bh and sh==bs and len(data)==len(bd)
     cols=[head.index(k) for k in metrics];ub=head.index('peak_ub')
     for x,y in zip(bd,data):
      assert x[0]==y[0]
      a=mode=='soft' or x[2]=='1'; b=mode=='soft' or y[2]=='1'
      total+=1;exe+=b;both+=a and b;onlyb+=a and not b;onlyt+=b and not a
      peak=max(peak,int(y[ub] or 0))
      for j,c in enumerate(cols):
       delta=int(y[c] or 0)-int(x[c] or 0);diff[j]+=delta
       if a and b:reg[j]+=delta>0;paired[j]+=delta
    out.append(dict(version=v,mode=mode,suite=suite,tag=t,shards=len(shards),total=total,executed=exe,skipped=total-exe,paired=both,base_only=onlyb,cand_only=onlyt,peak_ub=peak,all_delta=str(diff),paired_delta=str(paired),paired_reg=str(reg),sha_table=dig.hexdigest()))
   print(mode,suite,'ok',flush=True)
if __name__=='__main__':
 out=[]
 for v in (720,721):review(v)
 write('proxy.csv',out)
