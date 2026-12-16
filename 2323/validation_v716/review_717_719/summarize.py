"""Cross-check archived 2323 results without executing any scripts in the uploaded archives."""
from pathlib import Path
import csv,json,hashlib,zipfile,io,gzip,collections,re,sys
D=Path(__file__).resolve().parent
R=D.parent/'round4'
DL=Path.home()/'Downloads'
def sha(x):return hashlib.sha256(x).hexdigest()
def rows(b):
 return {v['name']:v for v in csv.DictReader(io.StringIO(b.decode('utf8')))}
def save(name,data):
 with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
z17,z18,z19=[zipfile.ZipFile(DL/f'validation_v{t}_gemini.zip') for t in [717,718,719]]
P='validation_v719_gemini/'
summary=[]
base=rows((R/'baseline_500.csv').read_bytes())
info={r['name']:r for r in json.loads((R/'training500.json').read_bytes())}
def diff(a,b,k):return int(b[k])-int(a[k])
def count(a,b):
 assert list(a)==list(b)
 d={}
 d['changed']=sum(a[n]!=b[n] for n in a)
 d['key_changes']=sum(a[n]['key']!=b[n]['key'] for n in a)
 for k in ['read_segments','write_segments','read_calls','write_calls','read_lt32','write_lt32','max_segments_per_core','read_bytes','peak_ub','gather_calls','trans5hd_calls','write_cores']:
  v=[diff(a[n],b[n],k) for n in a]
  d['d_'+k]=sum(v)
  if k in ('write_segments','read_calls','max_segments_per_core','read_bytes','write_lt32'):
   d[k+'_lower']=sum(x<0 for x in v)
   d[k+'_higher']=sum(x>0 for x in v)
 return d
fields=['version','id','tree','source','changed','key_changes','d_read_segments','d_write_segments','d_read_calls','d_write_calls','d_max_segments_per_core','write_segments_lower','write_segments_higher','replay_group','note']
def add(ver,t,tree,source,stats,group='',note=''):
 rec=dict(version=ver,id=t,tree=tree,source=source,replay_group=group,note=note,**stats)
 summary.append({k:rec.get(k,'') for k in fields})
def fp(d):return sha(json.dumps(d,sort_keys=True).encode())[:16]
old={}
for n in sorted(z17.namelist()):
 if not n.endswith('/manifest.json'):continue
 m=json.loads(z17.read(n));t=m['candidate_id']
 x=rows(z17.read('validation_v717_gemini/results/'+t+'/replay.csv'));old[t]=x
 add('7.17',t,m['candidate_tree_sha256'],'archived CSV',count(base,x),fp(x))
for n in sorted(z18.namelist()):
 if not re.fullmatch('cases/G[0-9]{2}[ABCD]/manifest.json',n):continue
 m=json.loads(z18.read(n));t=m['tag']
 found=[f for f in z18.namelist() if f.startswith('cases/'+t+'/results/'+m['tree_sha256'][:12]+'/') and f.endswith('/replay.csv') and '_c40_ub196608_xNone_yNone/' in f]
 x=rows(z18.read(sorted(found)[0]));assert all(rows(z18.read(f))==x for f in found);old[t]=x
 add('7.18',t,m['tree_sha256'],'archived CSV',count(base,x),fp(x))
for n in ['pair_results/summary_66pairs.json','triplet_results/summary_12triplets.json']:
 for g in json.loads(z18.read(n))['results']:
  t=g.get('pair',g.get('triplet'))
  add('7.18',t,g['tree_sha256'],'archived summary',dict(key_changes=g.get('route_diffs',''),d_write_segments=g['wseg_delta'],write_segments_lower=g['wseg_improved'],write_segments_higher=g['wseg_regressed']))
prog=list(csv.DictReader(io.StringIO(z19.read(P+'progress.csv').decode('utf-8-sig'))))
assert z19.read(P+'progress.csv')==(DL/'progress.csv').read_bytes()
assert z19.read(P+'REPORT_V719.md')==(DL/'report_v719.md').read_bytes()
for g in prog:
 t=g['id'];n=P+'evidence/'+t+'/result.json'
 v=json.loads(z19.read(n)) if n in z19.namelist() else {}
 st=v.get('train500',{})
 meta=P+'cases/'+t+'/manifest.json'
 h=json.loads(z19.read(meta))['tree_sha256'] if meta in z19.namelist() else ''
 remap={'changed_cases':'changed','wseg_delta':'d_write_segments','rseg_delta':'d_read_segments','wcalls_delta':'d_write_calls','rcalls_delta':'d_read_calls','maxseg_delta':'d_max_segments_per_core','w_imp':'write_segments_lower','w_reg':'write_segments_higher','route_diffs':'key_changes'}
 add('7.19',t,h,'archived summary' if st else 'task record only',{remap[k]:v for k,v in st.items() if k in remap},note=v.get('desc',g['stage']))
save('catalog.csv',summary)
print('catalog',len(summary),'G unchanged',sum(v==base for k,v in old.items() if k.startswith('G')))
print('distinct G',len(set(fp(v) for k,v in old.items() if k.startswith('G'))))
print([(t,count(base,v)['d_write_segments']) for t,v in old.items() if t.startswith('G') and count(base,v)['d_write_segments']!=0])
loads=[]
for n,a in base.items():
 wc=int(a['write_cores']);wr=int(a['write_segments']);rd=int(a['read_segments']);peak=int(a['max_segments_per_core'])
 if wc>1 and wr>=16:loads.append(dict(name=n,write_cores=wc,reads=rd,writes=wr,max_total=peak,mixed_ratio=peak*wc/wr,matched_ratio=peak*wc/(rd+wr)))
save('load_check.csv',loads)
print('imbalance',len(loads),[sum(r[k]>1.5 for r in loads) for k in ('mixed_ratio','matched_ratio')])
def local(t,mode='soft',n='train500'):
 return rows(gzip.decompress(next((R/'runs'/t).glob('*/'+mode+'/'+n+'.csv.gz')).read_bytes()))
assert base==local('base')
assert old['T02a']==local('T02a')
m=local('M1111');e=local('EvalBand')
a=local('base','raw');b=local('M1111','raw')
print('raw changes',collections.Counter((a[k]['key'],b[k]['key']) for k in a if a[k]!=b[k]))
focus=[]
for n,r in base.items():
 if r==m[n] and r==e[n] and a[n]==b[n]:continue
 rec=dict(name=n,bytes=info[n]['total_bytes'],b3_v716_us=info[n]['b3_v716_us'],baseline_key=r['key'],candidate_key=m[n]['key'])
 for k in ['read_segments','write_segments','read_calls','write_calls','max_segments_per_core','write_lt32','trans5hd_calls']:
  for tag,data in [('v716',base),('top',m),('band',e)]:rec[tag+'_'+k]=data[n][k]
 for k in ['dma_write_blocks','peak_ub','vec_gather_elems','pipe_barriers']:
  for tag,data in [('v716',a),('top',b)]:rec[tag+'_raw_'+k]=data[n][k]
 focus.append(rec)
save('fixed_cases.csv',focus)
def get(t,ds):
 if ds=='neighbors':
  folder=next((R/'neighbors'/t).glob('*/soft'))
  parts=[folder/f'{i}_256_20261215.csv.gz' for i in range(1,9)]
 elif ds=='generative':parts=sorted((R/'runs'/t).glob('*/soft/F*P*N8.csv.gz'))
 else:return local(t,'soft',ds)
 out={}
 for f in parts:
  meta=json.loads(f.with_suffix('').with_suffix('.json').read_bytes())
  v=f.read_bytes();assert meta['ok'] and sha(v)==meta.get('output_sha256',meta.get('output'))
  out.update(rows(gzip.decompress(v)))
 assert len(out)==(12288 if ds=='neighbors' else 2304)
 return out
results=[];bad=[]
for ds in ['train500','large_proxy','generative','neighbors']:
 if ds=='neighbors' and not all(len(list((R/'neighbors'/t).glob('*/soft/*_256_20261215.json')))==8 for t in ['base','M1111','EvalBand']):continue
 table={t:get(t,ds) for t in ['base','M1111','EvalBand']+(['T02a'] if ds!='neighbors' else [])}
 for x,y in [('base','M1111'),('base','EvalBand'),('M1111','EvalBand')]+([('base','T02a')] if 'T02a' in table else []):
  A,B=table[x],table[y]
  stat=count(A,B);res=dict(dataset=ds,reference=x,candidate=y,n=len(A),**stat);results.append(res)
  print(ds,x,y,*(res[k] for k in ['changed','d_write_segments','d_read_calls','write_segments_higher','read_calls_higher','max_segments_per_core_higher','read_bytes_higher']))
  if y=='EvalBand' and x=='M1111':
   for n,u in A.items():
    v=B[n]
    ks=['write_segments','read_calls','read_bytes','max_segments_per_core','write_lt32','trans5hd_calls','peak_ub']
    if any(diff(u,v,k)>0 for k in ks[:5]):
     bad.append(dict(dataset=ds,name=n,**{'d_'+k:diff(u,v,k) for k in ks}))
save('comparisons.csv',results)
if bad:save('counterexamples.csv',bad)
for size in [500,96]:
 t=list(csv.DictReader((D/f'trace{size}.csv').open()))
 print('probe',size,[(k,sum(int(v[k])>0 for v in t),sum(int(v[k]) for v in t)) for k in ['grid_cores','iterations','single','dual_fit','four_fit','fallback','byte_tail_calls','new_rect_cores']])
