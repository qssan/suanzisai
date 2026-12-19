from pathlib import Path
import json,csv,math,statistics
from collections import Counter
d=Path(__file__).resolve().parent
def read(f):return json.loads((d/f).read_bytes())
def table(f):
 with (d/f).open(encoding='utf-8-sig',newline='') as stream:return {r['name']:r for r in csv.DictReader(stream)}
def save(name,rows):
 with (d/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
p=read('hw_main.json')['rows']
labels={r['name']:r for r in read('../round4/training500.json')}
assert p.keys()==labels.keys() and all(p[k][0]==labels[k]['total_bytes'] for k in p)
trace=table('trace500.csv')
delta=table('fixed_cases.csv')
baseline=table('../round4/baseline_500.csv')
flags={n:[] for n in p}
for n,(size,*_) in p.items():
 f=flags[n];f.append('all')
 f.append('small' if size<131072 else 'medium_large')
 if size<=32768:f.append('le32')
 b=labels[n]['key'];a=int(delta.get(n,{}).get('candidate_key',b))
 f.append(f'entry{b}')
 f.append(f'key{b}_to{a}' if a!=b else 'same_key')
 if a!=b:f.append('reroute')
 if int(trace[n]['new_rect_cores']):f.append('minCols')
 if int(trace[n]['byte_tail_calls']):f.append('byteTail')
 if int(trace[n]['fallback']):f.append('unalignedFallback')
 if int(trace[n]['grid_cores']):f.append('Grid')
 if n in delta:f.append('changed_or_raw')
 if '512x512' not in n and '257x131' not in n:f.append('exclude_512_and_257')
 if b==13 and n in delta:f.append('key13_seed')
sets=[('500',p)]
for t in ['hold','spot']:
 if (d/f'hw_{t}.json').is_file():sets.append((t,read(f'hw_{t}.json')['rows']))
summary=[]
for t,ds in sets:
 assert len(ds)=={'500':500,'hold':400,'spot':104}[t]
 windows={'500':['pooled','a','b'],'hold':['median'],'spot':['first40','last50']}[t]
 records=[]
 for i,w in enumerate(windows):
  times={n:[s[i] if type(s)==list else s for s in r[1:]] for n,r in ds.items()}
  for n,(a,b,c) in times.items():
   records.append(dict(name=n,window=w,bytes=ds[n][0],v716_us=a,C_TOP_us=b,EvalBand_us=c,base_over_top=round(a/b,6),base_over_band=round(a/c,6),top_over_band=round(b/c,6),groups='|'.join(flags.get(n,[]))))
  for group in ['all'] if t=='hold' else sorted({g for k in ds for g in flags[k]}):
   items=[v for k,v in times.items() if group=='all' or group in flags[k]]
   for l,r,tag in [(0,1,'top'),(0,2,'band'),(1,2,'band_vs_top')]:
    ratios=[x[l]/x[r] for x in items]
    geo=math.exp(statistics.mean(map(math.log,ratios)))
    obs=dict(suite=t,window=w,group=group,compare=tag,n=len(items),geomean=round(geo,6),faster=sum(x>1 for x in ratios),slower=sum(x<1 for x in ratios),over10pct_slower=sum(x<1/1.1 for x in ratios),median_delta_us=round(statistics.median(x[r]-x[l] for x in items),5))
    summary.append(obs)
    if group=='all' or group in ('reroute','byteTail','key8_to13','le32','medium_large','exclude_512_and_257') and w=='pooled':
     print(t,w,group,tag,len(items),round(geo,5),obs['over10pct_slower'])
 save('device_'+t+'.csv',records)
save('device_groups.csv',summary)
