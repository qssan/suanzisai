from pathlib import Path
import json,statistics,math,ast,struct,hashlib
r=Path('/workspace/ctd_v713_hw');read=lambda p:json.loads(p.read_text())
base=Path('/workspace/ctd_v712_hw/selected')
def merge(folder,a,b):
 x,y=read(folder/(a+'.json')),read(folder/(b+'.json'))
 return {k:statistics.median(x[k]['samples_us']+y[k]['samples_us']) for k in x}
b=merge(base,'dtype713a','dtype713b')
s={}
for tag in ['p1_lean','p2_split']:
 n=merge(r/tag,'a','b');geo=math.exp(statistics.mean(math.log(b[k]/n[k]) for k in n));s[tag]={'geo_vs_v712':geo,'worst':sorted([{'case':k,'v712':b[k],'new':n[k]} for k in n],key=lambda x:x['new']/x['v712'],reverse=True)[:8]};print('AB',tag,geo,s[tag]['worst'][:3])
 c=read(r/tag/'a_cold.json');print('COLD',tag,[(k,c[k]['prefix40mean_us'],c[k]['tail50median_us']) for k in ['public1_b0','grid512_b0','grid512_b32']])
(r/'ab-summary.json').write_text(json.dumps(s,indent=2))
