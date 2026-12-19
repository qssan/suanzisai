"""Validate the evidence bundles for both boards. No device or SSH needed here."""
from pathlib import Path
import tarfile,json,statistics as st,sys
from prepare716 import R,W,sha,paths,fingerprint,base
routes=json.loads((R/'routes716.json').read_bytes())
def load(label):
 tag={'board3':'lean','recheck3':'lean','b3span':'span','holdcheck3':'span'}.get(label,label)
 localroutes=json.loads((R/'spanroutes.json').read_bytes()) if tag=='span' else routes
 p=R/(label+'.tar.xz')
 with tarfile.open(p,'r:xz') as z:
  files={v.name:z.extractfile(v).read() for v in z if v.isfile()}
  assert len(z.getmembers())==len(files)
 assert json.loads(files.pop('sha256.json'))=={k:sha(b) for k,b in files.items()}
 read=lambda k:json.loads(files[k])
 checks={}
 candidate=paths(W/tag/'code')
 for folder,src in [('base',base),(tag,candidate)]:
  assert read(folder+'/hashes.json')=={n:sha(b) for n,b in src.items()}
  counts={}
  for n,b in files.items():
   if not n.startswith(folder+'/') or not n.endswith('-specs.json'):continue
   cases=read(n.replace('-specs',''));specs=json.loads(b)
   assert cases.keys()==specs.keys()
   assert all(a['bad_bytes']==0 and a['input_unchanged'] and a['gm_guards']=='pass' and min(a['samples_us'])>0 for a in cases.values())
   counts[n.split('/')[1][:-11]]=len(cases)
  checks[folder]=counts
 assert all(b.strip()==b'0' for n,b in files.items() if n.endswith('.exit'))
 x,y=read('base/elf.json'),read(tag+'/elf.json')
 assert len(x)==11 and x.keys()==y.keys()
 elf={}
 for dt,info in x.items():
  a=info['entries'];b=y[dt]['entries']
  changes=[k for k in a if a[k]['sha256']!=b[k]['sha256']]
  assert '5' not in changes and ('13' in b)==(tag!='trial')
  elf[dt]={'diff':changes,'sizes':{k:[a.get(k,{}).get('symbol_bytes'),v['symbol_bytes']] for k,v in b.items()}}
 summary=dict(board='Ascend910B2',source=fingerprint(candidate),bundle_sha256=sha(p.read_bytes()),checks=checks,executions=sum(checks[tag].values()),elf=elf)
 if label in ('board3','recheck3','b3span','holdcheck3'):
  summary['board']='Ascend910B3'
 if label in ('lean','b3span'):
  m=read('model.json')
  assert len(m['cases'])==10 and all(a['fresh'] for a in m['cases'])
  summary['simulator']=m
 def group(data):
  if not data:return None
  rates=[a['speedup'] for a in data]
  return {'cases':len(rates),'geo':st.geometric_mean(rates),'faster':sum(r>1 for r in rates),'slower':sum(r<1 for r in rates),'slow_over_10pct':sum(r<1/1.1 for r in rates)}
 def compare(key,names,measure):
  a=[read('base/'+n+'.json') for n in names]
  b=[read(tag+'/'+n+'.json') for n in names]
  assert all(t.keys()==a[0].keys() for t in a+b)
  for n in names:assert read('base/'+n+'-specs.json')==read(tag+'/'+n+'-specs.json')
  for suffix,fn in measure:
   rows=[]
   for k in a[0]:
    r=localroutes['hold' if k.startswith('hold_') else ('500' if key in ('focus','repeat') else key)][k]
    v,w=[fn([s for d in side for s in d[k]['samples_us']]) for side in (a,b)]
    rows.append(dict(name=k,bytes=a[0][k]['bytes'],baseKey=r['base'][0],key=r[tag if tag!='trial' else 'base'][0],v714=v,candidate=w,speedup=v/w))
   result={'all':group(rows),'le32KiB':group([t for t in rows if t['bytes']<=32768]),'byKey':{str(k):group([t for t in rows if t['key']==k]) for k in sorted(set(t['key'] for t in rows))},'worst':sorted(rows,key=lambda t:t['speedup'])[:5],'rows':rows}
   summary[key+suffix]=result
   print(label,key+suffix,round(result['all']['geo'],5),[(k,round(g['geo'],4)) for k,g in result['byKey'].items() if k in {'8','9','10','13'}])
 window=[('_first40',lambda a:st.mean(a[:40])),('_last50',lambda a:st.median(a[-50:]))]
 if label in ('recheck3','holdcheck3'):
  compare('repeat',['c','d'],[('_last50',lambda a:st.median(a[78:128]+a[206:256]))])
 else:compare('500',['a','b'],[('',st.median)])
 if label in ('lean','trial'):compare('cold',['cold'],window)
 if label in ('lean','board3','b3span'):
  compare('hold',['hold'],[('',st.median)])
  compare('focus',['focus'],window)
 (R/(label+'-hardware.json')).write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8',newline='\n')
if __name__=='__main__':
 for tag in sys.argv[1:] or ('trial','lean','board3','recheck3','b3span','holdcheck3'):load(tag)
