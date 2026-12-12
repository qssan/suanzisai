from pathlib import Path
import json,math,statistics,struct,re,ast,hashlib
R=Path('/workspace/ctd_v715_hw');B=Path('/workspace/ctd_v714_hw/work/final')
read=lambda p:json.loads(p.read_text())
def med(p,tt):
 ds=[read(p/(t+'.json')) for t in tt];assert all(d.keys()==ds[0].keys() for d in ds)
 return {k:statistics.median([s for d in ds for s in d[k]['samples_us']]) for k in ds[0]}
def comp(p,tt,bb):
 x=med(B,bb);y=med(p,tt);raw=read(p/(tt[0]+'.json'));assert x.keys()==y.keys()
 rows={k:{'baseline_us':x[k],'candidate_us':y[k],'bytes':raw[k]['bytes'],'speedup':x[k]/y[k]} for k in x}
 def sub(v):
  return {'cases':len(v),'geo':math.exp(statistics.mean(math.log(t['speedup']) for t in v)),'faster':sum(t['speedup']>1 for t in v),'slower':sum(t['speedup']<1 for t in v),'equal':sum(t['speedup']==1 for t in v),'regress_over_10pct':sum(t['speedup']<1/1.1 for t in v)}
 return {'all':sub(list(rows.values())),'le32K':sub([v for v in rows.values() if v['bytes']<=32768]),'worst':sorted(rows.items(),key=lambda a:a[1]['speedup'])[:8],'cases':rows}
ns={'struct':struct,'re':re}
for n in ast.parse(Path('/workspace/ctd_v714_hw/analyze714.py').read_text()).body:
 if isinstance(n,ast.FunctionDef) and n.name=='elf':exec(compile(ast.Module(body=[n],type_ignores=[]),'elf','exec'),ns)
def elf(folder):
 out={}
 for p in (folder/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d').glob('*.json'):
  dt=read(p)['supportInfo']['inputs'][0]['dtype'];obj=p.with_suffix('.o');v=ns['elf'](obj);b=obj.read_bytes()
  off=struct.unpack_from('<Q',b,40)[0];ent,num,si=struct.unpack_from('<HHH',b,58);hs=[struct.unpack_from('<IIQQQQIIQQ',b,off+i*ent) for i in range(num)]
  h=hs[si];st=b[h[4]:h[4]+h[5]];names=[st[h[0]:].split(b'\0',1)[0].decode() for h in hs];text=hs[names.index('.text')];sym=hs[names.index('.symtab')];ss=hs[sym[6]];strings=b[ss[4]:ss[4]+ss[5]]
  for i in range(sym[4],sym[4]+sym[5],sym[9]):
   n,info,other,sec,addr,size=struct.unpack_from('<IBBHQQ',b,i);name=strings[n:].split(b'\0',1)[0].decode();m=re.fullmatch(r'ConfusionTransposeD_[0-9a-f]+_(\d+)',name)
   if m:v['entries'][m[1]]['sha256']=hashlib.sha256(b[text[4]+addr-text[3]:text[4]+addr-text[3]+size]).hexdigest()
  out[dt]=v
 return out
out={'board':'Ascend910B2','cann':'9.1.0','baseline_elf':elf(B),'variants':{}}
for tag in ['c01','c02','fold','split','final']:
 c=R/'work'/tag
 if not c.exists():continue
 v={'checks':{},'elf':elf(c)}
 for p in c.glob('*.json'):
  d=read(p)
  if d and isinstance(d,dict) and isinstance(next(iter(d.values())),dict) and 'bad_bytes' in next(iter(d.values())):
   assert all(x['bad_bytes']==0 and x['input_unchanged'] and x['gm_guards']=='pass' for x in d.values()),(tag,p)
   v['checks'][p.stem]={'configurations':len(d),'failures':0}
 v['configuration_executions']=sum(x['configurations'] for x in v['checks'].values())
 for name,tt,bb in [('comparison500',['a','b'],['v715a','v715b']),('key5_340',['k5a','k5b'],['v715k5a','v715k5b']),('holdout400',['holdout'],['v715hold'])]:
  if all((c/(t+'.json')).exists() for t in tt):v[name]=comp(c,tt,bb)
 v['cold']={}
 for tagC,tagB in [('cold','v715cold'),('k5cold','v715k5cold')]:
  if not (c/(tagC+'.json')).exists():continue
  x=read(B/(tagB+'.json'));y=read(c/(tagC+'.json'));rows={}
  for k in x:
   rows[k]={'bytes':y[k]['bytes'],'baseline_first40_mean':statistics.mean(x[k]['samples_us'][:40]),'candidate_first40_mean':statistics.mean(y[k]['samples_us'][:40]),'baseline_tail50_median':statistics.median(x[k]['samples_us'][-50:]),'candidate_tail50_median':statistics.median(y[k]['samples_us'][-50:])}
  v['cold'][tagC]=rows
 v['legacy_entry_differences']={dt:[k for k,val in out['baseline_elf'][dt]['entries'].items() if k!='5' and k in e['entries'] and val['sha256']!=e['entries'][k]['sha256']] for dt,e in v['elf'].items()}
 out['variants'][tag]=v
 print(tag,'CONFIGS',v['configuration_executions'], {k:v[k]['all']['geo'] for k in ['comparison500','key5_340','holdout400'] if k in v},'KEY5', {dt:(e['entries']['5']['symbol_bytes'],e['entries'].get('13',{}).get('symbol_bytes')) for dt,e in v['elf'].items() if dt in ['float32','float16','int8']})
(R/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
