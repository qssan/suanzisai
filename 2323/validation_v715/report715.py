from pathlib import Path
import json,tarfile,hashlib,statistics as st,math,sys
R=Path(__file__).resolve().parent
load=lambda f:json.loads((R/f).read_text())
dump=lambda f,v:(R/f).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
sha=lambda b:hashlib.sha256(b).hexdigest()
manifest=load('source-manifests.json')
routes=load('routes.json')
def tree(tag):return sha(json.dumps(manifest[tag],sort_keys=True,separators=(',',':')).encode())
def stats(rows):
 if not rows:return None
 rates=[x['ratio'] for x in rows]
 return dict(n=len(rows),geo=st.geometric_mean(rates),faster=sum(v>1 for v in rates),slower=sum(v<1 for v in rates),over10=sum(v<1/1.1 for v in rates))
allmeta={}
result={}
def evaluate(group):
 p=R/(group+'.tar.xz')
 with tarfile.open(p,'r:xz') as z:
  files={m.name:z.extractfile(m).read() for m in z if m.isfile()}
  assert len(files)==len(z.getmembers())
 assert json.loads(files.pop('manifest.json'))=={n:sha(b) for n,b in files.items()}
 print(p.name,p.stat().st_size,sha(p.read_bytes()),len(files)+1,'files verified')
 result[group]={'file':p.name,'size':p.stat().st_size,'sha256':sha(p.read_bytes()),'files':len(files)+1}
 meta=json.loads(files['meta.json'])
 if group=='final':
  model=json.loads(files['b3.json']);assert len(model['cases'])==6 and all(c['fresh'] for c in model['cases'])
  dump('b3-model-check.json',model)
  bx=json.loads(files['baseline/dense_recheck.json'])
  cx=json.loads(files['dense_safe/recheck.json'])
  assert bx.keys()==cx.keys()
  retest={}
  for k in bx:
   x=bx[k]['samples_us'];y=cx[k]['samples_us']
   assert len(x)==len(y)==128
   retest[k]={'key':routes['500'][k]['key'],'v714':st.median(x[-50:]),'candidate':st.median(y[-50:]),'first40':[st.mean(x[:40]),st.mean(y[:40])]}
  dump('recheck.json',retest)
 for tag in meta.keys()-{'toolchain','board'}:
  e=meta[tag];assert e['tree']==tree(tag)
  if tag in allmeta:assert allmeta[tag]['elf']==e['elf']
  allmeta[tag]=e
  for name,n in e['checks'].items():
   d=json.loads(files[tag+'/'+name+'.json']);assert len(d)==n
   assert all(x['bad_bytes']==0 and x['input_unchanged'] and x['gm_guards']=='pass' and x['samples_us'] for x in d.values())
  if tag=='baseline':continue
  legacy={dt:[k for k,info in meta['baseline']['elf'][dt]['entries'].items() if k!='5' and info['sha256']!=v['entries'][k]['sha256']] for dt,v in e['elf'].items()}
  cmp={'checks':e['checks'],'executions':sum(e['checks'].values()),'legacy_differences':{k:v for k,v in legacy.items() if v},'key5_bytes':{dt:v['entries']['5']['symbol_bytes'] for dt,v in e['elf'].items()}}
  notes=[]
  def samples(folder,prefix,labels):
   data=[json.loads(files[folder+'/'+prefix+lab+'.json']) for lab in labels]
   assert all(d.keys()==data[0].keys() for d in data)
   return {k:[v for d in data for v in d[k]['samples_us']] for k in data[0]},data[0]
  groups=[('',{'prior':'v715','safe':'safe','final':'dense'}[group])]
  if tag=='mix':groups=[('','final715')]
  if tag=='fold':groups.append(('fresh_','final715'))
  for pref,ref in groups:
   for name,labels in [('340',['k5a','k5b']),('500',['a','b']),('hold',['holdout']),('cold',['cold']),('k5cold',['k5cold'])]:
    if pref+labels[0] not in e['checks']:continue
    x,bdata=samples('baseline',ref,['hold'] if group=='prior' and name=='hold' else labels)
    y,data=samples(tag,pref,labels)
    assert x.keys()==y.keys()==routes[name].keys()
    for win,fn in ([('_first40',lambda s:st.mean(s[:40])),('_last50',lambda s:st.median(s[-50:]))] if 'cold' in name else [('',st.median)]):
     rows=[]
     for k in x:
      route=routes[name][k]
      a,b=fn(x[k]),fn(y[k])
      assert data[k]['bytes']==bdata[k]['bytes'] and len(x[k])==len(y[k])
      rows.append(dict(name=k,key=route['key'],size=data[k]['bytes'],v714=a,candidate=b,ratio=a/b,blocks=data[k]['blocks'],samples=len(x[k])))
     lab=pref+name+win
     v={'all':stats(rows),'le32K':stats([r for r in rows if r['size']<=32768]),'key5':stats([r for r in rows if r['key']==5]),'other':stats([r for r in rows if r['key']!=5]),'worst':sorted(rows,key=lambda r:r['ratio'])[:3],'best':sorted(rows,key=lambda r:-r['ratio'])[:3]}
     if name=='340':
      v['multi_plan']=stats([r for r in rows if routes[name][r['name']]['dense_safe']['blocks']>1])
      v['single_plan']=stats([r for r in rows if routes[name][r['name']]['dense_safe']['blocks']==1])
      v['unaligned_word']=stats([r for r in rows if r['name'].endswith('_y511')])
      v['tile_changed']=stats([r for r in rows if routes[name][r['name']]['dense_safe']['tile']!=routes[name][r['name']]['baseline']['tile']])
      if tag=='dense_safe':assert all([str(routes[name][r['name']]['dense_safe']['blocks'])]==r['blocks'] for r in rows)
     cmp[lab]=v
     if tag=='dense_safe' and not win:dump('comparison-'+name+'.json',rows)
     notes.append(lab+'='+str(round(v['all']['geo'],5)))
  result[tag]=cmp
  print(tag,cmp['executions'],*notes)
for g in ['prior','safe','final']:
 if (R/(g+'.tar.xz')).exists():evaluate(g)
for a,b in [('fold','fold_safe'),('mix','mix_safe'),('stripe_safe','dense_safe')]:
 if b not in allmeta:continue
 matches=[dt for dt,v in allmeta[a]['elf'].items() if v['text_sha256']==allmeta[b]['elf'][dt]['text_sha256']]
 result[b]['text_equal_to_'+a]=matches
 print(a,b,'equal .text',len(matches))
dump('hardware-summary.json',result)
dump('elf-entries.json',{k:v['elf'] for k,v in allmeta.items()})
