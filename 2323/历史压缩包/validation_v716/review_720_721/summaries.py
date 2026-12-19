from audit_inputs import *
import tarfile,statistics
j=lambda n:json.loads((r/('hw_'+n+'.json')).read_bytes())
elf={**j('elf'),**j('wide')}
with tarfile.open(r/'hw_full.tar.gz') as f:config=json.load(f.extractfile('input.json'))
table=[];tests=[]
for k,x in elf.items():
 t=config['tags'][k];assert x['src']==config[k]
 for dt,v in x['objects'].items():
  assert len(v['entries'])==14
  table.append(dict(tag=t,dtype=dt,text_bytes=v['bytes'],text_sha256=v['sha'],**{'key'+i:q[0] for i,q in v['entries'].items()}))
 if k in ('base','top'):continue
 root=r.parent/'round4/cases'/t
 a=next((root/'results').rglob('result.json'))
 c=json.loads(a.read_bytes());assert c['complete'] and len(c['passed'])==17
 tests.append(dict(tag=t,fingerprint=config[k],suites=len(c['passed']),replay=c['replayed'],reroutes=len(c['key_changes_vs_500']),exact_elf=True))
write('elf.csv',table);write('local.csv',tests)
stats=[];cores=[]
for k,x in {**j('model'),**j('i64'),**j('attn')}.items():
 tag=config['tags'][k.replace('i64_','').replace('attn_','')]
 assert j('allmatch')[k]==[('float32' if k.startswith('attn_') else 'int64' if k.startswith('i64_') else 'uint8'),x['binary']]
 dx=[a[1] for a in x['stats']]
 assert x['cores']==len(dx) and len(x['checks'])==(1 if '_' in k else 14)
 out=dict(tag=tag,task=x['first'],checks=len(x['checks']),cores=len(dx))
 for group in ('_all','_pipe_SCALAR','DIV','REM','SET_FLAG','WAIT_FLAG','BAR','VGATHER','VNCHWCONV','MOV_SRC_TO_DST_ALIGN'):
  nums=[a.get(group,0) for a in dx];out[group]=sum(nums);out[group+'_max']=max(nums)
 print(tag,x['first'],len(dx),out['_all'],out['DIV'],out['REM'],out['MOV_SRC_TO_DST_ALIGN'],out['WAIT_FLAG'])
 stats.append(out)
 for core,v in x['stats']:cores.append(dict(tag=tag,task=x['first'],core=core,**v))
write('instructions.csv',stats)
keys=dict.fromkeys([k for a in cores for k in a],0)
write('instr_per_core.csv',[{**keys,**a} for a in cores])
