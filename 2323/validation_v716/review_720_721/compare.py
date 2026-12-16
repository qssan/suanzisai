from audit_inputs import *
import gzip
z=zipfile.ZipFile(d/'validation_v721_gemini.zip')
rows=[];changes=[];regress=[]
for typ,pat,expect in [('runs','*.csv.gz',290),('neighbors','*_1024_20261215.csv.gz',8)]:
 for mode in ['raw','soft']:
  groups=['Direct32','DirectCore']
  def folder(t):return next((r.parent/'round4'/typ/t).glob('*/'+mode))
  f1,f2=map(folder,groups)
  shards=sorted(f1.glob(pat));assert len(shards)==expect
  cols=['write_segments','read_segments','write_calls','read_calls','max_segments_per_core','peak_ub','read_bytes'] if mode=='soft' else ['dma_write_blocks','dma_reads','dma_writes','vec_gather_elems','vec_gather_calls','pipe_barriers','sv_waits','vs_waits','peak_ub']
  sums=collections.defaultdict(collections.Counter)
  for part in shards:
   ref=f'{typ}/V21_CHAMP32K/839e5574f633f4c8/{mode}/'+part.name
   r1=part.read_bytes();r2=(f2/part.name).read_bytes()
   data=gzip.decompress(r1).replace(b'\r\n',b'\n')
   assert data==gzip.decompress(z.read(ref)),ref
   def parse(b):return list(csv.DictReader(io.StringIO(b.decode())))
   x=parse(data);y=parse(gzip.decompress(r2));assert len(x)==len(y)
   base=parse(gzip.decompress(z.read(ref.replace('V21_CHAMP32K/839e5574f633f4c8','base/93fee973f53bc3d5'))))
   for f in (part,f2/part.name):
    j=json.loads(f.with_name(f.name[:-6]+'json').read_bytes())
    assert j['ok'] and j['exit']==0 and h(f.read_bytes())==j.get('output',j.get('output_sha256'))
   for a,b,o in zip(x,y,base):
    assert a['name']==b['name']==o['name']
    g='fixed500' if 'train500' in part.name else 'large96' if 'large_proxy' in part.name else typ
    for which,c in [('S05B',b),('DirectCore-v716',o)]:
     target=a if which=='S05B' else b
     for dest in ({g,'sweep'} if typ=='runs' else {g}):
      counter=sums[dest,which];counter['routed']+=1
      if c.get('executed','1')!=target.get('executed','1'):counter['one_side']+=1;continue
      if c.get('executed')=='0':counter['skipped']+=1;continue
      counter['paired']+=1
      counter['key_changes']+=c['key']!=target['key']
      if c==target:continue
      counter['changed']+=1
      for k in cols:
       if not target[k] or not c[k]:counter[k+'_missing']+=1;continue
       delta=int(target[k])-int(c[k]);counter[k]+=delta;counter[k+'_higher']+=delta>0
     if which=='S05B' and a!=c and mode=='raw':
      changes.append(dict(suite=g,shard=part.name,case=a['name'],before=c['key'],after=a['key'],**{k:int(a[k])-int(c[k]) for k in cols}))
    if mode=='soft' and int(a['read_calls'])>int(o['read_calls']):
     regress.append(dict(suite=g,shard=part.name,case=a['name'],key=a['key'],ub=a['ub_cap'],**{k:int(a[k])-int(o[k]) for k in cols}))
  for (g,which),ct in sums.items():
   rows.append(dict(suite=g,mode=mode,compare=which,**ct))
full=dict.fromkeys(dict.fromkeys(k for a in rows for k in a),0)
write('direct_stats.csv',[{**full,**a} for a in rows]);write('s05b.csv',changes);write('read_call_risks.csv',regress)
print('identical tables=596')
for a in rows:
 if a['suite'] in ('sweep','neighbors','fixed500') and (a['compare']=='S05B' or a['mode']=='soft'):
  print(a['suite'],a['mode'],a['compare'],{k:v for k,v in a.items() if isinstance(v,int) and v and not k.endswith('higher')})
