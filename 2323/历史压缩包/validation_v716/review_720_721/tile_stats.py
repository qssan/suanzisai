from audit_inputs import *
import gzip
z=zipfile.ZipFile(d/'validation_v721_gemini.zip')
z20=zipfile.ZipFile(d/'validation_v720_gemini.zip')
def read(tag,typ,shard):
 if tag in ['WideCore','DirectCore','Direct32']:
  p=next((r.parent/'round4'/typ/tag).glob('*/soft/'+shard))
  b=p.read_bytes()
  m=json.loads(p.with_name(shard[:-6]+'json').read_bytes())
  assert h(b)==m.get('output',m.get('output_sha256')) and m['ok']
 else:
  pack=z20 if tag=='M1111' else z
  b=pack.read(next(n for n in pack.namelist() if n.startswith(typ+'/'+tag+'/') and n.endswith('/soft/'+shard)))
 return list(csv.DictReader(io.StringIO(gzip.decompress(b).decode())))
keys='read_segments write_segments read_calls write_calls read_lt32 write_lt32 max_segments_per_core read_bytes gather_calls trans5hd_calls'.split()
result=[];flagged=[]
for typ in ['runs','neighbors']:
 names=sorted(f.name for f in (r.parent/'round4'/typ/'WideCore').glob('*/soft/*.csv.gz'))
 assert len(names)==(290 if typ=='runs' else 8)
 totals=collections.defaultdict(collections.Counter)
 for shard in names:
  suite={'train500.csv.gz':'500','large_proxy.csv.gz':'96'}.get(shard,typ)
  aa=read('base',typ,shard)
  for t in ['WideCore','DirectCore','V21_CHAMP32K','M1110_T02a','M1111','V21_CHAMP16K']:
   bb=read(t,typ,shard)
   assert len(aa)==len(bb)
   for a,b in zip(aa,bb):
    assert a['name']==b['name']
    x=totals[t,suite];x['n']+=1
    x['ub']=max(x['ub'],int(b['peak_ub']));x['blocks']=max(x['blocks'],int(b['max_dma_blocks']))
    if a==b:continue
    x['changed']+=1
    vals={k:int(b[k])-int(a[k]) for k in keys}
    vals['total_seg']=vals['read_segments']+vals['write_segments']
    for k,v in vals.items():
     x[k]+=v;x[k+'_higher']+=v>0
    if suite in ('500','96'):
     flagged.append(dict(tag=t,suite=suite,case=a['name'],before=a['key'],after=b['key'],**vals))
 for (t,s),x in sorted(totals.items()):
  result.append(dict(tag=t,suite=s,**x))
 for t in set(t for t,s in totals):
  if typ=='runs':
   x=totals[t,'runs'].copy()
   for s in ['500','96']:
    mx={k:max(x[k],totals[t,s][k]) for k in ['ub','blocks']}
    x.update(totals[t,s])
    for k,v in mx.items():x[k]=v
   result.append(dict(tag=t,suite='sweep',**x))
write('tile_stats.csv',result);write('fixed_changes.csv',flagged)
for a in result:
 if a['suite'] in ['96','sweep','neighbors','500'] and a['tag'] in ['WideCore','DirectCore','M1110_T02a']:
  print(*(a[k] for k in ['tag','suite','n','read_segments','write_segments','total_seg','total_seg_higher','read_calls','max_segments_per_core','write_segments_higher','read_calls_higher']))
