import os,lzma,json,subprocess,collections
from pathlib import Path
R=Path(__file__).resolve().parent
os.chdir(R)
env=os.environ.copy();env['PATH']='C:/msys64/ucrt64/bin;'+env['PATH']
specs=json.loads(lzma.decompress(Path('specs.json.xz').read_bytes()))
out={}
for label,items in specs.items():
 records={}
 for tag in ['baseline','dense_safe']:
  proc=subprocess.run(['work/'+tag+'-routes.exe'],env=env,input='\n'.join(items.values())+'\n',capture_output=True,text=True)
  if proc.returncode:print(proc.stderr);raise RuntimeError(label)
  assert len(items)==len(proc.stdout.splitlines())
  for n,line in zip(items,proc.stdout.splitlines()):
   key,blocks,tile,stripe,word=map(int,line.split())
   d=records.setdefault(n,{'key':key})
   assert d['key']==key
   d[tag]={'blocks':blocks,'tile':tile,'span':stripe,'word':word}
 out[label]=records
 print(label,collections.Counter(r['key'] for r in records.values()),'multi5',sum(r['key']==5 and r['dense_safe']['blocks']>1 for r in records.values()),'tail fix',sum(r['baseline']['tile']!=r['dense_safe']['tile'] for r in records.values()))
 if label=='500':
  for k in ('public2_u4_0','nhwc_c80_p2_dt4_off32','mat_16x64_dt1_off0'):print(k,records[k]['key'])
Path('routes.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8',newline='\n')
