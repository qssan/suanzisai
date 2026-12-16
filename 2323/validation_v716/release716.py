"""Reproduce the byte-verified 2323 archive for the final 910B3 build."""
import io,json,zipfile,re
from prepare716 import R,W,paths,sha,fingerprint,base,cur
def write_json(p,d):
 p.write_bytes((json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode())
def read(p):return json.loads((R/p).read_bytes())
def main():
 parent=R.parent
 s=read('status.json')
 d=paths(W/'span'/'code')
 lean=paths(W/'lean'/'code')
 old=paths(parent/'code')
 assert d.keys()==base.keys()==cur.keys() and old in (cur,d)
 assert len(d)==38 and all(b'\r' not in b and b.endswith(b'\n') for b in d.values())
 assert all(not x.is_symlink() for x in (parent/'code').rglob('*'))
 assert fingerprint(lean)=='ded32f6c6c598216eb93fb201631cec4bcb05ce3343b68ee5b711f4dbd89863f'
 assert fingerprint(d)=='93fee973f53bc3d50512ffe6f7e27908a6be47c97093a6edf7b85da3e35d1eba'
 assert [n for n in d if d[n]!=lean[n]]==['op_host/confusion_transpose_d_tiling.cpp']
 assert s['files']=={n:sha(v) for n,v in (lean if s['selected_for_validation']=='lean' else d).items()}
 def log(t):return (R/('span-'+t+'.log')).read_text(encoding='utf8')
 for kind,evidence in [('raw','RAW_MODEL_CASES=2614'),('short','checked=27327 exact=27327 skipped=0 key13=17901'),('regression','PASSED_CASES=18632'),('extended','EXTENDED_CASES=10080'),('stratified','STRATIFIED_CASES=528'),('extra','checked=11616 executed=9145')]:
  assert evidence in log(kind)
 assert sum(int(re.search(r'CASES=(\d+)',log('dtype'+str(i)))[1]) for i in [0,1,27,2,4,6,7,3,8,9,10])==1287
 assert sum(int(re.search(r'exact (\d+)',log('replay'+str(i)))[1]) for i in [1,2,4,8])==3240
 assert sum(map(int,re.findall(r'\d+:(\d+)',next(l for l in log('direct').splitlines() if l.startswith('EXECUTED_BY_KEY')))))==930
 s['local_breakdown']['short']=27327
 s.update(fingerprint=fingerprint(d),selected_for_validation='span',files={n:sha(v) for n,v in d.items()},local_byte_exact_executions=sum(s['local_breakdown'].values()))
 assert s['local_byte_exact_executions']==73783 and s['local_tiling_only']==3053
 for src in (base,cur):
  assert sorted(n for n in d if d[n]!=src[n])==sorted(s['changed_vs_v714'])
 summaries={}
 for lab,count,board in [('b3span',4449,'Ascend910B3')]:
  v=read(lab+'-hardware.json')
  assert v['board']==board and v['source']==s['fingerprint']
  assert v['bundle_sha256']==sha((R/(lab+'.tar.xz')).read_bytes())
  assert v['executions']==count and v['checks']['span']==dict(all11=297,a=500,b=500,hold=400,focus=30,target=781,key5=340,edge=34,bias=40,short=1527)
  assert len(v['elf'])==11 and all(set(t['diff'])<={'9','10'} for t in v['elf'].values())
  assert len(v['simulator']['cases'])==10
  rates={k:v[k]['all']['geo'] for k in ['500','hold','focus_first40','focus_last50']}
  rates['small500']=v['500']['le32KiB']['geo']
  assert all(x>1 for x in rates.values())
  summaries[board]=dict(executions=count,geomean_vs_v714=rates,report=lab+'-hardware.json',evidence_sha256=v['bundle_sha256'])
 with zipfile.ZipFile(parent/'ConfusionTransposeD_2323_v6A.zip') as z:
  regular=[v.filename for v in z.infolist() if not v.is_dir()]
 with zipfile.ZipFile(parent/'ConfusionTransposeD_2323_v7.14.zip') as z:
  names=z.namelist()
 assert len(regular)==len(names)==38 and set(regular)==set(names)=={'code/'+n for n in d}
 dst=parent/'ConfusionTransposeD_2323_v7.16.zip'
 buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w') as z:
  for n in names:
   f=zipfile.ZipInfo(n,(2026,12,14,0,0,0))
   f.create_system=3
   f.external_attr=0o100644<<16
   z.writestr(f,d[n[5:]],compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
 raw=buf.getvalue()
 def verify(archive):
  with zipfile.ZipFile(archive) as z:
   assert z.testzip() is None and z.namelist()==names
   assert {n[5:]:z.read(n) for n in names}==d
 verify(io.BytesIO(raw))
 if dst.exists():assert dst.read_bytes()==raw
 else:
  with dst.open('xb') as f:f.write(raw)
 for n in s['changed_vs_v714']:
  path=parent/'code'/n
  if old[n]!=d[n]:
   assert path.read_bytes()==cur[n]
   path.write_bytes(d[n])
 assert paths(parent/'code')==d
 verify(dst)
 p=dict(name=dst.name,size=len(raw),sha256=sha(raw),files=len(names),crc='pass',line_endings='LF',terminal_lf=True,source=s['fingerprint'],judge='Pending')
 write_json(R/'package.json',p)
 s.pop('native_observed_before_disconnect',None)
 s.update(main_tree='v7.16',official_package=True,package=p,native=summaries,simulator_B3=10,pending=['CANNJudge'],earlier_lean_ablations=['lean-hardware.json','board3-hardware.json','recheck3-hardware.json'])
 write_json(R/'status.json',s)
 print(json.dumps(p))
if __name__=='__main__':main()
