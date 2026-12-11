"""Apply only the frozen, tested 2323 candidate and package the baseline manifest."""
from pathlib import Path
import json,hashlib,zipfile,difflib
R=Path(__file__).resolve().parent;P=R.parent;S=R/'work/final/code';D=P/'code'
read=lambda n:json.loads((R/n).read_text(encoding='utf-8'))
sha=lambda b:hashlib.sha256(b).hexdigest()
write=lambda p,s:p.write_text(s,encoding='utf-8',newline='\n')
m=read('final-source-manifest.json');h=read('hardware-summary.json');l=read('local-summary.json');model=read('b3-model-check.json')
assert m==h['source_manifest'] and l['failures']==0 and l['combined_precision_executions']==33141
assert h['native_build']=='PASS' and all(v['failures']==0 for v in h['checks'].values())
assert h['comparison500_vs_v713']['all']['geomean_speedup']>1 and h['comparison500_vs_v713']['le32K']['geomean_speedup']>1
assert len(model['cases'])==5 and all(v['fresh'] for v in model['cases'])
with zipfile.ZipFile(P/'ConfusionTransposeD_2323_v6A.zip') as b: paths=[n for n in b.namelist() if not n.endswith('/')];attrs={n:b.getinfo(n).external_attr for n in paths}
assert len(paths)==38 and all(n.startswith('code/') and not n.endswith('/') for n in paths)
expected={n[5:] for n in paths};assert set(m)==expected
assert {p.relative_to(S).as_posix() for p in S.rglob('*') if p.is_file()}==expected
assert {p.relative_to(D).as_posix() for p in D.rglob('*') if p.is_file()}==expected
preserve={'v7.9':'07403a47519f748d3824fd61466b35f2a36dd89a93eb829386078cb64c1a4959',
 'v7.10':'92bd40029beed4d5ad2ecbd2ff5bff8e30626fbf6c8619cd9766e820e909e865',
 'v7.12':'e8aeba48360416cd1c4b13d337b6ad74f7d89cfef1960c9f2861d8f9b7a359da',
 'v7.13':'05a57c29916ec67e5d5c50090e63045019de1a9fd381676e955e0534fe7c6201'}
for v,hs in preserve.items():assert sha((P/f'ConfusionTransposeD_2323_{v}.zip').read_bytes())==hs
old=zipfile.ZipFile(P/'ConfusionTransposeD_2323_v7.13.zip');changes=[];patch=[]
for n in paths:
 before=old.read(n);data=(S/n[5:]).read_bytes()
 assert sha(data)==m[n[5:]] and b'\r' not in data and data.endswith(b'\n')
 assert (D/n[5:]).read_bytes() in (before,data),'main changed outside staged source'
 if data!=before:
  changes.append(n[5:]);patch.extend(difflib.unified_diff(before.decode().splitlines(True),data.decode().splitlines(True),fromfile='v7.13/'+n[5:],tofile='v7.14/'+n[5:]))
package=P/'ConfusionTransposeD_2323_v7.14.zip'
if not package.exists():
 with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for n in paths:
   info=zipfile.ZipInfo(n,(2026,12,12,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=attrs[n]
   z.writestr(info,(S/n[5:]).read_bytes(),compresslevel=9)
with zipfile.ZipFile(package) as z:
 assert len(z.namelist())==38 and set(z.namelist())==set(paths) and z.testzip() is None
 for n in paths:assert z.read(n)==(S/n[5:]).read_bytes()
for n in paths:(D/n[5:]).write_bytes((S/n[5:]).read_bytes())
write(R/'final-v713.patch',''.join(patch))
for p in (R/'work').glob('final*.log'):(R/p.name).write_bytes(p.read_bytes())
with zipfile.ZipFile(R/'regression-suite.zip','w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 names=['regression.cpp','extended.cpp','stratified.cpp','dtype_specialized.cpp','stratified-cases.txt','mock_ascend.hpp']
 names += [p.relative_to(R/'work').as_posix() for p in (R/'work/mock_inc').rglob('*') if p.is_file()]
 for n in names:z.writestr('work/'+n,(R/'work'/n).read_bytes())
 for n in ['raw_model.cpp','make_variant_model.py']:z.writestr(n,(R/n).read_bytes())
 for n in ['final_model.cpp','final_model_body.inc']:z.writestr('work/'+n,(R/'work'/n).read_bytes())
assert zipfile.ZipFile(R/'regression-suite.zip').testzip() is None
meta={'version':'v7.14','problem':'2323 ConfusionTransposeD','judge_status':'Pending','bytes':package.stat().st_size,
 'sha256':sha(package.read_bytes()),'regular_files':38,'directory_entries':0,'testzip':None,'cr_bytes':0,'trailing_lf':True,
 'source_manifest_sha256':h['source_manifest_sha256'],'modified_files':changes,'hardware_board':h['board'],'cann':h['cann'],
 'local_precision_executions':l['combined_precision_executions'],'native_configuration_executions':h['total_configuration_executions'],
 'b3_binary_model_cases':len(model['cases']),'physical_B3_tested':False}
write(R/'package.json',json.dumps(meta,indent=2)+'\n')
write(R/'status.json',json.dumps({'source':'applied frozen final','local':'PASS','cann_build':'PASS',
 'native':str(h['total_configuration_executions'])+' configurations PASS on Ascend910B2',
 'b3_binary_model':'5 fresh-output cases PASS','physical_B3_tested':False,'judge':'Pending'},indent=2)+'\n')
print('PACKAGE',meta['bytes'],meta['sha256']);print('SOURCE',meta['source_manifest_sha256']);print('FILES',changes)
