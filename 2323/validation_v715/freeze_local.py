import json,hashlib,zipfile,io,re,difflib,stat,copy
from pathlib import Path
R=Path(__file__).resolve().parent;P=R.parent;W=R/'work'
sha=lambda b:hashlib.sha256(b).hexdigest()
mf=json.loads((R/'source-manifests.json').read_text())
def hashes(p):
 return {f.relative_to(p).as_posix():sha(f.read_bytes()) for f in p.rglob('*') if f.is_file()}
def dump(file,data):
 (R/file).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
def produce(name,files):
 buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for n,f in files.items():
   data=f.read_bytes()
   zi=zipfile.ZipInfo(n,(2026,12,12,0,0,0));zi.create_system=3;zi.external_attr=0o100644<<16
   z.writestr(zi,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
 with zipfile.ZipFile(buf) as z:assert z.testzip() is None and len(z.namelist())==len(files)
 data=buf.getvalue()
 if name.exists():assert name.read_bytes()==data
 else:name.write_bytes(data)
 print(name.name,len(data),sha(data))
for tag in ['stripe_safe','dense_safe']:
 code=W/tag/'code'
 assert hashes(code)==mf[tag]
 patch=''
 for n in mf['baseline']:
  old=(W/'baseline/code'/n).read_bytes();new=(code/n).read_bytes()
  assert sha(old)==mf['baseline'][n] and b'\r' not in new and new.endswith(b'\n')
  if old!=new:
   patch+=''.join(difflib.unified_diff(old.decode().splitlines(True),new.decode().splitlines(True),'a/'+n,'b/'+n))
 (R/(tag+'-v714.patch')).write_bytes(patch.encode())
 print(tag,'delta',sum(s.startswith('+') and not s.startswith('+++') for s in patch.splitlines()),sum(s.startswith('-') and not s.startswith('---') for s in patch.splitlines()))
def log(n):return (R/('dense_safe-'+n+'.log')).read_text()
assert 'PASSED_CASES=18632' in log('regression') and 'EXTENDED_CASES=10080' in log('extended') and 'STRATIFIED_CASES=528' in log('stratified')
assert 'RAW_MODEL_CASES=2614' in log('raw2614') and 'totalChecked=1160 totalRawExecuted=899 key5Executed=537' in log('direct')
assert 'stripe-edge-pass 2130 raw=2130 key5=2130' in log('stripe_edges')
n=sum(int(re.search(r'CASES=(\d+)',log('dtype'+str(i)))[1]) for i in [0,1,27,2,4,6,7,3,8,9,10]);assert n==1287
assert sum(int(re.search('totalRawExecuted=(\\d+)',log('typed'+str(i)))[1]) for i in [1,2,4,8])==899
dump('local-release.json',dict(compiler='g++ -O3 -std=c++17',regression=18632,extended=10080,stratified=528,typed_high_level=n,raw_v714=2614,raw_direct=899,raw_typed_replay=899,raw_stripe_boundaries=2130,byte_exact_executions=37069,additional_tiling_only=522,distinct_shapes=False,raw_peak_ub=188416,legacy_peak_ub=192512,max_dma_blocks=4095))
base=P/'ConfusionTransposeD_2323_v7.14.zip'
assert sha(base.read_bytes())=='4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4'
hand={p.name:p for p in [base,P/'validation_v714/regression-suite.zip',R/'GEMINI_NEXT_TASK.md',R/'gemini-training-210.json',R/'gemini/scripts/make_v715_raw_model.py',R/'gemini/scripts/direct_raw_v715_test.cpp']}
produce(R/'Gemini_2323_next.zip',hand)
if __name__=='__main__':
 print('verified local checks')
