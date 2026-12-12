from freeze_local import *
import tarfile
target=P/'code'
dest=P/'ConfusionTransposeD_2323_v7.15.zip'
src=W/'dense_safe/code'
candidate=hashes(src)
assert candidate==mf['dense_safe']
assert hashes(target) in [mf['baseline'],candidate], 'Main source drift, reconcile before release'
fingerprint=sha(json.dumps(candidate,sort_keys=True,separators=(',',':')).encode())
assert len(candidate)==38
with tarfile.open(R/'final.tar.xz') as t:
 d=json.load(t.extractfile('meta.json'))['dense_safe']
assert d['tree']==fingerprint and len(d['elf'])==11
s=json.loads((R/'hardware-summary.json').read_text())
assert sha((R/'final.tar.xz').read_bytes())==s['final']['sha256']
v=s['dense_safe']
assert not v['legacy_differences'] and v['340']['all']['geo']>1 and v['500']['all']['geo']>1
assert v['checks']['stripes']==286 and v['checks']['stress']==480 and v['checks']['all11']==297
assert len(json.loads((R/'b3-model-check.json').read_text())['cases'])==6
changes=[n for n in candidate if candidate[n]!=mf['baseline'][n]]
assert set(changes)=={'op_kernel/confusion_transpose_d.cpp','op_host/confusion_transpose_d_tiling.cpp'}
with zipfile.ZipFile(P/'ConfusionTransposeD_2323_v6A.zip') as z:
 paths={i.filename for i in z.infolist() if not i.is_dir()}
with zipfile.ZipFile(base) as z:
 names=z.namelist()
 assert set(names)==paths=={'code/'+n for n in candidate}
 assert all(sha(z.read(n))==mf['baseline'][n[5:]] for n in names)
files={n:src/n[5:] for n in names}
produce(dest,files)
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None and z.namelist()==names and len(names)==38
 for n in names:
  data=z.read(n);assert b'\r' not in data and data.endswith(b'\n') and sha(data)==candidate[n[5:]]
for n in changes:
 old=(target/n).read_bytes()
 assert sha(old) in [mf['baseline'][n],candidate[n]]
 if sha(old)!=candidate[n]:(target/n).write_bytes((src/n).read_bytes())
assert hashes(target)==candidate
dump('package.json',dict(problem='2323 ConfusionTransposeD',version='v7.15',judge_status='Pending',file=dest.name,bytes=dest.stat().st_size,sha256=sha(dest.read_bytes()),regular_files=38,cr_bytes=0,trailing_lf=True,testzip=None,modified_files=changes,source_manifest_sha256=fingerprint,hardware='Ascend910B2',simulator='Ascend910B3',config_executions=v['executions']))
print('Verified source = build = ZIP',fingerprint)
