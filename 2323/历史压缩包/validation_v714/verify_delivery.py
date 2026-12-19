from pathlib import Path
import json,hashlib,zipfile,tarfile
R=Path(__file__).resolve().parent;P=R.parent
read=lambda n:json.loads((R/n).read_text(encoding='utf-8'))
sha=lambda b:hashlib.sha256(b).hexdigest()
m=read('final-source-manifest.json');p=read('package.json');h=read('hardware-summary.json')
assert m==h['source_manifest'] and p['source_manifest_sha256']==sha(json.dumps(m,sort_keys=True,separators=(',',':')).encode())
archive=P/'ConfusionTransposeD_2323_v7.14.zip'
assert archive.stat().st_size==p['bytes']==59689 and sha(archive.read_bytes())==p['sha256']
with zipfile.ZipFile(archive) as z,zipfile.ZipFile(P/'ConfusionTransposeD_2323_v6A.zip') as base:
 expected={n for n in base.namelist() if not n.endswith('/')}
 assert len(z.namelist())==38 and set(z.namelist())==expected and z.testzip() is None
 assert {q.relative_to(P/'code').as_posix() for q in (P/'code').rglob('*') if q.is_file()}==set(m)
 for n,hs in m.items():
  data=(P/'code'/n).read_bytes()
  assert z.read('code/'+n)==data and sha(data)==hs and b'\r' not in data and data.endswith(b'\n')
for n in ['regression-suite.zip','native-drivers.zip']:
 with zipfile.ZipFile(R/n) as z:assert z.testzip() is None
e=read('evidence-info.json');data=(R/'hardware-evidence.tar.xz').read_bytes()
assert sha(data)==e['sha256'] and len(data)==e['bytes']
with tarfile.open(R/'hardware-evidence.tar.xz') as t:
 em=json.load(t.extractfile('manifest.json'));assert len(t.getmembers())==e['files']
 assert all(sha(t.extractfile(n).read())==hs for n,hs in em.items())
log=(P.parent/'ICT/OPTIMIZATION_LOG.md').read_text(encoding='utf-8')
assert log.count('| `v7.14` |')==1 and log.count('### [GPT Turn] 2323 v7.14 -')==1
assert (R/'local-logs/raw-model-old.log').exists() and len(read('b3-model-check.json')['cases'])==5
assert h['total_configuration_executions']==5604
assert not (R/'work').exists()
print('FINAL_38_FILES_LF_CRC_SHA_EVIDENCE_LOG_PASS')
print('ZIP',p['bytes'],p['sha256'])
