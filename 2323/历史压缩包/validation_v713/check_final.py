from pathlib import Path
import hashlib,json,zipfile,tarfile,re
root=Path.cwd();r=root/'2323';v=r/'validation_v713'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
p=read(v/'package.json');m=read(v/'final-source-manifest.json')
files=[f for f in (r/'code').rglob('*') if f.is_file()];assert len(files)==38
actual={f.relative_to(r/'code').as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
assert actual==m
assert all(b'\r' not in f.read_bytes() and f.read_bytes().endswith(b'\n') for f in files)
with zipfile.ZipFile(r/'ConfusionTransposeD_2323_v7.13.zip') as z:
    assert len(z.namelist())==38 and z.testzip() is None
    assert all(z.read('code/'+n)==(r/'code'/n).read_bytes() for n in m)
assert hashlib.sha256((r/'ConfusionTransposeD_2323_v7.13.zip').read_bytes()).hexdigest()==p['sha256']
for ver,sha in p['prior_package_hashes'].items():
    assert hashlib.sha256((r/f'ConfusionTransposeD_2323_{ver}.zip').read_bytes()).hexdigest()==sha
assert zipfile.ZipFile(v/'regression-suite.zip').testzip() is None
with tarfile.open(v/'hardware-evidence.tar.xz') as t:
    entries=json.loads(t.extractfile('evidence-manifest.json').read())
    assert all(hashlib.sha256(t.extractfile(n).read()).hexdigest()==h for n,h in entries.items())
    assert all(b'jt_' not in t.extractfile(n).read() for n in entries if n.endswith(('.sh','.py','.log','.json','.txt')))
for link in re.findall(r'\]\(([^)]+)\)',(v/'README.md').read_text(encoding='utf-8')):
    if not link.startswith(('http','mailto:')):assert (v/link).is_file(),link
log=(root/'ICT/OPTIMIZATION_LOG.md').read_text(encoding='utf-8')
assert '`v7.12`' in log and '**51.50**' in log
assert log.count('### [GPT Turn] 2323 v7.13 - ')==1
qa={'file_count':38,'lf_only':True,'trailing_lf':True,'zip_crc':True,
    'source_package_device_manifest_equal':True,'prior_packages_unchanged':True,
    'evidence_integrity':True,'credential_scan':True,'local_links':True,'package_sha256':p['sha256']}
(v/'final-qa.json').write_text(json.dumps(qa,indent=2)+'\n',encoding='utf-8',newline='\n')
print('FINAL_QA_PASS',p['bytes'],p['sha256'])
