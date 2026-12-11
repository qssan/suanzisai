"""Apply the frozen, device-tested source and produce the 38-file submission."""
from pathlib import Path
import difflib,hashlib,json,re,zipfile

root=Path.cwd()/'2323'
validation=root/'validation_v713'
source=validation/'work/final/code'
dest=root/'code'
sha=lambda b:hashlib.sha256(b).hexdigest()
write=lambda p,s:p.write_text(s,encoding='utf-8',newline='\n')
baseline=zipfile.ZipFile(root/'ConfusionTransposeD_2323_v6A.zip')
paths=[n for n in baseline.namelist() if not n.endswith('/')]
assert len(paths)==38 and all(n.startswith('code/') for n in paths)
expected={n[5:] for n in paths}
manifest=json.loads((validation/'final-source-manifest.json').read_text())
hardware=json.loads((validation/'hardware-summary.json').read_text())
assert manifest==hardware['source_manifest']
assert len(manifest)==38 and set(manifest)==expected
assert hardware['total_configuration_executions']==4436
assert all(v['failures']==0 for v in hardware['checks'].values())
assert len(json.loads((validation/'b3-model-check.json').read_text())['cases'])==3
assert {p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}==expected
assert {p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file()}==expected

preserve={
    'v7.9':'07403a47519f748d3824fd61466b35f2a36dd89a93eb829386078cb64c1a4959',
    'v7.10':'92bd40029beed4d5ad2ecbd2ff5bff8e30626fbf6c8619cd9766e820e909e865',
    'v7.12':'e8aeba48360416cd1c4b13d337b6ad74f7d89cfef1960c9f2861d8f9b7a359da'}
for v,h in preserve.items():assert sha((root/f'ConfusionTransposeD_2323_{v}.zip').read_bytes())==h
old=zipfile.ZipFile(root/'ConfusionTransposeD_2323_v7.12.zip')
for n in paths:assert (dest/n[5:]).read_bytes()==old.read(n),'main source changed since staging'
changes=[];patch=[]
for n in sorted(paths):
    rel=n[5:];data=(source/rel).read_bytes()
    assert b'\r' not in data and data.endswith(b'\n') and sha(data)==manifest[rel]
    before=old.read(n)
    if before!=data:
        changes.append(rel)
        patch.extend(difflib.unified_diff(before.decode().splitlines(True),data.decode().splitlines(True),fromfile='v7.12/'+rel,tofile='v7.13/'+rel))
    (dest/rel).write_bytes(data)
assert len(changes)==6
write(validation/'final-v712.patch',''.join(patch))

package=root/'ConfusionTransposeD_2323_v7.13.zip'
assert not package.exists(),'refuse to overwrite an existing version package'
with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for n in paths:
        info=zipfile.ZipInfo(n,(2026,12,11,19,0,0))
        info.compress_type=zipfile.ZIP_DEFLATED
        info.external_attr=baseline.getinfo(n).external_attr
        z.writestr(info,(dest/n[5:]).read_bytes(),compresslevel=9)
with zipfile.ZipFile(package) as z:
    assert len(z.namelist())==38 and z.testzip() is None and set(z.namelist())==set(paths)
    for n in z.namelist():
        b=z.read(n);assert b'\r' not in b and b.endswith(b'\n') and sha(b)==manifest[n[5:]]
        assert b==(dest/n[5:]).read_bytes()

# Archive the strict standalone mock, including every source needed to reproduce it.
work=validation/'work';harness=validation/'regression-suite.zip'
with zipfile.ZipFile(harness,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    names=['regression.cpp','extended.cpp','stratified.cpp','dtype_specialized.cpp','stratified-cases.txt','mock_ascend.hpp']
    names += [p.relative_to(work).as_posix() for p in (work/'mock_inc').rglob('*') if p.is_file()]
    for n in names:z.writestr(n,(work/n).read_bytes())
    z.writestr('README.md', '''# Reproduce final V7.13 local regression
Unzip here. Pass the absolute final code directory as CODE and run from this harness directory.
Use g++ -O3 -std=c++17 -DCTD_SOFT_MOCK -I. -Imock_inc -I<CODE> regression.cpp -o regression.exe
Repeat for extended.cpp and stratified.cpp. Assertions must stay enabled.
For dtype_specialized.cpp add -DCTD_TEST_DTYPE=<id> and -DDTYPE_X=<storage_type>.
Map 0/3/8 to uint32_t, 1/27/6/7 to uint16_t, 2/4 to uint8_t, 9/10 to uint64_t.
Run all 11 IDs: 0,1,27,2,4,6,7,3,8,9,10.
The raw key intentionally uses its high-level equivalent under CTD_SOFT_MOCK;
native CANN and the official B3 binary model separately verify actual raw instructions.
CPU mock latency fields are not hardware measurements.
''')
assert zipfile.ZipFile(harness).testzip() is None
for p in work.glob('final*.log'):(validation/p.name).write_bytes(p.read_bytes())
local={'compiler':'g++ -O3 -std=c++17','main':18632,'extended':10080,'stratified':528,
       'dtype_specialized':1287,'precision_total':30527,'idle_guards':5,'quotient_checks':1310720,
       'failures':0,'max_ub_bytes':192512,'max_dma_block_count':4095,
       'raw_mock_limitation':'Host/LUT/high-level equivalent only; raw instructions verified natively and in B3 model',
       'official_gtest_run':False}
write(validation/'local-summary.json',json.dumps(local,indent=2)+'\n')
metadata={'version':'v7.13','problem':'2323 ConfusionTransposeD','judge_status':'Pending',
          'path':str(package),'bytes':package.stat().st_size,'sha256':sha(package.read_bytes()),
          'regular_files':38,'directory_entries':0,'testzip':None,'cr_bytes':0,'trailing_lf':True,
          'source_manifest_sha256':sha(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()),
          'modified_files':changes,'hardware_board':'Ascend910B2','cann':'9.1.0',
          'native_configurations':4436,'b3_model_cases':3,
          'hardware_evidence_bytes':(validation/'hardware-evidence.tar.xz').stat().st_size,
          'hardware_evidence_sha256':sha((validation/'hardware-evidence.tar.xz').read_bytes()),
          'prior_package_hashes':preserve}
write(validation/'package.json',json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
write(validation/'status.json',json.dumps({'source':'applied frozen final','local':'PASS','cann_build':'PASS',
    'native':'4436 configurations PASS on Ascend910B2','b3_model':'3 fresh-output cases PASS',
    'pmu':'unavailable: profiling channel start failed; CLI exit zero is not success',
    'judge':'Pending'},indent=2)+'\n')
print('PACKAGE',metadata['bytes'],metadata['sha256'])
print('MANIFEST',metadata['source_manifest_sha256'])
print('MODIFIED_FILES',len(changes),'FILES',38,'CRC_PASS')
