from pathlib import Path
import hashlib,json,tarfile,subprocess
r=Path('/workspace/ctd_v713_hw')
items={}
def add(p, name):
    if p.is_file(): items[name]=p
for p in r.glob('*'):
    if p.is_file() and p.suffix in ['.py','.sh','.json','.log','.exit','.txt']:
        add(p,'round/'+p.name)
for folder in r.iterdir():
    if folder.is_dir():
        for p in folder.glob('*.json'):
            add(p,'round/'+folder.name+'/'+p.name)
for folder,label,tags in [
    (Path('/workspace/ctd_v712_hw/selected'),'v712',['final713a','final713b','final713ca','final713cb','final713cc','final713hold','dtype713a','dtype713b']),
    (Path('/workspace/ctd_v78_hw/v79final'),'v79',['final713a','final713b'])]:
    for tag in tags:add(folder/(tag+'.json'),'baselines/'+label+'/'+tag+'.json')
for p in Path('/workspace/ctd_v78_hw').glob('hardware*.py'):add(p,'infrastructure/v78/'+p.name)
for folder in ['ctd_v710_hw','ctd_v711_hw']:
    for p in Path('/workspace',folder).glob('hardware*.py'):add(p,'infrastructure/'+folder+'/'+p.name)
add(Path('/workspace/ctd_v78_hw/disasm78/compare_all.py'),'infrastructure/compare_all.py')
for version,folder in [('v712',Path('/workspace/ctd_v712_hw/selected')),('v713',r/'final')]:
    for p in (folder/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d').glob('*.json'):
        if json.loads(p.read_text())['supportInfo']['inputs'][0]['dtype']=='float32':
            add(p,'elf/'+version+'/float32.json');add(p.with_suffix('.o'),'elf/'+version+'/float32.o')
for p in (r/'final-b3-model').glob('*/spec.txt'):add(p,'b3-model/'+p.parent.name+'/spec.txt')
try:
    (r/'board-info.txt').write_text(subprocess.check_output(['npu-smi','info'],text=True))
except Exception as e:(r/'board-info.txt').write_text(str(e))
add(r/'board-info.txt','round/board-info.txt')
manifest={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in sorted(items.items())}
(r/'evidence-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
add(r/'evidence-manifest.json','evidence-manifest.json')
out=r/'hardware-evidence.tar.xz'
with tarfile.open(out,'w:xz',preset=9) as t:
    for name,p in sorted(items.items()):t.add(p,arcname=name,recursive=False)
print('EVIDENCE',out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest(),len(items))
