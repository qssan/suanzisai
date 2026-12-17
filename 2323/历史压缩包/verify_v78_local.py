import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREVIOUS = Path(r'C:\Users\LENOVO\AppData\Local\Temp\ctd-v77-vrlbs0z2')
WORK = Path(tempfile.mkdtemp(prefix='ctd-v78-'))
(ROOT / 'v78-workdir.txt').write_text(str(WORK) + '\n', encoding='utf-8')
for name in ['mock_ascend.hpp', 'suspects.cpp', 'hardware.py', 'hardware77.py', 'hardware_edge.py']:
    shutil.copy2(PREVIOUS / name, WORK / name)
shutil.copytree(PREVIOUS / 'mock_inc', WORK / 'mock_inc')
report = {'workdir': str(WORK), 'versions': {}}
for tag, archive in [('v6A', 'ConfusionTransposeD_2323_v6A.zip'), ('v76', 'ConfusionTransposeD_2323_v7.6.zip'), ('v77', 'ConfusionTransposeD_2323_v7.7.zip')]:
    dest = WORK / tag
    dest.mkdir()
    with zipfile.ZipFile(ROOT / archive) as z:
        assert z.testzip() is None
        z.extractall(dest)
        files = [n for n in z.namelist() if not n.endswith('/')]
        assert len(files) == 38, (tag, len(files))
    code = dest / 'code'
    assert code.is_dir(), list(dest.iterdir())
    if tag == 'v77':
        current = {p.relative_to(ROOT / 'code').as_posix(): p.read_bytes() for p in (ROOT / 'code').rglob('*') if p.is_file()}
        snapshot = {p.relative_to(code).as_posix(): p.read_bytes() for p in code.rglob('*') if p.is_file()}
        assert current == snapshot, 'working sources differ from v7.7 archive'
        tiling = current['op_host/confusion_transpose_d_tiling.cpp'].decode()
        report['v77_tiling'] = {'lines': len(tiling.splitlines()), 'open_braces': tiling.count('{'), 'close_braces': tiling.count('}'), 'sha256': hashlib.sha256(tiling.encode()).hexdigest()}
    cmd = ['g++', '-O3', '-std=c++17', '-I' + str(WORK), '-I' + str(WORK / 'mock_inc'), '-I' + str(code), '-I' + str(code / 'op_kernel'), str(WORK / 'suspects.cpp'), '-o', str(WORK / (tag + '.exe'))]
    with (WORK / (tag + '-compile.log')).open('w') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    with (WORK / (tag + '-local.txt')).open('w') as f:
        subprocess.run([str(WORK / (tag + '.exe'))], stdout=f, stderr=subprocess.STDOUT, check=True)
    output = (WORK / (tag + '-local.txt')).read_text()
    assert 'PASSED_CASES=9890' in output, output
    report['versions'][tag] = {'passed': 9890, 'last_line': output.splitlines()[-1]}
    print(tag, report['versions'][tag], flush=True)
(ROOT / 'v78-local-initial.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print('WORKDIR=' + str(WORK), flush=True)
