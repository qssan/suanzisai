from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
WORK = Path((ROOT / 'v78-workdir.txt').read_text().strip())
trial = WORK / 'trial'
shutil.copytree(WORK / 'v77' / 'code', trial / 'code', dirs_exist_ok=True)
p = trial / 'code/op_host/confusion_transpose_d_tiling.cpp'
s = p.read_text()
s = s.replace('#include <algorithm>', '#include <algorithm>\n#include <cstdlib>', 1)
anchor = '    if (paddedRun && plan.srcStride[plan.axisCount - 1] - plan.runBytes <= UINT32_MAX) {'
patch = '''    // Exploratory host-only knob. Removed from the selected submission.
    if (plan.axisCount == 2 && plan.totalBytes > kGrain && plan.runBytes <= 8 &&
        plan.extent[1] >= 32 && plan.extent[0] >= 32 &&
        ((plan.extent[1] * plan.runBytes) % 32 || (plan.extent[0] * plan.runBytes) % 32) &&
        plan.srcStride[0] == plan.runBytes && plan.srcStride[1] == plan.extent[0] * plan.runBytes) {
        const char* setting = std::getenv("CTD_TRIAL_CORES");
        const uint32_t cap = setting ? static_cast<uint32_t>(std::strtoul(setting, nullptr, 10)) : 0;
        if (cap && cap < plan.blockCount) plan.blockCount = cap;
    }
'''
assert s.count(anchor) == 1
p.write_text(s.replace(anchor, patch + anchor), newline='\n')
runner = '''import hardware77 as hw
import sys

def cases():
    for dt,storage in [(4,'u1'),(1,'u2'),(27,'u2'),(0,'u4'),(9,'u8')]:
        for h,w in [(257,131),(129,131),(511,129),(65,257)]:
            for bias in [0,32]:
                yield f'odd_{h}x{w}_dt{dt}_off{bias}',[h,w],[1,0],[w,h],True,dt,storage,bias
hw.cases = cases
hw.main()
'''
(WORK / 'hardware_odd.py').write_text(runner, newline='\n')
with zipfile.ZipFile(WORK / 'trial.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted((trial / 'code').rglob('*')):
        if p.is_file(): z.writestr(p.relative_to(WORK).as_posix(), p.read_bytes())
    z.writestr('hardware_odd.py', runner)
print(WORK / 'trial.zip')
