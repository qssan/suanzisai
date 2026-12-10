import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path((ROOT / 'v78-workdir.txt').read_text().strip())
runner = '''import hardware77 as main_suite
import hardware_edge as edge_suite

main_cases = main_suite.cases
def combined_cases():
    yield from main_cases()
    yield from edge_suite.cases()
assert len(list(combined_cases())) == 500
main_suite.cases = combined_cases
if __name__ == '__main__':
    main_suite.main()
'''
(WORK / 'hardware500.py').write_text(runner, encoding='utf-8', newline='\n')
shell = '''#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source /usr/local/Ascend/cann/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
set -u
for variant in "$@"; do
  test "$variant" = v6A -o "$variant" = v76 -o "$variant" = v77 -o "$variant" = v78
  (cd "$variant/code" && bash build.sh -j4) > "$variant/build-live.log" 2>&1
  echo "BUILD_PASS $variant"
  python3 hardware500.py "$variant" "hardware500-$(date +%s)"
done
'''
(WORK / 'run_hardware.sh').write_text(shell, encoding='utf-8', newline='\n')
with zipfile.ZipFile(WORK / 'ctd_v78_hardware_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for tag in ['v6A', 'v76', 'v77']:
        for p in sorted((WORK / tag / 'code').rglob('*')):
            if p.is_file():
                z.writestr(p.relative_to(WORK).as_posix(), p.read_bytes())
    for name in ['hardware.py', 'hardware77.py', 'hardware_edge.py', 'hardware500.py', 'run_hardware.sh']:
        z.writestr(name, (WORK / name).read_bytes())
bundle = WORK / 'ctd_v78_hardware_bundle.zip'
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
print(json.dumps({'bundle': str(bundle), 'bytes': bundle.stat().st_size, 'sha256': hashlib.sha256(bundle.read_bytes()).hexdigest()}, indent=2))
