import subprocess as sp
from pathlib import Path
import sys
sp.run([sys.executable,'-X','utf8','gen.py'],check=True)
sp.run('g++ -std=c++20 -O0 -w -fno-strict-aliasing -ffp-contract=off test.cpp -o test.exe'.split(),check=True)
with open('diff.log','wb') as f:
 p=sp.run([str(Path('test.exe').resolve())],stdout=sp.PIPE,stderr=f)
print(p.stdout.decode(),Path('diff.log').read_bytes()[-170:])
p.check_returncode()
Path('results.txt').write_bytes(p.stdout)
