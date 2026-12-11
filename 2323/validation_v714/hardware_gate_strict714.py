import sys,ast
from pathlib import Path
sys.path.insert(0,'/workspace/ctd_v713_hw')
import hardware_all11_713 as strict
mode=sys.argv.pop(1);ns={'mode':mode}
for node in ast.parse(Path('/workspace/ctd_v714_hw/hardware_gate714.py').read_text()).body:
    if isinstance(node,ast.FunctionDef):exec(compile(ast.Module(body=[node],type_ignores=[]),'gate','exec'),ns)
old=ns['cases']
def cases():
    yield from old()
    if mode=='key1':
        for dt,storage in [(0,'u4'),(1,'u2'),(27,'u2'),(4,'u1'),(9,'u8')]:
            for bias in [0,32,511]:
                d=[2,3,4,32,64];p=[1,0,2,4,3]
                yield f'rect5_dt{dt}_o{bias}',d,p,[d[a] for a in p],True,dt,storage,bias
strict.hw.cases=cases
strict.hw.main()
