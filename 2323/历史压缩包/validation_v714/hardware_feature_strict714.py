import sys,ast
from pathlib import Path
sys.path.insert(0,'/workspace/ctd_v713_hw')
import hardware_all11_713 as strict
ns={}
for node in ast.parse(Path('/workspace/ctd_v714_hw/hardware_feature_batch714.py').read_text()).body:
    if isinstance(node,ast.FunctionDef):exec(compile(ast.Module(body=[node],type_ignores=[]),'feature','exec'),ns)
strict.hw.cases=ns['cases']
strict.hw.main()
