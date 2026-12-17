import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path((ROOT / 'v78-workdir.txt').read_text().strip())
code = ROOT / 'code'
s = (WORK / 'suspects-key4.cpp').read_text()
extra = '''    // Additional measured odd-matrix families, with element-aligned GM biases.
    for (auto dt : {ge::DT_UINT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64}) {
        for (auto hw : {std::pair<int64_t,int64_t>{257,131},{129,131},{511,129},{65,257},
                        {127,255},{255,127},{259,133},{513,129},{129,513},{257,513}}) {
            for (size_t bias : {size_t(0),size_t(32),size_t(ElemBytes(dt)),size_t(512-ElemBytes(dt))}) {
                assert(RunCTDCase({hw.first,hw.second},{1,0},{hw.second,hw.first},true,dt,bias,
                                 nullptr,nullptr,nullptr,nullptr,nullptr));
                ++passed;
            }
        }
    }

'''
assert s.count('    struct B {') == 1
s = s.replace('    struct B {', extra + '    struct B {')
(WORK / 'strict-final.cpp').write_text(s, newline='\n')
cmd = ['g++','-O3','-std=c++17','-I'+str(WORK),'-I'+str(WORK/'mock_inc'),'-I'+str(code),'-I'+str(code/'op_kernel'),str(WORK/'strict-final.cpp'),'-o',str(WORK/'strict-final.exe')]
with (WORK/'strict-final-compile.log').open('w') as f:
    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
with (WORK/'strict-final.txt').open('w') as f:
    subprocess.run([str(WORK/'strict-final.exe')], stdout=f, stderr=subprocess.STDOUT, check=True)
out = (WORK/'strict-final.txt').read_text()
assert 'PASSED_CASES=10090' in out, out
report = {'passed':10090,'compiler':'g++ -O3 -std=c++17','last_line':out.splitlines()[-1]}
(ROOT/'v78-local-final.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
