from pathlib import Path
import re, shutil, subprocess, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build

D = build.D
ARCH = D.parent / 'arch_v58'
out = ''
for v in ['PB', 'A', 'B', 'C']:
    d = build.a if v == 'PB' else build.read(build.path(v)) if build.path(v).exists() else {n: (D / v / n).read_bytes() for n in build.a}
    s = d[build.H].decode().replace('\r', '')
    t = d[build.T].decode().replace('\r', '')
    f = d[build.K].decode().replace('\r', '')
    host = (
        build.chunk(t, 10, 18)
        + '''Plan run(uint64_t n,uint64_t c,uint64_t k,int mode,uint64_t elemSize,uint32_t cores){
 uint64_t ub=196608;
'''
        + build.chunk(t, 44, 49)
        + t[t.index('    const uint64_t yRowUnit'):t.index('    auto raw =')]
        + t[t.index('    const bool useTinySmallKey'):t.index('    if (useTinySmallKey) {')]
        + '''return {workers,wsSize,tile,useTinySmallKey?3:useFastBatchKey?1:useSingleTileRowKey?2:0};}'''
    )
    out += 'namespace host' + v + '{' + host + '}\n'
    s = s[s.index('namespace Ns'):] + f[f.index('template<uint32_t schMode>'):]
    s = s.replace('NsMultilabelMarginLoss', 'NS' + v).replace('void multilabel_margin_loss(', 'void kernel' + v + '(')
    s = re.sub(r'\*\)uint64_t\((256|2304|4352|6400|6656|6912|7424)U\);', r'*)(arena+\1U);', s)
    s = s.replace('MULTILABELMARGINLOSS_TPL_SCH_MODE_', '')
    out += s + '\n'
(D / 'generated.inc').write_bytes(out.encode())

mock = (D.parent / 'opt_v57/mock.hpp').read_text(encoding='utf-8-sig').split('template<class T>void MrgSort')[0]
mock = mock.replace('event,ub', 'event,ub,sync,pipe,zero,prune,sort')
mock = mock.replace('struct TPipe{', 'struct TPipe{ TPipe(){m.pipe++;}')
mock = mock.replace('gate->', 'm.sync++;gate->')
extra = (ARCH / 'extra.inc').read_text(encoding='utf-8-sig').replace('\r', '')
extra = extra.replace('m.ub=6464;', 'm.ub=7936;')
(D / 'mock.hpp').write_bytes((mock.replace('\r', '') + extra).encode())

shutil.copyfile(ARCH / 'cases.inc', D / 'cases.inc')
test_src = (ARCH / 'test.cpp').read_text(encoding='utf8').replace('\r', '')
test_src = test_src.replace(
    '#define CALL(K) if constexpr(v==0)kernelPB<K>(x,t,y,c,w,plan);else if constexpr(v==1)kernelA<K>(x,t,y,c,w,plan);else kernelB<K>(x,t,y,c,w,plan);',
    '#define CALL(K) if constexpr(v==0)kernelPB<K>(x,t,y,c,w,plan);else if constexpr(v==1)kernelA<K>(x,t,y,c,w,plan);else if constexpr(v==2)kernelB<K>(x,t,y,c,w,plan);else kernelC<K>(x,t,y,c,w,plan);',
)
test_src = test_src.replace('for(int v=0;v<3;v++)', 'for(int v=0;v<4;v++)')
test_src = test_src.replace(
    '(v==0?hostPB::run:v==1?hostA::run:hostB::run)',
    '(v==0?hostPB::run:v==1?hostA::run:v==2?hostB::run:hostC::run)',
)
test_src = test_src.replace(
    'auto fn=v==0?invoke<0,dt>:v==1?invoke<1,dt>:invoke<2,dt>;',
    'auto fn=v==0?invoke<0,dt>:v==1?invoke<1,dt>:v==2?invoke<2,dt>:invoke<3,dt>;',
)
# Also add extra Tiny edge cases: c=128 dense targets (used=64 > 32), rows=32 c=8 (rows>16), k!=c
test_src = test_src.replace(
    'test<T>("k7",4,96,r,2,2,false,7);',
    'test<T>("k7",4,96,r,2,2,false,7);\n  test<T>("tinyDense64",4,128,r,1,64);\n  test<T>("tinyDense127",4,128,r,1,127);\n  test<T>("tinyRows32",32,8,r,1,3);\n  test<T>("tinyRows64",64,8,r,1,4);',
)
(D / 'test.cpp').write_bytes(test_src.encode())

exe = D / 'test_s2.exe'
subprocess.run(['g++', '-std=c++20', '-O2', '-pthread', '-I', '.', 'test.cpp', '-o', 'test_s2.exe'], cwd=D, check=True)
res = subprocess.run([str(exe)], cwd=D, check=True)
print('VERIFY_S2_RC=', res.returncode)
