from pathlib import Path
import json,hashlib,shutil
V=Path(__file__).resolve().parent
C=V/'work/raw/code'
baseline=V/'work/baseline/code'
if baseline.is_dir():
    for p in baseline.rglob('*'):
        if p.is_file():
            target=C/p.relative_to(baseline);target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(p.read_bytes())
def edit(name,old,new):
    p=C/name;s=p.read_text(encoding='utf-8');assert s.count(old)==1,(name,old[:60],s.count(old))
    p.write_text(s.replace(old,new),encoding='utf-8',newline='\n')
def load(name):return (C/name).read_text(encoding='utf-8')
def save(name,s):(C/name).write_text(s,encoding='utf-8',newline='\n')
k='op_kernel/confusion_transpose_d_tiling_key.h';s=load(k).replace('#define CTD_TINY 12\n','').replace('#define CTD_RAW 13','#define CTD_RAW 12').replace('CTD_BATCH, CTD_TINY, CTD_RAW','CTD_BATCH, CTD_RAW');save(k,s)
k='op_kernel/confusion_transpose_d.cpp';s=load(k)
a=s.index('__aicore__ inline void RawSeedGather(');b=s.index('__aicore__ inline void BatchGather(',a)
raw=(V/'raw_kernels.txt').read_text(encoding='utf-8')
s=s[:a]+raw+'\n'+s[b:]
s=s.replace('    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 13", CTDFlat);\n','')
s=s.replace('schMode == CTD_SEED || schMode == CTD_TINY','schMode == CTD_SEED')
s=s.replace('RawSeedGather(x, y, data);','''#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatSeedGather(x, y, data);
#else
        RawSeedGeneral(x, y, data);
#endif''')
s=s.replace('        BatchGather(x, y, data);','''#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        BatchGather(x, y, data);
#else
        RawBatch(x, y, data);
#endif''')
s=s.replace('GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling); FlatRowGather(x,y,data);','''GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatRowGather(x,y,data);
#else
        RawRows(x,y,data);
#endif''')
s=s.replace('GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling); FlatSeedGather(x,y,data);','''GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatSeedGather(x,y,data);
#else
        RawSeedGeneral(x,y,data);
#endif''')
s=s.replace('        FlatGather(x, y, data);','''#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatGather(x, y, data);
#else
        RawFlat(x,y,data);
#endif''')
before='''        if (data.groups > data.blocks) {
            SmallBatches(x, y, data);
        } else {
            SmallTranspose(x, y, data);
        }'''
assert before in s;s=s.replace(before,'''#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
'''+before+'''
#else
        RawSmall(x,y,data);
#endif''')
before='        SmallGather(x, y, data, rows, cols, SmallGatherAlignedRows(data.run, rows));'
assert before in s;s=s.replace(before,'''#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
'''+before+'''
#else
        RawSmallGather(x,y,data,rows,cols,SmallGatherAlignedRows(data.run,rows));
#endif''')
save(k,s)
# Budget actual raw UB prefix, rather than assuming queues reserve it.
k='op_host/confusion_transpose_d_tiling.cpp';s=load(k)
s=s.replace('std::min<uint64_t>(ub - 8192, 184U * 1024U)','std::min<uint64_t>(ub - 8192, 184U * 1024U) - 256U')
a=s.index('bool FlatPlan(');b=s.index('// Experimental whole-UB',a)
part=s[a:b].replace('188U * 1024U','184U * 1024U - 256U');s=s[:a]+part+s[b:];save(k,s)
k='tests/ut/op_kernel/test_confusion_transpose_d.cpp';s=load(k).replace(' || key == CTD_TINY','');save(k,s)
manifest={p.relative_to(C).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in C.rglob('*') if p.is_file() and 'build' not in p.relative_to(C).parts and 'build_out' not in p.relative_to(C).parts}
assert len(manifest)==38
(V/'raw-source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8',newline='\n')
print('RAW714_STAGED',len(manifest))
