from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;src=R/'work/word2/code';dst=R/'work/broad/code'
m=json.loads((R/'word2-source-manifest.json').read_text())
for n in m:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((src/n).read_bytes())
def edit(n,fn):
 p=dst/n;p.write_text(fn(p.read_text(encoding='utf-8')),encoding='utf-8',newline='\n')
edit('op_kernel/confusion_transpose_d_tiling_key.h',lambda s:s.replace('#define CTD_RAW 12\n','').replace('CTD_BATCH, CTD_RAW','CTD_BATCH'))
def host(s):
 a=s.index('bool TinyGatherPlan(');b=s.index('// Byte payloads',a);p=s[a:b]
 p=p.replace('p.totalBytes < 8192','p.totalBytes < 128')
 p=p.replace('p.runBytes != 32','(p.runBytes < 4 || p.runBytes > 64 || (p.runBytes & (p.runBytes - 1)))')
 p=p.replace('reads < 12','reads < 6')
 return (s[:a]+p+s[b:]).replace('GET_TPL_TILING_KEY(CTD_RAW)','GET_TPL_TILING_KEY(CTD_SEED)')
edit('op_host/confusion_transpose_d_tiling.cpp',host)
def kernel(s):
 s=s.replace('    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDFlat);\n','')
 a=s.index('    } else if constexpr (schMode == CTD_RAW) {');b=s.index('    } else if constexpr (schMode == CTD_BATCH)',a)
 return s[:a]+s[b:]
edit('op_kernel/confusion_transpose_d.cpp',kernel)
edit('tests/ut/op_host/test_confusion_transpose_d_tiling.cpp',lambda s:s.replace('GET_TPL_TILING_KEY(CTD_RAW)','GET_TPL_TILING_KEY(CTD_SEED)'))
edit('tests/ut/op_kernel/test_confusion_transpose_d.cpp',lambda s:s.replace(' || key == CTD_RAW',''))
m={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m}
(R/'broad-source-manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print('BROAD_STAGED',len(m))
