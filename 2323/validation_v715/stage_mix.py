from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;m=json.loads((R/'source-manifests.json').read_text())
src=R/'work/fold/code';dst=R/'work/mix/code'
for n in m['baseline']:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((src/n).read_bytes())
s=(dst/'op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf-8');c=(R/'work/c01/code/op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf-8')
a=c.index('    // Exact integer LUT:');b=c.index('    auto pos=',a);fast=c[a:b]
at=s.index('    auto pos=',s.index('__aicore__ inline void RawFlat('))
s=s[:at]+'''    // Measured 64-bit payloads benefit from padded LUT; other dtype kernels
    // compile this block out and retain the lean folded generic path.
    if constexpr(kPayloadBytes==8){
'''+fast+'    }\n'+s[at:]
(dst/'op_kernel/confusion_transpose_d.cpp').write_text(s,encoding='utf-8',newline='\n')
m['mix']={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m['baseline']}
(R/'source-manifests.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n');print('MIX_STAGED')
