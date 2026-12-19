from pathlib import Path
import re,sys
r=Path(__file__).resolve().parent;tag=sys.argv[1];w=r/'work'
s=(w/tag/'code/op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf-8')
a=s.index('// A direct DMA cursor') if '// A direct DMA cursor' in s else s.index('// Whole-kernel ownership:')
b=s.index('\n#endif',a);s=s[a:b]+'\n'
s=re.sub(r'\(__ubuf__ (uint8_t|int32_t|float)\*\)uint64_t\(([^\n;]*?)\)',r'reinterpret_cast<\1*>(Arena(\2))',s)
(w/(tag+'_model_body.inc')).write_text(s,encoding='utf-8',newline='\n')
p=(r/'raw_model.cpp').read_text(encoding='utf-8').replace('"raw_model_body.inc"','"'+tag+'_model_body.inc"')
p=p.replace('NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows)','((t.tile&0x80000000U)?(rows%8?(rows+15U)/16U*16U:rows):NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows))')
(w/(tag+'_model.cpp')).write_text(p,encoding='utf-8',newline='\n')
