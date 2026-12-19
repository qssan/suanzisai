from pathlib import Path
import re
r=Path(__file__).resolve().parent
s=(r/'raw_kernels.txt').read_text(encoding='utf-8')
s='\n'.join(s.splitlines()[1:-1])+'\n'
s=re.sub(r'\(__ubuf__ (uint8_t|int32_t|float)\*\)uint64_t\(([^\n;]*?)\)',r'reinterpret_cast<\1*>(Arena(\2))',s)
assert ')uint64_t(' not in s
(r/'work/raw_model_body.inc').write_text(s,encoding='utf-8',newline='\n')
(r/'work/raw_model.cpp').write_bytes((r/'raw_model.cpp').read_bytes())
old=s.replace('if(start){set_flag(PIPE_V,PIPE_S,EVENT_ID0);wait_flag(PIPE_V,PIPE_S,EVENT_ID0);}','')
(r/'work/raw_model_body_old.inc').write_text(old,encoding='utf-8',newline='\n')
(r/'work/raw_model_old.cpp').write_text((r/'raw_model.cpp').read_text(encoding='utf-8').replace('"raw_model_body.inc"','"raw_model_body_old.inc"'),encoding='utf-8',newline='\n')
