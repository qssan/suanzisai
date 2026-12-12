from pathlib import Path
import re,sys
R=Path(__file__).resolve().parent
s=(R/'validate_payload8.py').read_text()
for b in [1,2,4,8]:
 v=s.replace('dt!=ge::DT_INT64 && dt!=ge::DT_UINT64','ElemBytes(dt)!='+str(b)).replace('uint64_t','uint'+str(b*8)+'_t').replace('payload8','typed'+str(b)).replace('PAYLOAD8','TYPED'+str(b))
 exec(v,{'__file__':__file__})
