import os,sys,subprocess,inspect,re
from pathlib import Path
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware500
hw=hardware500.main_suite
pick=['nhwc_c48_p2_dt4_off32','public1_u2_27','public1_u8_9','public3_u4_0','descriptor_5x820_dt0_off32','descriptor_5x820_dt1_off32','descriptor_5x820_dt27_off32','public8_u4_0','grid_512x512_fp32']
cases=[r for r in hw.cases() if r[0] in pick]
assert len(cases)>=8
hw.cases=lambda:iter(cases)
source=re.sub(r'\b15\b','128',inspect.getsource(hw.main))
source=source.replace('records[i*128+5:(i+1)*128]','records[i*128:(i+1)*128]')
exec(source,hw.__dict__)
for target,label in [('/workspace/ctd_v714_hw/work/final','dense_recheck'),('/workspace/ctd_v715_hw/work/dense_safe','recheck')]:
 sys.argv=[sys.argv[0],target,label]
 hw.main()
