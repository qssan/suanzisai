import sys
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as suite
import numpy as np
old='dt==ACL_UINT8?1:'
assert suite.DRIVER.count(old)==1
suite.DRIVER=suite.DRIVER.replace(old,'(dt==ACL_UINT8||dt==ACL_INT8)?1:')
class Ramp:
 def integers(self,lo,hi,size,dtype): return (np.arange(size,dtype=np.uint32)%256).astype(dtype)
suite.np.random.default_rng=lambda seed: Ramp()
def cases():
 for dt in [4,2]:
  for h,w in [(3,65),(5,819),(5,820),(13,65),(17,31),(31,65),(33,63),(2,4095),(2,4096),(3,2731),(3,5461),(2,8192),(5,3277)]:
   for bias in [0,1,32,511]:yield f'bytes_{h}x{w}_dt{dt}_b{bias}',[h,w],[1,0],[w,h],True,dt,'u1',bias
  for run in [1,3,5,7,9,15,17,31]:
   for h,w in [(3,17),(7,11),(13,17)]:
    for bias in [0,1,32,511]:yield f'odd_{h}x{w}x{run}_dt{dt}_b{bias}',[h,w,run],[1,0,2],[w,h,run],True,dt,'u1',bias
  for rank in [6,9,12,13]:
   d=[2]*rank;p=list(range(rank))[::-1]
   for bias in [0,1,32,511]:yield f'high_r{rank}_dt{dt}_b{bias}',d,p,d,True,dt,'u1',bias
suite.cases=cases
suite.main()
