import sys,inspect,re,json
from pathlib import Path
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware500
hw=hardware500.main_suite
standard=list(hw.cases())
driver=Path('/workspace/ctd_v715_hw/hardware_key5715.py').read_text()
exec(driver[:driver.index('rows=json.loads')])
hw.input_biases={}
def cases():
 if mode=='cold':
  order=Path('focus.txt').read_text().splitlines()
  selected={case[0]:case for case in standard}
  assert len(set(order))==30
  for n in order:
   t=selected[n];hw.input_biases[n]=0 if t[-1] else 32
   yield t
  return
 for dt in (1,27,0,9,10,3,8,6,7,2,4):
  eb=1 if dt in [2,4] else 2 if dt in [1,27,6,7] else 8 if dt in [9,10] else 4
  for i,(h,w) in enumerate([(5,819),(5,820),(17,241),(17,127),(17,128),(17,129),(17,143),(17,144),(17,145),(17,255),(19,255),(33,127),(33,129),(15,257),(13,513),(11,199),(9,911),(3,2731),(7,1171),(8,1024),(5,817),(5,818)]):
   for x,y in [(0,32),(511,0),(32,511)]:
    n=f'edge_{dt}_{i}_{y}';hw.input_biases[n]=x
    yield n,[h,w],[1,0],[w,h],True,dt,'u'+str(eb),y
  for i,(d,p) in enumerate([([2,3,4,5,7],[4,2,0,3,1]),([2]*12,list(range(12))[::-1]),([2,7,11,3],[0,2,1,3]),([3,5,8,5],[3,0,2,1]),([8,4,3,5,2],[1,2,4,0,3])]):
   n=f'axes_{dt}_{i}';hw.input_biases[n]=511
   yield n,d,p,[d[a] for a in p],True,dt,'u'+str(eb),32
hw.cases=cases
hw.main()
